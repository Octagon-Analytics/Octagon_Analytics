"""Shared training and prediction code for the Octagon Analytics app.

All performance features are lagged: a row only uses results and in-fight
statistics from bouts that occurred before that row's event date.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder


ROOT = Path(__file__).resolve().parent
STAT_COLUMNS = [
    "sig_str_landed", "td_landed", "knockdowns",
    "sub_att", "ctrl_seconds"
]
BASE_FEATURES = [
    "pre_bouts", "pre_win_pct", "last_3_win_pct", "age", "height_inches",
    "reach_inches", "pre_sig_str_landed_avg", "pre_td_landed_avg",
    "pre_knockdowns_avg", "pre_sub_att_avg", "pre_ctrl_seconds_avg",
    "days_since_last_fight", "strikes_absorbed_per_minute", "takedown_defense_pct",
]
NUMERIC_FEATURES = [f"{feature}_difference" for feature in BASE_FEATURES] + ["scheduled_rounds"]
CATEGORICAL_FEATURES = ["stance_matchup"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

#	Standardizes fighter names so they match across datasets and removes accents and punctuation and converts to uppercase.
def clean_name(value: object) -> str:
    """Create a reliable matching key without changing the display name."""
    if pd.isna(value):
        return ""
    value = unicodedata.normalize("NFKD", str(value))
    value = "".join(c for c in value if not unicodedata.combining(c))
    value = re.sub(r"[^A-Za-z\s]", "", value)
    return re.sub(r"\s+", " ", value).strip().upper()

# Converts text like "155 lbs." into a number like 155
def parse_number(value: object) -> float:
    if pd.isna(value):
        return np.nan
    value = str(value).replace("%", "").replace("lbs.", "").replace('"', "").strip()
    return pd.to_numeric(value.replace("---", ""), errors="coerce")

# Splits stats like "12 of 30" into 12 landed or 30 attempted
def parse_of(value: object, position: int) -> float:
    """Extract landed (0) or attempted (1) from strings like '12 of 30'."""
    match = re.match(r"^\s*(\d+)\s+of\s+(\d+)\s*$", str(value))
    return float(match.group(position + 1)) if match else np.nan

# Converts control time like "2:30" into 150 seconds
def parse_time(value: object) -> float:
    """Return control time in seconds from an M:SS value."""
    match = re.match(r"^\s*(\d+):(\d+)\s*$", str(value))
    return float(int(match.group(1)) * 60 + int(match.group(2))) if match else np.nan


#Reads scheduled round lengths in minutes, such as (5-5-5)
def round_lengths(value):
    match = re.search(r"\(([\d-]+)\)", str(value))

    if match is None:
        return []

    return [int(value) for value in match.group(1).split("-")]


#Calculates how long the completed fight lasted in seconds
def fight_duration(row):
    lengths = round_lengths(row["time_format"])
    ending_round = pd.to_numeric(row["round"], errors="coerce")
    ending_time = parse_time(row["time"])

    if pd.isna(ending_round) or pd.isna(ending_time):
        return np.nan

    ending_round = int(ending_round)

    if ending_round < 1 or ending_round > len(lengths):
        return np.nan

    if ending_time > lengths[ending_round - 1] * 60:
        return np.nan

    return sum(lengths[:ending_round - 1]) * 60 + ending_time


#Uses a consistent label when stance information is missing
def clean_stance(value):
    if pd.isna(value):
        return "Unknown"

    stance = str(value).strip().title()

    if stance in ["", "--", "---"]:
        return "Unknown"

    return stance


#Calculates performance features from earlier fights only
def summarize_prior(earlier, when):
    profile = {}

    profile["pre_bouts"] = len(earlier)
    wins = earlier["won_fight"].sum()
    profile["pre_win_pct"] = (wins + 1) / (len(earlier) + 2)

    if earlier.empty:
        profile["last_3_win_pct"] = 0.5
        profile["days_since_last_fight"] = np.nan
    else:
        profile["last_3_win_pct"] = earlier["won_fight"].tail(3).mean()
        profile["days_since_last_fight"] = (
            when - earlier["event_date"].max()
        ).days

    for column in STAT_COLUMNS:
        profile[f"pre_{column}_avg"] = earlier[column].mean()

    #Uses total significant strikes absorbed divided by total valid fight time
    valid = earlier.dropna(
        subset=["sig_str_absorbed", "duration_seconds"]
    )
    valid = valid[valid["duration_seconds"] > 0]
    minutes = valid["duration_seconds"].sum() / 60

    profile["strikes_absorbed_per_minute"] = np.nan
    if minutes > 0:
        profile["strikes_absorbed_per_minute"] = (
            valid["sig_str_absorbed"].sum() / minutes
        )

    #Defense is the percentage of opponent takedown attempts stopped
    valid = earlier.dropna(
        subset=["opponent_td_landed", "opponent_td_attempted"]
    )
    valid = valid[
        (valid["opponent_td_attempted"] >= 0)
        & (valid["opponent_td_landed"] >= 0)
        & (valid["opponent_td_landed"] <= valid["opponent_td_attempted"])
    ]

    attempts = valid["opponent_td_attempted"].sum()
    landed = valid["opponent_td_landed"].sum()

    profile["takedown_defense_pct"] = np.nan
    if attempts > 0:
        profile["takedown_defense_pct"] = 100 * (
            1 - landed / attempts
        )

    return profile

# Loads fighter information and cleans height, reach, weight, and birth dates.
def _load_bios() -> pd.DataFrame:
    bios = pd.read_csv(ROOT / "fighters_raw.csv")
    bios.columns = bios.columns.str.strip().str.lower().str.replace(".", "", regex=False)
    bios["fighter_key"] = bios["name"].map(clean_name)
    height = bios["height"].astype("string").str.extract(r"(\d+)'(\d+)")
    bios["height_inches"] = pd.to_numeric(height[0], errors="coerce") * 12 + pd.to_numeric(height[1], errors="coerce")
    bios["reach_inches"] = bios["reach"].map(parse_number)
    bios["weight_lbs"] = bios["weight"].map(parse_number)
    bios["dob"] = pd.to_datetime(bios["dob"], format="%b%d,%Y", errors="coerce")
    return bios[["fighter_key", "name", "height_inches", "reach_inches", "weight_lbs", "dob", "stance"]].drop_duplicates("fighter_key")

# Creates two rows per fight—one for each fighter—and calculates previous fight counts, win rates, recent form, and average stats. 
# Shifts performance stats back so the current fight’s results aren’t used to predict itself.
def _build_fighter_fights() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Make two fighter-perspective rows per completed fight with lagged data."""
    fights = pd.read_csv(ROOT / "merged_stats_n_scorecards.csv")
    fights.columns = fights.columns.str.strip().str.lower()
    fights["event_date"] = pd.to_datetime(fights["event_date"], dayfirst=True, errors="coerce")
    fights = fights.dropna(subset=["event_date", "red_fighter_name", "blue_fighter_name"])
    fights = fights.loc[
        fights["red_fighter_result"].isin(["W", "L"])
        & fights["blue_fighter_result"].isin(["W", "L"])
    ].copy()
    #Removes duplicate fights even if fighter ordering is reversed
    red_keys = fights["red_fighter_name"].map(clean_name)
    blue_keys = fights["blue_fighter_name"].map(clean_name)

    fights["pair"] = [
        tuple(sorted([red, blue]))
        for red, blue in zip(red_keys, blue_keys)
    ]

    fights = fights.drop_duplicates(["event_date", "pair"]).copy()

    #Scheduled rounds are known before the fight
    fights["scheduled_rounds"] = fights["time_format"].map(
        lambda value: len(round_lengths(value)) or np.nan
    )

    #Actual duration is only used when calculating later fights history
    fights["duration_seconds"] = fights.apply(fight_duration, axis=1)
    fights["fight_id"] = np.arange(len(fights))

    def side(prefix: str, other: str) -> pd.DataFrame:
        frame = pd.DataFrame({
            "fight_id": fights["fight_id"], "event_date": fights["event_date"],
            "fighter": fights[f"{prefix}_fighter_name"],
            "opponent": fights[f"{other}_fighter_name"],
            "won_fight": fights[f"{prefix}_fighter_result"].eq("W").astype(int),
        })
        frame["sig_str_landed"] = fights[f"{prefix}_fighter_sig_str"].map(lambda x: parse_of(x, 0))
        frame["sig_str_attempted"] = fights[f"{prefix}_fighter_sig_str"].map(lambda x: parse_of(x, 1))
        frame["td_landed"] = fights[f"{prefix}_fighter_td"].map(lambda x: parse_of(x, 0))
        frame["td_attempted"] = fights[f"{prefix}_fighter_td"].map(lambda x: parse_of(x, 1))
        frame["sub_att"] = fights[f"{prefix}_fighter_sub_att"].map(parse_number)
        frame["rev"] = fights[f"{prefix}_fighter_rev"].map(parse_number)
        frame["ctrl_seconds"] = fights[f"{prefix}_fighter_ctrl"].map(parse_time)
        frame["knockdowns"] = fights[f"{prefix}_fighter_kd"].map(parse_number)
        frame["sig_str_absorbed"] = fights[f"{other}_fighter_sig_str"].map(lambda value: parse_of(value, 0))
        frame["opponent_td_landed"] = fights[f"{other}_fighter_td"].map(lambda value: parse_of(value, 0))
        frame["opponent_td_attempted"] = fights[f"{other}_fighter_td"].map(lambda value: parse_of(value, 1))
        frame["duration_seconds"] = fights["duration_seconds"]
        frame["scheduled_rounds"] = fights["scheduled_rounds"]
        return frame

    history = pd.concat([side("red", "blue"), side("blue", "red")], ignore_index=True)
    history["fighter_key"] = history["fighter"].map(clean_name)
    history["opponent_key"] = history["opponent"].map(clean_name)
    history = history.sort_values(["fighter_key", "event_date", "fight_id"]).reset_index(drop=True)
    #Calculates each fighters features using strictly earlier dates
    #This also prevents same-day tournament results from leaking into inputs
    summaries = []

    for fighter_key, fighter_history in history.groupby("fighter_key"):
        for date, same_day in fighter_history.groupby("event_date", sort=True):
            earlier = fighter_history[
                fighter_history["event_date"] < date
            ]

            profile = summarize_prior(earlier, date)

            for index in same_day.index:
                summaries.append({"row_index": index, **profile})

    summary_table = pd.DataFrame(summaries).set_index("row_index")
    history = history.join(summary_table)

    #Loads fighter information before merging it with fight history
    bios = _load_bios()
    history = history.merge(
        bios.drop(columns="name"),
        on="fighter_key",
        how="left",
    )

    history["age"] = (
        history["event_date"] - history["dob"]
    ).dt.days / 365.25

    return history, bios

# Calculates fighter stats minus opponent stats. For example, a 75-inch reach versus 72 inches becomes +3. 
# Excludes matchups where either fighter has no previous UFC bouts.
def _matchup_table(history: pd.DataFrame) -> pd.DataFrame:
    left_columns = ["fight_id", "event_date", "fighter", "opponent",
        "fighter_key", "opponent_key", "won_fight",
        "stance", "scheduled_rounds"] + BASE_FEATURES

    left = history[left_columns].copy()

    right = history[["fight_id", "fighter_key", "stance"] + BASE_FEATURES].copy()

    rename_columns = {
        "fighter_key": "opponent_key",
        "stance": "opponent_stance",
    }

    for feature in BASE_FEATURES:
        rename_columns[feature] = "opponent_" + feature

    right = right.rename(columns=rename_columns)

    table = left.merge(
        right,
        on=["fight_id", "opponent_key"],
        how="inner",
        validate="one_to_one",
    )

    for feature in BASE_FEATURES:
        table[feature + "_difference"] = (
            table[feature] - table["opponent_" + feature]
        )

    table["stance_matchup"] = (
        table["stance"].map(clean_stance)
        + " vs "
        + table["opponent_stance"].map(clean_stance)
    )

    return table[
        (table["pre_bouts"] > 0)
        & (table["opponent_pre_bouts"] > 0)
    ].copy()


# Sets up logistic regression and gradient boosting. Fills missing values with medians and scales inputs for logistic regression.
def _make_models() -> dict[str, Pipeline]:
    prep_scaled = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(
                strategy="median",
                add_indicator=True,
            )),
            ("scale", StandardScaler()),
        ]), NUMERIC_FEATURES),

        ("stance", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        ), CATEGORICAL_FEATURES),
    ])

    prep_tree = ColumnTransformer([
        ("numeric", SimpleImputer(
            strategy="median",
            add_indicator=True,
        ), NUMERIC_FEATURES),

        ("stance", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        ), CATEGORICAL_FEATURES),
    ])

    return {
        "Logistic regression": Pipeline([
            ("prep", prep_scaled),
            ("model", LogisticRegression(
                C=0.4,
                max_iter=3000,
                random_state=42,
            )),
        ]),

        "Gradient boosting": Pipeline([
            ("prep", prep_tree),
            ("model", GradientBoostingClassifier(
                n_estimators=120,
                learning_rate=0.035,
                max_depth=2,
                min_samples_leaf=18,
                subsample=0.8,
                random_state=42,
            )),
        ]),
    }

# Splits by date: earlier roughly 80% of event dates for training, latest 20% for testing.
def _chronological_split(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    dates = np.sort(table["event_date"].dropna().unique())
    cutoff = pd.Timestamp(dates[int(len(dates) * 0.80)])
    train = table.loc[table["event_date"] < cutoff]
    test = table.loc[table["event_date"] >= cutoff]
    return train, test, cutoff

# Runs data preparation, trains and evaluates both models, then retrains them on all available history for website predictions.
# Caches the results to avoid repeating the work each time.
@lru_cache(maxsize=1)
def load_artifacts() -> dict:
    history, bios = _build_fighter_fights()
    table = _matchup_table(history)
    train, test, cutoff = _chronological_split(table)
    models = _make_models()
    metrics = []
    for name, model in models.items():
        model.fit(train[FEATURES], train["won_fight"])
        probability = model.predict_proba(test[FEATURES])[:, 1]
        metrics.append({
            "Model": name,
            "Accuracy": accuracy_score(test["won_fight"], probability >= 0.5),
            "ROC AUC": roc_auc_score(test["won_fight"], probability),
            "Brier score": brier_score_loss(test["won_fight"], probability),
        })
    # Refit on all available historical rows before serving live matchups.
    for model in models.values():
        model.fit(table[FEATURES], table["won_fight"])
    names = bios[["fighter_key", "name"]].copy()
    names = pd.concat([names, history[["fighter_key", "fighter"]].rename(columns={"fighter": "name"})])
    names = names.dropna().drop_duplicates("fighter_key").sort_values("name")
    return {
        "history": history, "bios": bios, "models": models, "metrics": pd.DataFrame(metrics),
        "names": names, "cutoff": cutoff, "latest_date": history["event_date"].max(),
        "training_rows": len(train), "test_rows": len(test), "fights": table["fight_id"].nunique(),
    }

# Builds a fighter’s statistical profile using fights before the selected matchup date.
def _profile_at(history: pd.DataFrame, bios: pd.DataFrame, fighter_key: str, when: pd.Timestamp) -> dict:
    earlier = history.loc[(history["fighter_key"] == fighter_key) & (history["event_date"] < when)].sort_values(["event_date", "fight_id"])
    bio = bios.loc[bios["fighter_key"] == fighter_key].head(1)
    profile = {feature: np.nan for feature in BASE_FEATURES}
    profile.update(summarize_prior(earlier, when))
    profile["stance"] = "Unknown"

    if not bio.empty:
        row = bio.iloc[0]

        profile["height_inches"] = row["height_inches"]
        profile["reach_inches"] = row["reach_inches"]
        profile["stance"] = clean_stance(row["stance"])

        if pd.notna(row["dob"]):
            profile["age"] = (when - row["dob"]).days / 365.25

    return profile

# Compares the selected fighters, gets predictions from both models, and normalizes the probabilities so the two fighters’ chances add up to 100%.
def predict_matchup(fighter_a: str,fighter_b: str,event_date: object,scheduled_rounds: int = 3) -> dict:
    artifacts = load_artifacts()
    names = artifacts["names"]
    key_a = names.loc[names["name"] == fighter_a, "fighter_key"].iloc[0]
    key_b = names.loc[names["name"] == fighter_b, "fighter_key"].iloc[0]
    when = pd.Timestamp(event_date)
    a = _profile_at(artifacts["history"], artifacts["bios"], key_a, when)
    b = _profile_at(artifacts["history"], artifacts["bios"], key_b, when)
    forward_row = {}
    reverse_row = {}

    for feature in BASE_FEATURES:
        difference = a[feature] - b[feature]
        forward_row[feature + "_difference"] = difference
        reverse_row[feature + "_difference"] = -difference

    #The number of scheduled rounds stays the same in either direction
    forward_row["scheduled_rounds"] = scheduled_rounds
    reverse_row["scheduled_rounds"] = scheduled_rounds

    #Stances swap when the fighter order swaps
    forward_row["stance_matchup"] = a["stance"] + " vs " + b["stance"]
    reverse_row["stance_matchup"] = b["stance"] + " vs " + a["stance"]

    forward = pd.DataFrame([forward_row])
    reverse = pd.DataFrame([reverse_row])

    result = {}
    for name, model in artifacts["models"].items():
        raw_a = model.predict_proba(forward[FEATURES])[:, 1][0]
        raw_b = model.predict_proba(reverse[FEATURES])[:, 1][0]
        # Normalization makes displayed A/B probabilities complementary even for trees.
        result[name] = float(raw_a / (raw_a + raw_b))
    return {"probabilities": result, "a": a, "b": b, "date": when, "latest_date": artifacts["latest_date"]}
