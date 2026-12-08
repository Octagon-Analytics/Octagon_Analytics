"""Leakage-aware UFC models for five pre-fight prediction questions.

All fighter-performance features are calculated from bouts before the event date.
"""

from __future__ import annotations

import re
import unicodedata
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
STAT_COLUMNS = ["sig_str_landed", "td_landed", "knockdowns", "sub_att", "ctrl_seconds"]
BASE_FEATURES = [
    "pre_bouts", "pre_win_pct", "last_3_win_pct", "age", "height_inches",
    "reach_inches", "pre_sig_str_landed_avg", "pre_td_landed_avg",
    "pre_knockdowns_avg", "pre_sub_att_avg", "pre_ctrl_seconds_avg",
    "days_since_last_fight", "strikes_absorbed_per_minute", "takedown_defense_pct",
]
WIN_NUMERIC_FEATURES = [f"{feature}_difference" for feature in BASE_FEATURES] + ["scheduled_rounds"]
WIN_CATEGORICAL_FEATURES = ["stance_matchup"]
WIN_FEATURES = WIN_NUMERIC_FEATURES + WIN_CATEGORICAL_FEATURES
BOUT_NUMERIC_FEATURES = (
    [f"red_{feature}" for feature in BASE_FEATURES]
    + [f"blue_{feature}" for feature in BASE_FEATURES]
    + [f"{feature}_difference" for feature in BASE_FEATURES]
    + ["scheduled_rounds"]
)
BOUT_CATEGORICAL_FEATURES = ["stance_matchup"]
FIGHT_FEATURES = BOUT_NUMERIC_FEATURES + BOUT_CATEGORICAL_FEATURES

QUESTIONS = {
    "win": {
        "title": "1. Which fighter is more likely to win?",
        "unit": "fighter-fight",
        "target": "Fighter win",
        "features": WIN_FEATURES,
        "categorical": WIN_CATEGORICAL_FEATURES,
        "description": "A fighter-perspective classification: does the selected fighter win this bout?",
    },
    "finish": {
        "title": "2. Will the bout end before a decision?",
        "unit": "fight",
        "target": "Finish",
        "features": FIGHT_FEATURES,
        "categorical": BOUT_CATEGORICAL_FEATURES,
        "description": "A fight-level classification: KO/TKO or submission rather than a judges' decision.",
    },
    "ko": {
        "title": "3. Will the bout end by KO/TKO?",
        "unit": "fight",
        "target": "KO/TKO",
        "features": FIGHT_FEATURES,
        "categorical": BOUT_CATEGORICAL_FEATURES,
        "description": "A fight-level classification using the recorded UFC method.",
    },
    "submission": {
        "title": "4. Will the bout end by submission?",
        "unit": "fight",
        "target": "Submission",
        "features": FIGHT_FEATURES,
        "categorical": BOUT_CATEGORICAL_FEATURES,
        "description": "A fight-level classification using the recorded UFC method.",
    },
    "long": {
        "title": "5. Will the bout last at least 10 minutes?",
        "unit": "fight",
        "target": "10+ minutes",
        "features": FIGHT_FEATURES,
        "categorical": BOUT_CATEGORICAL_FEATURES,
        "description": "A fight-level classification using elapsed bout time reconstructed from round and clock.",
    },
}


def clean_name(value: object) -> str:
    if pd.isna(value):
        return ""
    value = unicodedata.normalize("NFKD", str(value))
    value = "".join(char for char in value if not unicodedata.combining(char))
    value = re.sub(r"[^A-Za-z\s]", "", value)
    return re.sub(r"\s+", " ", value).strip().upper()


def parse_number(value: object) -> float:
    if pd.isna(value):
        return np.nan
    value = str(value).replace("%", "").replace("lbs.", "").replace('"', "").strip()
    return pd.to_numeric(value.replace("---", ""), errors="coerce")


def parse_of(value: object, position: int) -> float:
    match = re.match(r"^\s*(\d+)\s+of\s+(\d+)\s*$", str(value))
    return float(match.group(position + 1)) if match else np.nan


def parse_time(value: object) -> float:
    match = re.match(r"^\s*(\d+):(\d+)\s*$", str(value))
    return float(int(match.group(1)) * 60 + int(match.group(2))) if match else np.nan


def round_lengths(value: object) -> list[int]:
    match = re.search(r"\(([\d-]+)\)", str(value))
    return [int(minutes) for minutes in match.group(1).split("-")] if match else []


DIVISION_WEIGHTS = {
    "Atomweight": 105, "Strawweight": 115, "Flyweight": 125,
    "Bantamweight": 135, "Featherweight": 145, "Lightweight": 155,
    "Welterweight": 170, "Middleweight": 185, "Light Heavyweight": 205,
    "Heavyweight": 265,
}


def bout_weight_lbs(bout_type: object) -> float:
    """Return the usual division limit for a bout, when it is a named UFC division."""
    text = str(bout_type)
    for division, weight in sorted(DIVISION_WEIGHTS.items(), key=lambda item: len(item[0]), reverse=True):
        if division.lower() in text.lower():
            return float(weight)
    return np.nan


def fight_duration(row: pd.Series) -> float:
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
    return sum(lengths[: ending_round - 1]) * 60 + ending_time


def clean_stance(value: object) -> str:
    if pd.isna(value) or str(value).strip().title() in {"", "--", "---"}:
        return "Unknown"
    return str(value).strip().title()


def summarize_prior(earlier: pd.DataFrame, when: pd.Timestamp) -> dict:
    profile = {"pre_bouts": len(earlier)}
    profile["pre_win_pct"] = (earlier["won_fight"].sum() + 1) / (len(earlier) + 2)
    if earlier.empty:
        profile["last_3_win_pct"] = 0.5
        profile["days_since_last_fight"] = np.nan
    else:
        profile["last_3_win_pct"] = earlier["won_fight"].tail(3).mean()
        profile["days_since_last_fight"] = (when - earlier["event_date"].max()).days

    for column in STAT_COLUMNS:
        profile[f"pre_{column}_avg"] = earlier[column].mean()

    valid = earlier.dropna(subset=["sig_str_absorbed", "duration_seconds"])
    valid = valid.loc[valid["duration_seconds"] > 0]
    minutes = valid["duration_seconds"].sum() / 60
    profile["strikes_absorbed_per_minute"] = (
        valid["sig_str_absorbed"].sum() / minutes if minutes > 0 else np.nan
    )

    valid = earlier.dropna(subset=["opponent_td_landed", "opponent_td_attempted"])
    valid = valid.loc[
        (valid["opponent_td_attempted"] >= 0)
        & (valid["opponent_td_landed"] >= 0)
        & (valid["opponent_td_landed"] <= valid["opponent_td_attempted"])
    ]
    attempts = valid["opponent_td_attempted"].sum()
    profile["takedown_defense_pct"] = (
        100 * (1 - valid["opponent_td_landed"].sum() / attempts) if attempts > 0 else np.nan
    )
    return profile


def _load_bios() -> pd.DataFrame:
    bios = pd.read_csv(ROOT / "fighters_raw.csv")
    bios.columns = bios.columns.str.strip().str.lower().str.replace(".", "", regex=False)
    bios["fighter_key"] = bios["name"].map(clean_name)
    height = bios["height"].astype("string").str.extract(r"(\d+)'(\d+)")
    bios["height_inches"] = pd.to_numeric(height[0], errors="coerce") * 12 + pd.to_numeric(height[1], errors="coerce")
    bios["reach_inches"] = bios["reach"].map(parse_number)
    bios["weight_lbs"] = bios["weight"].map(parse_number)
    bios["dob"] = pd.to_datetime(bios["dob"], format="%b%d,%Y", errors="coerce")
    # A name alone is not a safe identifier: e.g., the data contains two Bruno Silvas.
    # Name plus DOB is stable in this source; the profile number keeps the ID unique if DOB is absent.
    bios["profile_number"] = bios.groupby("fighter_key").cumcount() + 1
    dob_part = bios["dob"].dt.strftime("%Y%m%d").fillna("NO_DOB")
    bios["fighter_id"] = bios["fighter_key"] + "__" + dob_part
    duplicate_ids = bios["fighter_id"].duplicated(keep=False)
    bios.loc[duplicate_ids, "fighter_id"] += "__P" + bios.loc[duplicate_ids, "profile_number"].astype(str)
    return bios[["fighter_id", "fighter_key", "name", "height_inches", "reach_inches", "weight_lbs", "dob", "stance"]].drop_duplicates("fighter_id")


def _assign_fighter_ids(frame: pd.DataFrame, bios: pd.DataFrame) -> pd.DataFrame:
    """Attach a fighter ID, resolving duplicate names from the bout's weight class.

    A duplicate name is only assigned when its bio profile has the uniquely closest
    listed weight. Ambiguous records are excluded from model rows instead of silently
    mixing two fighters' careers.
    """
    candidates_by_name = {
        key: group[["fighter_id", "weight_lbs"]].copy()
        for key, group in bios.groupby("fighter_key")
    }
    ids, status = [], []
    for fighter_key, division_weight in zip(frame["fighter_key"], frame["bout_weight_lbs"]):
        candidates = candidates_by_name.get(fighter_key)
        if candidates is None or candidates.empty:
            ids.append(f"{fighter_key}__NO_BIO")
            status.append("no_bio_match")
        elif len(candidates) == 1:
            ids.append(candidates.iloc[0]["fighter_id"])
            status.append("unique_name")
        elif pd.notna(division_weight) and candidates["weight_lbs"].notna().any():
            distances = (candidates["weight_lbs"] - division_weight).abs()
            minimum = distances.min()
            closest = candidates.loc[distances.eq(minimum)]
            if len(closest) == 1:
                ids.append(closest.iloc[0]["fighter_id"])
                status.append("division_resolved")
            else:
                ids.append(f"{fighter_key}__UNRESOLVED")
                status.append("ambiguous_duplicate")
        else:
            ids.append(f"{fighter_key}__UNRESOLVED")
            status.append("ambiguous_duplicate")
    resolved = frame.copy()
    resolved["fighter_id"] = ids
    resolved["identity_status"] = status
    return resolved


def _build_history() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    bios = _load_bios()
    raw = pd.read_csv(ROOT / "merged_stats_n_scorecards.csv")
    raw.columns = raw.columns.str.strip().str.lower()
    raw["event_date"] = pd.to_datetime(raw["event_date"], dayfirst=True, errors="coerce")
    valid = raw.dropna(subset=["event_date", "red_fighter_name", "blue_fighter_name"]).copy()
    valid = valid.loc[
        valid["red_fighter_result"].isin(["W", "L"])
        & valid["blue_fighter_result"].isin(["W", "L"])
    ].copy()

    red_keys = valid["red_fighter_name"].map(clean_name)
    blue_keys = valid["blue_fighter_name"].map(clean_name)
    valid["pair"] = [tuple(sorted(pair)) for pair in zip(red_keys, blue_keys)]
    valid = valid.drop_duplicates(["event_date", "pair"]).copy()
    valid["scheduled_rounds"] = valid["time_format"].map(lambda value: len(round_lengths(value)) or np.nan)
    valid["duration_seconds"] = valid.apply(fight_duration, axis=1)
    valid["bout_weight_lbs"] = valid["bout_type"].map(bout_weight_lbs)
    valid["fight_id"] = np.arange(len(valid))

    def side(prefix: str, other: str, corner: str) -> pd.DataFrame:
        frame = pd.DataFrame({
            "fight_id": valid["fight_id"],
            "event_date": valid["event_date"],
            "fighter": valid[f"{prefix}_fighter_name"],
            "opponent": valid[f"{other}_fighter_name"],
            "won_fight": valid[f"{prefix}_fighter_result"].eq("W").astype(int),
            "corner": corner,
            "method": valid["method"],
            "duration_seconds": valid["duration_seconds"],
            "scheduled_rounds": valid["scheduled_rounds"],
            "bout_weight_lbs": valid["bout_weight_lbs"],
        })
        frame["sig_str_landed"] = valid[f"{prefix}_fighter_sig_str"].map(lambda value: parse_of(value, 0))
        frame["td_landed"] = valid[f"{prefix}_fighter_td"].map(lambda value: parse_of(value, 0))
        frame["knockdowns"] = valid[f"{prefix}_fighter_kd"].map(parse_number)
        frame["sub_att"] = valid[f"{prefix}_fighter_sub_att"].map(parse_number)
        frame["ctrl_seconds"] = valid[f"{prefix}_fighter_ctrl"].map(parse_time)
        frame["sig_str_absorbed"] = valid[f"{other}_fighter_sig_str"].map(lambda value: parse_of(value, 0))
        frame["opponent_td_landed"] = valid[f"{other}_fighter_td"].map(lambda value: parse_of(value, 0))
        frame["opponent_td_attempted"] = valid[f"{other}_fighter_td"].map(lambda value: parse_of(value, 1))
        return frame

    history = pd.concat([side("red", "blue", "red"), side("blue", "red", "blue")], ignore_index=True)
    history["fighter_key"] = history["fighter"].map(clean_name)
    history["opponent_key"] = history["opponent"].map(clean_name)
    history = _assign_fighter_ids(history, bios)
    opponent_lookup = history[["opponent_key", "bout_weight_lbs"]].rename(columns={"opponent_key": "fighter_key"})
    opponent_ids = _assign_fighter_ids(opponent_lookup, bios)
    history["opponent_id"] = opponent_ids["fighter_id"].to_numpy()
    history["opponent_identity_status"] = opponent_ids["identity_status"].to_numpy()
    # Keep unresolved names out of model construction rather than combining two careers.
    history = history.loc[
        ~history["fighter_id"].str.endswith("__UNRESOLVED")
        & ~history["opponent_id"].str.endswith("__UNRESOLVED")
    ].copy()
    history = history.sort_values(["fighter_id", "event_date", "fight_id"]).reset_index(drop=True)

    summaries = []
    for _, fighter_history in history.groupby("fighter_id"):
        for date, same_day in fighter_history.groupby("event_date", sort=True):
            profile = summarize_prior(fighter_history.loc[fighter_history["event_date"] < date], date)
            summaries.extend({"row_index": index, **profile} for index in same_day.index)
    history = history.join(pd.DataFrame(summaries).set_index("row_index"))

    history = history.merge(bios.drop(columns=["name", "fighter_key"]), on="fighter_id", how="left")
    history["age"] = (history["event_date"] - history["dob"]).dt.days / 365.25
    return raw, valid, history, bios


def _build_tables(history: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    left = history[
        ["fight_id", "event_date", "fighter", "opponent", "fighter_id", "opponent_id", "won_fight", "corner",
         "method", "duration_seconds", "scheduled_rounds", "stance"] + BASE_FEATURES
    ].copy()
    right = history[["fight_id", "fighter_id", "stance"] + BASE_FEATURES].copy()
    rename = {"fighter_id": "opponent_id", "stance": "opponent_stance"}
    rename.update({feature: f"opponent_{feature}" for feature in BASE_FEATURES})
    table = left.merge(right.rename(columns=rename), on=["fight_id", "opponent_id"], how="inner", validate="one_to_one")
    for feature in BASE_FEATURES:
        table[f"{feature}_difference"] = table[feature] - table[f"opponent_{feature}"]
    table["stance_matchup"] = table["stance"].map(clean_stance) + " vs " + table["opponent_stance"].map(clean_stance)
    fighter = table.loc[(table["pre_bouts"] > 0) & (table["opponent_pre_bouts"] > 0)].copy()

    fight = fighter.loc[fighter["corner"].eq("red")].copy()
    fight["finish"] = ~fight["method"].fillna("").str.contains("DEC", case=False)
    fight["ko"] = fight["method"].fillna("").str.contains("KO/TKO", case=False, regex=False)
    fight["submission"] = fight["method"].fillna("").str.contains("SUBMISSION", case=False)
    fight["long"] = fight["duration_seconds"].ge(600)
    for target in ["finish", "ko", "submission", "long"]:
        fight[target] = fight[target].astype(int)

    for feature in BASE_FEATURES:
        fight[f"red_{feature}"] = fight[feature]
        fight[f"blue_{feature}"] = fight[f"opponent_{feature}"]
    return fighter, fight


def _chronological_split(table: pd.DataFrame) -> tuple[pd.Timestamp, pd.DataFrame, pd.DataFrame]:
    dates = np.sort(table["event_date"].dropna().unique())
    cutoff = pd.Timestamp(dates[int(len(dates) * 0.80)])
    return cutoff, table.loc[table["event_date"] < cutoff], table.loc[table["event_date"] >= cutoff]


def _make_pipeline(features: list[str], categorical: list[str], kind: str) -> Pipeline:
    numeric = [feature for feature in features if feature not in categorical]
    scaled_numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    tree_numeric = SimpleImputer(strategy="median", add_indicator=True)
    numeric_transformer = scaled_numeric if kind == "logistic" else tree_numeric
    preprocessor = ColumnTransformer([
        ("numeric", numeric_transformer, numeric),
        ("stance", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])
    if kind == "logistic":
        model = LogisticRegression(C=0.4, max_iter=3000, random_state=42)
    elif kind == "forest":
        model = RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=20,
            max_features="sqrt", n_jobs=-1, random_state=42)
    else:
        model = GradientBoostingClassifier(
            n_estimators=120, learning_rate=0.035, max_depth=2,
            min_samples_leaf=18, subsample=0.8, random_state=42)
    
    return Pipeline([("prep", preprocessor), ("model", model)])


def _score(target: pd.Series, probability: np.ndarray) -> dict:
    return {
        "Accuracy": accuracy_score(target, probability >= 0.5),
        "ROC AUC": roc_auc_score(target, probability),
        "Brier score": brier_score_loss(target, probability),
    }


@lru_cache(maxsize=1)
def load_artifacts() -> dict:
    raw, valid, history, bios = _build_history()
    fighter, fight = _build_tables(history)
    cutoff, _, _ = _chronological_split(fight)
    live_models, test_models, scores = {}, {}, []
    for key, detail in QUESTIONS.items():
        table = fighter.rename(columns={"won_fight": "target"}) if key == "win" else fight.rename(columns={key: "target"})
        train = table.loc[table["event_date"] < cutoff]
        test = table.loc[table["event_date"] >= cutoff]
        fitted = {
            "Logistic regression": _make_pipeline(detail["features"], detail["categorical"], "logistic"),
            "Gradient boosting": _make_pipeline(detail["features"], detail["categorical"], "tree"),
            "Random forest": _make_pipeline(detail["features"], detail["categorical"], "forest")
        }
        baseline = np.repeat(train["target"].mean(), len(test))
        for name, model in fitted.items():
            model.fit(train[detail["features"]], train["target"])
        probabilities = [("Baseline", baseline)] + [
            (name, model.predict_proba(test[detail["features"]])[:, 1]) for name, model in fitted.items()
        ]
        for name, probability in probabilities:
            scores.append({
                "Question": detail["title"], "Approach": name,
                **_score(test["target"], probability), "Test rows": len(test),
                "Positive rate": test["target"].mean(),
            })
        # Preserve models trained only before the cutoff for honest historical test cases.
        test_models[key] = deepcopy(fitted)
        for model in fitted.values():
            model.fit(table[detail["features"]], table["target"])
        live_models[key] = fitted

    names = pd.concat([
        bios[["fighter_id", "name", "dob"]],
        history[["fighter_id", "fighter"]].rename(columns={"fighter": "name"}).assign(dob=pd.NaT),
    ]).dropna(subset=["fighter_id"]).drop_duplicates("fighter_id")
    names["duplicate_name"] = names["name"].duplicated(keep=False)
    names["name"] = np.where(
        names["duplicate_name"],
        names["name"] + " (" + names["dob"].dt.strftime("%Y").fillna("ID " + names["fighter_id"].str[-8:]) + ")",
        names["name"],
    )
    names = names[["fighter_id", "name"]].sort_values("name")
    # Missingness of the model features (rows actually used for modeling), by period.
    feature_labels = {
        "reach_inches": "Reach", "height_inches": "Height", "age": "Age",
        "takedown_defense_pct": "Takedown defense", "pre_ctrl_seconds_avg": "Avg. control time",
        "strikes_absorbed_per_minute": "Sig. strikes absorbed per minute",
        "pre_bouts": "UFC bouts", "pre_win_pct": "Smoothed win rate", "last_3_win_pct": "Last 3 fight win rate",
        "pre_sig_str_landed_avg": "Avg. sig. strikes landed", "pre_td_landed_avg": "Avg. takedowns landed",
        "pre_knockdowns_avg": "Avg. knockdowns", "pre_sub_att_avg": "Avg. submission attempts",
        "days_since_last_fight": "Days since last fight",
    }
    period = np.where(fighter["event_date"] < cutoff, "Train", "Test")
    missing = fighter[list(feature_labels)].isna().groupby(period).mean().mul(100).round(1).T
    missing = (
        missing.loc[missing.max(axis=1) > 0, ["Train", "Test"]]
        .rename(index=feature_labels, columns={"Train": "Training missing %", "Test": "Test missing %"})
        .rename_axis("Model feature").reset_index().sort_values("Test missing %", ascending=False)
    )
    diagnostics = {
        "Raw fight rows": len(raw), "Completed W/L fights retained": len(valid),
        "Fighter-fight rows": len(history), "Unique fighters": history["fighter_id"].nunique(),
        "Date range": f"{history['event_date'].min():%b %Y} - {history['event_date'].max():%b %Y}",
        "Rows excluded before modeling": len(raw) - len(valid), "Chronological cutoff": cutoff,
        "Debut fights excluded": len(valid) - len(fight), "Modeled fights": len(fight),
        "Train bio missing %": fighter.loc[fighter["event_date"] < cutoff, "height_inches"].isna().mean() * 100,
        "Test bio missing %": fighter.loc[fighter["event_date"] >= cutoff, "height_inches"].isna().mean() * 100,
        "Duplicate-name bouts resolved by division": int(history["identity_status"].eq("division_resolved").sum() / 2),
    }
    return {
        "raw": raw, "valid": valid, "history": history, "bios": bios,
        "fighter": fighter, "fight": fight, "scores": pd.DataFrame(scores),
        "live_models": live_models, "test_models": test_models, "names": names, "missing": missing,
        "diagnostics": diagnostics, "cutoff": cutoff,
    }


def _profile_at(artifacts: dict, fighter_id: str, when: pd.Timestamp) -> dict:
    history, bios = artifacts["history"], artifacts["bios"]
    earlier = history.loc[
        (history["fighter_id"] == fighter_id) & (history["event_date"] < when)
    ].sort_values(["event_date", "fight_id"])
    profile = {feature: np.nan for feature in BASE_FEATURES}
    profile.update(summarize_prior(earlier, when))
    profile["stance"] = "Unknown"
    bio = bios.loc[bios["fighter_id"] == fighter_id].head(1)
    if not bio.empty:
        row = bio.iloc[0]
        profile["height_inches"] = row["height_inches"]
        profile["reach_inches"] = row["reach_inches"]
        profile["stance"] = clean_stance(row["stance"])
        if pd.notna(row["dob"]):
            profile["age"] = (when - row["dob"]).days / 365.25
    return profile


def predict_matchup(fighter_a: str, fighter_b: str, event_date: object, scheduled_rounds: int = 3, use_heldout_models: bool = False) -> dict:
    """Return five matchup probabilities, optionally using pre-cutoff held-out models."""
    artifacts = load_artifacts()
    names, when = artifacts["names"], pd.Timestamp(event_date)
    key_a = names.loc[names["name"] == fighter_a, "fighter_id"].iloc[0]
    key_b = names.loc[names["name"] == fighter_b, "fighter_id"].iloc[0]
    a, b = _profile_at(artifacts, key_a, when), _profile_at(artifacts, key_b, when)

    forward = {f"{feature}_difference": a[feature] - b[feature] for feature in BASE_FEATURES}
    reverse = {f"{feature}_difference": b[feature] - a[feature] for feature in BASE_FEATURES}
    forward.update({"scheduled_rounds": scheduled_rounds, "stance_matchup": f"{a['stance']} vs {b['stance']}"})
    reverse.update({"scheduled_rounds": scheduled_rounds, "stance_matchup": f"{b['stance']} vs {a['stance']}"})
    forward_frame, reverse_frame = pd.DataFrame([forward]), pd.DataFrame([reverse])
    winner = {}
    model_set = artifacts["test_models"] if use_heldout_models else artifacts["live_models"]
    for name, model in model_set["win"].items():
        probability_a = model.predict_proba(forward_frame[WIN_FEATURES])[:, 1][0]
        probability_b = model.predict_proba(reverse_frame[WIN_FEATURES])[:, 1][0]
        winner[name] = float(probability_a / (probability_a + probability_b))

    bout_row = {"scheduled_rounds": scheduled_rounds, "stance_matchup": f"{a['stance']} vs {b['stance']}"}
    for feature in BASE_FEATURES:
        bout_row[f"red_{feature}"] = a[feature]
        bout_row[f"blue_{feature}"] = b[feature]
        bout_row[f"{feature}_difference"] = a[feature] - b[feature]
    bout_frame = pd.DataFrame([bout_row])
    bout = {
        key: {
            name: float(model.predict_proba(bout_frame[FIGHT_FEATURES])[:, 1][0])
            for name, model in model_set[key].items()
        }
        for key in ["finish", "ko", "submission", "long"]
    }
    return {"a": a, "b": b, "winner": winner, "bout": bout}


def predict_winner(fighter_a: str, fighter_b: str, event_date: object, scheduled_rounds: int = 3, use_heldout_models: bool = False) -> dict:
    output = predict_matchup(fighter_a, fighter_b, event_date, scheduled_rounds, use_heldout_models)
    return {"a": output["a"], "b": output["b"], "probabilities": output["winner"]}
