import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"

TEAM_NAME_MAP = {
    "South Korea": "Korea Republic",
    "Czech Republic": "Czechia",
    "Bosnia & Herzegovina": "Bosnia and Herzegovina",
    "Ivory Coast": "Côte d'Ivoire",
    "Turkey": "Türkiye",
    "Iran": "IR Iran",
    "Cape Verde": "Cabo Verde",
    "DR Congo": "Congo DR",
}

HOST_COUNTRY_CITIES = {
    "Mexico": [
        "Mexico City",
        "Guadalajara",
        "Monterrey",
        "Zapopan",
        "Guadalajara (Zapopan)",
    ],
    "Canada": [
        "Toronto",
        "Vancouver",
        "Montreal",
        "Edmonton",
        "Winnipeg",
        "Ottawa",
        "Calgary",
    ],
    "USA": [
        "New York",
        "East Rutherford",
        "Boston",
        "Foxborough",
        "Los Angeles",
        "San Francisco",
        "Santa Clara",
        "Seattle",
        "Atlanta",
        "Philadelphia",
        "Houston",
        "Dallas",
        "Kansas City",
        "Miami",
        "Denver",
        "Cincinnati",
        "Charlotte",
        "Minneapolis",
        "Jacksonville",
        "Orlando",
        "Salt Lake",
    ],
}

DEFAULT_RANK_POINTS = 1500.0
RATING_SCALE = 420.0
DRAW_BASE = 0.18
DRAW_DECAY = 0.12
DRAW_THRESHOLD_GROUP = 0.30
# Knockout matches cannot end in a draw, so set the threshold above the maximum
# possible p_draw (0.40) to guarantee the draw branch never triggers there.
DRAW_THRESHOLD_KNOCKOUT = 1.00
GOAL_SCALING_FACTOR = 1.47
HOME_ADVANTAGE = 0.08
HISTORICAL_HOME_GOAL_ADJUSTMENT = 0.18
HISTORY_STRENGTH_SCALE = 50.0
GOAL_CAP = 5
DEFAULT_GROUP_RESULT_WEIGHT = 3.0


def normalize_team_name(team: str) -> str:
    """Return a canonical ranking name for a team."""
    return TEAM_NAME_MAP.get(team, team)


def load_rankings(path: Path | str = DATA_DIR / "rankings.json") -> pd.DataFrame:
    """Load FIFA ranking data and normalize team names."""
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)

    rankings = pd.json_normalize(payload["Results"])
    rankings["Team"] = rankings["TeamName"].apply(
        lambda teams: next(
            (entry["Description"] for entry in teams if entry.get("Locale") == "en-GB"),
            teams[0]["Description"],
        )
    )
    rankings["TotalPoints"] = rankings["TotalPoints"].astype(float)
    return rankings[["Team", "TotalPoints", "ConfederationName"]]


def infer_host_country(ground: str) -> str | None:
    """Infer the host country from a stadium or city name."""
    for country, city_list in HOST_COUNTRY_CITIES.items():
        for city in city_list:
            if city in ground:
                return country
    return None


def normalize_round_phrase(value: str | None) -> str:
    """Normalize round names for fuzzy matching."""
    if value is None:
        return ""

    normalized = re.sub(r"[^a-z0-9]+", " ", str(value).strip().lower()).strip()
    normalized = normalized.replace("finals", "final")
    normalized = normalized.replace("quarterfinal", "quarter final")
    normalized = normalized.replace("quarter-finals", "quarter final")
    normalized = normalized.replace("semi-final", "semi final")
    normalized = normalized.replace("semifinal", "semi final")
    normalized = normalized.replace("match day", "matchday")
    normalized = normalized.replace("matchdays", "matchday")
    return normalized


def round_matches_target(round_name: str | None, target: str | None) -> bool:
    """Return True when a round name matches the requested round target."""
    normalized_round = normalize_round_phrase(round_name)
    normalized_target = normalize_round_phrase(target)

    if normalized_target == "final":
        return "final" in normalized_round or "third place" in normalized_round

    return normalized_target in normalized_round


def is_knockout_round(round_name: str | None) -> bool:
    """Return True if the round name indicates a knockout stage."""
    normalized = normalize_round_phrase(round_name)
    return bool(
        any(
            token in normalized
            for token in [
                "round of",
                "quarter",
                "semi",
                "final",
                "third place",
            ]
        )
        and "matchday" not in normalized
    )


def draw_threshold_for_round(round_name: str | None) -> float:
    """Return a draw threshold appropriate for the match round."""
    if is_knockout_round(round_name):
        return DRAW_THRESHOLD_KNOCKOUT
    return DRAW_THRESHOLD_GROUP


def result_from_goals(team1_goals: float, team2_goals: float) -> str:
    """Return the match outcome implied by a scoreline."""
    if team1_goals > team2_goals:
        return "team1"
    if team1_goals < team2_goals:
        return "team2"
    return "draw"


def load_matches(
    path: Path | str = DATA_DIR / "worldcup.json", round_contains: str | None = None
) -> pd.DataFrame:
    """Load matches from the World Cup JSON; optionally filter by substring in the `round` field."""
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)

    matches = pd.DataFrame(payload.get("matches", []))
    if matches.empty:
        return matches

    matches["date"] = pd.to_datetime(matches["date"], errors="coerce")
    if round_contains:
        matches = matches[
            matches["round"]
            .fillna("")
            .apply(lambda r: round_matches_target(r, round_contains))
        ].copy()
    else:
        matches = matches.copy()
    matches["host_country"] = matches["ground"].apply(infer_host_country)
    return matches


def load_group_matches(path: Path | str = DATA_DIR / "worldcup.json") -> pd.DataFrame:
    """Backward-compatible wrapper to load group-stage matches."""
    return load_matches(path=path, round_contains="Matchday")


def build_rank_map(rankings: pd.DataFrame) -> dict[str, float]:
    """Build a mapping from team name to ranking points, including aliases."""
    base = rankings.set_index("Team")["TotalPoints"].astype(float).to_dict()
    rank_map = {normalize_team_name(team): points for team, points in base.items()}
    # Register the schedule spellings (aliases) so lookups resolve either way.
    for alias, canonical in TEAM_NAME_MAP.items():
        if canonical in rank_map:
            rank_map.setdefault(alias, rank_map[canonical])
    return rank_map


def rating_points_for(team: str, rank_map: dict[str, float]) -> float:
    """Look up the ranking points for a team, with fallback defaults."""
    if team in rank_map:
        return rank_map[team]
    normalized = normalize_team_name(team)
    if normalized in rank_map:
        return rank_map[normalized]
    return DEFAULT_RANK_POINTS


def tournament_importance_weight(tournament: str) -> float:
    """Return a relative importance weight for a historical tournament."""
    normalized = str(tournament).strip().lower()
    if "world cup" in normalized and "qualif" not in normalized:
        return 2.0
    if "friendly" in normalized:
        return 0.7
    if "qualif" in normalized or "qualification" in normalized:
        return 1.1
    if "cup" in normalized or "championship" in normalized:
        return 1.2
    return 1.0


def match_recency_weight(
    match_date: pd.Timestamp, reference_date: pd.Timestamp
) -> float:
    """Weight recent matches higher, decaying rapidly around 4 years and zero after 15 years."""
    if pd.isna(match_date):
        return 0.0

    age_years = float((reference_date - match_date).days) / 365.25
    if age_years <= 0.0:
        return 1.0
    if age_years >= 15.0:
        return 0.0
    return float(np.exp(-age_years / 4.0))


def ranking_similarity_weight(
    team1: str, team2: str, rank_map: dict[str, float]
) -> float:
    """Weight matches between similarly ranked teams higher."""
    diff = abs(rating_points_for(team1, rank_map) - rating_points_for(team2, rank_map))
    return float(np.exp(-diff / 200.0))


def historical_match_weight(
    row: pd.Series, rank_map: dict[str, float], reference_date: pd.Timestamp
) -> float:
    """Compute a combined weight for a historical match."""
    base = (
        tournament_importance_weight(row.get("tournament", ""))
        * match_recency_weight(row.get("date", pd.NaT), reference_date)
        * ranking_similarity_weight(
            row.get("home_team", ""), row.get("away_team", ""), rank_map
        )
    )
    # Allow injected rows (e.g. boosted group-stage results) to increase their influence
    boost = float(row.get("injected_group_boost", 1.0))
    return base * boost


def add_historical_weights(
    historical: pd.DataFrame, rank_map: dict[str, float], reference_date: pd.Timestamp
) -> pd.DataFrame:
    """Return a copy of the history with a vectorised per-match weight column."""
    weighted = historical.copy()
    if weighted.empty:
        weighted["weight"] = pd.Series(dtype=float)
        return weighted

    tournaments = (
        weighted.get("tournament", pd.Series("", index=weighted.index))
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )
    importance = np.select(
        [
            tournaments.str.contains("world cup") & ~tournaments.str.contains("qualif"),
            tournaments.str.contains("friendly"),
            tournaments.str.contains("qualif"),
            tournaments.str.contains("cup") | tournaments.str.contains("championship"),
        ],
        [2.0, 0.7, 1.1, 1.2],
        default=1.0,
    )

    dates = pd.to_datetime(weighted.get("date"), errors="coerce")
    age_years = ((reference_date - dates).dt.days / 365.25).fillna(999.0)
    recency = np.exp(-age_years / 4.0)
    recency = np.where(age_years <= 0.0, 1.0, recency)
    recency = np.where(age_years >= 15.0, 0.0, recency)

    team_ratings = {
        team: rating_points_for(team, rank_map)
        for team in set(weighted["home_team"]).union(weighted["away_team"])
    }
    rating1 = weighted["home_team"].map(team_ratings)
    rating2 = weighted["away_team"].map(team_ratings)
    similarity = np.exp(-(rating1 - rating2).abs() / 200.0)

    if "injected_group_boost" in weighted.columns:
        boost = weighted["injected_group_boost"].fillna(1.0).astype(float)
    else:
        boost = 1.0

    weighted["weight"] = importance * recency * similarity * boost
    return weighted


def build_historical_team_strengths(
    historical: pd.DataFrame, rank_map: dict[str, float], reference_date: pd.Timestamp
) -> dict[str, float]:
    """Build weighted team strength offsets from historical international results."""
    if "weight" not in historical.columns:
        historical = add_historical_weights(historical, rank_map, reference_date)
    if historical.empty:
        return {}

    home_diff = historical["home_score"] - historical["away_score"]
    away_diff = historical["away_score"] - historical["home_score"]
    home = pd.DataFrame(
        {
            "team": historical["home_team"].astype(str),
            "weighted_diff": (home_diff - HISTORICAL_HOME_GOAL_ADJUSTMENT)
            * historical["weight"],
            "weight": historical["weight"],
        }
    )
    away = pd.DataFrame(
        {
            "team": historical["away_team"].astype(str),
            "weighted_diff": (away_diff + HISTORICAL_HOME_GOAL_ADJUSTMENT)
            * historical["weight"],
            "weight": historical["weight"],
        }
    )
    strength_frame = pd.concat([home, away], ignore_index=True)

    grouped = strength_frame.groupby("team", as_index=False).agg(
        total_diff=("weighted_diff", "sum"),
        total_weight=("weight", "sum"),
    )
    grouped["strength"] = grouped["total_diff"] / grouped["total_weight"].clip(
        lower=1e-8
    )
    return grouped.set_index("team")["strength"].astype(float).to_dict()


def compute_weighted_average_goals(
    historical: pd.DataFrame,
    rank_map: dict[str, float],
    reference_date: pd.Timestamp,
) -> float:
    """Compute the weighted average goals per team from historical matches."""
    if historical.empty:
        return 1.45
    if "weight" not in historical.columns:
        historical = add_historical_weights(historical, rank_map, reference_date)

    total_weight = historical["weight"].sum()
    if total_weight > 0.0:
        per_match_goals = (historical["home_score"] + historical["away_score"]) / 2.0
        average_goals = (per_match_goals * historical["weight"]).sum() / total_weight
    else:
        average_goals = (
            historical["home_score"].mean() + historical["away_score"].mean()
        ) / 2.0

    return float(np.clip(average_goals, 1.20, 1.70))


def apply_goal_dampening(team1_goals: float, team2_goals: float) -> tuple[int, int]:
    """Dampen extreme goal predictions to be more realistic."""
    # Reduce extreme scores to avoid unrealistic blowouts
    # Shift extreme predictions toward more realistic outcomes
    max_for_winner = 3.5
    max_for_loser = 1.5

    if team1_goals > team2_goals:
        # team1 is winning, dampen excessive goals
        if team1_goals > max_for_winner:
            team1_goals = max(2, team1_goals - 1.0)
        if team2_goals > max_for_loser:
            team2_goals = max(0, team2_goals - 0.5)
    elif team2_goals > team1_goals:
        # team2 is winning
        if team2_goals > max_for_winner:
            team2_goals = max(2, team2_goals - 1.0)
        if team1_goals > max_for_loser:
            team1_goals = max(0, team1_goals - 0.5)

    return round(team1_goals), round(team2_goals)


def backtest_last_year(
    rank_map: dict[str, float],
    days: int = 365,
    reference_date: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Backtest the model on the most recent year of international matches."""
    historical = pd.read_csv(DATA_DIR / "results.csv", parse_dates=["date"])
    if historical.empty:
        raise ValueError("Historical results are empty; cannot run backtest.")

    if reference_date is None:
        reference_date = historical["date"].max()
    if pd.isna(reference_date):
        raise ValueError("Historical results contain no valid dates.")

    cutoff_date = reference_date - pd.Timedelta(days=days)
    training = historical[historical["date"] < cutoff_date].copy()
    test = historical[historical["date"] >= cutoff_date].copy()

    if training.empty:
        training = historical[historical["date"] < reference_date].copy()

    test = test.dropna(subset=["home_score", "away_score", "home_team", "away_team"])
    if test.empty:
        raise ValueError("No complete matches found in the last year for backtesting.")

    weighted_training = add_historical_weights(training, rank_map, reference_date)
    historical_strength = build_historical_team_strengths(
        weighted_training, rank_map, reference_date
    )
    base_goal = compute_weighted_average_goals(
        weighted_training, rank_map, reference_date
    )

    rows = []
    for _, row in test.iterrows():
        host_country = (
            None if bool(row.get("neutral", False)) else str(row.get("country", ""))
        )
        prediction = predict_match(
            row["home_team"],
            row["away_team"],
            rank_map,
            "",
            host_country,
            base_goal,
            historical_strength,
        )
        actual_result = result_from_goals(
            float(row["home_score"]), float(row["away_score"])
        )
        goal_diff_error = abs(
            (prediction["team1_goals"] - prediction["team2_goals"])
            - (float(row["home_score"]) - float(row["away_score"]))
        )
        rows.append(
            {
                "date": row["date"],
                "home_team": row["home_team"],
                "away_team": row["away_team"],
                "home_score": int(row["home_score"]),
                "away_score": int(row["away_score"]),
                "predicted_home_goals": prediction["team1_goals"],
                "predicted_away_goals": prediction["team2_goals"],
                "predicted_result": prediction["result"],
                "actual_result": actual_result,
                "correct_outcome": prediction["result"] == actual_result,
                "exact_score": (
                    prediction["team1_goals"] == int(row["home_score"])
                    and prediction["team2_goals"] == int(row["away_score"])
                ),
                "goal_diff_error": float(goal_diff_error),
            }
        )

    results = pd.DataFrame.from_records(rows)
    metrics = {
        "matches": len(results),
        "outcome_accuracy": float(results["correct_outcome"].mean()),
        "exact_score_accuracy": float(results["exact_score"].mean()),
        "mean_absolute_goal_diff_error": float(results["goal_diff_error"].mean()),
    }
    return results, metrics


def compute_match_probabilities(
    team1: str,
    team2: str,
    rank_map: dict[str, float],
    host_country: str | None,
    base_goal: float,
    historical_strength: dict[str, float] | None,
) -> dict:
    """Compute Elo-style outcome probabilities and expected goals for a match."""
    rating1 = rating_points_for(team1, rank_map)
    rating2 = rating_points_for(team2, rank_map)
    rating_diff = rating1 - rating2

    history_diff = 0.0
    if historical_strength is not None:
        history_diff = historical_strength.get(team1, 0.0) - historical_strength.get(
            team2, 0.0
        )

    adjusted_diff = rating_diff + history_diff * HISTORY_STRENGTH_SCALE

    host_adjustment = 0.0
    if host_country is not None:
        if team1 == host_country:
            host_adjustment = HOME_ADVANTAGE
        elif team2 == host_country:
            host_adjustment = -HOME_ADVANTAGE

    p_draw = DRAW_BASE + DRAW_DECAY * np.exp(-abs(adjusted_diff) / 200.0)
    p_draw = float(np.clip(p_draw, 0.08, 0.40))
    raw_win = 1.0 / (1.0 + 10.0 ** (-adjusted_diff / 300.0))
    p_team1 = (1.0 - p_draw) * raw_win
    p_team2 = (1.0 - p_draw) * (1.0 - raw_win)

    expected_goals1 = base_goal * np.exp(
        (adjusted_diff / RATING_SCALE) + host_adjustment
    )
    expected_goals2 = base_goal * np.exp(
        (-adjusted_diff / RATING_SCALE) - host_adjustment
    )

    return {
        "rating1": rating1,
        "rating2": rating2,
        "p_team1": float(p_team1),
        "p_draw": float(p_draw),
        "p_team2": float(p_team2),
        "expected_goals1": float(expected_goals1),
        "expected_goals2": float(expected_goals2),
    }


def predict_match(
    team1: str,
    team2: str,
    rank_map: dict[str, float],
    ground: str,
    host_country: str | None,
    base_goal: float,
    historical_strength: dict[str, float] | None = None,
    allow_draw: bool = True,
    round_name: str | None = None,
) -> dict:
    """Predict the scoreline and outcome probabilities for one match."""
    probabilities = compute_match_probabilities(
        team1, team2, rank_map, host_country, base_goal, historical_strength
    )
    p_team1 = probabilities["p_team1"]
    p_draw = probabilities["p_draw"]
    p_team2 = probabilities["p_team2"]
    expected_goals1 = probabilities["expected_goals1"]
    expected_goals2 = probabilities["expected_goals2"]

    draw_threshold = draw_threshold_for_round(round_name)
    forced_draw = allow_draw and p_draw >= draw_threshold

    if forced_draw:
        score = max(0, round((expected_goals1 + expected_goals2) / 2.0))
        team1_goals = team2_goals = score
    elif p_team1 > p_team2:
        team1_goals = max(1, round(expected_goals1))
        team2_goals = max(0, round(expected_goals2 * 0.65))
    else:
        team2_goals = max(1, round(expected_goals2))
        team1_goals = max(0, round(expected_goals1 * 0.65))

    # Apply goal cap to avoid extreme deterministic blowouts
    team1_goals = int(min(team1_goals, GOAL_CAP))
    team2_goals = int(min(team2_goals, GOAL_CAP))

    # Apply dampening to reduce unrealistic extreme scorelines
    team1_goals, team2_goals = apply_goal_dampening(team1_goals, team2_goals)

    # Keep the scoreline consistent with the chosen outcome (no accidental ties).
    if not forced_draw:
        if p_team1 > p_team2 and team1_goals <= team2_goals:
            if team1_goals < GOAL_CAP:
                team1_goals = team2_goals + 1
            else:
                team2_goals = max(0, team1_goals - 1)
        elif p_team2 >= p_team1 and team2_goals <= team1_goals:
            if team2_goals < GOAL_CAP:
                team2_goals = team1_goals + 1
            else:
                team1_goals = max(0, team2_goals - 1)

    return {
        "team1": team1,
        "team2": team2,
        "group": None,
        "ground": ground,
        "team1_goals": int(team1_goals),
        "team2_goals": int(team2_goals),
        "prob_team1": float(p_team1),
        "prob_draw": float(p_draw),
        "prob_team2": float(p_team2),
        "result": result_from_goals(team1_goals, team2_goals),
        "rating1": float(probabilities["rating1"]),
        "rating2": float(probabilities["rating2"]),
        "host_country": host_country,
    }


def predict_match_stochastic(
    team1: str,
    team2: str,
    rank_map: dict[str, float],
    ground: str,
    host_country: str | None,
    base_goal: float,
    rng: np.random.Generator | None,
    historical_strength: dict[str, float] | None = None,
    allow_draw: bool = True,
) -> dict:
    """Predict one match by sampling from probabilistic outcomes."""
    if rng is None:
        rng = np.random.default_rng()

    probabilities = compute_match_probabilities(
        team1, team2, rank_map, host_country, base_goal, historical_strength
    )
    p_team1 = probabilities["p_team1"]
    p_draw = probabilities["p_draw"]
    p_team2 = probabilities["p_team2"]
    expected_goals1 = probabilities["expected_goals1"]
    expected_goals2 = probabilities["expected_goals2"]

    if allow_draw:
        outcome = rng.choice(["team1", "draw", "team2"], p=[p_team1, p_draw, p_team2])
    else:
        win_total = p_team1 + p_team2
        outcome = rng.choice(
            ["team1", "team2"], p=[p_team1 / win_total, p_team2 / win_total]
        )

    if outcome == "draw":
        score = max(0, rng.poisson((expected_goals1 + expected_goals2) / 2.0))
        team1_goals = team2_goals = int(score)
    elif outcome == "team1":
        team1_goals = max(1, int(rng.poisson(expected_goals1)))
        team2_goals = max(0, int(rng.poisson(expected_goals2 * 0.65)))
        if team1_goals <= team2_goals:
            team1_goals = team2_goals + 1
    else:
        team2_goals = max(1, int(rng.poisson(expected_goals2)))
        team1_goals = max(0, int(rng.poisson(expected_goals1 * 0.65)))
        if team2_goals <= team1_goals:
            team2_goals = team1_goals + 1

    # Apply goal cap to sampled results and recompute final result
    team1_goals = int(min(team1_goals, GOAL_CAP))
    team2_goals = int(min(team2_goals, GOAL_CAP))

    # Apply dampening to reduce unrealistic extreme scorelines
    team1_goals, team2_goals = apply_goal_dampening(team1_goals, team2_goals)

    # Knockout matches cannot end level, so break any accidental tie.
    if not allow_draw and team1_goals == team2_goals:
        if team1_goals < GOAL_CAP:
            team1_goals += 1
        else:
            team2_goals = max(0, team2_goals - 1)

    return {
        "team1": team1,
        "team2": team2,
        "group": None,
        "ground": ground,
        "team1_goals": int(team1_goals),
        "team2_goals": int(team2_goals),
        "prob_team1": float(p_team1),
        "prob_draw": float(p_draw),
        "prob_team2": float(p_team2),
        "result": result_from_goals(team1_goals, team2_goals),
        "rating1": float(probabilities["rating1"]),
        "rating2": float(probabilities["rating2"]),
        "host_country": host_country,
    }


def report_missing_rankings(matches: pd.DataFrame, rank_map: dict[str, float]) -> None:
    """Print a warning for fixture teams that have no ranking entry."""
    if (
        matches.empty
        or "team1" not in matches.columns
        or "team2" not in matches.columns
    ):
        return
    teams = set(matches["team1"]).union(matches["team2"])
    missing = sorted(
        team
        for team in teams
        if normalize_team_name(team) not in rank_map and team not in rank_map
    )
    for team in missing:
        print(
            f"Warning: {team} has no ranking entry; using default "
            f"{DEFAULT_RANK_POINTS:.0f} points."
        )


def reference_date_for_matches(matches: pd.DataFrame) -> pd.Timestamp:
    """Return the latest match date, falling back to the tournament start."""
    if "date" in matches.columns and pd.notna(matches["date"].max()):
        return matches["date"].max()
    return pd.Timestamp("2026-06-01")


def inject_completed_group_results(
    historical: pd.DataFrame, group_weight_factor: float
) -> pd.DataFrame:
    """Merge completed group-stage results from the schedule into the history."""
    group_matches = load_group_matches()
    injected = []
    for _, gm in group_matches.iterrows():
        score = gm.get("score", {})
        if isinstance(score, dict) and isinstance(score.get("ft"), list):
            ft = score["ft"]
            injected.append(
                {
                    "date": gm["date"],
                    "tournament": "World Cup 2026",
                    "home_team": gm["team1"],
                    "away_team": gm["team2"],
                    "home_score": int(ft[0]),
                    "away_score": int(ft[1]),
                    "injected_group_boost": float(group_weight_factor),
                }
            )
    if not injected:
        return historical

    injected_df = pd.DataFrame.from_records(injected)
    if not historical.empty:
        # Anti-join on the join keys only, so other shared columns are not suffixed.
        keys = ["date", "home_team", "away_team"]
        existing = injected_df[keys].drop_duplicates()
        merged = historical.merge(existing, on=keys, how="left", indicator=True)
        historical = merged[merged["_merge"] == "left_only"].drop(columns=["_merge"])
    return pd.concat([historical, injected_df], ignore_index=True, sort=False)


def build_training_context(
    matches: pd.DataFrame,
    rank_map: dict[str, float],
    use_group_results: bool = True,
    group_weight_factor: float = DEFAULT_GROUP_RESULT_WEIGHT,
) -> tuple[dict[str, float], float]:
    """Build team strengths and a base goal rate once, for reuse across runs."""
    reference_date = reference_date_for_matches(matches)
    historical = pd.read_csv(DATA_DIR / "results.csv", parse_dates=["date"])
    if use_group_results:
        historical = inject_completed_group_results(historical, group_weight_factor)
    weighted = add_historical_weights(historical, rank_map, reference_date)
    historical_strength = build_historical_team_strengths(
        weighted, rank_map, reference_date
    )
    base_goal = compute_weighted_average_goals(weighted, rank_map, reference_date)
    return historical_strength, base_goal


def simulate_group_stage(
    matches: pd.DataFrame,
    rank_map: dict[str, float],
    stochastic: bool = False,
    random_state: np.random.Generator | None = None,
    use_group_results: bool = True,
    group_weight_factor: float = DEFAULT_GROUP_RESULT_WEIGHT,
    historical_strength: dict[str, float] | None = None,
    base_goal: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predict every group-stage match and simulate the resulting tables."""
    if stochastic and random_state is None:
        random_state = np.random.default_rng()

    # Building the historical model is the expensive step, so callers running many
    # simulations precompute it once and pass it back in to avoid recomputation.
    if historical_strength is None or base_goal is None:
        report_missing_rankings(matches, rank_map)
        historical_strength, base_goal = build_training_context(
            matches,
            rank_map,
            use_group_results=use_group_results,
            group_weight_factor=group_weight_factor,
        )

    predictions = []
    for _, row in matches.iterrows():
        if stochastic:
            prediction = predict_match_stochastic(
                row["team1"],
                row["team2"],
                rank_map,
                row.get("ground", ""),
                row.get("host_country"),
                base_goal,
                random_state,
                historical_strength,
            )
        else:
            prediction = predict_match(
                row["team1"],
                row["team2"],
                rank_map,
                row.get("ground", ""),
                row.get("host_country"),
                base_goal,
                historical_strength,
            )
        prediction["group"] = row["group"]
        prediction["round"] = row["round"]
        prediction["date"] = row.get("date", pd.NaT)
        predictions.append(prediction)

    prediction_frame = pd.DataFrame(predictions)
    prediction_frame["points1"] = np.where(
        prediction_frame["team1_goals"] > prediction_frame["team2_goals"],
        3,
        np.where(
            prediction_frame["team1_goals"] == prediction_frame["team2_goals"], 1, 0
        ),
    )
    prediction_frame["points2"] = np.where(
        prediction_frame["team2_goals"] > prediction_frame["team1_goals"],
        3,
        np.where(
            prediction_frame["team1_goals"] == prediction_frame["team2_goals"], 1, 0
        ),
    )

    rows = []
    for _, row in prediction_frame.iterrows():
        rows.append(
            {
                "group": row["group"],
                "team": row["team1"],
                "played": 1,
                "wins": int(row["team1_goals"] > row["team2_goals"]),
                "draws": int(row["team1_goals"] == row["team2_goals"]),
                "losses": int(row["team1_goals"] < row["team2_goals"]),
                "goals_for": int(row["team1_goals"]),
                "goals_against": int(row["team2_goals"]),
                "points": int(row["points1"]),
            }
        )
        rows.append(
            {
                "group": row["group"],
                "team": row["team2"],
                "played": 1,
                "wins": int(row["team2_goals"] > row["team1_goals"]),
                "draws": int(row["team2_goals"] == row["team1_goals"]),
                "losses": int(row["team2_goals"] < row["team1_goals"]),
                "goals_for": int(row["team2_goals"]),
                "goals_against": int(row["team1_goals"]),
                "points": int(row["points2"]),
            }
        )

    table = pd.DataFrame(rows)
    grouped = table.groupby(["group", "team"], as_index=False).sum()
    grouped["goal_difference"] = grouped["goals_for"] - grouped["goals_against"]
    grouped["points"] = grouped["points"].astype(int)
    grouped["goal_difference"] = grouped["goal_difference"].astype(int)

    grouped = grouped.sort_values(
        ["group", "points", "goal_difference", "goals_for"],
        ascending=[True, False, False, False],
    )

    return prediction_frame, grouped


def export_match_predictions(predictions: pd.DataFrame, path: Path) -> None:
    """Export all match predictions to a CSV file in chronological order."""
    export_frame = predictions.copy()
    if "date" in export_frame.columns:
        export_frame["date"] = pd.to_datetime(export_frame["date"], errors="coerce")

    sort_columns = []
    if "date" in export_frame.columns:
        sort_columns.append("date")
    sort_columns.extend(["group", "round", "team1"])

    sorted_predictions = export_frame.sort_values(
        sort_columns, ascending=True, na_position="last"
    )
    sorted_predictions.to_csv(path, index=False)


def predict_knockout_round(
    round_name: str,
    rank_map: dict[str, float],
    deterministic: bool = True,
    use_group_results: bool = True,
    group_weight_factor: float = DEFAULT_GROUP_RESULT_WEIGHT,
    seed: int | None = None,
) -> pd.DataFrame:
    """Predict matches for a knockout round (e.g., 'Round of 32').

    Completed matches present in the JSON with a final `score.ft` are used as ground truth.
    """
    matches = load_matches(round_contains=round_name)
    if matches.empty:
        return pd.DataFrame()

    report_missing_rankings(matches, rank_map)
    historical_strength, base_goal = build_training_context(
        matches,
        rank_map,
        use_group_results=use_group_results,
        group_weight_factor=group_weight_factor,
    )

    rng = np.random.default_rng(seed) if seed is not None else None
    predictions = []

    for _, row in matches.iterrows():
        actual_score = None
        if isinstance(row.get("score"), dict) and isinstance(
            row["score"].get("ft"), list
        ):
            ft = row["score"]["ft"]
            actual_score = (int(ft[0]), int(ft[1]))

        if actual_score is not None:
            # Compute probabilities but keep the actual goals as ground truth.
            prediction = predict_match(
                row["team1"],
                row["team2"],
                rank_map,
                row.get("ground", ""),
                row.get("host_country"),
                base_goal,
                historical_strength,
                allow_draw=False,
            )
            prediction["team1_goals"] = int(actual_score[0])
            prediction["team2_goals"] = int(actual_score[1])
            prediction["result"] = result_from_goals(actual_score[0], actual_score[1])
        elif deterministic:
            prediction = predict_match(
                row["team1"],
                row["team2"],
                rank_map,
                row.get("ground", ""),
                row.get("host_country"),
                base_goal,
                historical_strength,
                allow_draw=False,
                round_name=row.get("round"),
            )
        else:
            prediction = predict_match_stochastic(
                row["team1"],
                row["team2"],
                rank_map,
                row.get("ground", ""),
                row.get("host_country"),
                base_goal,
                rng,
                historical_strength,
                allow_draw=False,
            )

        prediction["group"] = row.get("group")
        prediction["round"] = row.get("round")
        prediction["date"] = row.get("date", pd.NaT)
        predictions.append(prediction)

    prediction_frame = pd.DataFrame.from_records(predictions)
    return prediction_frame


def summarize_monte_carlo(
    matches: pd.DataFrame,
    rank_map: dict[str, float],
    simulations: int,
    seed: int | None = None,
    use_group_results: bool = True,
    group_weight_factor: float = DEFAULT_GROUP_RESULT_WEIGHT,
) -> pd.DataFrame:
    """Run multiple stochastic simulations and summarize team distribution statistics."""
    rng = np.random.default_rng(seed)
    report_missing_rankings(matches, rank_map)
    # Build the historical model once; the loop only re-samples match outcomes.
    historical_strength, base_goal = build_training_context(
        matches,
        rank_map,
        use_group_results=use_group_results,
        group_weight_factor=group_weight_factor,
    )
    records = []

    for simulation in range(1, simulations + 1):
        _, grouped = simulate_group_stage(
            matches,
            rank_map,
            stochastic=True,
            random_state=rng,
            use_group_results=use_group_results,
            group_weight_factor=group_weight_factor,
            historical_strength=historical_strength,
            base_goal=base_goal,
        )
        for group, entries in grouped.groupby("group"):
            sorted_entries = entries.sort_values(
                ["points", "goal_difference", "goals_for"],
                ascending=[False, False, False],
            )
            for position, row in enumerate(
                sorted_entries.itertuples(index=False), start=1
            ):
                records.append(
                    {
                        "simulation": simulation,
                        "group": group,
                        "team": row.team,
                        "position": position,
                        "points": row.points,
                        "goal_difference": row.goal_difference,
                        "goals_for": row.goals_for,
                    }
                )

    all_results = pd.DataFrame.from_records(records)
    summary = (
        all_results.groupby(["group", "team"], as_index=False)
        .agg(
            simulations=("position", "size"),
            first_count=("position", lambda x: (x == 1).sum()),
            second_count=("position", lambda x: (x == 2).sum()),
            third_count=("position", lambda x: (x == 3).sum()),
            fourth_count=("position", lambda x: (x == 4).sum()),
            avg_points=("points", "mean"),
            avg_goal_difference=("goal_difference", "mean"),
            avg_goals_for=("goals_for", "mean"),
        )
        .assign(
            prob_first=lambda df: df["first_count"] / simulations,
            prob_second=lambda df: df["second_count"] / simulations,
            prob_third=lambda df: df["third_count"] / simulations,
            prob_fourth=lambda df: df["fourth_count"] / simulations,
            prob_top2=lambda df: (df["first_count"] + df["second_count"]) / simulations,
        )
    )

    return summary.sort_values(
        ["group", "prob_top2", "prob_first"], ascending=[True, False, False]
    )


def print_group_predictions(grouped: pd.DataFrame) -> None:
    """Print group table predictions in readable format."""
    for group, entries in grouped.groupby("group"):
        print(f"\n{group}")
        for _idx, row in entries.iterrows():
            print(
                f"{row['team']}: {row['points']} pts, {row['goal_difference']} GD, {row['goals_for']} GF, "
                f"{row['goals_against']} GA, {row['wins']}-{row['draws']}-{row['losses']}"
            )


def main() -> None:
    """Run the group-stage prediction pipeline and print results."""
    parser = argparse.ArgumentParser(
        description=(
            "Predict 2026 World Cup group-stage results deterministically, "
            "stochastically, or with Monte Carlo simulations."
        )
    )
    parser.add_argument(
        "--mode",
        choices=["deterministic", "stochastic", "montecarlo", "backtest"],
        default="deterministic",
        help="Choose deterministic, stochastic, Monte Carlo, or backtest mode.",
    )
    parser.add_argument(
        "--use-group-results",
        dest="use_group_results",
        action="store_true",
        default=True,
        help=(
            "Use completed group-stage results from data/worldcup.json as ground truth "
            "and inject them into historical strengths. Enabled by default."
        ),
    )
    parser.add_argument(
        "--no-use-group-results",
        dest="use_group_results",
        action="store_false",
        help=(
            "Do not use completed group-stage results from data/worldcup.json when "
            "building historical strengths."
        ),
    )
    parser.add_argument(
        "--group-weight-factor",
        type=float,
        default=DEFAULT_GROUP_RESULT_WEIGHT,
        help=(
            "Multiplier to increase influence of injected group-stage results when building "
            "historical strengths. Defaults to increased group-stage weight."
        ),
    )
    parser.add_argument(
        "--predict-round",
        type=str,
        default=None,
        help="If set, predict the specified knockout round (e.g., 'Round of 32') and export to a separate CSV.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for stochastic predictions and Monte Carlo simulations.",
    )
    parser.add_argument(
        "--simulations",
        type=int,
        default=1000,
        help="Number of Monte Carlo simulations when mode is montecarlo.",
    )
    args = parser.parse_args()

    rankings = load_rankings()
    rank_map = build_rank_map(rankings)
    matches = load_group_matches()

    # If the user asked to predict a knockout round, do that first and exit
    if args.predict_round:
        deterministic = args.mode == "deterministic"
        predictions = predict_knockout_round(
            args.predict_round,
            rank_map,
            deterministic=deterministic,
            use_group_results=args.use_group_results,
            group_weight_factor=args.group_weight_factor,
            seed=args.seed,
        )
        out_path = (
            Path(__file__).resolve().parent
            / f"predicted_{args.predict_round.replace(' ', '_').lower()}.csv"
        )
        if not predictions.empty:
            export_match_predictions(predictions, out_path)
            print(f"Wrote knockout predictions to {out_path}")
        else:
            print(f"No matches found for round '{args.predict_round}' in worldcup.json")
        return

    if args.mode == "montecarlo":
        summary = summarize_monte_carlo(
            matches,
            rank_map,
            args.simulations,
            seed=args.seed,
            use_group_results=args.use_group_results,
            group_weight_factor=args.group_weight_factor,
        )
        csv_path = Path(__file__).resolve().parent / "montecarlo_group_distribution.csv"
        summary.to_csv(csv_path, index=False)
        print(f"Wrote Monte Carlo summary to {csv_path}")
        print(f"Ran {args.simulations} Monte Carlo simulations")
        for group, entries in summary.groupby("group"):
            print(f"\n{group}")
            for row in (
                entries.sort_values("prob_top2", ascending=False).head(4).itertuples()
            ):
                print(
                    f"{row.team}: top2={row.prob_top2:.3f}, first={row.prob_first:.3f}, "
                    f"avg_pts={row.avg_points:.2f}, avg_gd={row.avg_goal_difference:.2f}"
                )
    elif args.mode == "backtest":
        results, metrics = backtest_last_year(rank_map)
        csv_path = Path(__file__).resolve().parent / "backtest_last_year_results.csv"
        results.to_csv(csv_path, index=False)
        print(f"Wrote backtest results to {csv_path}")
        print("\nBacktest metrics")
        print(f"Matches: {metrics['matches']}")
        print(f"Outcome accuracy: {metrics['outcome_accuracy']:.3f}")
        print(f"Exact score accuracy: {metrics['exact_score_accuracy']:.3f}")
        print(
            f"Mean absolute goal difference error: {metrics['mean_absolute_goal_diff_error']:.3f}"
        )
        print("\nSample backtest rows")
        for _, row in results.sort_values(["date"]).head(10).iterrows():
            print(
                f"{row['date'].date()}: {row['home_team']} {row['home_score']}-{row['away_score']} "
                f"predicted {row['predicted_home_goals']}-{row['predicted_away_goals']} "
                f"(correct_outcome={row['correct_outcome']})"
            )
    else:
        predictions, group_table = simulate_group_stage(
            matches,
            rank_map,
            stochastic=args.mode == "stochastic",
            random_state=(
                np.random.default_rng(args.seed) if args.seed is not None else None
            ),
            use_group_results=args.use_group_results,
            group_weight_factor=args.group_weight_factor,
        )

        csv_path = (
            Path(__file__).resolve().parent
            / f"predicted_group_stage_matches_{args.mode}.csv"
        )
        export_match_predictions(predictions, csv_path)
        print(f"Wrote all match predictions to {csv_path}")

        print("\nPredicted group standings")
        print_group_predictions(group_table)

        print("\nSample match predictions")
        for _, row in predictions.sort_values(["group", "round"]).head(12).iterrows():
            print(
                f"{row['group']} {row['round']}: {row['team1']} {row['team1_goals']}-{row['team2_goals']} {row['team2']} "
                f"(P1={row['prob_team1']:.2f}, D={row['prob_draw']:.2f}, P2={row['prob_team2']:.2f})"
            )


if __name__ == "__main__":
    main()
