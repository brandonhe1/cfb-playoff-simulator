"""Build one row of pregame features per FBS game: python -m cfb_sim.features.build"""

import pandas as pd

from cfb_sim.config import PROCESSED_DIR, load_model_config
from cfb_sim.features.efficiency import METRICS, game_day, pregame_efficiency
from cfb_sim.models.elo import EloParams, run_elo

# Identifiers and outcomes are kept for training and scoring, but are not features.
INFO = [
    "game_id", "season", "kickoff", "game_type", "playoff_round", "completed", "neutral_site",
    "home_team", "away_team", "home_margin", "vegas_home_margin",
]  # fmt: skip
FEATURES = [
    "home_field", "elo_diff", "talent_diff", "rest_diff",
    *[f"{side}_{metric}_diff" for side in ("off", "def") for metric in METRICS],
]  # fmt: skip
MAX_REST_DAYS = 14


def pregame_schedule(games: pd.DataFrame) -> pd.DataFrame:
    """Days of rest and games already played this season, per team per game."""
    sides = [
        games[["game_id", "season", "kickoff", f"{s}_team"]].rename(columns={f"{s}_team": "team"})
        for s in ("home", "away")
    ]
    long = pd.concat(sides).sort_values(["kickoff", "game_id"])
    by_team = long.groupby(["season", "team"])
    rest = by_team["kickoff"].diff().dt.total_seconds() / 86400
    long["rest"] = rest.fillna(MAX_REST_DAYS).clip(upper=MAX_REST_DAYS)
    long["games_played"] = by_team.cumcount()
    return long[["game_id", "team", "rest", "games_played"]]


def standardized_talent(talent: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Talent relative to FBS that season. A missing team keeps its previous season's value."""
    fbs = pd.concat(
        games.loc[games[f"{s}_classification"].eq("fbs"), ["season", f"{s}_team"]].set_axis(
            ["season", "team"], axis=1
        )
        for s in ("home", "away")
    ).drop_duplicates()
    table = fbs.merge(talent, on=["season", "team"], how="left").sort_values(["team", "season"])
    by_season = table.groupby("season")["talent"]
    table["talent"] = (table["talent"] - by_season.transform("mean")) / by_season.transform("std")
    table["talent"] = table.groupby("team")["talent"].ffill(limit=1)
    return table


def build_features(
    games: pd.DataFrame,
    team_games: pd.DataFrame,
    talent: pd.DataFrame,
    elo_params: EloParams,
    penalty: float,
) -> pd.DataFrame:
    games = games.sort_values(["kickoff", "game_id"]).reset_index(drop=True)
    elo, _ = run_elo(games, elo_params)
    table = games.merge(elo, on="game_id", validate="one_to_one")
    table = table[table["fbs_matchup"]].assign(day=lambda t: game_day(t["kickoff"]))

    efficiency = pregame_efficiency(games, team_games, penalty)
    schedule = pregame_schedule(games)
    talent = standardized_talent(talent, games)
    for side in ("home", "away"):
        for part, keys in (
            (efficiency, ["season", "day", "team"]),
            (schedule, ["game_id", "team"]),
            (talent, ["season", "team"]),
        ):
            values = [c for c in part.columns if c not in keys]
            renamed = part.rename(columns={c: f"{side}_{c}" for c in [*values, "team"]})
            on = [f"{side}_team" if key == "team" else key for key in keys]
            table = table.merge(renamed, on=on, how="left", validate="many_to_one")

    rated = [f"{part}_{metric}" for part in ("off", "def") for metric in METRICS]
    for name in rated:  # no games yet this season: league average
        table[[f"home_{name}", f"away_{name}"]] = table[[f"home_{name}", f"away_{name}"]].fillna(0)
    for name in ["talent", "rest", *rated]:
        table[f"{name}_diff"] = table[f"home_{name}"] - table[f"away_{name}"]
    table["home_field"] = (~table["neutral_site"].astype(bool)).astype(int)
    extra = ["home_elo", "away_elo", "home_games_played", "away_games_played"]
    return table[[*INFO, *extra, *FEATURES]].reset_index(drop=True)


def main() -> None:
    config = load_model_config()
    tables = [
        pd.read_parquet(PROCESSED_DIR / f"{name}.parquet")
        for name in ("games", "team_games", "talent")
    ]
    features = build_features(*tables, EloParams(**config["elo"]), config["efficiency_penalty"])
    features.to_parquet(PROCESSED_DIR / "features.parquet", index=False)
    print(f"Saved {len(features)} games with {len(FEATURES)} features")


if __name__ == "__main__":
    main()
