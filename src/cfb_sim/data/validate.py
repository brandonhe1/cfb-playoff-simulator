"""Checks that stop bad data before it reaches the model."""

import pandas as pd


class DataError(ValueError):
    """Downloaded data failed a check."""


def expected_playoff_games(season: int) -> int:
    return 11 if season >= 2024 else 3


def validate(
    games: pd.DataFrame,
    team_games: pd.DataFrame,
    playoff_teams: pd.DataFrame,
    finished_seasons: set[int],
) -> None:
    problems = []
    if games["game_id"].duplicated().any():
        problems.append("duplicate game ids")
    if team_games.duplicated(["game_id", "team"]).any():
        problems.append("duplicate team-game rows")

    done = games[games["completed"].astype(bool)]
    if done["kickoff"].isna().any():
        problems.append("completed games without a kickoff time")
    fbs = done[done["fbs_matchup"]]
    if fbs["home_margin"].isna().any():
        problems.append("completed FBS games without a score")
    if fbs["home_margin"].eq(0).any():
        problems.append("tied FBS games (overtime makes ties impossible)")

    lined = fbs.dropna(subset=["home_margin", "vegas_home_margin"])
    if len(lined) >= 100:
        r = lined["home_margin"].astype(float).corr(lined["vegas_home_margin"])
        if not r > 0.3:
            problems.append(f"Vegas lines do not track results (r={r:.2f}); check the sign")

    for season in sorted(finished_seasons):
        n = int(((games["season"] == season) & (games["game_type"] == "playoff")).sum())
        if n != expected_playoff_games(season):
            problems.append(f"{season}: {n} playoff games, not {expected_playoff_games(season)}")
        teams = int((playoff_teams["season"] == season).sum())
        if teams != (12 if season >= 2024 else 4):
            problems.append(f"{season}: {teams} playoff teams")

    if problems:
        raise DataError("Data checks failed:\n- " + "\n- ".join(problems))
