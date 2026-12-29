"""Opponent-adjusted efficiency, using only games played on earlier days.

For each game day, a ridge regression splits every offensive performance so far that
season into: league average + this offense + the opposing defense + home field. The
penalty pulls teams with few games toward average.
"""

import numpy as np
import pandas as pd

from cfb_sim.models.elo import FCS

METRICS = ["ppa", "success_rate", "explosiveness"]


def game_day(kickoff: pd.Series) -> pd.Series:
    """US calendar day. Late kickoffs fall on the next day in UTC."""
    return (kickoff - pd.Timedelta(hours=10)).dt.floor("D")


def offense_rows(team_games: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    keys = games[
        ["game_id", "home_team", "neutral_site", "home_classification", "away_classification"]
    ]
    rows = team_games.merge(keys, on="game_id", validate="many_to_one")
    at_home = rows["team"].eq(rows["home_team"])
    own = rows["home_classification"].where(at_home, rows["away_classification"])
    other = rows["away_classification"].where(at_home, rows["home_classification"])
    return pd.DataFrame(
        {
            "season": rows["season"],
            "day": game_day(rows["kickoff"]),
            "offense": rows["team"].where(own.eq("fbs"), FCS),
            "defense": rows["opponent"].where(other.eq("fbs"), FCS),
            "home": np.where(rows["neutral_site"].astype(bool), 0, np.where(at_home, 1, -1)),
            "plays": rows["off_plays"],
            **{metric: rows[f"off_{metric}"] for metric in METRICS},
        }
    ).dropna()


def fit_ratings(rows: pd.DataFrame, teams: pd.Index, penalty: float) -> pd.DataFrame:
    """Offense and defense ratings per team. Lower defense ratings are better."""
    n, t = len(rows), len(teams)
    design = np.zeros((n, 2 * t + 2))
    line = np.arange(n)
    design[line, teams.get_indexer(rows["offense"])] = 1
    design[line, t + teams.get_indexer(rows["defense"])] = 1
    design[:, -2] = rows["home"]
    design[:, -1] = 1
    weight = rows["plays"].to_numpy(float) / 60  # about one full game of offense
    ridge = np.diag(np.r_[np.full(2 * t, penalty), 1e-6, 1e-6])
    weighted = design.T * weight
    solution = np.linalg.solve(weighted @ design + ridge, weighted @ rows[METRICS].to_numpy(float))
    out = {f"off_{m}": solution[:t, i] for i, m in enumerate(METRICS)}
    out |= {f"def_{m}": solution[t : 2 * t, i] for i, m in enumerate(METRICS)}
    return pd.DataFrame(out, index=teams)


def pregame_efficiency(
    games: pd.DataFrame, team_games: pd.DataFrame, penalty: float
) -> pd.DataFrame:
    """Ratings for every (season, day, team) with a game that day."""
    rows = offense_rows(team_games, games)
    parts = []
    for season, slate in games.groupby("season"):
        season_rows = rows[rows["season"].eq(season)]
        teams = pd.Index(
            pd.unique(pd.concat([season_rows["offense"], season_rows["defense"]])), name="team"
        )
        for day in game_day(slate["kickoff"]).unique():
            earlier = season_rows[season_rows["day"] < day]
            if earlier.empty:
                continue
            fitted = fit_ratings(earlier, teams, penalty).reset_index()
            parts.append(fitted.assign(season=season, day=day))
    return pd.concat(parts, ignore_index=True)
