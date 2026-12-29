"""Elo ratings: each team has one number, updated after every game.

Teams below the top division (FBS) share a single "FCS" rating.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

FCS = "FCS"


@dataclass(frozen=True)
class EloParams:
    k: float = 40.0  # how far one game moves a rating
    home_advantage: float = 60.0  # rating points added to a home team
    carryover: float = 0.7  # share of a team's rating kept between seasons
    start: float = 1500.0
    fcs_start: float = 1150.0
    new_team_start: float = 1300.0  # teams joining FBS after the first season


def rating_name(teams: pd.Series, classification: pd.Series) -> pd.Series:
    return teams.where(classification.eq("fbs"), FCS)


def win_probability(rating_diff):
    return 1 / (1 + 10 ** (-np.asarray(rating_diff, dtype=float) / 400))


def run_elo(games: pd.DataFrame, params: EloParams) -> tuple[pd.DataFrame, dict[str, float]]:
    """Return pregame ratings for each game, and every team's rating after the last game.

    Games must be sorted by kickoff. Unfinished games get a rating but change nothing.
    """
    if not games["kickoff"].is_monotonic_increasing:
        raise ValueError("games must be sorted by kickoff")
    ratings = {FCS: params.fcs_start}
    first_season = season = games["season"].iloc[0]
    pregame = []
    columns = zip(
        games["season"],
        rating_name(games["home_team"], games["home_classification"]),
        rating_name(games["away_team"], games["away_classification"]),
        games["neutral_site"].astype(bool),
        games["home_margin"].astype("float64"),
        strict=True,
    )
    for game_season, home, away, neutral, margin in columns:
        if game_season != season:
            season = game_season
            for team, rating in ratings.items():
                base = params.fcs_start if team == FCS else params.start
                ratings[team] = base + params.carryover * (rating - base)
        new = params.start if season == first_season else params.new_team_start
        home_rating, away_rating = ratings.setdefault(home, new), ratings.setdefault(away, new)
        diff = home_rating - away_rating + (0 if neutral else params.home_advantage)
        pregame.append((home_rating, away_rating, diff))
        if np.isnan(margin) or home == away:
            continue
        expected = 1 / (1 + 10 ** (-diff / 400))
        # Bigger wins count more, but less so when the favorite was expected to win big.
        winner_diff = diff if margin > 0 else -diff
        size = np.log(abs(margin) + 1) * 2.2 / (0.001 * winner_diff + 2.2)
        change = params.k * size * ((margin > 0) - expected)
        ratings[home] += change
        ratings[away] -= change
    result = pd.DataFrame(pregame, columns=["home_elo", "away_elo", "elo_diff"], index=games.index)
    result.insert(0, "game_id", games["game_id"])
    return result, ratings
