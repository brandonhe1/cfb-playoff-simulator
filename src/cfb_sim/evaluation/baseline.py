"""Tune and score the Elo baseline: python -m cfb_sim.evaluation.baseline [--tune]

Settings are chosen on seasons before first_test_season. The holdout season and
anything later is never scored here.
"""

import argparse
from itertools import product

import numpy as np
import pandas as pd

from cfb_sim.config import PROCESSED_DIR, load_model_config
from cfb_sim.evaluation.metrics import calibration, margin_to_probability, score
from cfb_sim.models.elo import EloParams, run_elo, win_probability

WARMUP_SEASONS = 2  # ratings need time to settle before they are scored
GRID = {
    "k": [20, 30, 40, 50, 60],
    "home_advantage": [40, 55, 70, 85],
    "carryover": [0.5, 0.6, 0.7, 0.8, 0.9],
}


def scored_games(games: pd.DataFrame, params: EloParams) -> pd.DataFrame:
    table = games.merge(run_elo(games, params)[0], on="game_id", validate="one_to_one")
    table = table[table["fbs_matchup"] & table["home_margin"].notna()].copy()
    table["home_margin"] = table["home_margin"].astype(float)
    table["home_win"] = table["home_margin"] > 0
    return table


def tune(games: pd.DataFrame, config: dict) -> pd.DataFrame:
    past = games[games["season"] < config["first_test_season"]]
    first = config["first_season"] + WARMUP_SEASONS
    rows = []
    for values in product(*GRID.values()):
        setting = dict(zip(GRID, values, strict=True))
        table = scored_games(past, EloParams(**setting))
        table = table[table["season"] >= first]
        rows.append({**setting, **score(table["home_win"], win_probability(table["elo_diff"]))})
    return pd.DataFrame(rows).sort_values("log_loss").reset_index(drop=True)


def evaluate(games: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    table = scored_games(
        games[games["season"] < config["holdout_season"]], EloParams(**config["elo"])
    )
    train = table[
        table["season"].between(
            config["first_season"] + WARMUP_SEASONS, config["first_test_season"] - 1
        )
    ]
    points_per_elo = (train["elo_diff"] * train["home_margin"]).sum() / (
        train["elo_diff"] ** 2
    ).sum()
    vegas_sd = (train["home_margin"] - train["vegas_home_margin"]).std()
    home_rate = train["home_win"].mean()

    test = table[
        (table["season"] >= config["first_test_season"]) & table["vegas_home_margin"].notna()
    ]
    month = test["kickoff"].dt.month
    groups = {
        "all": test,
        "November on": test[month.isin([11, 12, 1])],
        "playoff": test[test["game_type"].eq("playoff")],
    }
    rows = []
    for group, part in groups.items():
        if part.empty:
            continue
        actual = part["home_win"], part["home_margin"]
        forecasts = {
            "home win rate": (np.full(len(part), home_rate), None),
            "Elo": (win_probability(part["elo_diff"]), part["elo_diff"] * points_per_elo),
            "Vegas": (
                margin_to_probability(part["vegas_home_margin"], vegas_sd),
                part["vegas_home_margin"],
            ),
        }
        for name, (probability, margin) in forecasts.items():
            result = score(actual[0], probability, actual[1], margin)
            rows.append({"group": group, "forecast": name, **result})
    return pd.DataFrame(rows), calibration(test["home_win"], win_probability(test["elo_diff"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tune", action="store_true", help="search Elo settings and stop")
    args = parser.parse_args()
    config = load_model_config()
    games = pd.read_parquet(PROCESSED_DIR / "games.parquet").sort_values(["kickoff", "game_id"])
    if args.tune:
        print(tune(games, config).head(10).round(4).to_string(index=False))
        return
    scores, table = evaluate(games, config)
    print(scores.round(3).to_string(index=False), "\n\nElo calibration (favorites)")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
