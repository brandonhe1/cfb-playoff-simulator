"""Backtest the margin models: python -m cfb_sim.evaluation.backtest

--tune      choose settings, using only seasons before first_test_season
(default)   predict each season from first_test_season up to the holdout, training on
            earlier seasons only
--holdout   final test of the chosen model on the holdout season. Run once.
"""

import argparse
from itertools import product

import numpy as np
import pandas as pd

from cfb_sim.config import PROCESSED_DIR, ROOT, load_model_config
from cfb_sim.evaluation.metrics import calibration, margin_to_probability, score
from cfb_sim.features.build import FEATURES, build_features
from cfb_sim.features.efficiency import game_day
from cfb_sim.models.elo import EloParams, win_probability
from cfb_sim.models.margin import MarginModel

RESULTS_DIR = ROOT / "results"
TUNING_SEASONS = 3  # the last seasons before first_test_season are used to compare settings
PENALTIES = [1.0, 2.0, 4.0, 8.0]
GRIDS = {
    "ridge": {"alpha": [1, 10, 100, 300, 1000]},
    "boosting": {
        "learning_rate": [0.03],
        "max_iter": [100, 200, 400],
        "max_leaf_nodes": [4, 8, 16],
        "min_samples_leaf": [50, 200],
    },
}


def played(features: pd.DataFrame, config: dict) -> pd.DataFrame:
    keep = features["home_margin"].notna() & (features["season"] >= config["first_train_season"])
    table = features[keep].copy()
    table["home_margin"] = table["home_margin"].astype(float)
    return table


def tune(tables: list[pd.DataFrame], config: dict) -> pd.DataFrame:
    """Average squared miss for each setting, always training on earlier seasons."""
    end = config["first_test_season"]
    games, team_games, talent = (t[t["season"] < end] for t in tables)
    rows = []
    for penalty in PENALTIES:
        table = played(
            build_features(games, team_games, talent, EloParams(**config["elo"]), penalty), config
        )
        for kind, grid in GRIDS.items():
            for values in product(*grid.values()):
                settings = dict(zip(grid, values, strict=True))
                misses = []
                for season in range(end - TUNING_SEASONS, end):
                    past, now = table[table["season"] < season], table[table["season"] == season]
                    estimator = MarginModel(kind, settings).fit_estimator(past)
                    predicted = estimator.predict(now[FEATURES].to_numpy(float))
                    misses.append(now["home_margin"].to_numpy() - predicted)
                rmse = np.sqrt(np.mean(np.concatenate(misses) ** 2))
                rows.append({"kind": kind, "penalty": penalty, "settings": settings, "rmse": rmse})
    return pd.DataFrame(rows).sort_values(["kind", "rmse"]).reset_index(drop=True)


def walk_forward(table: pd.DataFrame, seasons: list[int], kinds: list[str], config: dict):
    """Predict each season with models trained only on the seasons before it."""
    parts = []
    for season in seasons:
        past = table[table["season"] < season]
        now = table[(table["season"] == season) & table["vegas_home_margin"].notna()].copy()
        points_per_elo = (past["elo_diff"] @ past["home_margin"]) / (past["elo_diff"] ** 2).sum()
        now["Elo_margin"] = now["elo_diff"] * points_per_elo
        now["Elo_probability"] = win_probability(now["elo_diff"])
        for kind in kinds:
            model = MarginModel(kind, config["models"][kind]).fit(past)
            now[f"{kind}_margin"] = model.predict_margin(now)
            now[f"{kind}_probability"] = model.predict_probability(now)
        vegas_sd = (past["home_margin"] - past["vegas_home_margin"]).std()
        now["Vegas_margin"] = now["vegas_home_margin"]
        now["Vegas_probability"] = margin_to_probability(now["vegas_home_margin"], vegas_sd)
        parts.append(now)
    return pd.concat(parts, ignore_index=True)


def score_table(predictions: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    month = predictions["kickoff"].dt.month
    groups = {
        "all": predictions,
        "November on": predictions[month.isin([11, 12, 1])],
        "playoff": predictions[predictions["game_type"].eq("playoff")],
    }
    rows = [
        {
            "group": group,
            "forecast": name,
            **score(
                part["home_margin"] > 0,
                part[f"{name}_probability"],
                part["home_margin"],
                part[f"{name}_margin"],
            ),
        }
        for group, part in groups.items()
        if len(part)
        for name in names
    ]
    return pd.DataFrame(rows)


def log_loss_gap(predictions: pd.DataFrame, name: str, other: str, draws: int = 5000):
    """Log loss of `name` minus `other`, with a 95% interval. Negative favors `name`.

    Whole game days are resampled, since games on the same day share conditions.
    """
    won = predictions["home_margin"] > 0

    def loss(who):
        p = predictions[f"{who}_probability"].clip(1e-6, 1 - 1e-6)
        return -np.log(p.where(won, 1 - p))

    days = (loss(name) - loss(other)).groupby(game_day(predictions["kickoff"])).agg(["sum", "size"])
    pick = np.random.default_rng(0).integers(len(days), size=(draws, len(days)))
    totals, sizes = days["sum"].to_numpy()[pick].sum(1), days["size"].to_numpy()[pick].sum(1)
    low, high = np.quantile(totals / sizes, [0.025, 0.975])
    return days["sum"].sum() / days["size"].sum(), low, high


def report(predictions: pd.DataFrame, kinds: list[str]) -> pd.DataFrame:
    names = ["Elo", *kinds, "Vegas"]
    scores = score_table(predictions, names)
    print(scores.round(4).to_string(index=False))
    print("\nLog loss gaps (negative favors the first), 95% interval")
    pairs = [(kind, other) for kind in kinds for other in ("Elo", "Vegas")]
    if len(kinds) == 2:
        pairs.append((kinds[1], kinds[0]))
    for name, other in pairs:
        gap, low, high = log_loss_gap(predictions, name, other)
        print(f"  {name} vs {other}: {gap:+.4f} [{low:+.4f}, {high:+.4f}]")
    for kind in kinds:
        print(f"\n{kind} calibration (favorites)")
        won = predictions["home_margin"] > 0
        print(calibration(won, predictions[f"{kind}_probability"]).round(3).to_string())
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest the margin models")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tune", action="store_true", help="choose settings on early seasons")
    mode.add_argument("--holdout", action="store_true", help="final test; run once")
    args = parser.parse_args()
    config = load_model_config()

    if args.tune:
        names = ("games", "team_games", "talent")
        results = tune([pd.read_parquet(PROCESSED_DIR / f"{n}.parquet") for n in names], config)
        print(results.groupby("kind").head(6).round(3).to_string(index=False))
        return

    table = played(pd.read_parquet(PROCESSED_DIR / "features.parquet"), config)
    holdout = config["holdout_season"]
    RESULTS_DIR.mkdir(exist_ok=True)
    if args.holdout:
        output = RESULTS_DIR / f"holdout_{holdout}.csv"
        if output.exists():
            raise SystemExit(f"{output.name} exists: the holdout has already been used.")
        kinds = [config["model"]]
        predictions = walk_forward(table[table["season"] <= holdout], [holdout], kinds, config)
    else:
        output = RESULTS_DIR / "backtest.csv"
        kinds = list(config["models"])
        seasons = list(range(config["first_test_season"], holdout))
        predictions = walk_forward(table[table["season"] < holdout], seasons, kinds, config)
    report(predictions, kinds).round(4).to_csv(output, index=False)


if __name__ == "__main__":
    main()
