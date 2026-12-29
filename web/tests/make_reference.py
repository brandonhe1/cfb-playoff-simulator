"""Write the Python answers that model.test.js compares the browser code against."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cfb_sim.config import load_model_config, load_season_config
from cfb_sim.features.build import FEATURES
from cfb_sim.features.efficiency import METRICS
from cfb_sim.models.elo import win_probability
from cfb_sim.models.margin import MarginModel
from cfb_sim.simulation.bracket import load_bracket, round_odds, simulate
from cfb_sim.simulation.run import elo_matchups

HOME_ADVANTAGE, SHARE = 55, 0.105
RATINGS = [2000, 1950, 1930, 1900, 1890, 1880, 1870, 1850, 1840, 1800, 1780, 1600]


def simulations() -> dict:
    bracket = load_bracket(load_season_config(2026))
    result = {}
    for name, decided in {"open": {}, "partly played": {"R1A": 8, "QFA": 8, "R1B": 11}}.items():
        winners = simulate(
            bracket, *elo_matchups(RATINGS, HOME_ADVANTAGE), 400_000, SHARE, results=decided
        )
        odds = {k: v.round(5).tolist() for k, v in round_odds(bracket, winners, 12).items()}
        result[name] = {"decided": decided, "odds": odds}
    return result


def matchups() -> tuple[dict, list]:
    """A ridge model fitted to random numbers: the test is that both languages agree."""
    rng = np.random.default_rng(0)
    games = pd.DataFrame(rng.normal(size=(300, len(FEATURES))), columns=FEATURES)
    games["season"] = np.repeat([1, 2, 3], 100)
    games["home_margin"] = games[FEATURES] @ rng.normal(size=len(FEATURES)) + rng.normal(size=300)
    model = MarginModel("ridge", load_model_config()["models"]["ridge"]).fit(games)
    scaler, ridge = model.estimator[0], model.estimator[-1]
    weights = dict(zip(FEATURES, (ridge.coef_ / scaler.scale_).tolist(), strict=True))
    parts = ["talent", *[f"{side}_{m}" for side in ("off", "def") for m in METRICS]]
    cases = []
    for site, field in (("neutral", 0), ("a", 1), ("b", -1)):
        a, b = (dict(zip(["elo", *parts], rng.normal(size=8) / 5, strict=True)) for _ in range(2))
        diff = a["elo"] - b["elo"] + field * 2
        row = {f"{p}_diff": a[p] - b[p] for p in parts}
        row = pd.DataFrame([{**row, "elo_diff": diff, "home_field": field, "rest_diff": 0}])
        cases.append(
            {
                "site": site,
                "a": a,
                "b": b,
                "ridge_margin": float(model.predict_margin(row)[0]),
                "ridge_probability": float(model.predict_probability(row)[0]),
                "elo_probability": float(win_probability(diff)),
            }  # fmt: skip
        )
    models = {
        "home_advantage": 2, "points_per_elo": 0.05, "metrics": METRICS,
        "ridge": {"weights": weights, "error_sd": model.error_sd},
    }  # fmt: skip
    return models, cases


if __name__ == "__main__":
    models, cases = matchups()
    data = {
        "inputs": {"ratings": RATINGS, "homeAdvantage": HOME_ADVANTAGE, "strengthShare": SHARE},
        "simulations": simulations(),
        "models": models,
        "matchups": cases,
    }
    Path(__file__).with_name("python_reference.json").write_text(json.dumps(data, indent=1) + "\n")
