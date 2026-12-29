"""Scores for win probabilities and margins."""

from statistics import NormalDist

import numpy as np
import pandas as pd


def margin_to_probability(margin, error_sd: float) -> np.ndarray:
    """Chance the home team wins if the true margin is normal around the prediction."""
    return np.array([NormalDist(0, error_sd).cdf(m) for m in np.asarray(margin, dtype=float)])


def score(home_win, probability, margin=None, predicted_margin=None) -> dict[str, float]:
    y = np.asarray(home_win, dtype=float)
    p = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    result = {
        "games": len(y),
        "log_loss": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()),
        "brier": float(((p - y) ** 2).mean()),
        "accuracy": float(((p > 0.5) == (y == 1)).mean()),
    }
    if predicted_margin is not None:
        miss = np.asarray(margin, dtype=float) - np.asarray(predicted_margin, dtype=float)
        result["margin_mae"] = float(np.abs(miss).mean())
    return result


def calibration(home_win, probability, bins: int = 10) -> pd.DataFrame:
    """Predicted and actual win rates, from the favorite's point of view."""
    p, y = np.asarray(probability, dtype=float), np.asarray(home_win, dtype=float)
    favorite = np.where(p >= 0.5, p, 1 - p)
    won = np.where(p >= 0.5, y, 1 - y)
    group = pd.cut(favorite, np.linspace(0.5, 1, bins // 2 + 1), include_lowest=True)
    return (
        pd.DataFrame({"predicted": favorite, "actual": won})
        .groupby(group, observed=True)
        .agg(games=("actual", "size"), predicted=("predicted", "mean"), actual=("actual", "mean"))
    )
