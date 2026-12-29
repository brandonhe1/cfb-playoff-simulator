"""Models that predict the home team's winning margin from pregame features.

Every feature is a home-minus-away difference, so swapping the teams flips all signs.
Both models respect that: swapping the teams exactly flips the prediction. This matters
at neutral sites, where "home" is only a label.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cfb_sim.evaluation.metrics import margin_to_probability
from cfb_sim.features.build import FEATURES


class MirroredBoosting:
    """Gradient boosting trained on each game from both teams' points of view."""

    def __init__(self, **settings):
        self.model = HistGradientBoostingRegressor(early_stopping=False, random_state=0, **settings)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "MirroredBoosting":
        self.model.fit(np.vstack([x, -x]), np.concatenate([y, -y]))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (self.model.predict(x) - self.model.predict(-x)) / 2


def make_estimator(kind: str, settings: dict):
    if kind == "ridge":
        # No centering and no intercept: evenly matched teams at a neutral site get 0.
        return make_pipeline(
            StandardScaler(with_mean=False), Ridge(fit_intercept=False, **settings)
        )
    if kind == "boosting":
        return MirroredBoosting(**settings)
    raise ValueError(f"unknown model: {kind}")


class MarginModel:
    """Predicts a margin, then turns it into a win probability."""

    def __init__(self, kind: str, settings: dict):
        self.kind, self.settings = kind, settings

    def fit_estimator(self, games: pd.DataFrame):
        x, y = games[FEATURES].to_numpy(float), games["home_margin"].to_numpy(float)
        return make_estimator(self.kind, self.settings).fit(x, y)

    def fit(self, games: pd.DataFrame) -> "MarginModel":
        # The typical miss is measured on seasons left out of the fit. Misses on the
        # training games themselves would look too small and make us overconfident.
        misses = []
        for season in games["season"].unique():
            left_out = games["season"].eq(season)
            estimator = self.fit_estimator(games[~left_out])
            predicted = estimator.predict(games.loc[left_out, FEATURES].to_numpy(float))
            misses.append(games.loc[left_out, "home_margin"].to_numpy(float) - predicted)
        self.error_sd = float(np.sqrt(np.mean(np.concatenate(misses) ** 2)))
        self.estimator = self.fit_estimator(games)
        return self

    def predict_margin(self, games: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict(games[FEATURES].to_numpy(float))

    def predict_probability(self, games: pd.DataFrame) -> np.ndarray:
        return margin_to_probability(self.predict_margin(games), self.error_sd)
