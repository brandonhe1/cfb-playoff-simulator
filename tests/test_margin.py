import numpy as np
import pandas as pd
import pytest

from cfb_sim.config import load_model_config
from cfb_sim.evaluation import backtest
from cfb_sim.features.build import FEATURES
from cfb_sim.models.margin import MarginModel

SMALL = {
    "ridge": {"alpha": 1},
    "boosting": {"max_iter": 30, "max_leaf_nodes": 4, "min_samples_leaf": 20},
}


@pytest.fixture
def table():
    """Five seasons where the margin is 10 x elo_diff + 3 x home_field + noise (sd 5)."""
    rng = np.random.default_rng(1)
    n = 1000
    data = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    data["home_field"] = rng.integers(0, 2, n)
    data["season"] = np.repeat(range(2018, 2023), n // 5)
    day = pd.to_timedelta(np.tile(np.arange(n // 5) // 10, 5), unit="D")
    data["kickoff"] = pd.to_datetime(data["season"].astype(str) + "-10-01T20:00Z") + day
    data["game_type"] = "regular"
    data["home_margin"] = 10 * data["elo_diff"] + 3 * data["home_field"] + rng.normal(0, 5, n)
    data["vegas_home_margin"] = 10 * data["elo_diff"]
    return data


@pytest.mark.parametrize("kind", SMALL)
def test_swapping_teams_flips_the_prediction(table, kind):
    model = MarginModel(kind, SMALL[kind]).fit(table)
    swapped = table.copy()
    swapped[FEATURES] *= -1
    assert model.predict_margin(swapped) == pytest.approx(-model.predict_margin(table))
    total = model.predict_probability(swapped) + model.predict_probability(table)
    assert total == pytest.approx(np.ones(len(table)))


def test_ridge_recovers_the_pattern_and_the_noise(table):
    model = MarginModel("ridge", SMALL["ridge"]).fit(table)
    game = pd.DataFrame([dict.fromkeys(FEATURES, 0.0)])
    assert model.predict_margin(game)[0] == 0
    assert model.predict_margin(game.assign(home_field=1.0))[0] == pytest.approx(3, abs=0.6)
    assert model.predict_margin(game.assign(elo_diff=1.0))[0] == pytest.approx(10, abs=0.5)
    assert model.error_sd == pytest.approx(5, abs=0.5)


def test_walk_forward_ignores_the_test_season_and_later(table):
    config = {"models": SMALL}
    before = backtest.walk_forward(table, [2021], ["ridge"], config)
    changed = table.copy()
    changed.loc[changed["season"] >= 2021, "home_margin"] *= -4
    after = backtest.walk_forward(changed, [2021], ["ridge"], config)
    columns = ["ridge_margin", "ridge_probability", "Elo_margin", "Vegas_probability"]
    pd.testing.assert_frame_equal(before[columns], after[columns])

    changed.loc[changed["season"] == 2020, "home_margin"] *= -4  # earlier data must matter
    moved = backtest.walk_forward(changed, [2021], ["ridge"], config)
    assert not np.allclose(before["ridge_margin"], moved["ridge_margin"])


def test_log_loss_gap_direction_and_interval(table):
    won = table["home_margin"] > 0
    table["good_probability"] = np.where(won, 0.8, 0.2)
    table["bad_probability"] = 0.5
    gap, low, high = backtest.log_loss_gap(table, "good", "bad", draws=200)
    assert gap == pytest.approx(np.log(0.5) - np.log(0.8))
    assert low <= gap + 1e-9 and gap <= high + 1e-9 and high < 0


def run_main(monkeypatch, tmp_path, table, *args):
    config = {
        "first_train_season": 2018, "first_test_season": 2020, "holdout_season": 2022,
        "models": SMALL, "model": "ridge",
    }  # fmt: skip
    table.to_parquet(tmp_path / "features.parquet")
    monkeypatch.setattr(backtest, "load_model_config", lambda: config)
    monkeypatch.setattr(backtest, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(backtest, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr("sys.argv", ["backtest", *args])
    backtest.main()


def test_default_run_excludes_the_holdout(monkeypatch, tmp_path, table):
    run_main(monkeypatch, tmp_path, table)
    scores = pd.read_csv(tmp_path / "results" / "backtest.csv")
    assert scores.loc[0, "games"] == 400  # 2020 and 2021 only
    assert not list(tmp_path.rglob("holdout*"))


def test_holdout_runs_once(monkeypatch, tmp_path, table):
    run_main(monkeypatch, tmp_path, table, "--holdout")
    with pytest.raises(SystemExit, match="already been used"):
        run_main(monkeypatch, tmp_path, table, "--holdout")


def test_config_names_a_configured_model():
    config = load_model_config()
    assert config["model"] in config["models"]
