from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from cfb_sim import forecast as forecast_module
from cfb_sim.evaluation import baseline
from cfb_sim.evaluation.metrics import calibration, margin_to_probability, score
from cfb_sim.features.build import FEATURES, build_features
from cfb_sim.features.efficiency import METRICS, fit_ratings
from cfb_sim.models.elo import FCS, EloParams, run_elo, win_probability

TEAMS = list("ABCDEF")


@pytest.fixture
def league():
    """Two seasons, three games a week. Teams earlier in the alphabet are better."""
    rng = np.random.default_rng(0)
    games, stats = [], []
    for season in (2023, 2024):
        for week in range(8):
            order = rng.permutation(TEAMS)
            for slot in range(3):
                home, away = order[2 * slot], order[2 * slot + 1]
                gap = TEAMS.index(away) - TEAMS.index(home)
                margin = int(np.round(6 * gap + rng.normal(0, 8))) or 1
                game_id = len(games)
                kickoff = pd.Timestamp(f"{season}-09-01T18:00Z") + pd.Timedelta(days=7 * week)
                games.append(
                    {
                        "game_id": game_id,
                        "season": season,
                        "kickoff": kickoff,
                        "game_type": "regular",
                        "playoff_round": None,
                        "completed": True,
                        "neutral_site": False,
                        "fbs_matchup": True,
                        "home_team": home,
                        "away_team": away,
                        "home_classification": "fbs",
                        "away_classification": "fbs",
                        "home_margin": margin,
                        "vegas_home_margin": 6.0 * gap,
                    }  # fmt: skip
                )
                for team, other, sign in ((home, away, 1), (away, home, -1)):
                    stats.append(
                        {
                            "game_id": game_id,
                            "season": season,
                            "kickoff": kickoff,
                            "team": team,
                            "opponent": other,
                            "off_plays": 60.0,
                            **{f"off_{m}": sign * margin / 50 for m in METRICS},
                        }  # fmt: skip
                    )
    talent = pd.DataFrame(
        [(s, t, 900.0 - 50 * i) for s in (2023, 2024) for i, t in enumerate(TEAMS)],
        columns=["season", "team", "talent"],
    )
    return pd.DataFrame(games), pd.DataFrame(stats), talent


def test_features_ignore_this_game_and_later_games(league):
    games, stats, talent = league
    before = build_features(games, stats, talent, EloParams(), 2.0)
    cutoff = games["kickoff"].unique()[11]
    changed_games, changed_stats = games.copy(), stats.copy()
    late = changed_games["kickoff"] >= cutoff
    changed_games.loc[late, "home_margin"] *= -3
    late_stats = changed_stats["kickoff"] >= cutoff
    changed_stats.loc[late_stats, [f"off_{m}" for m in METRICS]] *= -3
    after = build_features(changed_games, changed_stats, talent, EloParams(), 2.0)

    upto = before["kickoff"] <= cutoff
    pd.testing.assert_frame_equal(before.loc[upto, FEATURES], after.loc[upto, FEATURES])
    # The change must matter afterwards, or this test would prove nothing.
    for name in ("elo_diff", "off_ppa_diff"):
        assert not np.allclose(before.loc[~upto, name], after.loc[~upto, name])


def test_features_are_complete_and_outcomes_are_not_features(league):
    table = build_features(*league, EloParams(), 2.0)
    assert not table[FEATURES].isna().any().any()
    assert not {"home_margin", "vegas_home_margin"} & set(FEATURES)


def test_missing_talent_uses_previous_season(league):
    games, stats, talent = league
    talent = talent[~(talent["season"].eq(2024) & talent["team"].eq("A"))]
    table = build_features(games, stats, talent, EloParams(), 2.0)
    assert not table["talent_diff"].isna().any()


def test_elo_ranks_teams_and_conserves_points(league):
    games = league[0]
    _, ratings = run_elo(games, EloParams(carryover=1.0, new_team_start=1500))
    ratings.pop(FCS)
    assert max(ratings, key=ratings.get) == "A" and min(ratings, key=ratings.get) == "F"
    assert sum(ratings.values()) == pytest.approx(1500 * len(TEAMS))


def test_elo_unplayed_game_changes_nothing_and_neutral_has_no_home_edge(league):
    games = league[0].head(1).assign(home_margin=np.nan, neutral_site=True)
    pregame, ratings = run_elo(games, EloParams())
    assert pregame["elo_diff"].item() == 0
    assert {r for t, r in ratings.items() if t != FCS} == {1500}
    assert win_probability(0) == 0.5


def test_elo_rejects_unsorted_games(league):
    with pytest.raises(ValueError, match="sorted"):
        run_elo(league[0].iloc[::-1], EloParams())


def test_efficiency_adjusts_for_opponent():
    """X and Y gain the same, but X did it against the better defense."""
    pairs = [("X", "Good", 0.2), ("Y", "Bad", 0.2), ("Z", "Good", -0.3), ("Z", "Bad", 0.5)] * 5
    rows = pd.DataFrame(pairs, columns=["offense", "defense", "ppa"])
    rows = rows.assign(success_rate=0.4, explosiveness=1.0, home=0, plays=60)
    ratings = fit_ratings(rows, pd.Index(["X", "Y", "Z", "Good", "Bad"]), 0.5)
    assert ratings.loc["X", "off_ppa"] > ratings.loc["Y", "off_ppa"]
    assert ratings.loc["Good", "def_ppa"] < ratings.loc["Bad", "def_ppa"]


def test_metrics():
    result = score([1, 0], [0.5, 0.5], [7, -3], [4, 0])
    assert result["log_loss"] == pytest.approx(np.log(2))
    assert result["brier"] == 0.25 and result["margin_mae"] == 3
    assert margin_to_probability([0, 100], 15) == pytest.approx([0.5, 1.0])
    table = calibration([1, 0, 1, 1], [0.75, 0.25, 0.75, 0.25])
    assert table["games"].tolist() == [4] and table["actual"].item() == 0.75


def test_evaluation_never_scores_holdout(league, monkeypatch):
    seen = []
    original = baseline.scored_games
    monkeypatch.setattr(
        baseline, "scored_games", lambda g, p: seen.append(g["season"].max()) or original(g, p)
    )
    games = pd.concat(
        [
            league[0].assign(season=lambda t, n=n: t["season"] + n,
                             game_id=lambda t, n=n: t["game_id"] + 1000 * n,
                             kickoff=lambda t, n=n: t["kickoff"] + pd.DateOffset(years=n))
            for n in (0, 2)
        ]
    )  # fmt: skip
    config = {"first_season": 2021, "first_test_season": 2024, "holdout_season": 2025, "elo": {}}
    scores, _ = baseline.evaluate(games, config)
    assert seen == [2024]
    assert scores.loc[0, "games"] == 24


def test_forecast_skips_started_games_and_never_overwrites(league, tmp_path):
    games = league[0]
    games.loc[games.index[-3:], ["completed", "game_type"]] = [False, "playoff"]
    games["home_margin"] = games["home_margin"].astype(float).where(games["completed"])
    kickoff = games["kickoff"].iloc[-1]
    games.loc[games.index[-1], "kickoff"] = kickoff + pd.Timedelta(hours=5)
    now = (kickoff + pd.Timedelta(hours=1)).to_pydatetime().astimezone(UTC)
    assert isinstance(now, datetime)
    table = forecast_module.forecast(games, EloParams(), now)
    assert len(table) == 1
    forecast_module.save(table, tmp_path)
    with pytest.raises(FileExistsError):
        forecast_module.save(table, tmp_path)
