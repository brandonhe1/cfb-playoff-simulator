from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from cfb_sim import update
from cfb_sim.simulation.run import missing_results

NOW = datetime(2027, 1, 2, 10, tzinfo=UTC)


def game(game_id, day, home, away, margin, playoff_round="quarterfinal"):
    return {
        "game_id": game_id, "kickoff": pd.Timestamp(day, tz="UTC"), "game_type": "playoff",
        "playoff_round": playoff_round, "home_team": home, "away_team": away,
        "home_margin": margin, "completed": not np.isnan(margin), "fbs_matchup": away != "TBD",
    }  # fmt: skip


@pytest.fixture
def games():
    return pd.DataFrame(
        [
            game(1, "2026-12-31", "A", "B", -3.0),
            game(2, "2027-01-15", "B", "C", np.nan, "semifinal"),
            game(3, "2027-01-26", "D", "TBD", np.nan, "championship"),
        ]
    )


def odds(a, b):
    return pd.DataFrame({"team": ["A", "B"], "reach_semifinal": [a, b]})


def test_only_results_missing_from_saved_odds_count(games):
    assert missing_results(odds(0.6, 0.4), games) == ["B beat A"]
    assert missing_results(odds(0.0, 1.0), games) == []


def test_new_matchups_need_both_teams_and_no_saved_forecast(games):
    assert update.coming_without_forecast(games, NOW, []) == ["B vs. C"]
    assert update.coming_without_forecast(games, NOW, [pd.DataFrame({"game_id": [2]})]) == []
    late = datetime(2027, 1, 15, 1, tzinfo=UTC)
    assert update.coming_without_forecast(games, late, []) == []


def test_game_being_played_is_noticed(games):
    assert not update.in_progress(games, NOW)
    assert update.in_progress(games, datetime(2027, 1, 15, 1, tzinfo=UTC))


@pytest.mark.parametrize(
    ("clock", "message"),
    [("2027-01-02", "up to date"), ("2027-01-15T02:00", "being played")],
)
def test_quiet_runs_make_one_call_and_save_nothing(
    monkeypatch, tmp_path, capsys, games, clock, message
):
    calls = []

    class Client:
        def fetch(self, name, *_, refresh):
            calls.append(name)

    class Clock(datetime):
        @classmethod
        def now(cls, tz):
            return pd.Timestamp(clock, tz="UTC").to_pydatetime()

    saved = {"elo_simulation": [odds(0.0, 1.0)], "elo_baseline": [pd.DataFrame({"game_id": [2]})]}
    monkeypatch.setattr(update, "CFBDClient", Client)
    monkeypatch.setattr(update, "datetime", Clock)
    monkeypatch.setattr(update, "clean_games", lambda _: games)
    monkeypatch.setattr(update, "PREDICTIONS", tmp_path)
    monkeypatch.setattr(update.export, "read_forecasts", lambda _, model: saved[model])
    monkeypatch.setattr(update.pipeline, "run", lambda *_: pytest.fail("ran the full update"))
    update.main()
    assert calls == ["games_postseason"]
    assert message in capsys.readouterr().out
    assert not list(tmp_path.iterdir())
