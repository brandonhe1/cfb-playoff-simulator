import json

import pandas as pd
import pytest

from cfb_sim import export
from cfb_sim.config import ROOT, load_season_config

TEAMS = [f"T{seed}" for seed in range(1, 13)]


def forecast(at, probability):
    return pd.DataFrame(
        {
            "forecast_at": [at],
            "game_id": [1],
            "playoff_round": ["quarterfinal"],
            "kickoff": ["2027-01-01T17:00Z"],
            "home_team": ["A"],
            "away_team": ["B"],
            "home_win_probability": [probability],
        }  # fmt: skip
    )


def game(margin):
    return pd.DataFrame(
        {
            "game_id": [1],
            "kickoff": pd.to_datetime(["2027-01-01T17:00Z"]),
            "home_margin": [margin],
            "home_points": [24],
            "away_points": [21],
        }  # fmt: skip
    )


def test_track_record_uses_last_forecast_before_kickoff():
    forecasts = [
        forecast("2026-12-29T12:00:00+00:00", 0.6),
        forecast("2026-12-31T12:00:00+00:00", 0.7),
        forecast("2027-01-01T18:00:00+00:00", 0.99),  # after kickoff: must be ignored
    ]
    record = export.track_record(forecasts, game(3.0))
    assert [g["home_probability"] for g in record["games"]] == [0.7]
    assert record["games"][0]["score"] == [24, 21]
    assert record["summary"]["brier"] == pytest.approx(0.09)


def test_track_record_does_not_score_unplayed_games():
    record = export.track_record([forecast("2026-12-29T12:00:00+00:00", 0.6)], game(float("nan")))
    assert record["games"][0]["score"] is None and record["summary"] is None


def test_bracket_scores_follow_bracket_order():
    games = pd.DataFrame(
        {
            "season": 2026,
            "game_type": "playoff",
            "home_team": ["T12"],
            "away_team": ["T5"],
            "home_margin": [-4.0],
            "home_points": [20],
            "away_points": [24],
            "kickoff": pd.to_datetime(["2026-12-19T17:00Z"]),
        }  # fmt: skip
    )
    rows = {r["name"]: r for r in export.bracket_rows(load_season_config(2026), games, TEAMS)}
    assert rows["R1B"]["slots"] == [4, 11] and rows["R1B"]["score"] == [24, 20]
    assert rows["R1B"]["winner"] == 4 and rows["QFB"]["winner"] is None


def test_published_site_matches_the_saved_forecast():
    site = json.loads((ROOT / "web" / "data" / "site.json").read_text())
    live = [p for p in site["history"] if not p["replay"]]
    saved = export.read_forecasts(ROOT / "predictions" / str(site["season"]), "elo_simulation")
    assert len(live) == len(saved)
    for point, table in zip(live, saved, strict=True):
        expected = table.set_index("team")["win_title"].round(4).to_dict()
        assert {t: o["win_title"] for t, o in point["odds"].items()} == expected
