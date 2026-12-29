from datetime import date

import pandas as pd
import pytest

from cfb_sim.config import load_season_config
from cfb_sim.data import clean, pipeline
from cfb_sim.data.validate import DataError, validate


def make_game(game_id, start, home=("A", 28), away=("B", 21), **extra):
    return {
        "id": game_id, "season": 2024, "week": 1, "seasonType": "regular", "startDate": start,
        "completed": True, "neutralSite": False, "conferenceGame": False,
        "homeId": 1, "homeTeam": home[0], "homeClassification": "fbs", "homePoints": home[1],
        "awayId": 2, "awayTeam": away[0], "awayClassification": "fbs", "awayPoints": away[1],
        "homePostgameWinProbability": 0.99, "excitementIndex": 5.0, **extra,
    }  # fmt: skip


def make_stat(game_id, team, opponent):
    side = {"plays": 60, "ppa": 0.2, "successRate": 0.45, "explosiveness": 1.2}
    return {
        "gameId": game_id, "team": team, "opponent": opponent, "offense": side, "defense": side,
    }  # fmt: skip


REGULAR = make_game(1, "2024-11-30T17:00:00.000Z")
PLAYOFF = make_game(
    2, "2024-12-21T01:00:00.000Z", seasonType="postseason", playoff={"round": "first_round"}
)
BOWL = make_game(3, "2024-12-28T01:00:00.000Z", seasonType="postseason", playoff=None)


def test_postgame_fields_are_dropped():
    columns = " ".join(clean.clean_games([REGULAR]).columns).lower()
    assert "probability" not in columns and "excitement" not in columns


def test_games_sort_by_kickoff_not_week_and_get_a_type():
    games = clean.clean_games([BOWL, PLAYOFF, {**REGULAR, "week": 14}])
    assert games["game_id"].tolist() == [1, 2, 3]
    assert games["game_type"].tolist() == ["regular", "playoff", "other_postseason"]


def test_live_score_is_not_a_result():
    games = clean.clean_games([{**REGULAR, "completed": False}, PLAYOFF])
    assert pd.isna(games.loc[0, "home_margin"])
    assert games.loc[1, "home_margin"] == 7


def test_vegas_margin_is_median_with_home_favorite_positive():
    books = [{"spread": -7}, {"spread": -6}, {"spread": -10}, {"spread": None}]
    lines = clean.clean_lines([{"id": 1, "lines": books}, {"id": 2, "lines": []}])
    assert lines.to_dict("records") == [{"game_id": 1, "vegas_home_margin": 7.0, "vegas_books": 3}]


def test_ties_and_duplicates_are_rejected():
    games = clean.clean_games([make_game(1, "2024-09-01T00:00:00Z", ("A", 7), ("B", 7)), REGULAR])
    games["vegas_home_margin"] = float("nan")
    team_games = clean.clean_team_games([], games.drop_duplicates("game_id"))
    with pytest.raises(DataError) as error:
        validate(games, team_games, pd.DataFrame({"season": []}), set())
    assert "duplicate game ids" in str(error.value) and "tied" in str(error.value)


def test_reversed_vegas_sign_is_rejected():
    games = clean.clean_games(
        [make_game(i, "2024-09-01T00:00:00Z", ("A", 20 + i % 30), ("B", 10)) for i in range(120)]
    )
    games["vegas_home_margin"] = -games["home_margin"].astype(float)
    with pytest.raises(DataError, match="check the sign"):
        validate(games, clean.clean_team_games([], games), pd.DataFrame({"season": []}), set())


class FakeClient:
    def __init__(self):
        self.refreshed = []

    def fetch(self, name, season, path, params, refresh, newer_than):
        self.refreshed.append(refresh)
        team = {"team": {"id": 1, "school": "A"}, "seed": 1, "firstRoundBye": True}
        return {
            "games_regular": [REGULAR],
            "games_postseason": [PLAYOFF],
            "lines_regular": [{"id": 1, "lines": [{"spread": -3.5}]}],
            "lines_postseason": [],
            "advanced_regular": [make_stat(1, "A", "B"), make_stat(1, "B", "A")],
            "advanced_postseason": [],
            "talent": [{"year": 2024, "team": "A", "talent": 900.5}],
            "playoff": {"season": 2024, "participants": [{**team, "bidType": "automatic"}]},
        }[name]


def test_pipeline_end_to_end(tmp_path):
    client = FakeClient()
    pipeline.run(client, [2024], out_dir=tmp_path, today=date(2024, 12, 29))
    assert all(client.refreshed)  # season still being played
    games = pd.read_parquet(tmp_path / "games.parquet")
    assert len(games) == 2
    assert games.loc[0, "vegas_home_margin"] == 3.5
    stats = pd.read_parquet(tmp_path / "team_games.parquet")
    assert stats["kickoff"].eq(games.loc[0, "kickoff"]).all()
    assert len(pd.read_parquet(tmp_path / "playoff_teams.parquet")) == 1


def test_finished_season_uses_cache_and_must_have_full_playoff(tmp_path):
    client = FakeClient()
    with pytest.raises(DataError, match="1 playoff games, not 11"):
        pipeline.run(client, [2024], out_dir=tmp_path, today=date(2025, 2, 1))
    assert not any(client.refreshed)
    assert not list(tmp_path.iterdir())  # nothing saved when checks fail


def test_bracket_config_is_consistent():
    config = load_season_config(2026)
    games = {name: g for rnd in config["bracket"].values() for name, g in rnd.items()}
    slots = [slot for game in games.values() for slot in game["teams"]]
    seeds = [slot for slot in slots if isinstance(slot, int)]
    assert sorted(seeds) == list(range(1, config["team_count"] + 1))
    feeders = [slot.removeprefix("winner:") for slot in slots if isinstance(slot, str)]
    assert sorted(feeders) == sorted(set(games) - {"F"})
    opening = {s for g in config["bracket"]["first_round"].values() for s in g["teams"]}
    assert sorted(set(seeds) - opening) == config["byes"]
