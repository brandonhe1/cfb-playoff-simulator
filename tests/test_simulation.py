from itertools import product

import numpy as np
import pandas as pd
import pytest

from cfb_sim.config import load_season_config
from cfb_sim.models.elo import win_probability
from cfb_sim.simulation import run as run_module
from cfb_sim.simulation.bracket import load_bracket, round_odds, simulate
from cfb_sim.simulation.strength import strength_share

SEASON = load_season_config(2026)
BRACKET = load_bracket(SEASON)
TEAMS = [f"T{seed}" for seed in range(1, 13)]
RATINGS = np.array([2000, 1950, 1930, 1900, 1890, 1880, 1870, 1850, 1840, 1800, 1780, 1600])
NEUTRAL, HOME = run_module.elo_matchups(RATINGS, 55)


def exact_odds(results=None):
    """Win chances from probability rules, with no simulation."""
    results = results or {}
    chance = {}  # game -> chance each team wins it
    for game in BRACKET:
        sides = [np.eye(12)[s] if isinstance(s, int) else chance[s] for s in game.slots]
        table = HOME if game.home else NEUTRAL
        won = np.zeros(12)
        for a, b in product(range(12), repeat=2):
            meet = sides[0][a] * sides[1][b]
            won[a] += meet * table[a, b]
            won[b] += meet * (1 - table[a, b])
        chance[game.name] = np.eye(12)[results[game.name]] if game.name in results else won
    return chance


@pytest.mark.parametrize("results", [None, {"R1A": 8, "QFA": 8}])
def test_simulation_matches_exact_math(results):
    runs = 200_000
    winners = simulate(BRACKET, NEUTRAL, HOME, runs, results=results)
    for name, exact in exact_odds(results).items():
        simulated = np.bincount(winners[name], minlength=12) / runs
        assert simulated == pytest.approx(exact, abs=0.005), name


def test_strength_uncertainty_keeps_single_game_odds_but_links_rounds():
    runs = 200_000
    plain = simulate(BRACKET, NEUTRAL, HOME, runs)
    linked = simulate(BRACKET, NEUTRAL, HOME, runs, strength_share=0.2)
    # The 5 v 12 opener: same chance either way.
    assert (linked["R1B"] == 4).mean() == pytest.approx(HOME[4, 11], abs=0.005)

    # A 12 seed that wins its opener is probably better than its rating.
    def follow_up(w):
        return (w["QFB"][w["R1B"] == 11] == 11).mean()

    assert follow_up(linked) > follow_up(plain) + 0.03


def test_odds_add_up_and_byes_count():
    winners = simulate(BRACKET, NEUTRAL, HOME, 2000, strength_share=0.1)
    odds = round_odds(BRACKET, winners, 12)
    assert [round(v.sum(), 9) for v in odds.values()] == [8, 4, 2, 1]
    assert (odds["reach_quarterfinal"][:4] == 1).all()
    steps = np.array(list(odds.values()))
    assert (np.diff(steps, axis=0) <= 0).all()


def test_same_seed_repeats_and_bad_inputs_fail():
    a, b = (simulate(BRACKET, NEUTRAL, HOME, 100, seed=3) for _ in range(2))
    assert all((a[name] == b[name]).all() for name in a)
    with pytest.raises(ValueError, match="not in the game"):
        simulate(BRACKET, NEUTRAL, HOME, 10, results={"R1A": 0})
    with pytest.raises(ValueError, match="strength_share"):
        simulate(BRACKET, NEUTRAL, HOME, 10, strength_share=0.5)


def test_home_field_helps():
    assert HOME[7, 8] > NEUTRAL[7, 8]
    assert NEUTRAL + NEUTRAL.T == pytest.approx(np.ones((12, 12)))
    assert HOME[0, 1] == pytest.approx(win_probability(50 + 55))


def playoff_game(game_id, day, home, away, margin):
    return {
        "game_id": game_id, "season": 2026, "kickoff": pd.Timestamp(day, tz="UTC"),
        "game_type": "playoff", "home_team": home, "away_team": away, "home_margin": margin,
        "neutral_site": False, "home_classification": "fbs", "away_classification": "fbs",
    }  # fmt: skip


@pytest.fixture
def season():
    regular = [
        {**playoff_game(10 + i, "2026-10-03", TEAMS[i], TEAMS[i + 6], 7), "game_type": "regular"}
        for i in range(6)
    ]
    games = pd.DataFrame(
        [
            *regular,
            playoff_game(1, "2026-12-19", "T8", "T9", -3),
            # The bracket lists T1 first; the data may list the teams either way round.
            playoff_game(2, "2027-01-01", "T9", "T1", 10),
        ]
    )
    field = pd.DataFrame({"season": 2026, "team": TEAMS, "seed": range(1, 13)})
    config = {"elo": {}, "simulation": {"runs": 2000, "strength_share": 0.1}}
    return games, field.assign(bye=field["seed"] <= 4), config


def test_finished_games_are_fixed_and_future_results_are_hidden(season):
    games, field, config = season

    def odds(moment):
        known = run_module.as_known_at(games, pd.Timestamp(moment, tz="UTC"))
        table = run_module.playoff_odds(known, field, 2026, config, SEASON)
        return table.set_index("team")

    before, middle, after = odds("2026-12-18"), odds("2026-12-25"), odds("2027-01-05")
    assert 0 < before.loc["T8", "reach_quarterfinal"] < 1
    assert middle.loc["T8", "win_title"] == 0 and middle.loc["T9", "reach_quarterfinal"] == 1
    assert 0 < middle.loc["T1", "reach_semifinal"] < 1
    assert after.loc["T9", "reach_semifinal"] == 1 and after.loc["T1", "win_title"] == 0


def test_mismatched_field_or_bracket_is_rejected(season):
    games, field, config = season
    with pytest.raises(ValueError, match="byes"):
        run_module.playoff_odds(games, field.assign(bye=False), 2026, config, SEASON)
    with pytest.raises(ValueError, match="seeds"):
        run_module.playoff_odds(games, field.head(11), 2026, config, SEASON)
    games.loc[games["game_id"].eq(2), "away_team"] = "T2"  # T9 cannot meet T2 in a quarterfinal
    with pytest.raises(ValueError, match="not in the bracket"):
        run_module.playoff_odds(games, field, 2026, config, SEASON)


@pytest.mark.parametrize("share", [0.0, 0.15])
def test_strength_share_is_recovered(share):
    rng = np.random.default_rng(0)
    teams, per_team = 3000, 4
    strength = rng.normal(0, np.sqrt(share), teams).repeat(per_team)
    miss = strength + rng.normal(0, np.sqrt(1 - share), teams * per_team)
    misses = pd.DataFrame({"season": 2020, "team": np.arange(teams).repeat(per_team), "miss": miss})
    estimate, low, high = strength_share(misses, draws=200)
    assert estimate == pytest.approx(share, abs=0.03) and low < estimate < high
