"""Simulate a season's playoff: python -m cfb_sim.simulation.run

Uses the Elo baseline, which the backtests found hard to beat late in the season.
Finished playoff games are fixed at their real results.
"""

import argparse
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from cfb_sim.config import PROCESSED_DIR, ROOT, load_model_config, load_season_config
from cfb_sim.forecast import save
from cfb_sim.models.elo import EloParams, run_elo, win_probability
from cfb_sim.simulation.bracket import ROUNDS, Game, load_bracket, round_odds, simulate


def as_known_at(games: pd.DataFrame, moment: pd.Timestamp) -> pd.DataFrame:
    """Hide the result of every game that kicked off at or after `moment`."""
    games = games.sort_values(["kickoff", "game_id"]).reset_index(drop=True)
    known = games["kickoff"] < moment
    games["home_margin"] = games["home_margin"].astype(float).where(known)
    return games


def elo_matchups(ratings: list[float], home_advantage: float) -> tuple[np.ndarray, np.ndarray]:
    """Win probabilities for every pair of teams, at a neutral site and at home."""
    r = np.array(ratings)
    diff = r[:, None] - r[None, :]
    return win_probability(diff), win_probability(diff + home_advantage)


def decided_games(bracket: list[Game], games: pd.DataFrame, teams: list[str]) -> dict[str, int]:
    """Winners of finished playoff games, by bracket game name."""
    done = games[games["game_type"].eq("playoff") & games["home_margin"].notna()]
    winner_of = {
        frozenset((g.home_team, g.away_team)): g.home_team if g.home_margin > 0 else g.away_team
        for g in done.itertuples()
    }
    results: dict[str, int] = {}
    for game in bracket:
        playing = [slot if isinstance(slot, int) else results.get(slot) for slot in game.slots]
        if None not in playing:
            winner = winner_of.pop(frozenset(teams[t] for t in playing), None)
            if winner is not None:
                results[game.name] = teams.index(winner)
    if winner_of:
        raise ValueError(f"finished games not in the bracket: {[sorted(g) for g in winner_of]}")
    return results


def missing_results(odds: pd.DataFrame, games: pd.DataFrame) -> list[str]:
    """Finished playoff games that saved odds do not reflect yet.

    Comparing results, not times, also catches a game that was being played when the odds
    were saved.
    """
    next_step = dict(
        zip(ROUNDS, ["reach_quarterfinal", "reach_semifinal", "reach_final", "win_title"],
            strict=True)
    )  # fmt: skip
    table = odds.set_index("team")
    done = games[games["game_type"].eq("playoff") & games["home_margin"].notna()]
    missing = []
    for g in done.itertuples():
        teams = [g.home_team, g.away_team]
        winner, loser = teams if g.home_margin > 0 else teams[::-1]
        chance = table[next_step[g.playoff_round]]
        if chance[winner] != 1 or chance[loser] != 0:
            missing.append(f"{winner} beat {loser}")
    return missing


def playoff_odds(
    games: pd.DataFrame, playoff_teams: pd.DataFrame, season: int, config: dict, season_config: dict
) -> pd.DataFrame:
    """One row per playoff team. `games` must hide results that are not known yet."""
    field = playoff_teams[playoff_teams["season"].eq(season)].sort_values("seed")
    if field["seed"].tolist() != list(range(1, season_config["team_count"] + 1)):
        raise ValueError(f"{season}: seeds do not match a {season_config['team_count']}-team field")
    if field.loc[field["bye"].astype(bool), "seed"].tolist() != season_config["byes"]:
        raise ValueError(f"{season}: byes do not match the season settings")

    params = EloParams(**config["elo"])
    _, ratings = run_elo(games[games["season"] <= season].reset_index(drop=True), params)
    teams = field["team"].tolist()
    bracket = load_bracket(season_config)
    current = games[games["season"].eq(season)]
    winners = simulate(
        bracket,
        *elo_matchups([ratings[t] for t in teams], params.home_advantage),
        runs=config["simulation"]["runs"],
        strength_share=config["simulation"]["strength_share"],
        results=decided_games(bracket, current, teams),
    )
    table = pd.DataFrame({"season": season, "seed": field["seed"].tolist(), "team": teams})
    table["elo"] = [round(ratings[t], 1) for t in teams]
    return table.assign(**round_odds(bracket, winners, len(teams)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate a season's playoff")
    parser.add_argument("--season", type=int)
    parser.add_argument(
        "--as-of", help="replay the odds at a past UTC time, e.g. 2026-12-18; printed, not saved"
    )
    args = parser.parse_args()
    config = load_model_config()
    season = args.season or config["last_season"]
    now = datetime.now(UTC)
    moment = pd.Timestamp(args.as_of, tz="UTC") if args.as_of else pd.Timestamp(now)

    games = as_known_at(pd.read_parquet(PROCESSED_DIR / "games.parquet"), moment)
    playoff_teams = pd.read_parquet(PROCESSED_DIR / "playoff_teams.parquet")
    table = playoff_odds(games, playoff_teams, season, config, load_season_config(season))
    shown = table.drop(columns="season").sort_values("win_title", ascending=False)
    print(shown.to_string(index=False, float_format="{:.3f}".format))
    if args.as_of:
        print(f"\nReplay as of {moment}. Not saved: only live forecasts go in predictions/.")
        return
    table.insert(0, "forecast_at", now.isoformat(timespec="seconds"))
    table.insert(1, "model", "elo_simulation")
    print("\nSaved", save(table, ROOT / "predictions").relative_to(ROOT))


if __name__ == "__main__":
    main()
