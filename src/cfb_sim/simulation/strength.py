"""Measure how wrong ratings are about teams: python -m cfb_sim.simulation.strength

A forecast can miss because of luck on the day, or because a team is better or worse than
its rating. Only the second kind carries over from game to game. So: freeze ratings on
November 1, predict the rest of the regular season, and see whether a team that beats
expectations in one game also tends to in its others.
"""

import numpy as np
import pandas as pd

from cfb_sim.config import PROCESSED_DIR, load_model_config
from cfb_sim.models.elo import EloParams, run_elo

WARMUP_SEASONS = 2


def frozen_misses(games: pd.DataFrame, params: EloParams) -> pd.DataFrame:
    """Each team's misses (actual minus expected margin) in games after November 1."""
    parts = []
    for season in sorted(games["season"].unique())[WARMUP_SEASONS:]:
        known = games["kickoff"] < pd.Timestamp(f"{season}-11-01", tz="UTC")
        table = games[games["season"] <= season].copy()
        table["home_margin"] = table["home_margin"].astype(float).where(known)
        pregame, _ = run_elo(table, params)
        table["elo_diff"] = pregame["elo_diff"]
        table["actual"] = games["home_margin"].astype(float)
        late = table["season"].eq(season) & table["home_margin"].isna()
        late &= table["game_type"].eq("regular") & table["fbs_matchup"]
        parts.append(table[late & table["actual"].notna()])
    late = pd.concat(parts)
    points_per_elo = (late["elo_diff"] @ late["actual"]) / (late["elo_diff"] ** 2).sum()
    miss = late["actual"] - points_per_elo * late["elo_diff"]
    home = pd.DataFrame({"season": late["season"], "team": late["home_team"], "miss": miss})
    away = pd.DataFrame({"season": late["season"], "team": late["away_team"], "miss": -miss})
    return pd.concat([home, away], ignore_index=True)


def strength_share(misses: pd.DataFrame, draws: int = 2000) -> tuple[float, float, float]:
    """Share of one game's variance due to one team's rating error, with a 95% interval."""
    by_team = misses.groupby(["season", "team"])["miss"].agg(
        total="sum", squares=lambda m: (m**2).sum(), n="size"
    )
    # Sum over all pairs of different games, without listing the pairs.
    pairs = np.column_stack(
        [
            by_team["total"] ** 2 - by_team["squares"],
            by_team["n"] * (by_team["n"] - 1),
            by_team["squares"],
            by_team["n"],
        ]
    ).astype(float)

    def share(sums):
        return (sums[..., 0] / sums[..., 1]) / (sums[..., 2] / sums[..., 3])

    pick = np.random.default_rng(0).integers(len(pairs), size=(draws, len(pairs)))
    low, high = np.quantile(share(pairs[pick].sum(axis=1)), [0.025, 0.975])
    return float(share(pairs.sum(axis=0))), float(low), float(high)


def main() -> None:
    config = load_model_config()
    games = pd.read_parquet(PROCESSED_DIR / "games.parquet").sort_values(["kickoff", "game_id"])
    games = games[games["season"] < config["first_test_season"]].reset_index(drop=True)
    misses = frozen_misses(games, EloParams(**config["elo"]))
    share, low, high = strength_share(misses)
    print(f"{len(misses) // 2} games, typical miss {misses['miss'].std():.1f} points")
    print(f"strength share {share:.3f} [{low:.3f}, {high:.3f}]")
    print(f"typical rating error {np.sqrt(max(share, 0)) * misses['miss'].std():.1f} points")


if __name__ == "__main__":
    main()
