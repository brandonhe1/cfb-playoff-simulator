"""Save dated Elo forecasts for upcoming playoff games: python -m cfb_sim.forecast"""

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from cfb_sim.config import PROCESSED_DIR, ROOT, load_model_config
from cfb_sim.models.elo import EloParams, run_elo, win_probability


def forecast(games: pd.DataFrame, params: EloParams, now: datetime) -> pd.DataFrame:
    """Playoff games that have both teams set and have not kicked off."""
    games = games.sort_values(["kickoff", "game_id"]).reset_index(drop=True)
    table = games.merge(run_elo(games, params)[0], on="game_id", validate="one_to_one")
    ready = (
        table["game_type"].eq("playoff")
        & ~table["completed"].astype(bool)
        & (table["kickoff"] > now)
        & table["fbs_matchup"]
    )
    table = table[ready].copy()
    table["home_win_probability"] = win_probability(table["elo_diff"]).round(4)
    table["model"] = "elo_baseline"
    table["forecast_at"] = now.isoformat(timespec="seconds")
    columns = [
        "forecast_at", "model", "game_id", "season", "playoff_round", "kickoff", "neutral_site",
        "home_team", "away_team", "home_elo", "away_elo", "home_win_probability",
    ]  # fmt: skip
    return table[columns].round({"home_elo": 1, "away_elo": 1})


def save(table: pd.DataFrame, folder: Path) -> Path:
    """Write a new file. Past forecasts are never overwritten."""
    first = table.iloc[0]
    stamp = pd.Timestamp(first["forecast_at"]).strftime("%Y-%m-%dT%H%MZ")
    path = folder / str(first["season"]) / f"{stamp}_{first['model']}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as file:
        table.to_csv(file, index=False)
    return path


def main() -> None:
    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    table = forecast(games, EloParams(**load_model_config()["elo"]), datetime.now(UTC))
    if table.empty:
        raise SystemExit("No upcoming playoff games with both teams set.")
    print(table.drop(columns=["forecast_at", "model", "game_id"]).to_string(index=False))
    print("Saved", save(table, ROOT / "predictions").relative_to(ROOT))


if __name__ == "__main__":
    main()
