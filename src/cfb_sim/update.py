"""Update the forecasts and website if anything has changed: python -m cfb_sim.update

One API call checks the playoff games. The full update only runs when a game has finished
since the last saved odds, or a coming game has no saved forecast yet.
"""

from datetime import UTC, datetime

import pandas as pd

from cfb_sim import export
from cfb_sim.config import PROCESSED_DIR, ROOT, load_model_config, load_season_config
from cfb_sim.data import pipeline
from cfb_sim.data.clean import clean_games
from cfb_sim.data.client import CFBDClient, CFBDError
from cfb_sim.data.validate import DataError
from cfb_sim.features import build
from cfb_sim.forecast import forecast, save
from cfb_sim.models.elo import EloParams
from cfb_sim.simulation.run import as_known_at, missing_results, playoff_odds

PREDICTIONS = ROOT / "predictions"


def in_progress(games: pd.DataFrame, now: datetime) -> bool:
    playoff = games[games["game_type"].eq("playoff")]
    return bool(((playoff["kickoff"] <= now) & ~playoff["completed"].astype(bool)).any())


def coming_without_forecast(
    games: pd.DataFrame, now: datetime, saved: list[pd.DataFrame]
) -> list[str]:
    """Playoff games with both teams set that nobody has forecast."""
    done = {game_id for table in saved for game_id in table["game_id"]}
    coming = games[
        games["game_type"].eq("playoff")
        & games["fbs_matchup"]
        & ~games["completed"].astype(bool)
        & (games["kickoff"] > now)
        & ~games["game_id"].isin(done)
    ]
    return [f"{g.home_team} vs. {g.away_team}" for g in coming.itertuples()]


def main() -> None:
    config = load_model_config()
    season = config["last_season"]
    folder = PREDICTIONS / str(season)
    now = datetime.now(UTC)
    client = CFBDClient()
    try:
        path, params = pipeline.season_requests(season)["games_postseason"]
        raw = client.fetch("games_postseason", season, path, params, refresh=True)
        games = clean_games(raw)
        if not games["game_type"].eq("playoff").any():
            print(f"The {season} playoff field is not set yet.")
            return
        if in_progress(games, now):
            print("A playoff game is being played. Trying again next time.")
            return

        odds = export.read_forecasts(folder, "elo_simulation")
        finished = missing_results(odds[-1], games) if odds else ["no saved odds yet"]
        coming = coming_without_forecast(games, now, export.read_forecasts(folder, "elo_baseline"))
        if not finished and not coming:
            print("Everything is up to date.")
            return
        print("New results:", finished, "\nNew matchups:", coming)

        first = config["first_season"]
        tables = pipeline.run(client, list(range(first, season + 1)))
    except (CFBDError, DataError) as error:
        raise SystemExit(f"error: {error}") from None

    build.main()
    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    now = datetime.now(UTC)
    if in_progress(games[games["season"].eq(season)], now):
        raise SystemExit("error: a playoff game started during the update, so nothing was saved")
    upcoming = forecast(games, EloParams(**config["elo"]), now)
    if not upcoming.empty:
        print("Saved", save(upcoming, PREDICTIONS).relative_to(ROOT))
    if finished:
        table = playoff_odds(
            as_known_at(games, pd.Timestamp(now)),
            tables["playoff_teams"],
            season,
            config,
            load_season_config(season),
        )
        table.insert(0, "forecast_at", now.isoformat(timespec="seconds"))
        table.insert(1, "model", "elo_simulation")
        print("Saved", save(table, PREDICTIONS).relative_to(ROOT))
    export.main()


if __name__ == "__main__":
    main()
