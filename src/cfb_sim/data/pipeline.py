"""Download, clean, check and save all data: python -m cfb_sim.data.pipeline"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from cfb_sim.config import PROCESSED_DIR, load_model_config
from cfb_sim.data import clean
from cfb_sim.data.client import CFBDClient, CFBDError
from cfb_sim.data.validate import DataError, validate

SEASON_TYPES = ("regular", "postseason")


def season_end(season: int) -> datetime:
    """A season's championship is played in January of the following year."""
    return datetime(season + 1, 2, 1, tzinfo=UTC)


def is_finished(season: int, today: date) -> bool:
    return today >= season_end(season).date()


def season_requests(season: int) -> dict[str, tuple[str, dict]]:
    requests = {
        "talent": ("/talent", {"year": season}),
        "playoff": ("/playoffs/cfp", {"year": season}),
    }
    for kind in SEASON_TYPES:
        base = {"year": season, "seasonType": kind}
        requests[f"games_{kind}"] = ("/games", {**base, "classification": "fbs"})
        requests[f"lines_{kind}"] = ("/lines", base)
        requests[f"advanced_{kind}"] = (
            "/stats/game/advanced",
            {**base, "excludeGarbageTime": "true"},
        )
    return requests


def build_season(client: CFBDClient, season: int, refresh: bool) -> dict[str, pd.DataFrame]:
    raw = {
        name: client.fetch(name, season, path, params, refresh, season_end(season))
        for name, (path, params) in season_requests(season).items()
    }

    def both(prefix: str) -> list[dict]:
        return [row for kind in SEASON_TYPES for row in raw[f"{prefix}_{kind}"]]

    games = clean.clean_games(both("games"))
    lines = clean.clean_lines(both("lines"))
    return {
        "games": games.merge(lines, on="game_id", how="left", validate="one_to_one"),
        "team_games": clean.clean_team_games(both("advanced"), games),
        "talent": clean.clean_talent(raw["talent"]),
        "playoff_teams": clean.clean_playoff_teams(raw["playoff"]),
    }


def run(
    client: CFBDClient,
    seasons: list[int],
    refresh: bool = False,
    out_dir: Path = PROCESSED_DIR,
    today: date | None = None,
) -> dict[str, pd.DataFrame]:
    today = today or date.today()
    finished = {season for season in seasons if is_finished(season, today)}
    # The API rejects bursts of requests, so download only two seasons at a time.
    with ThreadPoolExecutor(max_workers=2) as pool:
        parts = list(
            pool.map(lambda s: build_season(client, s, refresh or s not in finished), seasons)
        )
    tables = {
        name: pd.concat([part[name] for part in parts], ignore_index=True) for name in parts[0]
    }
    validate(tables["games"], tables["team_games"], tables["playoff_teams"], finished)

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(out_dir / f"{name}.parquet", index=False)
    return tables


def summarize(games: pd.DataFrame) -> pd.DataFrame:
    done = games[games["completed"].astype(bool) & games["fbs_matchup"]]
    return done.groupby("season").agg(
        fbs_games=("game_id", "size"),
        playoff_games=("game_type", lambda t: int((t == "playoff").sum())),
        with_vegas_line=("vegas_home_margin", lambda v: f"{v.notna().mean():.0%}"),
    )


def main() -> None:
    config = load_model_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seasons", type=int, nargs="+", help="default: all in config/model.yaml")
    parser.add_argument("--refresh", action="store_true", help="download finished seasons again")
    args = parser.parse_args()
    seasons = args.seasons or list(range(config["first_season"], config["last_season"] + 1))
    try:
        tables = run(CFBDClient(), sorted(set(seasons)), args.refresh)
    except (CFBDError, DataError) as error:
        raise SystemExit(f"error: {error}") from None
    print(summarize(tables["games"]).to_string())
    print(f"\nSaved {', '.join(tables)} to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
