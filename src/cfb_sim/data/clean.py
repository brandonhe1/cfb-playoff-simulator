"""Turn raw API responses into tidy tables."""

import pandas as pd

GAME_COLUMNS = {
    "id": "game_id",
    "season": "season",
    "week": "week",
    "seasonType": "season_type",
    "startDate": "kickoff",
    "completed": "completed",
    "neutralSite": "neutral_site",
    "conferenceGame": "conference_game",
    "homeId": "home_id",
    "homeTeam": "home_team",
    "homeConference": "home_conference",
    "homeClassification": "home_classification",
    "homePoints": "home_points",
    "awayId": "away_id",
    "awayTeam": "away_team",
    "awayConference": "away_conference",
    "awayClassification": "away_classification",
    "awayPoints": "away_points",
}
EFFICIENCY_COLUMNS = {
    "plays": "plays",
    "ppa": "ppa",
    "successRate": "success_rate",
    "explosiveness": "explosiveness",
}


def clean_games(raw: list[dict]) -> pd.DataFrame:
    """One row per game. Keeping only named columns drops postgame fields that would leak."""
    rows = []
    for game in raw:
        row = {new: game.get(old) for old, new in GAME_COLUMNS.items()}
        playoff = game.get("playoff") or {}
        row["playoff_round"] = playoff.get("round")
        rows.append(row)
    games = pd.DataFrame(rows, columns=[*GAME_COLUMNS.values(), "playoff_round"])

    games["kickoff"] = pd.to_datetime(games["kickoff"], utc=True, format="ISO8601")
    games[["home_points", "away_points"]] = games[["home_points", "away_points"]].astype("Int64")
    # Unfinished games can carry a live score, which must not look like a result.
    done = games["completed"].astype(bool)
    games["home_margin"] = (games["home_points"] - games["away_points"]).where(done)
    games["fbs_matchup"] = games["home_classification"].eq("fbs") & games["away_classification"].eq(
        "fbs"
    )
    games["game_type"] = "regular"
    games.loc[games["season_type"].eq("postseason"), "game_type"] = "other_postseason"
    games.loc[games["playoff_round"].notna(), "game_type"] = "playoff"
    return games.sort_values(["kickoff", "game_id"]).reset_index(drop=True)


def clean_lines(raw: list[dict]) -> pd.DataFrame:
    """Median spread across sportsbooks, flipped so positive means the home team is favored."""
    rows = [
        {"game_id": game["id"], "spread": line["spread"]}
        for game in raw
        for line in game.get("lines") or []
        if line.get("spread") is not None
    ]
    lines = pd.DataFrame(rows, columns=["game_id", "spread"]).astype(
        {"game_id": "int64", "spread": "float64"}
    )
    grouped = lines.groupby("game_id")["spread"]
    return pd.DataFrame(
        {"vegas_home_margin": -grouped.median(), "vegas_books": grouped.size()}
    ).reset_index()


def clean_team_games(raw: list[dict], games: pd.DataFrame) -> pd.DataFrame:
    """One row per team per game, with kickoff so features can be cut off by time."""
    rows = []
    for stat in raw:
        row = {"game_id": stat["gameId"], "team": stat["team"], "opponent": stat["opponent"]}
        for side, prefix in (("offense", "off"), ("defense", "def")):
            for old, new in EFFICIENCY_COLUMNS.items():
                row[f"{prefix}_{new}"] = (stat.get(side) or {}).get(old)
        rows.append(row)
    metrics = [f"{p}_{m}" for p in ("off", "def") for m in EFFICIENCY_COLUMNS.values()]
    stats = pd.DataFrame(rows, columns=["game_id", "team", "opponent", *metrics])
    stats = stats.astype({"game_id": "int64", **dict.fromkeys(metrics, "float64")})
    keys = games[["game_id", "season", "kickoff", "fbs_matchup"]]
    merged = stats.merge(keys, on="game_id", how="inner", validate="many_to_one")
    return merged.sort_values(["kickoff", "game_id", "team"]).reset_index(drop=True)


def clean_talent(raw: list[dict]) -> pd.DataFrame:
    talent = pd.DataFrame(raw, columns=["year", "team", "talent"])
    return talent.rename(columns={"year": "season"}).astype(
        {"season": "int64", "talent": "float64"}
    )


def clean_playoff_teams(raw: dict) -> pd.DataFrame:
    rows = [
        {
            "season": raw["season"],
            "team_id": entry["team"]["id"],
            "team": entry["team"]["school"],
            "seed": entry["seed"],
            "bye": entry["firstRoundBye"],
            "bid_type": entry["bidType"],
        }
        for entry in raw["participants"]
    ]
    columns = ["season", "team_id", "team", "seed", "bye", "bid_type"]
    return pd.DataFrame(rows, columns=columns).sort_values("seed").reset_index(drop=True)
