"""Write everything the website shows to web/data/site.json: python -m cfb_sim.export

Title odds come from saved forecasts, never recalculated here, so the site always matches
the public record in predictions/.
"""

import json
from pathlib import Path

import pandas as pd

from cfb_sim.config import PROCESSED_DIR, ROOT, load_model_config, load_season_config
from cfb_sim.evaluation.backtest import played, walk_forward
from cfb_sim.evaluation.metrics import calibration, score
from cfb_sim.features.build import FEATURES, standardized_talent
from cfb_sim.features.efficiency import METRICS, fit_ratings, offense_rows
from cfb_sim.models.elo import FCS, EloParams, run_elo
from cfb_sim.models.margin import MarginModel
from cfb_sim.simulation.bracket import load_bracket
from cfb_sim.simulation.run import as_known_at, decided_games, playoff_odds

OUTPUT = ROOT / "web" / "data" / "site.json"
ODDS = ["reach_quarterfinal", "reach_semifinal", "reach_final", "win_title"]


def read_forecasts(folder: Path, model: str) -> list[pd.DataFrame]:
    """Saved forecasts of one kind, oldest first."""
    return [pd.read_csv(path) for path in sorted(folder.glob(f"*_{model}.csv"))]


def first_playoff_kickoff(games: pd.DataFrame, season: int) -> pd.Timestamp:
    return games.loc[games["season"].eq(season) & games["game_type"].eq("playoff"), "kickoff"].min()


def odds_history(saved: list[pd.DataFrame], replay: pd.DataFrame, start: pd.Timestamp) -> list:
    """Title odds over time. The pre-playoff replay is marked, since it was made afterwards."""
    points = [{"at": start.isoformat(), "replay": True, "table": replay}]
    points += [{"at": t["forecast_at"].iloc[0], "replay": False, "table": t} for t in saved]
    return [
        {
            "at": point["at"],
            "replay": point["replay"],
            "odds": {
                row["team"]: {name: round(row[name], 4) for name in ODDS}
                for row in point["table"].to_dict("records")
            },
        }
        for point in points
    ]


def track_record(forecasts: list[pd.DataFrame], games: pd.DataFrame) -> dict:
    """The last forecast made before each game's kickoff, scored once the game is over."""
    if not forecasts:
        return {"games": [], "summary": None}
    table = pd.concat(forecasts, ignore_index=True)
    table["forecast_at"] = pd.to_datetime(table["forecast_at"], utc=True)
    actual = games[["game_id", "kickoff", "home_margin", "home_points", "away_points"]]
    table = table.drop(columns="kickoff").merge(actual, on="game_id", validate="many_to_one")
    table = table[table["forecast_at"] < table["kickoff"]].sort_values("forecast_at")
    table = table.groupby("game_id").tail(1).sort_values("kickoff")
    done = table[table["home_margin"].notna()]
    summary = None
    if len(done):
        summary = score(done["home_margin"] > 0, done["home_win_probability"])
    rows = [
        {
            "round": g.playoff_round,
            "kickoff": g.kickoff.isoformat(),
            "forecast_at": g.forecast_at.isoformat(),
            "home": g.home_team,
            "away": g.away_team,
            "home_probability": g.home_win_probability,
            "score": None if pd.isna(g.home_margin) else [int(g.home_points), int(g.away_points)],
        }
        for g in table.itertuples()
    ]
    return {"games": rows, "summary": summary}


def bracket_rows(season_config: dict, games: pd.DataFrame, teams: list[str]) -> list[dict]:
    """The bracket, with real results and kickoff times where they are known."""
    bracket = load_bracket(season_config)
    playoff = games[games["season"].eq(season_config["season"]) & games["game_type"].eq("playoff")]
    results = decided_games(bracket, playoff, teams)
    by_teams = {frozenset((g.home_team, g.away_team)): g for g in playoff.itertuples()}
    rows = []
    for game in bracket:
        playing = [s if isinstance(s, int) else results.get(s) for s in game.slots]
        actual = None
        if None not in playing:
            actual = by_teams.get(frozenset(teams[t] for t in playing))
        points = None
        if game.name in results:
            points = [int(actual.home_points), int(actual.away_points)]
            if actual.home_team != teams[playing[0]]:
                points.reverse()
        rows.append(
            {
                "name": game.name,
                "round": game.round,
                "slots": list(game.slots),
                "home": game.home,
                "winner": results.get(game.name),
                "score": points,
                "kickoff": actual.kickoff.isoformat() if actual else None,
            }
        )
    return rows


def team_rows(
    games: pd.DataFrame, team_games: pd.DataFrame, talent: pd.DataFrame, season: int, config: dict
) -> dict[str, dict]:
    """Current numbers for every FBS team."""
    params = EloParams(**config["elo"])
    _, now = run_elo(games, params)
    _, before = run_elo(as_known_at(games, first_playoff_kickoff(games, season)), params)
    current = games[games["season"].eq(season)]
    rows = offense_rows(team_games[team_games["season"].eq(season)], current)
    names = pd.Index(pd.unique(pd.concat([rows["offense"], rows["defense"]])), name="team")
    efficiency = fit_ratings(rows, names, config["efficiency_penalty"])
    roster = standardized_talent(talent, games)
    roster = roster[roster["season"].eq(season)].set_index("team")["talent"]
    done = current[current["home_margin"].notna()]
    winners = done["home_team"].where(done["home_margin"] > 0, done["away_team"])
    losers = done["away_team"].where(done["home_margin"] > 0, done["home_team"])
    result = {}
    for team in sorted(set(roster.index) - {FCS}):
        result[team] = {
            "elo": round(now[team], 1),
            "elo_before": round(before[team], 1),
            "record": [int((winners == team).sum()), int((losers == team).sum())],
            "talent": round(float(roster[team]), 4),
            **{column: round(float(efficiency.loc[team, column]), 5) for column in efficiency},
        }
    return result


def model_numbers(features: pd.DataFrame, season: int, config: dict) -> dict:
    """What the browser needs to reproduce both models for any matchup."""
    past = played(features[features["season"] < season], config)
    model = MarginModel("ridge", config["models"]["ridge"]).fit(past)
    scaler, ridge = model.estimator[0], model.estimator[-1]
    points_per_elo = (past["elo_diff"] @ past["home_margin"]) / (past["elo_diff"] ** 2).sum()
    return {
        "home_advantage": config["elo"]["home_advantage"],
        "points_per_elo": float(points_per_elo),
        "ridge": {
            "weights": dict(zip(FEATURES, (ridge.coef_ / scaler.scale_).tolist(), strict=True)),
            "error_sd": model.error_sd,
            "trained_on": [int(past["season"].min()), int(past["season"].max())],
        },
        "metrics": METRICS,
    }


def performance(features: pd.DataFrame, config: dict) -> dict:
    holdout, first = config["holdout_season"], config["first_test_season"]
    table = played(features[features["season"] < holdout], config)
    predictions = walk_forward(table, list(range(first, holdout)), ["ridge"], config)
    won = predictions["home_margin"] > 0
    return {
        "seasons": [first, holdout - 1],
        "holdout": holdout,
        "backtest": pd.read_csv(ROOT / "results" / "backtest.csv").to_dict("records"),
        "final_test": pd.read_csv(ROOT / "results" / f"holdout_{holdout}.csv").to_dict("records"),
        "calibration": {
            name: calibration(won, predictions[f"{name}_probability"]).round(4).to_dict("records")
            for name in ("Elo", "ridge")
        },
    }


def build(season: int, config: dict, folder: Path) -> dict:
    names = ("games", "team_games", "talent", "playoff_teams", "features")
    games, team_games, talent, playoff_teams, features = (
        pd.read_parquet(PROCESSED_DIR / f"{name}.parquet") for name in names
    )
    games = games.sort_values(["kickoff", "game_id"]).reset_index(drop=True)
    games["home_margin"] = games["home_margin"].astype(float)
    season_config = load_season_config(season)

    saved = read_forecasts(folder / str(season), "elo_simulation")
    if not saved:
        raise SystemExit("No saved title odds. Run: python -m cfb_sim.simulation.run")
    latest = saved[-1]
    made = pd.Timestamp(latest["forecast_at"].iloc[0])
    finished = games[games["game_type"].eq("playoff") & games["season"].eq(season)]
    finished = finished[finished["home_margin"].notna()]
    if (finished["kickoff"] > made).any():
        raise SystemExit("A playoff game has finished since the last saved title odds. Run: "
                         "python -m cfb_sim.simulation.run")  # fmt: skip

    start = first_playoff_kickoff(games, season)
    replay = playoff_odds(as_known_at(games, start), playoff_teams, season, config, season_config)
    field = latest.sort_values("seed")["team"].tolist()
    return {
        "season": season,
        "updated_at": made.isoformat(),
        "runs": config["simulation"]["runs"],
        "strength_share": config["simulation"]["strength_share"],
        "field": field,
        "bracket": bracket_rows(season_config, games, field),
        "history": odds_history(saved, replay, start),
        "teams": team_rows(games, team_games, talent, season, config),
        "models": model_numbers(features, season, config),
        "performance": performance(features, config),
        "track_record": track_record(read_forecasts(folder / str(season), "elo_baseline"), games),
        "training_games": int((games["fbs_matchup"] & games["home_margin"].notna()).sum()),
    }


def main() -> None:
    config = load_model_config()
    data = build(config["last_season"], config, ROOT / "predictions")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
    print(f"Saved {OUTPUT.relative_to(ROOT)} ({OUTPUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
