# College Football Playoff Simulator

Given the selected playoff field, estimate each team's chance of reaching every
round and winning the title.

**Status:** data pipeline built. Features, models, simulator and website are next.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # then add your free CollegeFootballData key
python -m cfb_sim.data.pipeline
```

Finished seasons are cached in `data/raw/`; the current season is downloaded again
on each run. Use `--seasons 2024 2025` to limit the run, or `--refresh` to download
everything again.

## Data

Written to `data/processed/`:

| File | One row per | Contents |
|---|---|---|
| `games.parquet` | game | teams, kickoff, site, score, game type, Vegas line |
| `team_games.parquet` | team per game | offensive and defensive efficiency, garbage time excluded |
| `talent.parquet` | team per season | roster talent rating |
| `playoff_teams.parquet` | playoff team per season | seed, bye, bid type |

- `home_margin` is home points minus away points. `vegas_home_margin` uses the same sign.
- `game_type` is `regular`, `playoff` or `other_postseason`.
- **Efficiency stats and scores describe the game itself.** Features may only use rows
  with an earlier `kickoff`. Never order by `week`: it restarts at 1 in the postseason.
- Postgame fields such as the API's postgame win probability are dropped.

Known gaps:

- No talent ratings for 2014, or for Navy and Air Force in 2025.
- Efficiency stats are missing for up to about 2% of games a season before 2018.
- With garbage time removed, blowouts can leave few plays, so weight efficiency by plays.
- 2020 has about 30% fewer games and a smaller home advantage.

A full first download takes a few minutes and about 100 of the free tier's 1,000
monthly API calls.

Data: [CollegeFootballData.com](https://collegefootballdata.com).

## Tests

```bash
pytest
```
