# College Football Playoff Simulator

Given the selected playoff field, estimate each team's chance of reaching every
round and winning the title.

**Status:** data pipeline, features, Elo baseline and margin models built and
backtested. The simulator and website are next.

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

## Features and baseline

```bash
python -m cfb_sim.features.build        # one row of pregame features per game
python -m cfb_sim.evaluation.baseline   # score Elo against Vegas
python -m cfb_sim.forecast              # save a dated forecast of upcoming playoff games
```

Features are home minus away differences in Elo, opponent-adjusted efficiency, roster
talent and rest, plus home field. A test changes later results and confirms that
earlier features stay the same.

Elo settings were chosen on 2016-2020 and scored on 2021-2024 (lower is better):

| Forecast | Log loss | Brier score | Average margin miss |
|---|---|---|---|
| Home win rate | 0.681 | 0.244 | - |
| **Elo baseline** | **0.570** | **0.195** | **13.3** |
| Vegas line | 0.530 | 0.179 | 12.2 |

Forecasts in `predictions/` are
dated and never edited; those marked `elo_baseline` come from this simple model.

## Margin models

```bash
python -m cfb_sim.evaluation.backtest --tune   # choose settings on 2018-2020 (minutes)
python -m cfb_sim.evaluation.backtest          # predict 2021-2024
```

Two models predict the point margin from the features: ridge regression and gradient
boosting. The margin becomes a win probability using the model's typical miss, measured
on seasons left out of training. Swapping the two teams exactly flips a prediction.

Each season is predicted using earlier seasons only. Log loss, lower is better:

| Forecast | 2021-2024 | 2021-2024, Nov on | 2025 (final test) | 2025, Nov on |
|---|---|---|---|---|
| Games | 3,136 | 1,234 | 808 | 336 |
| Elo | 0.570 | **0.572** | **0.547** | **0.549** |
| Ridge (chosen) | 0.557 | 0.574 | 0.550 | 0.569 |
| Gradient boosting | **0.555** | **0.572** | - | - |
| Vegas (benchmark) | 0.530 | 0.552 | 0.519 | 0.529 |

What this shows:

- **Ridge was chosen for simplicity.** Boosting's edge on 2021-2024 was 0.002, with a 95%
  interval that includes zero.
- **Ridge beat Elo on 2021-2024 but not on the 2025 final test.** The 2025 gap was +0.002
  (95% interval -0.015 to +0.022), so the two are too close to separate. Ridge did miss
  margins by less: 12.7 points against 13.1.
- **The gain over Elo came before November.** Later in the season there was no measurable
  improvement, and that is the part of the season closest to the playoff.
- **Vegas is still clearly better** than every model here.
- There are too few playoff games (20 in 2021-2024, 11 in 2025) to judge models on them.

2025 was scored once, after the model was chosen, and nothing was changed afterwards.
It can't serve as an untouched test again. Full results are in `results/`.

## Tests

```bash
pytest
```
