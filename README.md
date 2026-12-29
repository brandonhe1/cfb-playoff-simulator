# College Football Playoff Simulator

Given the selected playoff field, estimate each team's chance of reaching every
round and winning the title.

**Status:** data pipeline, Elo baseline, margin models, playoff simulator and website
built. Automatic updates are next.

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

## Playoff simulator

```bash
python -m cfb_sim.data.pipeline                          # get the latest results
python -m cfb_sim.simulation.run                         # save dated title odds
python -m cfb_sim.simulation.run --as-of 2026-12-18      # replay past odds, not saved
```

The bracket is played 10,000 times. Finished games keep their real results, and each
team's odds are the share of runs in which it got that far. With 10,000 runs, random noise
is at most about one percentage point either way.

- **Probabilities come from Elo**, because the margin models did not improve on it late in
  the season. The simulator takes a table of matchup probabilities, so another model can
  replace it.
- **Ratings can be wrong, and that carries over.** Each run draws how much better or worse
  each team is than its rating and keeps it for the whole bracket, so a team that pulls
  off an upset is more likely to win again. Single-game probabilities stay the same.
- **The size of that error is measured, not guessed.** With ratings frozen on November 1,
  teams' later misses in 2016-2020 were correlated: about 10% of a game's variance per
  team (95% interval 7% to 14%), or 5.5 points. Ratings know more by the playoff, so this
  may be slightly too high.
- With that uncertainty switched off, a test checks the simulator against exact
  probabilities.

It does not account for injuries, opt-outs, matchup styles or crowd advantages at
neutral-site bowls. Bracket formats are in `config/seasons/`; add one file per season.

## Website

Plain HTML, CSS and JavaScript in `web/`, with no build step or outside libraries. It
shows the saved odds, lets visitors run the simulator with their own picks, compares any
two teams, and reports how accurate the models have been.

```bash
python -m cfb_sim.export                       # write web/data/site.json
python -m http.server 8000 --directory web     # view at http://localhost:8000
```

Title odds on the site are read from `predictions/`, not recalculated. The export stops if
a playoff game has finished since the last saved odds. Pushing changes in `web/` to `main`
publishes the site through GitHub Pages.

To update after a round:

```bash
python -m cfb_sim.data.pipeline
python -m cfb_sim.features.build
python -m cfb_sim.forecast          # skip after the championship
python -m cfb_sim.simulation.run
python -m cfb_sim.export
```

## Tests

```bash
pytest
node --test web/tests/*.test.js     # needs Node.js; also runs on GitHub
```

The browser repeats the simulator and model math in JavaScript. Its tests compare the
answers with Python's, which are saved by `web/tests/make_reference.py`.
