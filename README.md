# College Football Playoff Simulator

Title odds for the College Football Playoff, from a rating model tested on thousands of
games and 10,000 simulated brackets.

**[See the live site](https://brandonhe1.github.io/cfb-playoff-simulator/)**

![The simulator page: the 2026 bracket with win probabilities, where visitors can pick winners](docs/simulator.jpg)

## Summary

- **Data:** 9,900 games between top-division (FBS) teams since 2014, with scores,
  efficiency stats, roster talent and Vegas lines.
- **Models:** an Elo rating system, ridge regression and gradient boosting, each tested by
  predicting seasons it had not seen.
- **Simulation:** a Monte Carlo bracket that allows for the ratings themselves being wrong.
- **Live forecasts:** saved with a date before games are played, never edited, and scored
  on the site.

## Results

Log loss for each forecast. Lower is better, and a coin flip scores 0.693.

| Forecast | 2021-2024 | 2021-2024, Nov on | 2025 (final test) | 2025, Nov on |
|---|---|---|---|---|
| Games | 3,136 | 1,234 | 808 | 336 |
| Elo (used for title odds) | 0.570 | **0.572** | **0.547** | **0.549** |
| Ridge regression | 0.557 | 0.574 | 0.550 | 0.569 |
| Gradient boosting | **0.555** | **0.572** | - | - |
| Vegas (benchmark) | 0.530 | 0.552 | 0.519 | 0.529 |

- **The machine learning models beat Elo on 2021-2024, but only before November.** Later in
  the season, the part closest to the playoff, there was no measurable gain.
- **Ridge did not beat Elo on the 2025 final test.** The gap was +0.002 (95% interval
  -0.015 to +0.022), too close to call. Its margins were slightly better: off by 12.7
  points on average, against 13.1.
- **So the title odds use Elo**, the simpler model.
- **Ridge was chosen over boosting** because boosting's edge on 2021-2024 was 0.002, with a
  95% interval that includes zero.
- **Vegas is still clearly better** than every model here.

2025 was scored once, after the model was chosen, and nothing was changed afterwards. Full
results are in `results/`.

## How it works

```
game data -> pregame features -> win probabilities -> 10,000 brackets -> website
```

**Features** are home minus away differences in Elo, opponent-adjusted efficiency, roster
talent and rest, plus home field. Efficiency is a ridge regression refitted for every game
day, using earlier days only.

**Margin models** predict the point margin, then turn it into a win probability using the
model's typical miss, measured on seasons left out of training. Swapping the two teams
exactly flips a prediction.

**Simulation** plays the bracket 10,000 times, keeping real results for finished games.
Each run draws how much better or worse every team is than its rating and keeps it for the
whole bracket, so a team that pulls off an upset is more likely to win again. The size of
that error was measured on 2016-2020 games: about 10% of a game's variance per team (95%
interval 7% to 14%), or 5.5 points.

**Guarding against leaks and overfitting:**

- A test changes later results and confirms that earlier features stay the same.
- Settings were chosen on seasons before 2021. Models were compared on 2021-2024.
- Vegas lines are a benchmark, never an input.

**Limits:** it knows nothing about injuries, opt-outs, coaching changes, matchup styles or
crowds at neutral-site bowls. One champion a year says little about title odds, so the
evidence comes from single games.

## Run it

You need Python 3.11 or later and a free
[CollegeFootballData key](https://collegefootballdata.com/key).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env     # then add your key
```

| Command | What it does |
|---|---|
| `python -m cfb_sim.data.pipeline` | Download, clean and check the data (about 100 API calls the first time) |
| `python -m cfb_sim.features.build` | Build pregame features |
| `python -m cfb_sim.evaluation.baseline` | Score Elo; `--tune` searches its settings |
| `python -m cfb_sim.evaluation.backtest` | Backtest the margin models; `--tune` searches their settings |
| `python -m cfb_sim.simulation.run --as-of 2026-12-18` | Replay the title odds from a past date |
| `python -m cfb_sim.update` | Save new forecasts and refresh the site data, if anything changed |
| `python -m http.server 8000 --directory web` | View the site at http://localhost:8000 |

Tests:

```bash
pytest
node --test web/tests/*.test.js     # needs Node.js; also runs on GitHub
```

The website is plain HTML, CSS and JavaScript with no build step. It repeats the simulator
in the browser, and its tests compare the answers with Python's.

## Automatic updates

In December and January, `.github/workflows/update.yml` checks for finished playoff games
twice a day. When a game has finished or a new matchup is set, it saves dated forecasts,
runs the tests, commits and publishes the site. It refuses to change a saved forecast. The
workflow needs the API key as a repository secret named `CFBD_API_KEY`, and can also be
started by hand from the Actions tab.

**For a new season**, after the playoff field is announced:

1. Copy `config/seasons/2026.yaml` to the new year and check the format, byes and bracket.
2. Set `last_season` in `config/model.yaml`.
3. In the Actions tab, turn "update forecasts" back on if GitHub has paused it, which it
   does after 60 days without activity. Then run it once.

## Project layout

```
config/        model settings and each season's bracket format
src/cfb_sim/
  data/        download, clean and check
  features/    pregame features
  models/      Elo and margin models
  evaluation/  metrics, tuning and backtests
  simulation/  bracket simulator and rating uncertainty
  export.py    website data
  update.py    automatic updates
predictions/   dated forecasts, never edited
results/       backtest and final test scores
web/           website
tests/         Python tests
```

## Data notes

- No talent ratings for 2014, or for Navy and Air Force in 2025.
- Efficiency stats leave out garbage time, and are missing for up to about 2% of games a
  season before 2018.
- 2020 has about 30% fewer games. Leaving it out barely changes the results.
- `week` restarts at 1 in the postseason, so everything is ordered by kickoff time.

Data from [CollegeFootballData.com](https://collegefootballdata.com). Not affiliated with
the College Football Playoff.
