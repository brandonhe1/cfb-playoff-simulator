import { h } from "../dom.js";

const list = (...items) => h("ul", {}, items.map((i) => h("li", {}, i)));

export function render(main, data) {
  const games = data.training_games.toLocaleString("en-US");
  main.replaceChildren(h("div", { class: "prose" },
    h("h1", {}, "How it works"),
    h("p", { class: "lede" }, "A rating model gives the chance of winning any game. A simulator turns those chances into title odds."),
    h("section", {}, h("h2", {}, "1. The data"),
      h("p", {}, `${games} games between top-division teams since 2014, with scores, efficiency stats, roster talent and Vegas lines. Every prediction uses only what was known before kickoff. An automated test changes later results and checks that earlier predictions stay the same.`)),
    h("section", {}, h("h2", {}, "2. Win probabilities"),
      h("p", {}, "Three models were built and compared:"),
      list("Elo: one number per team that rises with wins and falls with losses, more for bigger or more surprising results.",
        "Ridge regression: predicts the margin from Elo, talent, rest, home field and opponent-adjusted efficiency.",
        "Gradient boosting: the same inputs, but able to learn more complex patterns."),
      h("p", {}, "The title odds use Elo. The machine learning models were better early in the season, but not from November on, and ridge did not beat Elo in the final test. Vegas lines are only used for comparison, never as an input.")),
    h("section", {}, h("h2", {}, "3. Simulating the bracket"),
      h("p", {}, `The bracket is played ${data.runs.toLocaleString("en-US")} times. If a team has a 60% chance in a game, it wins about 60% of the time. Finished games keep their real results. A team's title odds are the share of brackets it wins.`),
      h("p", {}, "Ratings can also be wrong. In each run, every team is made a little better or worse than its rating for the whole bracket. So a team that pulls off one upset is more likely to pull off another. The size of that error, about 5.5 points, was measured on 2016–2020 games.")),
    h("section", {}, h("h2", {}, "4. What it doesn't know"),
      list("Injuries, opt-outs, coaching changes and matchup styles.",
        "Crowd advantages at neutral-site bowls.",
        "Whether a title forecast was right. One champion a year says little, so the evidence comes from thousands of single games.")),
    h("section", {}, h("h2", {}, "5. Keeping it honest"),
      list("Settings were chosen on seasons before 2021, and models were compared on 2021–2024.",
        "2025 was scored once, after the model was chosen. The result is published even though the chosen model didn't win.",
        "Forecasts are saved with a date before games are played and never edited."))));
}
