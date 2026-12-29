import { historyChart } from "../charts.js";
import { day, dayTime, h, percent, select } from "../dom.js";
import { winProbability } from "../model.js";
import { bracketView, oddsTable } from "../parts.js";

export function render(main, data) {
  const latest = data.history.at(-1);
  const first = data.history[0];
  const rows = data.field.map((team, i) => ({ seed: i + 1, team, odds: latest.odds[team], before: first.odds[team].win_title }));
  const favorite = rows.reduce((best, r) => (r.odds.win_title > best.odds.win_title ? r : best));
  const decided = Object.fromEntries(data.bracket.filter((g) => g.winner !== null).map((g) => [g.name, g.winner]));
  const over = favorite.odds.win_title === 1;
  const points = data.history.map((p) => ({ ...p, label: p.replay ? "Pre-playoff (replay)" : day(p.at) }));

  const chartBox = h("div");
  const draw = (team) => chartBox.replaceChildren(h("div", { class: "scroll" }, historyChart(points, team)));
  draw(favorite.team);

  main.replaceChildren(
    h("h1", {}, `Who wins the ${data.season} College Football Playoff?`),
    h("p", { class: "lede" }, `Each team's chances, from ${data.runs.toLocaleString("en-US")} simulated brackets. Forecast saved ${dayTime(latest.at)}.`),
    h("div", { class: "hero" }, h("strong", {}, over ? favorite.team : percent(favorite.odds.win_title)),
      h("span", {}, over ? "won the title" : `${favorite.team}, the current favorite`)),
    ...(over ? [] : [h("p", { class: "note" }, `That still leaves a ${100 - Math.round(favorite.odds.win_title * 100)}% chance that someone else wins.`)]),
    h("section", {}, h("h2", {}, "Chance of reaching each round"),
      h("p", { class: "note" }, "Differences of a point or two are too small to mean anything."),
      oddsTable(rows, { beforeLabel: "Title, pre-playoff" })),
    h("section", {}, h("h2", {}, "Bracket"),
      h("p", { class: "note" }, "Percentages are chances of winning that game. Finished games show the score."),
      bracketView({
        bracket: data.bracket, teams: data.field, decided, locked: new Set(Object.keys(decided)),
        chance: (game, a, b) => winProbability(data.teams[data.field[a]].elo - data.teams[data.field[b]].elo + (game.home ? data.models.home_advantage : 0)),
      })),
    h("section", {}, h("h2", {}, "Title odds over time"),
      h("p", { class: "note" }, "The first point is a replay, calculated later using only results from before the playoff. Every other point was saved at the time and never edited."),
      select("Highlight a team", data.field.map((t) => [t, t]), favorite.team, draw),
      chartBox,
      h("details", {}, h("summary", {}, "Show as a table"),
        h("div", { class: "scroll" }, h("table", {},
          h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Team"), points.map((p) => h("th", { scope: "col" }, p.label)))),
          h("tbody", {}, data.field.map((t) => h("tr", {}, h("th", { scope: "row" }, t), points.map((p) => h("td", {}, percent(p.odds[t].win_title)))))))))),
  );
}
