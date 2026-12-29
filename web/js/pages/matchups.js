import { factorChart } from "../charts.js";
import { h, percent, segments, select } from "../dom.js";
import { matchup } from "../model.js";

export function render(main, data) {
  const names = Object.keys(data.teams);
  const next = data.bracket.find((g) => g.winner === null && g.slots.every((s) => typeof s === "number" || data.bracket.find((o) => o.name === s).winner !== null));
  const team = (slot) => data.field[typeof slot === "number" ? slot : data.bracket.find((g) => g.name === slot).winner];
  const state = next ? { a: team(next.slots[0]), b: team(next.slots[1]), site: "neutral" } : { a: data.field[0], b: data.field[1], site: "neutral" };

  // direction 1: bigger is better. -1: smaller is better.
  const rank = (name, key, direction) => 1 + names.filter((n) => direction * (data.teams[n][key] - data.teams[name][key]) > 0).length;
  const stats = [["Elo rating", "elo", 1], ["Roster talent", "talent", 1], ["Offense success rate", "off_success_rate", 1], ["Defense success rate", "def_success_rate", -1]];

  function draw() {
    const { a, b, site } = state;
    const result = matchup(data.models, data.teams[a], data.teams[b], site);
    const favored = (margin) => (Math.abs(margin) < 0.5 ? "Even" : `${margin > 0 ? a : b} by ${Math.abs(margin).toFixed(1)}`);
    const change = (key) => (value) => {
      const other = key === "a" ? "b" : "a";
      if (state[other] === value) state[other] = state[key];
      state[key] = value;
      draw();
    };
    const tile = (label, r) => h("div", { class: "tile" }, label,
      h("strong", {}, `${r.probability >= 0.5 ? a : b} ${percent(Math.max(r.probability, 1 - r.probability))}`),
      h("span", { class: "note" }, favored(r.margin)));

    main.replaceChildren(
      h("h1", {}, "Any two teams, head to head"),
      h("p", { class: "lede" }, "Pick a matchup to see who is favored and why."),
      h("div", { class: "controls" },
        select("Team", names.map((n) => [n, n]), a, change("a")),
        select("Opponent", names.map((n) => [n, n]), b, change("b")),
        segments("Where", [["neutral", "Neutral site"], ["a", `At ${a}`], ["b", `At ${b}`]], site, (value) => { state.site = value; draw(); })),
      h("section", {}, h("h2", {}, "Prediction"),
        h("div", { class: "two" }, tile("Elo, used for the title odds", result.elo), tile("Ridge regression, the machine learning model", result.ridge)),
        h("p", { class: "note", style: "margin-top:12px" }, "The two can disagree. Elo only knows results. Ridge also sees talent and efficiency, but was no better than Elo late in the season.")),
      h("section", {}, h("h2", {}, "What drives the ridge prediction"),
        h("p", { class: "note" }, "Points each factor adds toward one team. They add up to ridge's predicted margin. Rest is assumed equal."),
        h("div", { class: "scroll" }, factorChart(result.factors, a, b))),
      h("section", {}, h("h2", {}, "Season so far"),
        h("div", { class: "scroll" }, h("table", {},
          h("caption", {}, `National rank among ${names.length} top-division teams. Success rates are adjusted for opponents.`),
          h("thead", {}, h("tr", {}, h("th", { scope: "col" }, ""), h("th", { scope: "col" }, a), h("th", { scope: "col" }, b))),
          h("tbody", {},
            h("tr", {}, h("th", { scope: "row" }, "Record"), [a, b].map((t) => h("td", {}, data.teams[t].record.join("–")))),
            stats.map(([label, key, direction]) => h("tr", {}, h("th", { scope: "row" }, label), [a, b].map((t) => h("td", {}, `#${rank(t, key, direction)}`)))))))),
    );
  }
  draw();
}
