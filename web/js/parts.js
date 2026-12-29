// Pieces used by more than one page.
import { ROUNDS, knownSlots } from "./model.js";
import { day, h, percent } from "./dom.js";

export const ROUND_NAMES = {
  first_round: "First round",
  quarterfinal: "Quarterfinals",
  semifinal: "Semifinals",
  championship: "Championship",
};

// rows: [{ seed, team, odds, before? }]. `before` adds a column for comparison.
export function oddsTable(rows, { caption, beforeLabel } = {}) {
  const sorted = [...rows].sort((a, b) => b.odds.win_title - a.odds.win_title || a.seed - b.seed);
  const widest = Math.max(...sorted.map((r) => r.odds.win_title), 0.01);
  return h("div", { class: "scroll" }, h("table", {},
    caption && h("caption", {}, caption),
    h("thead", {}, h("tr", {},
      h("th", { scope: "col" }, "Team"),
      h("th", { scope: "col", class: "hide-small" }, "Quarterfinal"),
      h("th", { scope: "col" }, "Semifinal"),
      h("th", { scope: "col" }, "Final"),
      beforeLabel && h("th", { scope: "col", class: "hide-small" }, beforeLabel),
      h("th", { scope: "col", class: "left" }, "Win title"))),
    h("tbody", {}, sorted.map((r) =>
      h("tr", { class: r.odds.win_title === 0 ? "out" : undefined },
        h("th", { scope: "row" }, h("span", { class: "seed" }, String(r.seed)), r.team),
        h("td", { class: "hide-small" }, percent(r.odds.reach_quarterfinal)),
        h("td", {}, percent(r.odds.reach_semifinal)),
        h("td", {}, percent(r.odds.reach_final)),
        beforeLabel && h("td", { class: "hide-small" }, percent(r.before)),
        h("td", { class: "barcell left" }, h("div", { class: "bar" },
          r.odds.win_title > 0 && h("i", { style: `width:${(r.odds.win_title / widest) * 75}%` }),
          h("span", {}, percent(r.odds.win_title))))))))); 
}

// decided: every known winner. onPick makes undecided games clickable.
// chance(game, a, b): the first team's win probability.
export function bracketView({ bracket, teams, decided, locked, chance, onPick }) {
  const known = knownSlots(bracket, decided);
  const byName = Object.fromEntries(bracket.map((g) => [g.name, g]));
  const waiting = (slot) => {
    const names = known[slot].filter((t) => t !== null).map((t) => teams[t]);
    return names.length === 2 ? `${names[0]} or ${names[1]}` : `${ROUND_NAMES[byName[slot].round].replace(/s$/, "")} winner`;
  };
  const card = (game) => {
    const pair = known[game.name];
    const p = pair.includes(null) ? null : chance(game, ...pair);
    const winner = decided[game.name];
    const isLocked = locked.has(game.name);
    const when = isLocked ? "Final" : game.kickoff ? day(game.kickoff) : null;
    return h("div", { class: "game" }, when && h("small", {}, when),
      pair.map((team, i) => {
        if (team === null) return h("div", { class: "side open" }, h("b", {}, waiting(game.slots[i])));
        const state = winner === undefined ? "" : winner === team ? " won" : " lost";
        const value = isLocked && game.score ? String(game.score[i]) : p === null ? "" : percent(i ? 1 - p : p);
        const content = [h("span", { class: "seed" }, String(team + 1)), h("b", {}, teams[team]), h("span", {}, value)];
        return onPick && !isLocked && p !== null
          ? h("button", { type: "button", class: `side${state}`, "data-pick": `${game.name}-${team}`, "aria-pressed": String(winner === team), onclick: () => onPick(game.name, team) }, content)
          : h("div", { class: `side${state}` }, content);
      }));
  };
  // Order games so each sits beside the game it feeds.
  const order = (name) => byName[name].slots.flatMap((s) => (typeof s === "string" ? [...order(s), s] : []));
  const final = bracket.find((g) => g.round === "championship").name;
  const inOrder = [...order(final), final];
  return h("div", { class: "scroll", tabindex: 0, role: "group", "aria-label": "Bracket" }, h("div", { class: "bracket" },
    ROUNDS.map((round) => h("div", { class: "round" }, h("h3", {}, ROUND_NAMES[round]),
      h("div", { class: "games" }, inOrder.filter((name) => byName[name].round === round).map((name) => card(byName[name])))))));
}
