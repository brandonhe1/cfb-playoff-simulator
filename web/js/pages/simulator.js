import { h, select, segments } from "../dom.js";
import { simulate, validPicks, winProbability } from "../model.js";
import { bracketView, oddsTable } from "../parts.js";

const RUNS = 10000;

export function render(main, data) {
  const real = Object.fromEntries(data.bracket.filter((g) => g.winner !== null).map((g) => [g.name, g.winner]));
  const state = { start: "now", field: [...data.field], picks: {}, seat: 0, seed: 1 };
  const allTeams = Object.keys(data.teams);

  const changed = () => state.field.some((t, i) => t !== data.field[i]);
  const locked = () => (state.start === "now" ? real : {});
  // Starting over uses ratings from before the playoff, so finished games don't leak in.
  const rating = (team) => data.teams[team][state.start === "now" ? "elo" : "elo_before"];

  function pick(game, team) {
    const picks = { ...locked(), ...state.picks };
    if (picks[game] === team) delete picks[game];
    else picks[game] = team;
    state.picks = Object.fromEntries(Object.entries(validPicks(data.bracket, picks)).filter(([name]) => !(name in locked())));
    draw(`${game}-${team}`);
  }

  function draw(focus) {
    const decided = { ...locked(), ...state.picks };
    const ratings = state.field.map(rating);
    const odds = simulate({
      bracket: data.bracket, ratings, homeAdvantage: data.models.home_advantage,
      strengthShare: data.strength_share, runs: RUNS, decided, seed: state.seed,
    });
    const rows = state.field.map((team, i) => ({ seed: i + 1, team, odds: odds[i] }));
    const picked = Object.keys(state.picks).length;

    main.replaceChildren(
      h("h1", {}, "Run your own playoff"),
      h("p", { class: "lede" }, "Click a team to make it win that game. The rest of the bracket is simulated 10,000 times around your picks, right here in your browser."),
      h("div", { class: "controls" },
        segments("Starting point", [["now", "From today"], ["start", "From the first round"]], state.start, (value) => {
          Object.assign(state, { start: value, picks: {} });
          if (value === "now") state.field = [...data.field];
          draw("start");
        }),
        h("button", { type: "button", class: "primary", "data-pick": "rerun", onclick: () => { state.seed++; draw("rerun"); } }, "Run again"),
        h("button", { type: "button", "data-pick": "reset", onclick: () => { Object.assign(state, { picks: {}, field: [...data.field] }); draw("reset"); } }, "Clear changes")),
      h("p", { class: "note", role: "status", style: "margin-top:12px" },
        `${picked ? `${picked} pick${picked > 1 ? "s" : ""} made. ` : ""}${changed() ? "The field has been changed. " : ""}Running again shows how much random noise is left, usually within a point.`),
      h("section", {}, bracketView({
        bracket: state.start === "now" ? data.bracket : data.bracket.map((g) => ({ ...g, kickoff: null })),
        teams: state.field, decided, locked: new Set(Object.keys(locked())), onPick: pick,
        chance: (game, a, b) => winProbability(ratings[a] - ratings[b] + (game.home ? data.models.home_advantage : 0)),
      })),
      h("section", {}, h("h2", {}, "Odds with your picks"),
        h("p", { class: "note" }, "Picks are treated as certain and don't change any team's rating."),
        oddsTable(rows)),
      h("section", {}, h("h2", {}, "Change the field"),
        h("p", { class: "note" }, "Put any top-division team in any seed. This restarts from the first round."),
        h("div", { class: "controls", style: "margin-top:0" },
          select("Seed", state.field.map((t, i) => [i, `${i + 1}. ${t}`]), state.seat, (value) => { state.seat = Number(value); draw(); }),
          select("Team", allTeams.map((t) => [t, t]), state.field[state.seat], (team) => {
            const other = state.field.indexOf(team);
            if (other >= 0) state.field[other] = state.field[state.seat]; // swap, so nobody plays twice
            state.field[state.seat] = team;
            Object.assign(state, { start: "start", picks: {} });
            draw();
          }))),
    );
    if (focus) main.querySelector(focus === "start" ? ".segments [aria-pressed=true]" : `[data-pick="${focus}"]`)?.focus({ preventScroll: true });
  }
  draw();
}
