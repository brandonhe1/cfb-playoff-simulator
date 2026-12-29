import { calibrationChart, lossChart } from "../charts.js";
import { dayTime, h, percent, segments } from "../dom.js";

const LABELS = { Elo: "Elo", ridge: "Ridge", boosting: "Gradient boosting", Vegas: "Vegas" };

export function render(main, data) {
  const { backtest, final_test: finalTest, seasons, holdout, calibration } = data.performance;
  const span = `${seasons[0]}–${seasons[1]}`;
  const views = {
    all: [span, backtest.filter((r) => r.group === "all")],
    late: [`${span}, November on`, backtest.filter((r) => r.group === "November on")],
    final: [`${holdout} final test`, finalTest.filter((r) => r.group === "all")],
    finalLate: [`${holdout}, November on`, finalTest.filter((r) => r.group === "November on")],
  };
  const notes = {
    all: "Ridge and gradient boosting beat Elo. Boosting's edge over ridge could be chance, so the simpler ridge was chosen.",
    late: "From November on, the gain over Elo disappears. This is the part of the season closest to the playoff.",
    final: `This season was scored once, after the model was chosen. Ridge did not beat Elo here. The gap is too small to call.`,
    finalLate: "Elo was ahead late in the final test season too, which is why the title odds use Elo.",
  };
  const box = h("div");
  const draw = (view) => {
    const [, rows] = views[view];
    box.replaceChildren(
      segments("Games", Object.entries(views).map(([key, [label]]) => [key, label]), view, (value) => { draw(value); box.querySelector("[aria-pressed=true]").focus(); }),
      h("p", { style: "margin-top:14px" }, notes[view]),
      h("div", { class: "scroll" }, lossChart(rows.map((r) => ({ ...r, label: LABELS[r.forecast] })))),
      h("div", { class: "scroll" }, h("table", {},
        h("thead", {}, h("tr", {}, ["Forecast", "Log loss", "Brier score", "Picked winner", "Average miss"].map((t) => h("th", { scope: "col" }, t)))),
        h("tbody", {}, rows.map((r) => h("tr", {}, h("th", { scope: "row" }, LABELS[r.forecast]),
          h("td", {}, r.log_loss.toFixed(3)), h("td", {}, r.brier.toFixed(3)), h("td", {}, percent(r.accuracy)), h("td", {}, `${r.margin_mae.toFixed(1)} pts`)))))),
      h("p", { class: "note", style: "margin-top:12px" }, `${rows[0].games.toLocaleString("en-US")} games. Lower log loss and Brier score are better.`));
  };
  draw("all");

  const record = data.track_record;
  const series = [
    { name: "Elo", color: "var(--blue)", points: calibration.Elo },
    { name: "Ridge", color: "var(--orange)", points: calibration.ridge },
  ];
  main.replaceChildren(
    h("h1", {}, "How good are the forecasts?"),
    h("p", { class: "lede" }, "Better than a simple guess, not as good as Vegas. Every season below was predicted using only earlier seasons."),
    h("section", {}, h("h2", {}, "Compared with each other and Vegas"),
      h("p", { class: "note" }, "Log loss punishes confident misses. A coin flip scores 0.693."), box),
    h("section", {}, h("h2", {}, "When it says 70%, does that happen 70% of the time?"),
      h("p", { class: "note" }, `Favorites in ${span}, grouped by predicted chance. On the dashed line, predictions match reality. Below it, the model was overconfident.`),
      h("div", { class: "legend" }, series.map((s) => h("span", {}, h("i", { style: `background:${s.color}` }), s.name)), h("span", {}, "Dashed: perfect")),
      h("div", { style: "max-width:620px" }, calibrationChart(series)),
      h("details", {}, h("summary", {}, "Show as a table"), h("div", { class: "scroll" }, h("table", {},
        h("thead", {}, h("tr", {}, ["Predicted range", "Elo said", "Elo won", "Ridge said", "Ridge won"].map((t) => h("th", { scope: "col" }, t)))),
        h("tbody", {}, calibration.Elo.map((e, i) => h("tr", {}, h("th", { scope: "row" }, `${50 + i * 10}–${60 + i * 10}%`),
          [e.predicted, e.actual, calibration.ridge[i].predicted, calibration.ridge[i].actual].map((v) => h("td", {}, percent(v)))))))))),
    h("section", {}, h("h2", {}, `${data.season} playoff predictions`),
      h("p", { class: "note" }, record.summary
        ? `${record.summary.games} finished so far: log loss ${record.summary.log_loss.toFixed(3)}, picked the winner in ${percent(record.summary.accuracy)}. Too few games to judge a model.`
        : "Saved before kickoff and never edited. None of these games has been scored yet. The first round was over before forecasts began, so it isn't listed."),
      h("div", { class: "scroll" }, h("table", {},
        h("thead", {}, h("tr", {}, ["Game", "Kickoff", "Forecast saved", "Pick", "Chance", "Result"].map((t) => h("th", { scope: "col" }, t)))),
        h("tbody", {}, record.games.map((g) => {
          const home = g.home_probability >= 0.5;
          const result = !g.score ? "Not played" : `${(g.score[0] > g.score[1]) === home ? "✓ Right" : "✗ Wrong"}, ${g.score.join("–")}`;
          return h("tr", {}, h("th", { scope: "row" }, `${g.home} vs. ${g.away}`), h("td", {}, dayTime(g.kickoff)), h("td", {}, dayTime(g.forecast_at)),
            h("td", {}, home ? g.home : g.away), h("td", {}, percent(home ? g.home_probability : 1 - g.home_probability)), h("td", {}, result));
        }))))),
  );
}
