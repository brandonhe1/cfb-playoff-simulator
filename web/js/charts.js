import { h, percent, tipProps } from "./dom.js";

const svg = (width, height, label, ...children) =>
  h("svg", { class: "chart", viewBox: `0 0 ${width} ${height}`, role: "group", "aria-label": label }, children);

// Draw at the width available, so text stays readable on phones.
const fit = (most) => Math.max(280, Math.min(most, document.getElementById("main").clientWidth - 76));

// Title odds over time: one team stands out, the rest are context.
export function historyChart(points, highlighted) {
  const [W, H, left, right, top, bottom] = [fit(960), 300, 44, 130, 14, 34];
  const teams = Object.keys(points[0].odds);
  const value = (point, team) => point.odds[team].win_title;
  const max = Math.ceil(Math.max(...points.flatMap((p) => teams.map((t) => value(p, t)))) * 10) / 10;
  const x = (i) => left + (i * (W - left - right)) / Math.max(points.length - 1, 1);
  const y = (v) => top + (1 - v / max) * (H - top - bottom);
  const path = (team) => points.map((p, i) => `${i ? "L" : "M"}${x(i)},${y(value(p, team))}`).join("");
  const ticks = Array.from({ length: Math.round(max * 10) + 1 }, (_, i) => i / 10);
  const last = points.length - 1;
  const step = (W - left - right) / Math.max(last, 1);
  const line = (team, color, width) =>
    h("path", { d: path(team), fill: "none", stroke: color, "stroke-width": width, "stroke-linejoin": "round", "stroke-linecap": "round" });
  return svg(W, H, `Title odds over time, ${highlighted} highlighted`,
    ticks.map((v) => [
      h("line", { class: v ? "grid" : "axis", x1: left, x2: W - right, y1: y(v), y2: y(v) }),
      h("text", { x: left - 8, y: y(v) + 4, "text-anchor": "end" }, percent(v)),
    ]).flat(),
    teams.filter((t) => t !== highlighted).map((t) => line(t, "var(--muted)", 1.5)),
    line(highlighted, "var(--blue)", 2.5),
    points.map((p, i) => h("circle", { cx: x(i), cy: y(value(p, highlighted)), r: 5, fill: "var(--blue)", stroke: "var(--surface)", "stroke-width": 2 })),
    h("text", { class: "strong", x: x(last) + 12, y: y(value(points[last], highlighted)) + 4 }, `${highlighted} ${percent(value(points[last], highlighted))}`),
    points.map((p, i) => (step > 90 || i === 0 || i === last) &&
      h("text", { x: x(i), y: H - 10, "text-anchor": i ? "middle" : "start" }, p.label)),
    points.map((p, i) => h("rect", {
      class: "hit", x: x(i) - Math.min(step / 2, 60), y: top, width: Math.min(step, 120), height: H - top - bottom,
      ...tipProps(p.label, teams.filter((t) => value(p, t) > 0).sort((a, b) => value(p, b) - value(p, a)).map((t) => [t, percent(value(p, t))])),
    })));
}

// Points each factor adds, for one team or the other.
export function factorChart(factors, a, b) {
  const [W, row, left, right] = [fit(760), 36, 100, 20];
  const H = factors.length * row + 34;
  const limit = Math.max(4, ...factors.map((f) => Math.abs(f.points))) * 1.25;
  const middle = left + (W - left - right) / 2;
  const scale = (W - left - right) / 2 / limit;
  return svg(W, H, `What moves the prediction toward ${a} or ${b}`,
    h("text", { x: middle - 10, y: 14, "text-anchor": "end" }, `← Helps ${b}`),
    h("text", { x: middle + 10, y: 14 }, `Helps ${a} →`),
    factors.map((f, i) => {
      const y = 28 + i * row;
      const size = Math.abs(f.points) * scale;
      const good = f.points >= 0;
      const r = Math.min(4, size);
      const d = good
        ? `M${middle},${y}h${size - r}q${r},0 ${r},${r}v${18 - 2 * r}q0,${r} ${-r},${r}h${-(size - r)}z`
        : `M${middle},${y}h${-(size - r)}q${-r},0 ${-r},${r}v${18 - 2 * r}q0,${r} ${r},${r}h${size - r}z`;
      return h("g", tipProps(f.name, [[`Points toward ${good ? a : b}`, Math.abs(f.points).toFixed(1)]]),
        h("rect", { class: "hit", x: 0, y: y - 8, width: W, height: row }),
        h("text", { x: 0, y: y + 13, class: "strong" }, f.name),
        size > 0.5 && h("path", { d, fill: good ? "var(--blue)" : "var(--red)" }),
        h("text", { x: middle + (good ? size + 8 : -size - 8), y: y + 13, "text-anchor": good ? "start" : "end" }, Math.abs(f.points).toFixed(1)));
    }),
    h("line", { class: "axis", x1: middle, x2: middle, y1: 22, y2: H }));
}

// Log loss as dots: position, not bar length, because the scale does not start at zero.
export function lossChart(rows) {
  const [W, row, left, right] = [fit(760), 38, 124, 50];
  const H = rows.length * row + 34;
  const [low, high] = [0.5, 0.6];
  const x = (v) => left + ((v - low) / (high - low)) * (W - left - right);
  return svg(W, H, "Log loss by forecast, lower is better",
    (W < 500 ? [0.5, 0.55, 0.6] : [0.5, 0.52, 0.54, 0.56, 0.58, 0.6]).map((v) => [
      h("line", { class: "grid", x1: x(v), x2: x(v), y1: 0, y2: H - 30 }),
      h("text", { x: x(v), y: H - 12, "text-anchor": "middle" }, v.toFixed(2)),
    ]).flat(),
    rows.map((r, i) => {
      const y = 18 + i * row;
      return h("g", tipProps(r.label, [["Log loss", r.log_loss.toFixed(3)], ["Picked the winner", percent(r.accuracy)], ["Games", r.games.toLocaleString("en-US")]]),
        h("rect", { class: "hit", x: 0, y: y - 18, width: W, height: row }),
        h("text", { x: 0, y: y + 4, class: "strong" }, r.label),
        h("circle", { cx: x(r.log_loss), cy: y, r: 7, fill: r.label === "Vegas" ? "var(--muted)" : "var(--blue)", stroke: "var(--surface)", "stroke-width": 2 }),
        h("text", { x: x(r.log_loss) + 14, y: y + 4 }, r.log_loss.toFixed(3)));
    }));
}

export function calibrationChart(series) {
  const [W, H, left, right, top, bottom] = [fit(560), 360, 44, 20, 12, 46];
  const x = (v) => left + ((v - 0.5) / 0.5) * (W - left - right);
  const y = (v) => top + (1 - (v - 0.5) / 0.5) * (H - top - bottom);
  const ticks = [0.5, 0.6, 0.7, 0.8, 0.9, 1];
  return svg(W, H, "Predicted and actual win rates for favorites",
    ticks.map((v) => [
      h("line", { class: v === 0.5 ? "axis" : "grid", x1: left, x2: W - right, y1: y(v), y2: y(v) }),
      h("text", { x: left - 8, y: y(v) + 4, "text-anchor": "end" }, percent(v)),
      h("text", { x: x(v), y: H - bottom + 18, "text-anchor": "middle" }, percent(v)),
    ]).flat(),
    h("text", { x: (left + W - right) / 2, y: H - 6, "text-anchor": "middle" }, "Predicted chance of winning"),
    h("line", { class: "ref", x1: x(0.5), y1: y(0.5), x2: x(1), y2: y(1) }),
    series.map((s) => [
      h("path", { d: s.points.map((p, i) => `${i ? "L" : "M"}${x(p.predicted)},${y(p.actual)}`).join(""), fill: "none", stroke: s.color, "stroke-width": 2 }),
      s.points.map((p) => h("circle", { cx: x(p.predicted), cy: y(p.actual), r: 5, fill: s.color, stroke: "var(--surface)", "stroke-width": 2 })),
    ]).flat(2),
    series[0].points.map((_, i) => {
      const middle = x(0.55 + i * 0.1);
      const width = (W - left - right) / 5;
      return h("rect", {
        class: "hit", x: middle - width / 2, y: top, width, height: H - top - bottom,
        ...tipProps(`Favorites given ${50 + i * 10}–${60 + i * 10}%`, series.map((s) => [`${s.name} said ${percent(s.points[i].predicted)}`, `won ${percent(s.points[i].actual)}`])),
      });
    }));
}

