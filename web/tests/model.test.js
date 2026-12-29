// Run with: node --test web/tests/*.test.js
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { knownSlots, matchup, normalCdf, normalQuantile, simulate, validPicks, winProbability } from "../js/model.js";

const read = (path) => JSON.parse(readFileSync(new URL(path, import.meta.url)));
const site = read("../data/site.json");
const python = read("./python_reference.json");
const close = (a, b, tolerance, label) => assert.ok(Math.abs(a - b) <= tolerance, `${label}: ${a} vs ${b}`);

test("normal distribution matches known values", () => {
  close(normalCdf(1.96), 0.9750021, 1e-6, "cdf");
  for (const p of [0.01, 0.3, 0.5, 0.9]) close(normalCdf(normalQuantile(p)), p, 1e-9, "round trip");
});

test("simulator matches the Python simulator, with and without finished games", () => {
  for (const [name, expected] of Object.entries(python.simulations)) {
    const odds = simulate({ bracket: site.bracket, ...python.inputs, runs: 100000, decided: expected.decided });
    odds.forEach((team, i) => {
      for (const [round, value] of Object.entries(team)) close(value, expected.odds[round][i], 0.008, `${name} ${i} ${round}`);
    });
  }
});

test("ridge and Elo match Python for every site", () => {
  for (const c of python.matchups) {
    const result = matchup(python.models, c.a, c.b, c.site);
    close(result.ridge.margin, c.ridge_margin, 1e-6, "margin");
    close(result.ridge.probability, c.ridge_probability, 1e-6, "ridge probability");
    close(result.elo.probability, c.elo_probability, 1e-9, "Elo probability");
    close(result.factors.reduce((s, f) => s + f.points, 0), result.ridge.margin, 1e-9, "factors add up");
  }
});

test("a decided team always advances and an impossible winner fails", () => {
  const ratings = site.field.map(() => 1500);
  const base = { bracket: site.bracket, ratings, homeAdvantage: 0, strengthShare: 0.1, runs: 200 };
  const first = site.bracket[0];
  assert.equal(simulate({ ...base, decided: { [first.name]: first.slots[1] } })[first.slots[0]].win_title, 0);
  assert.throws(() => simulate({ ...base, decided: { [first.name]: 0 } }), /not in the game/);
});

test("changing an early pick drops later picks that depended on it", () => {
  const picks = { R1A: 8, QFA: 8, R1B: 4 };
  assert.deepEqual(validPicks(site.bracket, picks), picks);
  assert.deepEqual(validPicks(site.bracket, { ...picks, R1A: 7 }), { R1A: 7, R1B: 4 });
  assert.deepEqual(knownSlots(site.bracket, { R1A: 8 }).QFA, [0, 8]);
});

test("equal ratings are a coin flip", () => assert.equal(winProbability(0), 0.5));
