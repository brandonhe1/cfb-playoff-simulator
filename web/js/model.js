// The same math as the Python code, so visitors can run it in the browser. No page code here.

export const ROUNDS = ["first_round", "quarterfinal", "semifinal", "championship"];

export const winProbability = (ratingDiff) => 1 / (1 + 10 ** (-ratingDiff / 400));

// Chance a standard normal value is below x (Abramowitz & Stegun 7.1.26, error < 2e-7).
export function normalCdf(x) {
  const z = Math.abs(x) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * z);
  const series = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  const tail = (series * Math.exp(-z * z)) / 2;
  return x > 0 ? 1 - tail : tail;
}

// The reverse of normalCdf, by bisection.
export function normalQuantile(p) {
  let low = -9;
  let high = 9;
  for (let i = 0; i < 60; i++) {
    const middle = (low + high) / 2;
    if (normalCdf(middle) < p) low = middle;
    else high = middle;
  }
  return (low + high) / 2;
}

// Small repeatable random number generator (mulberry32).
export function makeRandom(seed) {
  let state = seed >>> 0;
  const uniform = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let spare = null;
  const normal = () => {
    if (spare !== null) {
      const value = spare;
      spare = null;
      return value;
    }
    const radius = Math.sqrt(-2 * Math.log(1 - uniform()));
    const angle = 2 * Math.PI * uniform();
    spare = radius * Math.sin(angle);
    return radius * Math.cos(angle);
  };
  return { uniform, normal };
}

// Play the bracket `runs` times. `decided` maps a game name to the team that wins it.
// Returns each team's chance of reaching each round and winning the title.
// See src/cfb_sim/simulation/bracket.py for why each team's strength is drawn once per run.
export function simulate({ bracket, ratings, homeAdvantage, strengthShare, runs, decided = {}, seed = 1 }) {
  const n = ratings.length;
  const random = makeRandom(seed);
  const edge = (bonus) =>
    ratings.map((a) => ratings.map((b) => normalQuantile(winProbability(a - b + bonus))));
  const neutral = edge(0);
  const home = edge(homeAdvantage);
  const strengthSd = Math.sqrt(strengthShare);
  const luckSd = Math.sqrt(1 - 2 * strengthShare);
  const wins = Object.fromEntries(ROUNDS.map((round) => [round, new Array(n).fill(0)]));
  const strength = new Array(n);

  for (let run = 0; run < runs; run++) {
    for (let t = 0; t < n; t++) strength[t] = strengthSd * random.normal();
    const winners = {};
    for (const game of bracket) {
      const [a, b] = game.slots.map((slot) => (typeof slot === "number" ? slot : winners[slot]));
      let winner = decided[game.name];
      if (winner === undefined) {
        const table = game.home ? home : neutral;
        const result = table[a][b] + strength[a] - strength[b] + luckSd * random.normal();
        winner = result > 0 ? a : b;
      } else if (winner !== a && winner !== b) {
        throw new Error(`${game.name}: decided winner is not in the game`);
      }
      winners[game.name] = winner;
      wins[game.round][winner]++;
    }
  }

  const opening = new Set(bracket.filter((g) => g.round === ROUNDS[0]).flatMap((g) => g.slots));
  return ratings.map((_, t) => ({
    reach_quarterfinal: opening.has(t) ? wins.first_round[t] / runs : 1,
    reach_semifinal: wins.quarterfinal[t] / runs,
    reach_final: wins.semifinal[t] / runs,
    win_title: wins.championship[t] / runs,
  }));
}

// Teams in each game that are known so far: a team number, or null.
export function knownSlots(bracket, decided) {
  const slots = {};
  for (const game of bracket) {
    slots[game.name] = game.slots.map((s) => (typeof s === "number" ? s : (decided[s] ?? null)));
  }
  return slots;
}

// Drop picks that no longer fit after an earlier pick changed.
export function validPicks(bracket, picks) {
  const kept = {};
  for (const game of bracket) {
    if (picks[game.name] === undefined) continue;
    if (knownSlots(bracket, kept)[game.name].includes(picks[game.name])) kept[game.name] = picks[game.name];
  }
  return kept;
}

// Both models' view of one game. site: "neutral", "a" (a is home) or "b".
export function matchup(models, a, b, site) {
  const field = site === "a" ? 1 : site === "b" ? -1 : 0;
  const w = models.ridge.weights;
  const bonus = field * models.home_advantage;
  const side = (prefix) =>
    models.metrics.reduce(
      (sum, m) => sum + w[`${prefix}_${m}_diff`] * (a[`${prefix}_${m}`] - b[`${prefix}_${m}`]), 0);
  const factors = [
    { name: "Elo rating", points: w.elo_diff * (a.elo - b.elo) },
    { name: "Roster talent", points: w.talent_diff * (a.talent - b.talent) },
    { name: "Offense", points: side("off") },
    { name: "Defense", points: side("def") },
    { name: "Home field", points: w.home_field * field + w.elo_diff * bonus },
  ];
  const ridgeMargin = factors.reduce((sum, f) => sum + f.points, 0);
  const diff = a.elo - b.elo + bonus;
  return {
    elo: { probability: winProbability(diff), margin: diff * models.points_per_elo },
    ridge: { probability: normalCdf(ridgeMargin / models.ridge.error_sd), margin: ridgeMargin },
    factors,
  };
}
