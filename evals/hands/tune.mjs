// Fits the pose thresholds in src/hands.js on the tuning half of the people and prints them.
// node tune.mjs LIST RESULTS... (same arguments as score.mjs). Paste the printed numbers into src/hands.js.
import { loadRows, read, detection, table } from "./score.mjs";
import { STRAIGHT, VEE, CROSS, spread } from "../../src/hands.js";

const rows = loadRows(process.argv.slice(2)).filter((r) => r.tune && r.rec.hands?.length);
const all = loadRows(process.argv.slice(2)).filter((r) => r.tune);
const crossed = (r) => r.truth === "crossed";

// 1. Crossed fingers: logistic regression on how the two fingers lie against each other, among pictures where the
// index and middle finger are straight and the others are not (the only ones that can be crossed, two or a V).
const gated = [];
for (const r of rows) {
  const got = read(r.rec, 1);
  if (!got.straight || !(got.straight.index && got.straight.middle && !got.straight.ring && !got.straight.little)) continue;
  if (r.truth === "ambiguous" || r.truth === "twoOrVee") continue;
  const f = spread(detection(r.rec, 0).hands[0].points);
  gated.push({ truth: r.truth, x: [f.tip, f.dip, f.pip, f.gap] });
}
const KEYS = ["tip", "dip", "pip", "gap"];
const mu = KEYS.map((_, i) => gated.reduce((a, r) => a + r.x[i], 0) / gated.length);
const sd = KEYS.map((_, i) => Math.sqrt(gated.reduce((a, r) => a + (r.x[i] - mu[i]) ** 2, 0) / gated.length));
const z = (r) => r.x.map((v, i) => (v - mu[i]) / sd[i]);
const nPos = gated.filter(crossed).length, nNeg = gated.length - nPos;
let w = KEYS.map(() => 0), b = 0;
for (let it = 0; it < 3000; it++) {
  const gw = KEYS.map(() => 0); let gb = 0;
  for (const r of gated) {
    const x = z(r), p = 1 / (1 + Math.exp(-(b + x.reduce((a, v, i) => a + v * w[i], 0))));
    const e = (p - (crossed(r) ? 1 : 0)) * (crossed(r) ? gated.length / (2 * nPos) : gated.length / (2 * nNeg));
    x.forEach((v, i) => (gw[i] += e * v)); gb += e;
  }
  w = w.map((v, i) => v - 0.5 * gw[i] / gated.length); b -= 0.5 * gb / gated.length;
}
const raw = KEYS.map((_, i) => w[i] / sd[i]);
const bias = b - w.reduce((a, v, i) => a + v * mu[i] / sd[i], 0);
const score = (r) => bias + r.x.reduce((a, v, i) => a + v * raw[i], 0);
const negScores = gated.filter((r) => !crossed(r)).map(score).sort((a, c) => c - a);
const enter = negScores[Math.floor(negScores.length * 0.01)];
console.log("CROSS =", JSON.stringify({ bias: +bias.toFixed(2), tip: +raw[0].toFixed(2), dip: +raw[1].toFixed(2), pip: +raw[2].toFixed(2), gap: +raw[3].toFixed(2), enter: +enter.toFixed(2), leave: +(enter - 1).toFixed(2) }));
Object.assign(CROSS, { bias, tip: raw[0], dip: raw[1], pip: raw[2], gap: raw[3], enter, leave: enter - 1 });

// 2. How straight a finger must be, and how far apart a V: pick the pair that reads the most pictures right with no
// pose raising false alarms on more than 1% of the pictures that are not that pose (and no one kind of picture more than 5%).
function objective(sample) {
  let j = 0;
  const countable = sample.filter((r) => r.truth !== "ambiguous" && r.truth !== "twoOrVee");
  for (const p of ["crossed", "two", "vee", "open"]) {
    const pos = sample.filter((r) => r.truth === p), neg = countable.filter((r) => r.truth !== p);
    if (!pos.length) continue;
    const fa = neg.filter((r) => r.pose === p).length / neg.length;
    // and no single kind of picture may be mistaken for this pose more than 5% of the time (U for a V, say)
    const byClass = {};
    for (const r of neg) { const c = (byClass[r.cls] ??= [0, 0]); c[1]++; if (r.pose === p) c[0]++; }
    const worst = Math.max(0, ...Object.values(byClass).filter((c) => c[1] >= 100).map((c) => c[0] / c[1]));
    j += pos.filter((r) => r.pose === p).length / pos.length - 20 * Math.max(0, fa - 0.01) - 10 * Math.max(0, worst - 0.05);
  }
  const tv = sample.filter((r) => r.truth === "twoOrVee");
  if (tv.length) j += tv.filter((r) => r.pose === "two" || r.pose === "vee").length / tv.length;
  return j;
}
let best = { j: -1e9 };
for (const enterS of [0.8, 0.84, 0.87, 0.9, 0.93]) {
  for (const enterV of [1.3, 1.45, 1.6, 1.75, 1.9]) {
    STRAIGHT.enter = enterS; STRAIGHT.leave = enterS - 0.12; VEE.enter = enterV; VEE.leave = enterV - 0.3;
    const sample = all.map((r) => ({ ...r, pose: read(r.rec, 1).pose }));
    const j = objective(sample);
    if (j > best.j) best = { j, enterS, enterV };
  }
}
console.log("STRAIGHT.enter", best.enterS, "VEE.enter", best.enterV, "objective", best.j.toFixed(3));
STRAIGHT.enter = best.enterS; STRAIGHT.leave = best.enterS - 0.12; VEE.enter = best.enterV; VEE.leave = best.enterV - 0.3;
console.log(table(all.map((r) => ({ ...r, pose: read(r.rec, 1).pose })), "tuning half with these settings"));
const held = loadRows(process.argv.slice(2)).filter((r) => !r.tune);
console.log(table(held.map((r) => ({ ...r, pose: read(r.rec, 1).pose })), "the other half, never used for fitting"));
