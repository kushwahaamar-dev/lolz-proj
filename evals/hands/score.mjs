// Reads what the real hand model said about still pictures (collect.py) and asks src/hands.js which pose it sees.
// node score.mjs LIST RESULTS... [--tune] [--json OUT]
// Each picture is played as a still sequence: the same detection at 30 Hz for 600 ms, and the pose at the end counts.
import { readFileSync, writeFileSync } from "node:fs";
import { createHands, STRAIGHT, VEE, CROSS } from "../../src/hands.js";

/** @typedef {"crossed" | "two" | "vee" | "open" | "other"} Pose */

const ASL = {
  open: ["B", "5", "4"], crossed: ["R"], two: ["U"], vee: ["V"],
  // the same finger shape as a two or a V, only turned or with the thumb out
  ambiguous: ["H", "K", "P", "2", "3"],
};
const HAGRID = {
  open: ["palm", "stop", "stop_inverted", "four"], vee: ["peace", "peace_inverted"],
  twoOrVee: ["two_up", "two_up_inverted"], ambiguous: ["three", "three2"],
};

/** @param {{ set: string; cls: string }} it @returns {{ pose: Pose | "twoOrVee" | "ambiguous" }} */
export function truth(it) {
  const t = it.set === "asl-hg" ? ASL : HAGRID;
  for (const [pose, names] of Object.entries(t)) if (names.includes(it.cls)) return { pose: /** @type {any} */ (pose) };
  return { pose: "other" };
}

/** @param {any} r the collector's record @returns {import("../../src/types").Detection} */
function detection(r, t) {
  const [w, h] = r.frame, short = Math.min(w, h), ax = w / short, ay = h / short;
  return {
    t,
    hands: r.hands.map((/** @type {any} */ k) => ({
      label: k.label === "Left" ? "right" : "left", score: k.score,
      points: k.p.map((/** @type {number[]} */ p) => ({ x: p[0] * ax, y: p[1] * ay, z: p[2] * ax })),
      world: k.w.map((/** @type {number[]} */ p) => ({ x: p[0], y: p[1], z: p[2] })),
    })),
  };
}

/** The pose the page would report after 600 ms of this picture, and how big the hand is. */
export function read(r) {
  if (!r.hands?.length) return { pose: /** @type {Pose | "none"} */ ("none"), size: 0, aim: null };
  const hands = createHands("window");
  let out = [];
  for (let t = 0; t <= 600; t += 33) out = hands.update(detection(r, t), t);
  return out.length ? { pose: out[0].pose, size: out[0].size, aim: out[0].aim } : { pose: "none", size: 0, aim: null };
}

const pct = (/** @type {number} */ a, /** @type {number} */ b) => (b ? (100 * a / b).toFixed(1) : "-");

function main() {
  const args = process.argv.slice(2);
  const jsonOut = args.includes("--json") ? args[args.indexOf("--json") + 1] : null;
  const files = args.filter((a, i) => !a.startsWith("--") && args[i - 1] !== "--json");
  const list = JSON.parse(readFileSync(files[0], "utf8"));
  const rows = [];
  for (const f of files.slice(1)) {
    for (const line of readFileSync(f, "utf8").split("\n")) {
      if (!line) continue;
      const r = JSON.parse(line), it = list[r.i];
      const got = read(r);
      rows.push({ ...it, ...got, truth: truth(it).pose, nHands: r.hands?.length ?? 0, i: r.i });
    }
  }
  if (jsonOut) writeFileSync(jsonOut, JSON.stringify(rows.map(({ src, ...k }) => k)));
  report(rows);
}

/** @param {any[]} rows */
export function report(rows) {
  const poses = ["crossed", "two", "vee", "open"];
  console.log("thresholds", JSON.stringify({ STRAIGHT, VEE, CROSS }));
  for (const set of [...new Set(rows.map((r) => r.set))]) {
    const sub = rows.filter((r) => r.set === set);
    console.log(`\n== ${set}: ${sub.length} pictures`);
    for (const p of poses) {
      const pos = sub.filter((r) => r.truth === p);
      if (!pos.length) continue;
      const found = pos.filter((r) => r.pose !== "none"), right = pos.filter((r) => r.pose === p);
      const wrong = {};
      for (const r of found) if (r.pose !== p) wrong[r.pose] = (wrong[r.pose] ?? 0) + 1;
      console.log(`${p}: n=${pos.length} found ${pct(found.length, pos.length)}%  right ${pct(right.length, pos.length)}%  wrong ${pct(found.length - right.length, pos.length)}% ${JSON.stringify(wrong)}`);
    }
    const neg = sub.filter((r) => r.truth === "other");
    for (const p of poses) {
      const fa = neg.filter((r) => r.pose === p);
      if (!neg.length) continue;
      const by = {};
      for (const r of fa) by[r.cls] = (by[r.cls] ?? 0) + 1;
      console.log(`  false alarm ${p}: ${fa.length}/${neg.length} = ${pct(fa.length, neg.length)}%  ${JSON.stringify(Object.fromEntries(Object.entries(by).sort((a, b) => b[1] - a[1]).slice(0, 4)))}`);
    }
  }
}

if (process.argv[1].endsWith("score.mjs")) main();
