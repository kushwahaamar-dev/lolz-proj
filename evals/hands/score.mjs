// Reads what the real hand model said about still pictures (collect.py) and asks src/hands.js which pose it sees.
// node score.mjs LIST RESULTS... [--json OUT]    (LIST and RESULTS can be repeated per data set: LIST RES RES LIST RES ...)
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
  twoOrVee: ["two_up", "two_up_inverted"], ambiguous: ["three", "three2", "no_gesture"],
};

/** @param {{ set: string; cls: string }} it @returns {Pose | "twoOrVee" | "ambiguous"} */
export function truth(it) {
  const t = it.set === "asl-hg" ? ASL : HAGRID;
  for (const [pose, names] of Object.entries(t)) if (names.includes(it.cls)) return /** @type {any} */ (pose);
  return "other";
}

/** @param {any} r the collector's record @param {number} t @returns {import("../../src/types").Detection} */
export function detection(r, t) {
  const [w, h] = r.frame, short = Math.min(w, h), ax = w / short, ay = h / short;
  return {
    t,
    hands: r.hands.map((/** @type {any} */ k) => ({
      label: k.label === "Left" ? "left" : "right", score: k.score,
      points: k.p.map((/** @type {number[]} */ p) => ({ x: p[0] * ax, y: p[1] * ay, z: p[2] * ax })),
      world: k.w.map((/** @type {number[]} */ p) => ({ x: p[0], y: p[1], z: p[2] })),
    })),
  };
}

/** The pose the page would report after 600 ms of this picture, and how big the hand is. A still picture reads the same after one frame, so tuning passes frames = 1. */
export function read(r, frames = 19) {
  if (!r.hands?.length) return { pose: /** @type {Pose | "none"} */ ("none"), size: 0, aim: null };
  const hands = createHands("window");
  let out = [];
  for (let k = 0, t = 0; k < frames; k++, t += 33) out = hands.update(detection(r, t), t, false);
  return out.length ? { pose: out[0].pose, size: out[0].size, aim: out[0].aim, straight: out[0].straight } : { pose: "none", size: 0, aim: null };
}

/** Pictures from one half of the people are for tuning, the other half only for reporting (FOLD=swap turns the halves round). @param {any} it @param {number} i */
export const isTune = (it, i) => (it.set === "asl-hg" ? Number(it.person.slice(1)) % 2 === 1 : i % 2 === 0) !== (process.env.FOLD === "swap");

/** @param {string[]} files LIST RESULTS... LIST RESULTS... : a list is a .json, results are .jsonl */
export function loadRows(files) {
  const rows = [];
  let list = [];
  for (const f of files) {
    if (f.endsWith(".json")) { list = JSON.parse(readFileSync(f, "utf8")); continue; }
    for (const line of readFileSync(f, "utf8").split("\n")) {
      if (!line) continue;
      const r = JSON.parse(line), it = list[r.i];
      rows.push({ ...it, rec: r, truth: truth(it), tune: isTune(it, r.i) });
    }
  }
  return rows;
}

const pct = (/** @type {number} */ a, /** @type {number} */ b) => (b ? (100 * a / b).toFixed(1) : "-");
const POSES = ["crossed", "two", "vee", "open"];

/** @param {any[]} rows with .pose and .truth */
export function table(rows, label) {
  const lines = [`${label}  (${rows.length} pictures)`];
  const countable = rows.filter((r) => r.truth !== "ambiguous" && r.truth !== "twoOrVee");
  for (const p of POSES) {
    const pos = rows.filter((r) => r.truth === p);
    const neg = countable.filter((r) => r.truth !== p);
    const fa = neg.filter((r) => r.pose === p);
    const bits = [];
    if (pos.length) {
      const found = pos.filter((r) => r.pose !== "none"), right = pos.filter((r) => r.pose === p);
      const wrong = {};
      for (const r of found) if (r.pose !== p) wrong[r.pose] = (wrong[r.pose] ?? 0) + 1;
      bits.push(`n ${pos.length}  found ${pct(found.length, pos.length)}%  right ${pct(right.length, pos.length)}%  wrong ${pct(found.length - right.length, pos.length)}% ${JSON.stringify(wrong)}`);
    }
    if (neg.length) {
      const by = {};
      for (const r of fa) by[r.cls] = (by[r.cls] ?? 0) + 1;
      const top = Object.entries(by).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([k, v]) => `${k}:${v}`).join(" ");
      bits.push(`false alarms ${fa.length}/${neg.length} = ${pct(fa.length, neg.length)}%  ${top}`);
    }
    lines.push(`  ${p.padEnd(8)} ${bits.join("  |  ")}`);
  }
  const tv = rows.filter((r) => r.truth === "twoOrVee");
  if (tv.length) {
    const ok = tv.filter((r) => r.pose === "two" || r.pose === "vee");
    lines.push(`  two or V (two_up): n ${tv.length}  found ${pct(tv.filter((r) => r.pose !== "none").length, tv.length)}%  read as two or vee ${pct(ok.length, tv.length)}%`);
  }
  return lines.join("\n");
}

function main() {
  const args = process.argv.slice(2);
  const jsonOut = args.includes("--json") ? args[args.indexOf("--json") + 1] : null;
  const files = args.filter((a, i) => !a.startsWith("--") && args[i - 1] !== "--json");
  const rows = loadRows(files).map((r) => ({ ...r, ...read(r.rec) }));
  if (jsonOut) writeFileSync(jsonOut, JSON.stringify(rows.map(({ rec, src, ...k }) => k)));
  console.log("settings", JSON.stringify({ STRAIGHT, VEE, CROSS }));
  for (const set of [...new Set(rows.map((r) => r.set))]) {
    const sub = rows.filter((r) => r.set === set);
    console.log("\n" + table(sub, `${set}, all`));
    console.log("\n" + table(sub.filter((r) => r.tune), `${set}, tuning half`));
    console.log("\n" + table(sub.filter((r) => !r.tune), `${set}, other half`));
  }
  const asl = rows.filter((r) => r.set === "asl-hg");
  console.log("\nby picture size (asl-hg, other half; hand and wrist as a share of the frame height)");
  for (const sc of [0.2, 0.3, 0.45, 0.7]) console.log(table(asl.filter((r) => !r.tune && r.scale === sc), `  scale ${sc}`));
}

if (process.argv[1]?.endsWith("score.mjs")) main();
