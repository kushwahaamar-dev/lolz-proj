// What `aim.z` says about pictures of fingers pointing at, past or away from the camera, given the labels in LABELS.json.
// Usage: node aim.mjs RESULTS.jsonl LABELS.json [DUMP.json]   (RESULTS: collect.py output; LABELS: { "<picture number>": "at" | "across" | "away" })
import { readFileSync, writeFileSync } from "node:fs";
import { read } from "./score.mjs";

const [results, labelFile, dump] = process.argv.slice(2);
const labels = JSON.parse(readFileSync(labelFile, "utf8"));
const rows = readFileSync(results, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));

const found = [];
for (const r of rows) {
  const what = labels[r.i];
  if (!what) continue;
  const g = read(r);
  if (g.pose === "none" || !g.aim) { found.push({ i: r.i, what, found: false }); continue; }
  found.push({ i: r.i, what, found: true, pose: g.pose, aim: g.aim, hands: r.hands.length });
}
if (dump) writeFileSync(dump, JSON.stringify(found));

const mean = (a) => a.reduce((x, y) => x + y, 0) / (a.length || 1);
for (const what of ["at", "across", "away"]) {
  const all = found.filter((f) => f.what === what), f = all.filter((x) => x.found);
  const z = f.map((x) => x.aim.z).sort((a, b) => a - b);
  const q = (p) => (z.length ? z[Math.min(z.length - 1, Math.floor(p * z.length))].toFixed(2) : "-");
  console.log(what.padEnd(7), "pictures", all.length, "hand found", f.length, "aim.z quartiles", q(0.1), q(0.25), q(0.5), q(0.75), q(0.9), "mean", mean(z).toFixed(2));
}
const f = found.filter((x) => x.found);
console.log("\nthreshold  at-camera recall   false alarms (across/away read as at-camera)");
for (const th of [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]) {
  const at = f.filter((x) => x.what === "at"), no = f.filter((x) => x.what !== "at");
  const tp = at.filter((x) => x.aim.z > th).length, fp = no.filter((x) => x.aim.z > th).length;
  console.log(String(th).padEnd(10), `${tp}/${at.length} = ${((100 * tp) / (at.length || 1)).toFixed(0)}%`.padEnd(18), `${fp}/${no.length} = ${((100 * fp) / (no.length || 1)).toFixed(0)}%`);
}
