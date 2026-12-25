// What the real hand model does on real video: how long hands disappear, how often left and right swap, how noisy a hand
// held still is. Input: the JSON files collect_video.py wrote (VIDEO mode, 30 frames a second).
// node video.mjs OUT.json DIR_OF_JSON...
import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const FRAME = 1000 / 30;
const out = process.argv[2];
const files = process.argv.slice(3).flatMap((d) => readdirSync(d).filter((f) => f.endsWith(".json")).map((f) => join(d, f)));

const dist2 = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const q = (a, p) => { if (!a.length) return null; a = a.slice().sort((x, y) => x - y); return a[Math.min(a.length - 1, Math.floor(p * (a.length - 1) + 0.5))]; };
const mean = (a) => a.reduce((x, y) => x + y, 0) / (a.length || 1);

/** @param {{frames: any[][]; size: number[]}} v */
function tracks(v) {
  const [w, h] = v.size, s = Math.min(w, h);
  const T = []; // { dets: [{k, P, label, W}], dead: boolean }
  v.frames.forEach((hands, k) => {
    const dets = hands.map((d) => {
      const P = d.p.map((p) => [p[0] * w / s, p[1] * h / s, p[2] * w / s]);
      const palm = [0, 5, 9, 13, 17].reduce((a, i) => [a[0] + P[i][0] / 5, a[1] + P[i][1] / 5], [0, 0]);
      return { k, P, W: d.w, label: d.l, score: d.s, palm, size: dist2(P[0], P[9]) || 1e-3 };
    });
    const free = T.filter((t) => k - t.dets[t.dets.length - 1].k <= 30 && !t.taken);
    const pairs = [];
    for (const t of free) for (const d of dets) {
      const last = t.dets[t.dets.length - 1], gap = (k - last.k) * FRAME / 1000;
      const dd = dist2(last.palm, d.palm) / last.size;
      if (dd <= 1.5 + 4 * gap) pairs.push({ t, d, dd });
    }
    pairs.sort((a, b) => a.dd - b.dd);
    const usedT = new Set(), usedD = new Set();
    for (const p of pairs) if (!usedT.has(p.t) && !usedD.has(p.d)) { usedT.add(p.t); usedD.add(p.d); p.t.dets.push(p.d); }
    for (const d of dets) if (!usedD.has(d)) T.push({ dets: [d] });
  });
  return T;
}

const SPEEDS = [0.5, 2];   // hand sizes per second: still, ordinary movement, fast
const binOf = (v) => (v < SPEEDS[0] ? 0 : v < SPEEDS[1] ? 1 : 2);
const speedTime = [0, 0, 0], speedBlinks = [[], [], []], atEdge = [];
// a hand that vanishes with a landmark in the outer 2% of the picture most likely walked out of it; the others were lost by the model
const touchesEdge = (d) => d.P.some(([x, y]) => x < 0.02 || x > 0.98 || y < 0.02 || y > 0.98);
const blinks = [], flips = [], still = { x: Array.from({ length: 21 }, () => []), y: Array.from({ length: 21 }, () => []), z: Array.from({ length: 21 }, () => []), wx: [], ac: [] };
let handFrames = 0, handSeconds = 0, twoHandFrames = 0, sameLabelFrames = 0, orderPairs = [], flipEvents = 0, labelChecks = 0, stillWindows = 0, totalFrames = 0;
const perVideo = [];

for (const f of files) {
  const v = JSON.parse(readFileSync(f, "utf8"));
  if (!v.frames?.length) continue;
  totalFrames += v.frames.length;
  const T = tracks(v);
  let present = 0, b = 0;
  for (const t of T) {
    const d = t.dets;
    if (d.length < 5) continue;
    present += (d[d.length - 1].k - d[0].k + 1);
    const speedAt = (i) => {
      const a = d[Math.max(0, i - 3)], c = d[i];
      return c.k === a.k ? 0 : dist2(c.palm, a.palm) / ((c.size + a.size) / 2) / ((c.k - a.k) * FRAME / 1000);
    };
    for (let i = 1; i < d.length; i++) {
      const gap = d[i].k - d[i - 1].k - 1;
      const sp = speedAt(i - 1);
      speedTime[binOf(sp)] += (d[i].k - d[i - 1].k) * FRAME / 1000;
      if (gap > 0) {
        blinks.push((gap + 1) * FRAME); b++;
        if (touchesEdge(d[i - 1]) || touchesEdge(d[i])) atEdge.push((gap + 1) * FRAME);
        else speedBlinks[binOf(sp)].push((gap + 1) * FRAME);
      }
      labelChecks++;
      if (d[i].label !== d[i - 1].label) { flipEvents++; flips.push(d[i].k); }
    }
    // still windows: 12 frames (0.4 s) in a row in which no landmark drifts (the straight line through its positions moves less
    // than 0.06 hand sizes), so what is left over after taking that line away is the model's own jitter
    for (let i = 0; i + 12 <= d.length; i += 6) {
      const win = d.slice(i, i + 12);
      if (win[11].k - win[0].k !== 11) continue;
      const size = mean(win.map((x) => x.size));
      const ks = [...Array(12).keys()], km = 5.5, den = ks.reduce((a, k) => a + (k - km) ** 2, 0);
      const fits = [];
      let drift = 0;
      for (let L = 0; L < 21; L++) for (let axis = 0; axis < 3; axis++) {
        const y = win.map((x) => x.P[L][axis] / size), ym = mean(y);
        const slope = ks.reduce((a, k, j) => a + (k - km) * (y[j] - ym), 0) / den;
        drift = Math.max(drift, Math.abs(slope) * 11);
        fits.push({ L, axis, res: y.map((val, j) => val - ym - slope * (j - km)) });
      }
      if (drift > 0.06) continue;
      stillWindows++;
      for (const { L, axis, res } of fits) {
        (axis === 0 ? still.x : axis === 1 ? still.y : still.z)[L].push(Math.sqrt(res.reduce((a, r) => a + r * r, 0) / 10));
        if (L === 8 && axis === 0) {
          const num = res.slice(1).reduce((a, r, j) => a + r * res[j], 0), den2 = res.reduce((a, r) => a + r * r, 0);
          if (den2 > 0) still.ac.push(num / den2);
        }
      }
    }
  }
  handFrames += T.reduce((a, t) => a + t.dets.length, 0);
  handSeconds += present * FRAME / 1000;
  // two hands at once: do the labels agree with where the hands are?
  for (const hands of v.frames) {
    if (hands.length < 2) continue;
    twoHandFrames++;
    if (hands[0].l === hands[1].l) { sameLabelFrames++; continue; }
    const x = (hd) => hd.p[9][0];
    const left = hands.find((hd) => hd.l === "L"), right = hands.find((hd) => hd.l === "R");
    orderPairs.push(x(left) < x(right) ? 1 : 0);
  }
  perVideo.push({ file: f.split("/").pop(), frames: v.frames.length, withHands: v.frames.filter((h) => h.length).length, blinks: b });
}

const majority = mean(orderPairs) >= 0.5 ? 1 : 0;
const orderBreaks = orderPairs.filter((o) => o !== majority).length;
const sigma = (arrs) => q(arrs.flatMap((a) => a), 0.5);
const summary = {
  videos: perVideo.length, minutes: +(totalFrames * FRAME / 60000).toFixed(1),
  handSeconds: +handSeconds.toFixed(0), handFrames,
  blinks: {
    n: blinks.length, perHandMinute: +(blinks.length / (handSeconds / 60)).toFixed(2),
    ms: { p50: q(blinks, .5), p90: q(blinks, .9), p95: q(blinks, .95), p99: q(blinks, .99), max: Math.max(...blinks) },
    shareUpTo: Object.fromEntries([67, 100, 133, 200, 300, 500].map((ms) => [ms, +(blinks.filter((b) => b <= ms).length / blinks.length).toFixed(3)])),
    all: blinks,
  },
  atEdge: { n: atEdge.length, all: atEdge },
  // a blink's length is the time between the last picture with the hand and the first one after it, which is what `unseen` reads when it returns
  blinksBySpeed: speedBlinks.map((a, i) => ({ speedBelow: SPEEDS[i] ?? null, seconds: +speedTime[i].toFixed(0), n: a.length, perHandMinute: +(a.length / (speedTime[i] / 60)).toFixed(2), upTo200: +(a.filter((x) => x <= 200).length / (a.length || 1)).toFixed(2), p90: q(a, .9), max: a.length ? Math.max(...a) : null, all: a })),
  labels: {
    flipsPerHandMinute: +(flipEvents / (handSeconds / 60)).toFixed(2), flipEvents, twoHandFrames,
    sameLabelOfTwo: +(sameLabelFrames / twoHandFrames).toFixed(3), orderBreaks, orderChecked: orderPairs.length,
    orderBreakShare: +(orderBreaks / orderPairs.length).toFixed(3),
  },
  still: {
    windows: stillWindows,
    // per landmark, the median over still windows of the std of the position, in hand sizes (wrist to middle knuckle)
    sigmaX: still.x.map((a) => +q(a, .5).toFixed(4)), sigmaY: still.y.map((a) => +q(a, .5).toFixed(4)), sigmaZ: still.z.map((a) => +q(a, .5).toFixed(4)),
    sigmaP99: +q(still.x.flatMap((a) => a).concat(still.y.flatMap((a) => a)), .99).toFixed(4),
    sigmaP90: +q(still.x.flatMap((a) => a).concat(still.y.flatMap((a) => a)), .9).toFixed(4),
    sigmaMedianXY: +q(still.x.flatMap((a) => a).concat(still.y.flatMap((a) => a)), .5).toFixed(4),
    lag1: +mean(still.ac).toFixed(3),
  },
  perVideo,
};
writeFileSync(out, JSON.stringify(summary));
const { all, ...b } = summary.blinks;
console.log(JSON.stringify({ ...summary, blinks: b, blinksBySpeed: summary.blinksBySpeed.map(({ all: _, ...r }) => r), atEdge: summary.atEdge.n, perVideo: undefined }, null, 1));
void sigma;
