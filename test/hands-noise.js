// @ts-check
import { play } from "./helpers.js";
import { scriptedDetections } from "../src/script.js";
// What the real hand model does to a hand, as measured by evals/hands/video.mjs on real video of people signing, turned
// into a source of noise for the scripted hands. The numbers are in MEASURED; evals/hands/README.md says where they came from.

/** @typedef {import("../src/types").Detection} Detection */

export const MEASURED = {
  // Median over stretches of 0.4 s in which a hand is held still of the standard deviation of one landmark, in hand sizes (wrist to
  // middle knuckle), per landmark; and z.
  sigmaXY: [0.0094, 0.0109, 0.0118, 0.0129, 0.0144, 0.0074, 0.0074, 0.0082, 0.0097, 0.0074, 0.0069, 0.0076, 0.0089, 0.0082, 0.0076, 0.0075, 0.0086, 0.0092, 0.0086, 0.0082, 0.0088],
  sigmaZ: [0, 0.0058, 0.0088, 0.011, 0.0139, 0.0108, 0.0141, 0.016, 0.0174, 0.0111, 0.0142, 0.0152, 0.0165, 0.0109, 0.0137, 0.0138, 0.0146, 0.0115, 0.014, 0.0151, 0.0164],
  // jitter is not the same all the time: the spread (standard deviation of the log) of its size from one stretch to the next
  spread: 0.58,
  lag1: 0.097,
  // Hands that vanish and come back where they were: how many per hand-minute and how long (ms between the last picture with the
  // hand and the first one after). `ordinary` is hands that move less than two hand sizes a second and vanish away from the edge of the picture (the others walked out), which is how hands move in the ritual (all 29 measured);
  // `signing` is everything in the videos, with hands flying about and crossing each other.
  ordinary: { perMinute: 4.7, ms: [67, 67, 67, 67, 67, 67, 67, 67, 67, 67, 67, 67, 100, 100, 100, 133, 133, 167, 167, 267, 267, 333, 333, 667, 700, 800, 833, 900, 967] },
  signing: { perMinute: 28.42, ms: [67, 67, 67, 67, 67, 67, 100, 100, 133, 167, 267, 333, 467, 600, 800, 1000] },
  // the model's left/right name of a hand changes this often, per hand-minute
  flipsPerMinute: 43.05,
};

/** @param {number} seed */
export function rng(seed) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

/**
 * @typedef {object} HandNoise
 * @property {number[]} e AR(1) state, 21 landmarks by x, y, z
 * @property {number} scale how noisy this stretch is
 * @property {number} until when the stretch ends
 * @property {number} dropAt when the next disappearance starts
 * @property {number} dropEnd when the current one ends
 * @property {boolean} flipped the model is naming this hand the wrong way
 * @property {number} flipAt
 */

/**
 * The scripted hands hold their index and middle finger closer together than 19 in 20 real hands do (the middle
 * finger is 0.7 knuckle gaps from the index at the tip, where real two-finger hands are at 0.9 with the middle fifty
 * per cent between 0.83 and 1.01). This moves the middle finger away by `k` knuckle gaps, along the knuckle line.
 * @param {Detection["hands"][number]} h @param {number} k
 */
export function spaced(h, k) {
  const a = h.points[5], b = h.points[9];
  const kn = Math.hypot(b.x - a.x, b.y - a.y, b.z - a.z) || 1e-6;
  const u = { x: (b.x - a.x) / kn, y: (b.y - a.y) / kn, z: (b.z - a.z) / kn };
  const wa = h.world[5], wb = h.world[9];
  const wk = wa && wb ? Math.hypot(wb.x - wa.x, wb.y - wa.y, wb.z - wa.z) || 1e-6 : 0;
  const move = (/** @type {import("../src/types").Point3} */ p, /** @type {number} */ d, /** @type {{x:number;y:number;z:number}} */ v) => ({ x: p.x + v.x * d, y: p.y + v.y * d, z: p.z + v.z * d });
  const wu = wk ? { x: (wb.x - wa.x) / wk, y: (wb.y - wa.y) / wk, z: (wb.z - wa.z) / wk } : u;
  const moved = new Set([9, 10, 11, 12]);
  return {
    ...h,
    points: h.points.map((p, i) => (moved.has(i) ? move(p, k * kn, u) : p)),
    world: h.world.map((p, i) => (moved.has(i) ? move(p, k * wk, wu) : p)),
  };
}

/**
 * Wraps a source of detections so it behaves like the model on a real camera.
 * @param {(t: number) => Detection | null} source @param {number} seed
 * @param {{ jitter?: boolean; blinks?: boolean | "signing"; flips?: boolean; spacing?: number; maxBlink?: number }} [model] what to switch off; `maxBlink` leaves out disappearances longer than that (ms); `blinks: "signing"` uses the worse set of disappearances; spacing: see `spaced`, 0.15 by default
 * @returns {(t: number) => Detection | null}
 */
export function noisy(source, seed, model = {}) {
  const m = MEASURED;
  const all = model.blinks === "signing" ? m.signing : m.ordinary;
  const set = { perMinute: all.perMinute, ms: all.ms.filter((v) => v <= (model.maxBlink ?? Infinity)) };
  const r = rng(seed);
  const gauss = () => Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r());
  const exp = (/** @type {number} */ mean) => -Math.log(r() + 1e-12) * mean;
  /** @type {Map<string, HandNoise>} */
  const state = new Map();
  let last = -1e9;
  const on = model.jitter === false ? 0 : 1;
  const blinkMean = 60000 / set.perMinute, flipMean = 60000 / m.flipsPerMinute;
  return (t) => {
    const d = source(t);
    const dt = Math.min(Math.max(t - last, 1), 500);
    last = t;
    if (!d) return null;
    const keep = [];
    for (const raw of d.hands) {
      const h = spaced(raw, model.spacing ?? 0.15);
      let s = state.get(h.label);
      if (!s) {
        s = { e: new Array(63).fill(0), scale: 1, until: 0, dropAt: t + exp(blinkMean), dropEnd: 0, flipped: false, flipAt: t + exp(flipMean) };
        state.set(h.label, s);
      }
      if (t >= s.until) { s.scale = Math.exp(m.spread * gauss() - m.spread ** 2 / 2); s.until = t + 500; }
      if (model.blinks !== false && t >= s.dropAt) {
        s.dropEnd = t + set.ms[Math.floor(r() * set.ms.length)];
        s.dropAt = s.dropEnd + exp(blinkMean);
      }
      if (t < s.dropEnd) continue;
      if (model.flips !== false && t >= s.flipAt) { s.flipped = !s.flipped; s.flipAt = t + exp(flipMean); }
      const rho = m.lag1 ** (dt / (1000 / 30)), innov = Math.sqrt(1 - rho * rho);
      const size = Math.hypot(h.points[0].x - h.points[9].x, h.points[0].y - h.points[9].y) || 0.1;
      const worldSize = Math.hypot(h.world[0]?.x - h.world[9]?.x, h.world[0]?.y - h.world[9]?.y, h.world[0]?.z - h.world[9]?.z) || 0.1;
      const points = h.points.map((p, i) => {
        const k = i * 3;
        for (let a = 0; a < 3; a++) s.e[k + a] = rho * s.e[k + a] + innov * gauss();
        const sx = m.sigmaXY[i] * s.scale * size * on, sz = m.sigmaZ[i] * s.scale * size * on;
        return { x: p.x + s.e[k] * sx, y: p.y + s.e[k + 1] * sx, z: p.z + s.e[k + 2] * sz };
      });
      const world = h.world.map((p, i) => {
        const sx = m.sigmaXY[i] * s.scale * worldSize * on, sz = m.sigmaZ[i] * s.scale * worldSize * on;
        return { x: p.x + s.e[i * 3] * sx, y: p.y + s.e[i * 3 + 1] * sx, z: p.z + s.e[i * 3 + 2] * sz };
      });
      keep.push({ ...h, points, world, label: s.flipped ? (h.label === "left" ? "right" : "left") : h.label });
    }
    return keep.length ? { t, hands: keep } : null;
  };
}

/** @typedef {import("../src/types").View} View */

/** Earliest time, on the script's clock, at which a script with a release may let go: the open hand is shown at 5500, the fingers part at 6200. */
export const EARLIEST = (/** @type {string} */ which) => (which.startsWith("open") ? 5500 : 6200);

/**
 * Plays one script under the measured noise and says what the ritual did.
 * @param {View} view @param {string} which @param {number} seed @param {Parameters<typeof noisy>[2]} model
 */
export function runNoisy(view, which, seed, model) {
  const source = noisy(scriptedDetections(view, which, { noise: 0 }), 5000 + seed, model);
  const { events } = play(view, source, { hz: 30, jitter: 0.5, seed: seed + 1 });
  const released = events.filter((e) => e.what === "release");
  return { released, landed: events.some((e) => e.what === "landed") };
}
