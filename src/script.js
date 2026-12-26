// @ts-check
// Hands that move like a person's, for the front page and for the tests. The skeleton is built from bone lengths and
// knuckle positions measured with the hand model on photographs (wrist to middle knuckle is 1). The movement is
// eased, the fingers do not all move at the same moment, and everything has a small tremor.
// The scripts make raw detections and send them through the same hands.js the camera uses.

import { createHands } from "./hands.js";
import { clamp01 } from "./math.js";

/** @typedef {import("./types").Detection} Detection */
/** @typedef {import("./types").Hand} Hand */
/** @typedef {import("./types").Side} Side */
/** @typedef {import("./types").View} View */

const RAD = Math.PI / 180;
const WORLD_SIZE = 0.1; // metres from wrist to middle knuckle

const BONES = {
  thumb: [0.33, 0.38, 0.33], index: [0.29, 0.24, 0.28], middle: [0.38, 0.27, 0.23], ring: [0.285, 0.23, 0.22], little: [0.22, 0.22, 0.195],
};
/** Knuckle positions in the palm plane, x from the index side to the little finger side. */
const KNUCKLE = { index: [-0.19, 1.01], middle: [0, 1], ring: [0.17, 0.94], little: [0.35, 0.77] };
const THUMB_BASE = [-0.2, 0.26, 0];
const THUMB_OUT = [[-0.28, 0.5, 0.05], [-0.4, 0.83, 0.1], [-0.42, 1.14, 0.12]];
const THUMB_IN = [[-0.24, 0.5, 0.12], [-0.02, 0.58, 0.28], [0.17, 0.64, 0.3]];
const FINGERS = /** @type {const} */ (["index", "middle", "ring", "little"]);
const FIRST = { index: 5, middle: 9, ring: 13, little: 17 };
/** Fingers do not move in step. */
const LAG = { thumb: 40, index: 0, middle: 25, ring: 55, little: 80 };

/** Bend at knuckle, middle joint and tip joint, spread, and how far the finger lifts out of the palm plane, in degrees. */
/** @typedef {[number, number, number, number, number]} Finger */
/** @typedef {{ index: Finger; middle: Finger; ring: Finger; little: Finger; thumb: number }} PoseParams */

/** @type {Finger} */ const CURL = [80, 95, 50, 0, 0];
/** @type {Record<string, PoseParams>} */
const POSES = {
  two: { index: [4, 6, 4, 2, 0], middle: [4, 6, 4, -1.5, 0], ring: CURL, little: [82, 96, 50, 3, 0], thumb: 1 },
  vee: { index: [4, 6, 4, -13, 0], middle: [4, 6, 4, 13, 0], ring: CURL, little: [82, 96, 50, 3, 0], thumb: 1 },
  crossed: { index: [4, 14, 8, 10, 0], middle: [4, 12, 6, -12.5, 0.1], ring: CURL, little: [82, 96, 50, 3, 0], thumb: 1 },
  open: { index: [3, 5, 3, -4, 0], middle: [3, 5, 3, -0.5, 0], ring: [3, 5, 3, 3, 0], little: [3, 5, 3, 9, 0], thumb: 0 },
  fist: { index: [85, 100, 55, 0, 0], middle: [86, 100, 55, 0, 0], ring: CURL, little: [82, 96, 50, 3, 0], thumb: 1 },
  "half-vee": { index: [4, 6, 4, -5, 0], middle: [4, 6, 4, 5, 0], ring: CURL, little: [82, 96, 50, 3, 0], thumb: 1 },
  "half-ring": { index: [4, 6, 4, 2, 0], middle: [4, 6, 4, -1.5, 0], ring: [30, 48, 30, 0, 0], little: [82, 96, 50, 3, 0], thumb: 1 },
  three: { index: [4, 6, 4, 2, 0], middle: [4, 6, 4, -1.5, 0], ring: [4, 6, 4, 2, 0], little: [82, 96, 50, 3, 0], thumb: 1 },
};

/** Minimum-jerk easing: a hand starts and stops softly. @param {number} x */
const ease = (x) => { const u = clamp01(x); return u * u * u * (10 - 15 * u + 6 * u * u); };
/** @param {number} a @param {number} b @param {number} p */
const mix = (a, b, p) => a + (b - a) * p;

/** @param {number} seed */
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
/** @param {() => number} r */
const gauss = (r) => Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r());

/**
 * @param {PoseParams} a @param {PoseParams} b @param {number} t ms since the move began @param {number} dur
 * @returns {PoseParams}
 */
function blend(a, b, t, dur) {
  const span = Math.max(dur - 80, 1);
  const p = (/** @type {number} */ lag) => ease((t - lag) / span);
  /** @param {Finger} x @param {Finger} y @param {number} k @returns {Finger} */
  const f = (x, y, k) => /** @type {Finger} */ (x.map((v, i) => mix(v, y[i], k)));
  return {
    index: f(a.index, b.index, p(LAG.index)), middle: f(a.middle, b.middle, p(LAG.middle)),
    ring: f(a.ring, b.ring, p(LAG.ring)), little: f(a.little, b.little, p(LAG.little)), thumb: mix(a.thumb, b.thumb, p(LAG.thumb)),
  };
}

/**
 * One finger as four points, knuckle first.
 * @param {number[]} bones @param {number[]} base @param {Finger} pose @param {number} wobble degrees
 */
function chain(bones, base, pose, wobble) {
  const [m, pip, dip, spread, lift] = pose;
  const abd = spread * RAD;
  const pts = [[base[0], base[1], 0]];
  let [x, y, z] = [base[0], base[1], 0];
  const cum = [m + wobble, m + pip + wobble * 1.3, m + pip + dip + wobble * 1.5];
  bones.forEach((len, i) => {
    const th = cum[i] * RAD;
    x += len * Math.sin(abd) * Math.cos(th);
    y += len * Math.cos(abd) * Math.cos(th);
    z += len * Math.sin(th) + len * lift;
    pts.push([x, y, z]);
  });
  return pts;
}

/**
 * 21 landmarks of a hand in its own frame: wrist at the origin, fingers along +y, palm facing +z.
 * @param {PoseParams} pose @param {number} wobble
 */
function skeleton(pose, wobble) {
  /** @type {number[][]} */
  const lm = new Array(21);
  lm[0] = [0, 0, 0];
  const tuck = pose.thumb;
  const joints = THUMB_OUT.map((o, i) => o.map((v, k) => mix(v, THUMB_IN[i][k], tuck)));
  let prev = THUMB_BASE;
  lm[1] = THUMB_BASE;
  joints.forEach((j, i) => {
    const len = BONES.thumb[i];
    const d = [j[0] - prev[0], j[1] - prev[1], j[2] - prev[2]];
    const n = Math.hypot(d[0], d[1], d[2]);
    prev = [prev[0] + (d[0] / n) * len, prev[1] + (d[1] / n) * len, prev[2] + (d[2] / n) * len];
    lm[2 + i] = prev;
  });
  for (const name of FINGERS) {
    const pts = chain(BONES[name], KNUCKLE[name], pose[name], name === "little" ? -wobble : wobble);
    pts.forEach((p, i) => { lm[FIRST[name] + i] = p; });
  }
  return lm;
}

/**
 * @typedef {object} Key
 * @property {number} t ms at which this state is reached
 * @property {string} [pose]
 * @property {[number, number]} [tip] where the point between the two fingertips is
 * @property {number} [roll] degrees, fingers turned clockwise from straight up on the screen
 * @property {number} [pitch] degrees, fingers tilted towards the camera (negative: away)
 * @property {number} [size] wrist to middle knuckle, view units
 */
/** @typedef {{ pose: string; tip: [number, number]; roll: number; pitch: number; size: number }} State */

/**
 * @typedef {object} Track
 * @property {Side} side
 * @property {Key[]} keys states in time order; what a key leaves out stays as it was
 * @property {[number, number][]} [lost] times when the camera does not see this hand at all
 * @property {number} [seed]
 */
/** @typedef {{ side: Side; keys: (Key & State)[]; lost: [number, number][]; seed: number }} Ready */

/** Fills in what a key leaves out from the key before it. @param {Key[]} keys @returns {(Key & State)[]} */
function carry(keys) {
  /** @type {State} */
  let cur = { pose: "two", tip: [0, 2], roll: 0, pitch: 0, size: 0.2 };
  return keys.map((k) => {
    cur = { pose: k.pose ?? cur.pose, tip: k.tip ?? cur.tip, roll: k.roll ?? cur.roll, pitch: k.pitch ?? cur.pitch, size: k.size ?? cur.size };
    return { t: k.t, ...cur };
  });
}

/** @param {(Key & State)[]} keys @param {number} t */
function stateAt(keys, t) {
  let i = 0;
  while (i + 1 < keys.length && keys[i + 1].t <= t) i++;
  const a = keys[i], b = keys[Math.min(i + 1, keys.length - 1)];
  if (a === b || t <= a.t) return { s: { ...a }, params: POSES[a.pose] };
  const dur = b.t - a.t, p = ease((t - a.t) / dur);
  const s = {
    pose: b.pose, tip: /** @type {[number, number]} */ ([mix(a.tip[0], b.tip[0], p), mix(a.tip[1], b.tip[1], p)]),
    roll: mix(a.roll, b.roll, p), pitch: mix(a.pitch, b.pitch, p), size: mix(a.size, b.size, p),
  };
  return { s, params: a.pose === b.pose ? POSES[a.pose] : blend(POSES[a.pose], POSES[b.pose], t - a.t, dur) };
}

/**
 * Landmarks of one hand at one moment, in view units and in metres.
 * @param {Ready} track @param {number} t @param {View} view @param {number} width @param {number} height @param {number} noise
 * @returns {{ points: import("./types").Point3[]; world: import("./types").Point3[] } | null}
 */
function handAt(track, t, view, width, height, noise) {
  if (t < track.keys[0].t || track.lost.some(([a, b]) => t >= a && t < b)) return null;
  const { s, params } = stateAt(track.keys, t);
  const r = rng(track.seed);
  const ph = Array.from({ length: 8 }, () => r() * 6.28);
  const tremor = (/** @type {number} */ k, /** @type {number} */ f) => Math.sin((2 * Math.PI * f * t) / 1000 + ph[k]);
  const wobble = 1.4 * tremor(0, 6.7);
  const lm = skeleton(params, wobble);

  // palm facing the camera: a right hand in the mirror, and the same hand seen from behind in the window, have the thumb on opposite sides
  const hand = track.side === "right" ? 1 : -1;
  const flip = view === "mirror" ? hand : -hand;
  const yaw = 6 * RAD * tremor(1, 0.9), pitch = (s.pitch + 1.2 * tremor(2, 2.3)) * RAD, roll = (s.roll + 0.8 * tremor(3, 1.7)) * RAD;
  const placed = lm.map(([x, y, z]) => {
    let X = flip * x, Y = -y, Z = z;
    [X, Z] = [X * Math.cos(yaw) + Z * Math.sin(yaw), -X * Math.sin(yaw) + Z * Math.cos(yaw)];
    [Y, Z] = [Y * Math.cos(pitch) + Z * Math.sin(pitch), -Y * Math.sin(pitch) + Z * Math.cos(pitch)];
    [X, Y] = [X * Math.cos(roll) - Y * Math.sin(roll), X * Math.sin(roll) + Y * Math.cos(roll)];
    return [X, Y, Z];
  });
  // keep the fingertips where the key says; the wrist follows
  const tipMid = [(placed[8][0] + placed[12][0]) / 2, (placed[8][1] + placed[12][1]) / 2];
  const drift = 0.012 * tremor(4, 0.45) + 0.004 * tremor(5, 4.1), drift2 = 0.012 * tremor(6, 0.6) + 0.004 * tremor(7, 5.2);
  const wrist = [s.tip[0] - tipMid[0] * s.size + drift * s.size / 0.2, s.tip[1] - tipMid[1] * s.size + drift2 * s.size / 0.2];
  const nr = rng(Math.floor(t * 10) * 7919 + track.seed);
  const points = placed.map(([X, Y, Z]) => ({
    x: wrist[0] + X * s.size + gauss(nr) * noise * s.size, y: wrist[1] + Y * s.size + gauss(nr) * noise * s.size,
    z: -Z * s.size + gauss(nr) * noise * s.size * 2,
  }));
  const cx = placed.reduce((a, p) => a + p[0], 0) / 21, cy = placed.reduce((a, p) => a + p[1], 0) / 21, cz = placed.reduce((a, p) => a + p[2], 0) / 21;
  const world = placed.map(([X, Y, Z]) => ({
    x: (X - cx) * WORLD_SIZE + gauss(nr) * noise * WORLD_SIZE, y: (Y - cy) * WORLD_SIZE + gauss(nr) * noise * WORLD_SIZE,
    z: -(Z - cz) * WORLD_SIZE + gauss(nr) * noise * WORLD_SIZE,
  }));
  const px = points[0].x + (points[9].x - points[0].x) * 0.5, py = points[0].y + (points[9].y - points[0].y) * 0.5;
  if (px < -0.05 || px > width + 0.05 || py < -0.05 || py > height + 0.05) return null;
  return { points, world };
}

// ---------------------------------------------------------------------------------------------------------------
// The scripts

/** Names of the scripts for each view, with how long each lasts. */
export const SCRIPTS = {
  mirror: ["uncross-aside", "uncross-at-camera", "open-aside", "open-at-camera", "wrong-pose", "lost-brief", "lost-long", "crossing", "early-cross"],
  window: ["uncross-away", "uncross-at-camera", "open-away", "open-at-camera", "wrong-pose", "lost-brief", "lost-long", "crossing", "early-cross"],
};
/** @typedef {string} ScriptName one of SCRIPTS[view] */

/**
 * @typedef {object} Plan
 * @property {"uncross" | "open" | "never"} release
 * @property {"aside" | "at-camera" | "away"} goes
 * @property {[number, number][]} [lostRight] when the carrying hand is not seen
 * @property {boolean} [wrong] begin with a wrong pose
 * @property {boolean} [crossWhileCalling] cross the fingers before Purple exists
 * @property {boolean} [earlyCross] cross the fingers right after Purple appears
 */

/** @param {string} which @returns {Plan} */
function planFor(which) {
  const goes = which.endsWith("at-camera") ? "at-camera" : which.endsWith("aside") ? "aside" : "away";
  switch (which) {
    case "wrong-pose": return { release: "never", goes, wrong: true };
    case "lost-brief": return { release: "uncross", goes, lostRight: [[5750, 5900]] };
    case "lost-long": return { release: "uncross", goes, lostRight: [[5700, 6500]] };
    case "crossing": return { release: "never", goes, crossWhileCalling: true };
    case "early-cross": return { release: "never", goes, earlyCross: true };
    default: return { release: which.startsWith("open") ? "open" : "uncross", goes };
  }
}

/**
 * Milliseconds on the script's own clock where the ritual's moments fall, so tests and pages can find them.
 * (The ritual itself answers to the hands, not to these.)
 */
export const MOMENTS = { touch: 3900, held: 4400, release: 5300, end: 10600 };

/**
 * @param {View} view @param {Plan} plan @param {number} width @param {number} height
 * @returns {Track[]}
 */
function tracksFor(view, plan, width, height) {
  const cx = width / 2;
  const mirror = view === "mirror";
  const size = mirror ? 0.2 : 0.3;
  const calling = mirror ? "two" : "vee";
  // aside points left across the room, so the trench crosses what the picture is about
  const roll = plan.goes === "aside" ? -75 : mirror ? -8 : 0;
  const pitch = plan.goes === "at-camera" ? 58 : plan.goes === "away" ? -28 : 0;
  /** @type {[number, number]} */ const touch = mirror ? [cx + 0.035, 0.47] : [cx, 0.45];
  const born = mirror ? 4050 : 3700;
  /** @type {[number, number]} */ const gone = [touch[0] + (mirror ? 0.1 : 0), 1.5];

  /** @type {Key[]} */
  let carrier;
  if (plan.wrong) {
    const x = mirror ? cx + 0.45 : cx;
    carrier = [
      { t: 700, pose: "three", tip: [x, 1.5], roll: -6, size }, { t: 1500, tip: [x, 0.55] }, { t: 3200 },
      { t: 3700, pose: calling }, { t: 5200 }, { t: 5800, tip: [x, 1.5] },
    ];
  } else {
    carrier = mirror
      ? [{ t: 1800, pose: "two", tip: [cx + 0.55, 1.5], roll: -6, size }, { t: 2600, tip: [cx + 0.55, 0.55] }]
      : [{ t: 800, pose: "vee", tip: [cx, 1.5], roll: 0, size }, { t: 1700, tip: [cx, 0.5] }, { t: 2600 }];
    if (plan.crossWhileCalling) {
      const t0 = mirror ? 2800 : 2000;
      carrier.push(
        { t: t0, pose: calling }, { t: t0 + 300, pose: "crossed" }, { t: t0 + 700 }, { t: t0 + 1000, pose: calling },
        { t: t0 + 1400 }, { t: t0 + 1700, pose: "crossed" }, { t: t0 + 2200 }, { t: t0 + 2500, pose: calling }, { t: 7000 }, { t: 7600, tip: [cx, 1.5] },
      );
    } else {
      if (mirror) carrier.push({ t: 3000, tip: [cx + 0.4, 0.52], roll: -10 }, { t: 3900, tip: touch, roll: -28 });
      else carrier.push({ t: 3700, pose: "two", tip: touch, roll: 3 });
      if (plan.earlyCross) {
        // soon enough that Purple, which comes a little sooner for some than for others, has never been held for the full 400 ms
        carrier.push({ t: born + (mirror ? 30 : 10), pose: "two" }, { t: born + (mirror ? 130 : 60), pose: "crossed" }, { t: born + 450 }, { t: born + 650, pose: "two" }, { t: 6300 }, { t: 6800, tip: gone });
      } else {
        carrier.push({ t: 4350, tip: [touch[0] + (mirror ? 0.06 : 0), touch[1] + 0.02], roll: mirror ? -8 : 0 }, { t: 4700, roll, pitch }, { t: 5250 });
        if (plan.release === "uncross") carrier.push({ t: 5500, pose: "crossed" }, { t: 5950 }, { t: 6200, pose: "two" }, { t: 6350 });
        else if (plan.release === "open") carrier.push({ t: 5500, pose: "open" }, { t: 6100 });
        else carrier.push({ t: 6500 });
        carrier.push({ t: 7200, tip: gone });
      }
    }
  }
  /** @type {Track[]} */
  const tracks = [{ side: "right", keys: carrier, lost: plan.lostRight, seed: 3 }];
  if (mirror && !plan.wrong) {
    /** @type {Key[]} */
    const left = [{ t: 800, pose: "two", tip: [cx - 0.55, 1.5], roll: 6, size }, { t: 1500, tip: [cx - 0.55, 0.55] }];
    if (plan.crossWhileCalling) left.push({ t: 6200 }, { t: 6800, tip: [cx - 0.55, 1.5] });
    else left.push({ t: 3000, tip: [cx - 0.4, 0.52], roll: 10 }, { t: 3900, tip: [cx - 0.035, 0.47], roll: 28 }, { t: 4900 }, { t: 5500, tip: [cx - 0.5, 1.5], roll: 6 });
    tracks.push({ side: "left", keys: left, seed: 5 });
  }
  // heights above were written for a view one unit tall
  for (const tr of tracks) for (const k of tr.keys) if (k.tip) k.tip = [k.tip[0], k.tip[1] * height];
  return tracks;
}

/** The view's width and height, the short side being 1. @param {View} view @returns {[number, number]} */
export const defaultSize = (view) => (view === "mirror" ? [16 / 9, 1] : [1, 16 / 9]);

/**
 * Raw detections of hands that follow the given tracks, as the hand model would give them.
 * @param {View} view @param {Track[]} tracks
 * @param {{ width?: number; height?: number; noise?: number; label?: (side: Side, t: number) => Side }} [options]
 * noise is jitter in hand sizes; label lets a test make the model name the hands wrongly
 * @returns {(t: number) => Detection | null} null when the camera sees no hand
 */
export function perform(view, tracks, options = {}) {
  const [width, height] = [options.width ?? defaultSize(view)[0], options.height ?? defaultSize(view)[1]];
  const noise = options.noise ?? 0;
  /** @type {Ready[]} */
  const ready = tracks.map((tr) => ({ side: tr.side, keys: carry(tr.keys), lost: tr.lost ?? [], seed: tr.seed ?? 1 }));
  return (t) => {
    const hands = [];
    for (const tr of ready) {
      const h = handAt(tr, t, view, width, height, noise);
      if (h) hands.push({ label: options.label ? options.label(tr.side, t) : tr.side, score: 0.97, points: h.points, world: h.world });
    }
    return hands.length ? { t, hands } : null;
  };
}

/**
 * One of the named scripts as raw detections.
 * @param {View} view @param {string} which one of SCRIPTS[view]
 * @param {{ width?: number; height?: number; noise?: number }} [options]
 */
export function scriptedDetections(view, which, options = {}) {
  return perform(view, tracksFor(view, planFor(which), options.width ?? defaultSize(view)[0], options.height ?? defaultSize(view)[1]), options);
}

/**
 * The same, after hands.js: what the ritual receives. Call it with rising times.
 * @param {View} view @param {string} which one of SCRIPTS[view]
 * @param {{ width?: number; height?: number; noise?: number }} [options]
 * @returns {(t: number) => Hand[]}
 */
export function scriptedHands(view, which, options) {
  const detect = scriptedDetections(view, which, options);
  let hands = createHands(view), last = -Infinity;
  return (t) => {
    if (t < last) hands = createHands(view);
    last = t;
    return hands.update(detect(t), t, false); // scripted hands always come with the right names, so none is ever renamed
  };
}
