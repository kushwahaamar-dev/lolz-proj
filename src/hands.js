// @ts-check
// Turns what the hand model says into hands the ritual can trust: smooth, named left or right by where they were a
// moment ago, with a pose that does not flicker. Everything is measured in milliseconds and in hand sizes.

/** @typedef {import("./types").Detection} Detection */
/** @typedef {import("./types").Hand} Hand */
/** @typedef {import("./types").Pose} Pose */
/** @typedef {import("./types").Point3} Point3 */
/** @typedef {import("./types").Side} Side */
/** @typedef {import("./types").View} View */

/** Milliseconds: how long a hand is kept, frozen, after the camera stops seeing it, how long a new pose must last to be reported, and the time constant of the smoothing on the crossed and V measures. An object so the evals can sweep them. */
export const LIMITS = { grace: 300, debounce: 50, settle: 120 };
const FORGET = 700;       // how long a side remembers where its hand was
const TOGETHER = 200;     // both hands seen this long, apart from each other, before their names go with them when they cross
const DOUBT = 300;        // time constant of the average that says whether the model agrees with the name of a lone hand
const MIN_SCORE = 0.4;

/** One Euro filter settings, read from the table that test/tune.js prints for the jitter measured in evals/hands. Speed is in hand sizes per second. */
export const FILTER = { minCutoff: 0.3, beta: 1.5, derivativeCutoff: 2 };

// Finger bones in the model's numbering: knuckle, two joints, tip.
const FINGERS = /** @type {const} */ ({
  thumb: [1, 2, 3, 4], index: [5, 6, 7, 8], middle: [9, 10, 11, 12], ring: [13, 14, 15, 16], little: [17, 18, 19, 20],
});
// A finger counts as straight when tip-to-knuckle is this much of the bone length. Entering needs more than leaving.
export const STRAIGHT = { enter: 0.9, leave: 0.78, thumbEnter: 0.88, thumbLeave: 0.76 };
// Gap between the two fingertips divided by the gap between their knuckles.
export const VEE = { enter: 1.75, leave: 1.45 };
// Crossed fingers: a weighted sum of how far the middle finger sits to the side of the index at its tip, last joint and
// middle joint (knuckle gaps), and of the gap between the tips. Fitted on real hands in evals/hands, then `enter` was raised from the 1% false alarm point (0.93) to 2: under the measured noise a stretch of heavy jitter read as crossed about once in 1000 runs, and that let the ritual go early. Entering needs more than leaving.
// An open hand keeps the thumb tip this many knuckle gaps from the index tip. The OK sign and a loose curl do not.
export const OPEN_THUMB_GAP = 2.5;
export const CROSS = { bias: 6.72, tip: -3.01, dip: -3.22, pip: -5.81, gap: 2.09, enter: 2, leave: 1 };

/**
 * How the index and middle fingers lie against each other, in knuckle gaps: sideways offset of the middle finger from the
 * index at the tip, last joint and middle joint, the distance between the two tips, and the distance from thumb tip to
 * index tip.
 * @param {Point3[]} g
 */
export function spread(g) {
  const knuckle = dist3(g[5], g[9]) || 1e-6;
  const ux = (g[9].x - g[5].x) / knuckle, uy = (g[9].y - g[5].y) / knuckle, uz = (g[9].z - g[5].z) / knuckle;
  const side = (/** @type {number} */ a, /** @type {number} */ b) => ((g[b].x - g[a].x) * ux + (g[b].y - g[a].y) * uy + (g[b].z - g[a].z) * uz) / knuckle;
  return { tip: side(8, 12), dip: side(7, 11), pip: side(6, 10), gap: dist3(g[8], g[12]) / knuckle, thumb: dist3(g[4], g[8]) / knuckle };
}

/** @param {number} dt seconds @param {number} cutoff Hz */
const alpha = (dt, cutoff) => 1 / (1 + 1 / (2 * Math.PI * cutoff) / dt);

export class OneEuro {
  constructor() { this.t = -1; this.x = 0; this.dx = 0; }
  reset() { this.t = -1; }
  /** @param {number} v @param {number} t ms @param {number} scale one hand size in the unit of v */
  next(v, t, scale) {
    if (this.t < 0) { this.t = t; this.x = v; this.dx = 0; return v; }
    const dt = Math.max(t - this.t, 1) / 1000;
    this.t = t;
    const speed = (v - this.x) / dt / scale;
    this.dx += alpha(dt, FILTER.derivativeCutoff) * (speed - this.dx);
    this.x += alpha(dt, FILTER.minCutoff + FILTER.beta * Math.abs(this.dx)) * (v - this.x);
    return this.x;
  }
}

/** @typedef {{ x: OneEuro; y: OneEuro; z: OneEuro }} Bank */
const makeBank = () => ({ x: new OneEuro(), y: new OneEuro(), z: new OneEuro() });

/** @param {Point3[]} pts */
const palmOf = (pts) => {
  let x = 0, y = 0;
  for (const i of [0, 5, 9, 13, 17]) { x += pts[i].x; y += pts[i].y; }
  return { x: x / 5, y: y / 5 };
};
/** @param {Point3} a @param {Point3} b */
const dist3 = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
/** @param {{x:number;y:number}} a @param {{x:number;y:number}} b */
const dist2 = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

/**
 * Everything the filters and thresholds remember about one side.
 * @typedef {object} Slot
 * @property {Side} side
 * @property {boolean} live a hand is being followed
 * @property {number} seen time of the last real detection
 * @property {{x:number;y:number}} last palm position at that time, kept for FORGET ms
 * @property {Bank[]} points
 * @property {Bank[]} world
 * @property {Record<keyof typeof FINGERS, boolean>} straight
 * @property {boolean} vee
 * @property {boolean} crossed
 * @property {{ cross: number; gap: number; t: number }} measure smoothed crossing score and tip gap
 * @property {Pose} pose reported pose
 * @property {Pose} candidate
 * @property {number} candidateSince
 * @property {Hand | null} hand
 * @property {import("./types").Point3} aim
 * @property {number} agree how much the model has agreed with this side's name lately, 1 always to -1 never
 */
/** @param {Side} side @returns {Slot} */
const makeSlot = (side) => ({
  side, live: false, seen: -1e9, last: { x: 0, y: 0 },
  points: Array.from({ length: 21 }, makeBank), world: Array.from({ length: 21 }, makeBank),
  straight: { thumb: false, index: false, middle: false, ring: false, little: false },
  vee: false, crossed: false, measure: { cross: 0, gap: 0, t: -1 }, pose: "other", candidate: "other", candidateSince: 0, hand: null, aim: { x: 0, y: -1, z: 0 }, agree: 1,
});

/** @param {Slot} s */
const forget = (s) => {
  s.live = false;
  for (const b of [...s.points, ...s.world]) { b.x.reset(); b.y.reset(); b.z.reset(); }
  s.straight = { thumb: false, index: false, middle: false, ring: false, little: false };
  s.vee = false; s.crossed = false; s.measure.t = -1; s.pose = "other"; s.candidate = "other"; s.agree = 1;
};

/**
 * `held` says that a hand is carrying Purple: until it is gone no hand changes its name.
 * @param {View} view
 * @returns {{ update(detection: Detection | null, t: number, held?: boolean): Hand[] }}
 */
export function createHands(view) {
  const slots = view === "mirror" ? [makeSlot("left"), makeSlot("right")] : [makeSlot("right")];
  let together = 0, lastT = 0;

  /** The two sides change names, and all that is remembered about each hand goes with it. */
  function trade() {
    slots.reverse();
    slots[0].side = "left"; slots[1].side = "right";
    for (const s of slots) s.agree = 1;
  }

  /** @param {Detection["hands"][number]} d @param {Slot} s @param {number} t */
  function cost(d, s, t) {
    const remembered = t - s.seen < FORGET;
    // a side with no past is worth about a hand's reach of travel; the model's label only breaks ties
    if (!remembered) return 1.2 + (d.label === s.side ? 0 : 0.5);
    const size = dist2(d.points[0], d.points[9]) || 0.1;
    return dist2(palmOf(d.points), s.last) / size;
  }

  /** @param {Detection["hands"]} dets @param {number} t @param {number} dt @param {boolean} held @returns {(Detection["hands"][number] | null)[]} one per slot */
  function assign(dets, t, dt, held) {
    if (view === "window") {
      const mem = slots[0].live || t - slots[0].seen < FORGET;
      let best = null, bestScore = -1;
      for (const d of dets) {
        const size = dist2(d.points[0], d.points[9]);
        const score = mem ? 1 / (0.05 + dist2(palmOf(d.points), slots[0].last)) : d.score * size;
        if (score > bestScore) { best = d; bestScore = score; }
      }
      return [best];
    }
    if (dets.length === 0) return [null, null];
    if (dets.length === 1) {
      const d = dets[0];
      let i = cost(d, slots[0], t) < cost(d, slots[1], t) ? 0 : 1;
      // A hand alone has nothing but the model's word for which one it is. One picture is wrong now and then, half a second is not.
      if (!held && slots[i].live && t - slots[1 - i].seen >= FORGET) {
        slots[i].agree += (1 - Math.exp(-dt / DOUBT)) * ((d.label === slots[i].side ? 1 : -1) - slots[i].agree);
        if (slots[i].agree < -0.5) { trade(); i = 1 - i; }
      }
      return i === 0 ? [d, null] : [null, d];
    }
    const [a, b] = dets;
    const [l, r] = palmOf(a.points).x <= palmOf(b.points).x ? [a, b] : [b, a];
    const asSeen = cost(l, slots[0], t) + cost(r, slots[1], t), otherWay = cost(r, slots[0], t) + cost(l, slots[1], t);
    if (asSeen <= otherWay + 0.1) return [l, r];
    // They are the other way round from what was remembered. Hands that were both in view have crossed, and keep their names.
    // If one has only just come up, the names were a guess, and the hand further left is the left one.
    if (held ? t - slots[1].seen < FORGET : together >= TOGETHER) return [r, l];
    trade();
    return [l, r];
  }

  /** @param {Detection["hands"][number]} h */
  const sizeOf = (h) => dist2(h.points[0], h.points[9]);

  /**
   * The model sometimes reports one hand twice, the second time badly: on top of the first, or tiny and beside it. Two
   * hands of one person have their palms almost a hand size apart even when the fingertips touch.
   * @param {Detection["hands"][number]} a @param {Detection["hands"][number]} b
   */
  function isGhost(a, b) {
    const big = Math.max(sizeOf(a), sizeOf(b)) || 0.1, small = Math.min(sizeOf(a), sizeOf(b));
    const palms = dist2(palmOf(a.points), palmOf(b.points)) / big;
    const apart = a.points.reduce((sum, p, i) => sum + dist2(p, b.points[i]), 0) / 21 / big;
    return palms < 0.45 || apart < 0.45 || (small < 0.45 * big && palms < 1.3);
  }

  /** One of each pair of the same hand is kept: the surer one, or the whole one when the other is tiny. @param {Detection["hands"]} hands */
  function dedupe(hands) {
    const good = hands.filter((h) => h.score >= MIN_SCORE && h.points.length === 21).sort((p, q) => q.score - p.score);
    const kept = /** @type {typeof good} */ ([]);
    for (const h of good) {
      const i = kept.findIndex((k) => isGhost(k, h));
      if (i < 0) kept.push(h);
      else if (sizeOf(kept[i]) < 0.45 * sizeOf(h)) kept[i] = h;
    }
    // the one-hand view picks among all of them by where its hand was, so two people cannot swap it
    return view === "window" ? kept : kept.slice(0, slots.length);
  }

  /** @param {Slot} s @param {Detection["hands"][number]} d @param {number} t @returns {Hand} */
  function follow(s, d, t) {
    if (!s.live || t - s.seen > LIMITS.grace + 100) forget(s);
    s.live = true;
    const rawSize = dist2(d.points[0], d.points[9]) || 0.1;
    const useWorld = d.world.length === 21;
    const worldSize = useWorld ? dist3(d.world[0], d.world[9]) || 0.1 : 0.1;
    const pts = d.points.map((p, i) => ({
      x: s.points[i].x.next(p.x, t, rawSize), y: s.points[i].y.next(p.y, t, rawSize), z: s.points[i].z.next(p.z, t, rawSize),
    }));
    const geo = useWorld
      ? d.world.map((p, i) => ({
        x: s.world[i].x.next(p.x, t, worldSize), y: s.world[i].y.next(p.y, t, worldSize), z: s.world[i].z.next(p.z, t, worldSize),
      }))
      : pts;
    s.seen = t;
    s.last = palmOf(pts);
    return describe(s, pts, geo, useWorld, t);
  }

  /** @param {Slot} s @param {Point3[]} pts @param {Point3[]} geo @param {boolean} metric @param {number} t @returns {Hand} */
  function describe(s, pts, geo, metric, t) {
    for (const k of /** @type {(keyof typeof FINGERS)[]} */ (Object.keys(FINGERS))) {
      const [a, b, c, e] = FINGERS[k];
      const bones = dist3(geo[a], geo[b]) + dist3(geo[b], geo[c]) + dist3(geo[c], geo[e]);
      const ratio = bones > 0 ? dist3(geo[a], geo[e]) / bones : 0;
      const th = k === "thumb" ? [STRAIGHT.thumbEnter, STRAIGHT.thumbLeave] : [STRAIGHT.enter, STRAIGHT.leave];
      s.straight[k] = ratio >= th[s.straight[k] ? 1 : 0];
    }
    // Where the fingers cross or part is read from the picture, where it can be seen. The straightness of a finger uses
    // metres when the model gave them.
    const f = spread(pts);
    const c = CROSS;
    const raw = c.bias + c.tip * f.tip + c.dip * f.dip + c.pip * f.pip + c.gap * f.gap;
    // one picture of two fingers is a noisy thing to decide on, so the two measures that pick the pose are smoothed
    const m = s.measure;
    const k = m.t < 0 ? 1 : 1 - Math.exp(-(t - m.t) / LIMITS.settle);
    m.cross += k * (raw - m.cross); m.gap += k * (f.gap - m.gap); m.t = t;
    s.vee = m.gap >= VEE[s.vee ? "leave" : "enter"];
    s.crossed = m.cross >= c[s.crossed ? "leave" : "enter"];

    const st = s.straight;
    /** @type {Pose} */
    let pose = "other";
    if (st.index && st.middle && !st.ring && !st.little) pose = s.crossed ? "crossed" : s.vee ? "vee" : "two";
    else if (st.index && st.middle && st.ring && st.little && f.thumb >= OPEN_THUMB_GAP) pose = "open";
    if (!s.hand) { s.pose = pose; s.candidate = pose; s.candidateSince = t; }
    else if (pose !== s.candidate) { s.candidate = pose; s.candidateSince = t; }
    if (s.candidate !== s.pose && t - s.candidateSince >= LIMITS.debounce) s.pose = s.candidate;

    const size = dist2(pts[0], pts[9]);
    s.aim = aimOf(pts, geo, metric, s.aim, st);
    return {
      side: s.side, pose: s.pose, straight: { ...st },
      points: pts.map((p) => ({ x: p.x, y: p.y })),
      palm: palmOf(pts), index: { x: pts[8].x, y: pts[8].y }, middle: { x: pts[12].x, y: pts[12].y },
      tip: { x: (pts[8].x + pts[12].x) / 2, y: (pts[8].y + pts[12].y) / 2 },
      size, aim: s.aim, unseen: 0,
    };
  }

  return {
    update(detection, t, held = false) {
      const dt = Math.min(Math.max(t - lastT, 0), 100);
      lastT = t;
      const dets = detection ? dedupe(detection.hands) : [];
      const chosen = assign(dets, t, dt, held);
      if (chosen[0] && chosen[1]) together += dt;
      else if (slots.some((s) => t - s.seen >= FORGET)) together = 0;
      /** @type {Hand[]} */
      const out = [];
      slots.forEach((s, i) => {
        const d = chosen[i];
        if (d) s.hand = follow(s, d, t);
        else if (s.hand && t - s.seen <= LIMITS.grace) s.hand = { ...s.hand, unseen: t - s.seen };
        else { s.hand = null; if (s.live) forget(s); }
        if (s.hand) out.push(s.hand);
      });
      return out;
    },
  };
}

/**
 * Unit vector along the index and middle fingers, z towards the camera. Uses metres when there are any. Without them
 * the length that is missing from the picture says how far the fingers point along the view, and the model's own z says
 * which way.
 * Only fingers that are straight count: a curled middle finger points at the palm, not where the hand points.
 * @param {Point3[]} pts @param {Point3[]} geo @param {boolean} metric @param {Point3} previous @param {Slot["straight"]} straight
 * @returns {Point3}
 */
function aimOf(pts, geo, metric, previous, straight) {
  const mean = (/** @type {Point3[]} */ g, /** @type {number} */ i, /** @type {number} */ j) => ({
    x: (g[i].x + g[j].x) / 2, y: (g[i].y + g[j].y) / 2, z: (g[i].z + g[j].z) / 2,
  });
  const only = straight.index !== straight.middle;
  const [a, b] = only ? (straight.index ? [5, 8] : [9, 12]) : [-1, -1];
  const from = only ? geo[a] : mean(geo, 5, 9), to = only ? geo[b] : mean(geo, 8, 12);
  let x = to.x - from.x, y = to.y - from.y, z = -(to.z - from.z);
  if (!metric) {
    const flat = Math.hypot(x, y);
    // the knuckle line does not shorten when the fingers tip towards or away from the camera; the fingers are about 1.4
    // of it long, and the first 8% of shortening is just the shape of a hand
    const reach = 1.4 * 0.92 * dist2(pts[5], pts[17]);
    const along = Math.min(1, flat / Math.max(reach, 1e-6));
    const depth = Math.sqrt(1 - along * along);
    const dir = Math.hypot(x, y) > 1e-9 ? [x / Math.hypot(x, y), y / Math.hypot(x, y)] : [0, -1];
    return { x: dir[0] * along, y: dir[1] * along, z: (z < 0 ? -1 : 1) * depth };
  }
  const len = Math.hypot(x, y, z);
  if (len < 1e-9) return previous;
  const flat = Math.hypot(x, y);
  // the model's depth is the weak part: a finger lying across the picture often comes out leaning towards the camera. A finger
  // that really points at the camera also looks short in the picture, so the lean counts only as far as that shortening shows.
  const reach = 1.4 * 0.92 * dist2(pts[5], pts[17]);
  const seen = Math.sqrt(1 - Math.min(1, dist2(pts[a < 0 ? 5 : a], pts[b < 0 ? 8 : b]) / Math.max(reach, 1e-6)) ** 2);
  const lean = z / len > seen ? seen : z / len;
  if (flat < 1e-9) return { x: 0, y: -Math.sqrt(1 - lean * lean), z: lean };
  const k = Math.sqrt(1 - lean * lean) / flat;
  return { x: x * k, y: y * k, z: lean };
}
