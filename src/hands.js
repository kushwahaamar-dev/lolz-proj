// @ts-check
// Turns what the hand model says into hands the ritual can trust: smooth, named left or right by where they were a
// moment ago, with a pose that does not flicker. Everything is measured in milliseconds and in hand sizes.

/** @typedef {import("./types").Detection} Detection */
/** @typedef {import("./types").Hand} Hand */
/** @typedef {import("./types").Pose} Pose */
/** @typedef {import("./types").Point3} Point3 */
/** @typedef {import("./types").Side} Side */
/** @typedef {import("./types").View} View */

/** How long a hand is kept, frozen, after the camera stops seeing it. */
export const GRACE = 200;
const FORGET = 700;       // how long a side remembers where its hand was
const MIN_SCORE = 0.4;
const POSE_DEBOUNCE = 50; // a new pose must last this long to be reported

/** One Euro filter settings, tuned in test/filter.test.js. Speed is in hand sizes per second. */
export const FILTER = { minCutoff: 1, beta: 1, derivativeCutoff: 2 };

// Finger bones in the model's numbering: knuckle, two joints, tip.
const FINGERS = /** @type {const} */ ({
  thumb: [1, 2, 3, 4], index: [5, 6, 7, 8], middle: [9, 10, 11, 12], ring: [13, 14, 15, 16], little: [17, 18, 19, 20],
});
// A finger counts as straight when tip-to-knuckle is this much of the bone length. Entering needs more than leaving.
export const STRAIGHT = { enter: 0.9, leave: 0.78, thumbEnter: 0.88, thumbLeave: 0.76 };
// Gap between the two fingertips divided by the gap between their knuckles.
export const VEE = { enter: 1.45, leave: 1.15 };
// Sideways offset of middle tip from index tip, in knuckle gaps. Negative means the fingers are crossed.
export const CROSS = { enter: -0.25, leave: 0.1 };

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
 * @property {Pose} pose reported pose
 * @property {Pose} candidate
 * @property {number} candidateSince
 * @property {Hand | null} hand
 * @property {import("./types").Point3} aim
 */
/** @param {Side} side @returns {Slot} */
const makeSlot = (side) => ({
  side, live: false, seen: -1e9, last: { x: 0, y: 0 },
  points: Array.from({ length: 21 }, makeBank), world: Array.from({ length: 21 }, makeBank),
  straight: { thumb: false, index: false, middle: false, ring: false, little: false },
  vee: false, crossed: false, pose: "other", candidate: "other", candidateSince: 0, hand: null, aim: { x: 0, y: -1, z: 0 },
});

/** @param {Slot} s */
const forget = (s) => {
  s.live = false;
  for (const b of [...s.points, ...s.world]) { b.x.reset(); b.y.reset(); b.z.reset(); }
  s.straight = { thumb: false, index: false, middle: false, ring: false, little: false };
  s.vee = false; s.crossed = false; s.pose = "other"; s.candidate = "other";
};

/**
 * @param {View} view
 * @returns {{ update(detection: Detection | null, t: number): Hand[] }}
 */
export function createHands(view) {
  const slots = view === "mirror" ? [makeSlot("left"), makeSlot("right")] : [makeSlot("right")];

  /** @param {Detection["hands"][number]} d @param {Slot} s @param {number} t */
  function cost(d, s, t) {
    const remembered = t - s.seen < FORGET;
    // a side with no past is worth about a hand's reach of travel; the model's label only breaks ties
    if (!remembered) return 1.2 + (d.label === s.side ? 0 : 0.5);
    const size = dist2(d.points[0], d.points[9]) || 0.1;
    return dist2(palmOf(d.points), s.last) / size;
  }

  /** @param {Detection["hands"]} dets @param {number} t @returns {(Detection["hands"][number] | null)[]} one per slot */
  function assign(dets, t) {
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
      const toLeft = cost(d, slots[0], t), toRight = cost(d, slots[1], t);
      return toLeft < toRight ? [d, null] : [null, d];
    }
    const [a, b] = dets;
    // with no past to go on, the hand further left is the left one, whatever the model called it
    const fresh = t - slots[0].seen >= FORGET && t - slots[1].seen >= FORGET;
    const order = (/** @type {typeof a} */ l, /** @type {typeof a} */ r) => (fresh && palmOf(l.points).x > palmOf(r.points).x ? 2 : 0);
    const ab = cost(a, slots[0], t) + cost(b, slots[1], t) + order(a, b);
    const ba = cost(b, slots[0], t) + cost(a, slots[1], t) + order(b, a);
    return ab <= ba ? [a, b] : [b, a];
  }

  /** The model sometimes reports one hand twice. @param {Detection["hands"]} hands */
  function dedupe(hands) {
    const good = hands.filter((h) => h.score >= MIN_SCORE && h.points.length === 21).sort((p, q) => q.score - p.score);
    const kept = /** @type {typeof good} */ ([]);
    for (const h of good) {
      const size = dist2(h.points[0], h.points[9]) || 0.1;
      if (!kept.some((k) => dist2(palmOf(k.points), palmOf(h.points)) < 0.3 * size)) kept.push(h);
    }
    return kept.slice(0, slots.length);
  }

  /** @param {Slot} s @param {Detection["hands"][number]} d @param {number} t @returns {Hand} */
  function follow(s, d, t) {
    if (!s.live || t - s.seen > GRACE + 100) forget(s);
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
    // Two fingertips against two knuckles, in 3D when the model gave metres.
    const knuckle = dist3(geo[5], geo[9]) || 1e-6;
    const gap = dist3(geo[8], geo[12]) / knuckle;
    const ux = (geo[9].x - geo[5].x) / knuckle, uy = (geo[9].y - geo[5].y) / knuckle, uz = (geo[9].z - geo[5].z) / knuckle;
    const across = ((geo[12].x - geo[8].x) * ux + (geo[12].y - geo[8].y) * uy + (geo[12].z - geo[8].z) * uz) / knuckle;
    s.vee = gap >= VEE[s.vee ? "leave" : "enter"];
    s.crossed = across <= CROSS[s.crossed ? "leave" : "enter"];

    const st = s.straight;
    /** @type {Pose} */
    let pose = "other";
    if (st.index && st.middle && !st.ring && !st.little) pose = s.crossed ? "crossed" : s.vee ? "vee" : "two";
    else if (st.index && st.middle && st.ring && st.little) pose = "open";
    if (!s.hand) { s.pose = pose; s.candidate = pose; s.candidateSince = t; }
    else if (pose !== s.candidate) { s.candidate = pose; s.candidateSince = t; }
    if (s.candidate !== s.pose && t - s.candidateSince >= POSE_DEBOUNCE) s.pose = s.candidate;

    const size = dist2(pts[0], pts[9]);
    s.aim = aimOf(pts, geo, metric, s.aim);
    return {
      side: s.side, pose: s.pose, straight: { ...st },
      points: pts.map((p) => ({ x: p.x, y: p.y })),
      palm: palmOf(pts), index: { x: pts[8].x, y: pts[8].y }, middle: { x: pts[12].x, y: pts[12].y },
      tip: { x: (pts[8].x + pts[12].x) / 2, y: (pts[8].y + pts[12].y) / 2 },
      size, aim: s.aim, unseen: 0,
    };
  }

  return {
    update(detection, t) {
      const dets = detection ? dedupe(detection.hands) : [];
      const chosen = assign(dets, t);
      /** @type {Hand[]} */
      const out = [];
      slots.forEach((s, i) => {
        const d = chosen[i];
        if (d) s.hand = follow(s, d, t);
        else if (s.hand && t - s.seen <= GRACE) s.hand = { ...s.hand, unseen: t - s.seen };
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
 * @param {Point3[]} pts @param {Point3[]} geo @param {boolean} metric @param {Point3} previous
 * @returns {Point3}
 */
function aimOf(pts, geo, metric, previous) {
  const mean = (/** @type {Point3[]} */ g, /** @type {number} */ i, /** @type {number} */ j) => ({
    x: (g[i].x + g[j].x) / 2, y: (g[i].y + g[j].y) / 2, z: (g[i].z + g[j].z) / 2,
  });
  const from = mean(geo, 5, 9), to = mean(geo, 8, 12);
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
  return { x: x / len, y: y / len, z: z / len };
}
