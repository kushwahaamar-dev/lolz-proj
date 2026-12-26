// @ts-check
// The ritual: hands in, scene out. No browser, no clock of its own; it only knows the times it is given, in
// milliseconds, so it behaves the same at 30, 60 and 120 steps a second.
//
// mirror: left hand two fingers is Blue, right hand two fingers is Red, bring the fingertips together, Purple settles
//         on the right hand.
// window: one hand. Index fingertip is Blue, middle fingertip is Red, close the V and they join.
//
// Purple goes only after 400 ms of a clear two-finger pose, and then only when the hand opens, or when crossed fingers
// are uncrossed. Losing the hand never fires it.
import { clamp01 } from "./math.js";

/** @typedef {import("./types").Hand} Hand */
/** @typedef {import("./types").Scene} Scene */
/** @typedef {import("./types").Force} Force */
/** @typedef {import("./types").Shot} Shot */
/** @typedef {import("./types").Disc} Disc */
/** @typedef {import("./types").Point3} Point3 */
/** @typedef {import("./types").Happening} Happening */
/** @typedef {import("./types").View} View */

export const TIMES = {
  rise: 400,       // a force reaches full power this long after the pose appears
  fade: 250,       // and takes this long to go when it does not
  impact: 250,     // from the fingertips meeting to Purple
  hold: 400,       // a clear pose this long before Purple can go
  armed: 150,      // crossed this long before uncrossing counts
  uncross: 70,     // uncrossed this long before it fires
  open: 80,        // open hand this long before it fires
  wrongPose: 350,  // a pose that is none of the above this long drops Purple
  lost: 500,       // no hand this long drops Purple
  heal: 3000,      // from landing to the room being whole
  asOne: 3000,     // two hands that met may be seen as one for this long
  maxStep: 100,    // longest slice of time one step may count
  gap: 250,        // a step this long after the last one is a hole in time
};
const PURPLE_R = 0.16;
const SETTLE = 110; // Purple glides to the hand with this time constant

/**
 * Where the join starts and ends, as the gap between index and middle fingertips (window) or between the two hands'
 * fingertips (mirror), in hand sizes. In window, 87 real V signs measured 0.42 to 1.13 and 87 real closed two-finger
 * hands 0.11 to 0.39, one in twenty of them above 0.3. So `near` counts as closed for everybody, and after a wide V a
 * little over half of that V does too, up to `loose`.
 * @type {Record<View, { far: number; near: number; loose: number }>}
 */
export const REACH = { mirror: { far: 3, near: 0.5, loose: 0.5 }, window: { far: 0.6, near: 0.3, loose: 0.4 } };
/** Fingers that have closed count as closed until they are this much further apart than closing took, in hand sizes. */
const SLACK = 0.08;
/** Gaps between the two hands, in hand sizes: from `meeting` on the camera may see them as one, within `touching` it may misread their fingers. */
const CLOSE = { meeting: 1.2, touching: 0.8 };

const CALLS = new Set(["two", "vee"]);
/** @param {{x:number;y:number}} a @param {{x:number;y:number}} b */ const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
/** @param {number} x */ const smooth = (x) => { const u = clamp01(x); return u * u * (3 - 2 * u); };

/**
 * @typedef {object} Call a force that is on, or fading out
 * @property {number} power
 * @property {number} born
 * @property {number} x
 * @property {number} y
 * @property {number} size
 * @property {boolean} on
 */

/**
 * @param {View} view
 * @param {() => { w: number; h: number }} [extent] the size of the view in units, the short side being 1
 * @returns {{ step(hands: Hand[], t: number): Scene }}
 */
export function createRitual(view, extent = () => (view === "mirror" ? { w: 16 / 9, h: 1 } : { w: 1, h: 16 / 9 })) {
  const reach = REACH[view];
  /** @type {Call | null} */ let blue = null;
  /** @type {Call | null} */ let red = null;
  let joined = 0;
  // the V has to be seen open before it can close: a hand that is raised already closed, or left closed after a release, does nothing
  let needApart = view === "window";
  let impactAt = -1;
  let peakGap = 0;
  /** @type {Force | null} */ let purple = null;
  let purpleTarget = { x: 0, y: 0 };
  /** @type {Shot | null} */ let shot = null;
  let lastT = -1;
  let lastSeen = -1;
  let heldFor = 0, eligible = false, armed = false, crossedFor = 0, uncrossedFor = 0, openFor = 0, otherFor = 0, twoFor = 0;
  /** @type {{ t: number; aim: Point3 }[]} */ let samples = [];
  /** @type {Point3 | null} */ let frozen = null;
  let aim = /** @type {Point3} */ ({ x: 0, y: -1, z: 0 });
  /** @type {import("./types").Pose | null} */ let prev = null;
  let landed = false;
  /** Where the two hands met, and when they were last seen as two. @type {{ x: number; y: number; size: number; t: number } | null} */ let meeting = null;
  let nearest = Infinity;
  let asOne = false;

  const resetHold = () => { heldFor = 0; eligible = false; armed = false; crossedFor = 0; uncrossedFor = 0; openFor = 0; otherFor = 0; twoFor = 0; frozen = null; samples = []; prev = null; };

  /** @param {Hand[]} hands @param {import("./types").Side} side */
  const handOf = (hands, side) => (view === "window" ? hands[0] : hands.find((h) => h.side === side)) ?? null;

  /** Which part of a hand carries each force. @param {Hand} h @param {"blue" | "red"} which */
  const anchor = (h, which) => (view === "window" ? (which === "blue" ? h.index : h.middle) : h.tip);

  /**
   * True while two hands that came together are seen as one hand, or with fingers that cannot be right. The hand model does
   * that where hands touch, so it counts as touching. Hands that were moving apart do not count. Once the right hand has
   * been seen clearly with Purple on it, its fingers are believed again.
   * @param {Hand | null} left @param {Hand | null} right @param {number} dt @param {number} t
   */
  function seenAsOne(left, right, dt, t) {
    if (view === "window") return false;
    if (left && right) {
      if (left.unseen > 0 || right.unseen > 0) return asOne; // a frame the camera missed changes nothing
      const size = (left.size + right.size) / 2 || 1, gap = dist(left.tip, right.tip) / size;
      nearest = Math.min(nearest + dt * 0.0006, gap);
      meeting = gap < CLOSE.meeting && gap < nearest + 0.15 ? { x: (left.tip.x + right.tip.x) / 2, y: (left.tip.y + right.tip.y) / 2, size, t } : null;
      const clear = purple ? !asOne || right.pose === "two" : CALLS.has(left.pose) && CALLS.has(right.pose);
      return meeting !== null && gap < CLOSE.touching && !clear;
    }
    const one = left ?? right;
    const clear = purple && right?.unseen === 0 && right.pose === "two";
    if (meeting && (clear || t - meeting.t > TIMES.asOne || (one && dist(one.tip, meeting) > meeting.size))) meeting = null;
    if (!meeting) nearest = Infinity;
    return meeting !== null;
  }

  /**
   * @param {Call | null} call @param {Hand | null} hand @param {"blue" | "red"} which @param {number} dt @param {number} t
   * @param {boolean} allowed @param {Happening[]} happened
   * @returns {Call | null}
   */
  function tend(call, hand, which, dt, t, allowed, happened) {
    if (call && allowed && asOne) { call.on = true; call.power = Math.min(1, call.power + dt / TIMES.rise); return call; }
    const on = allowed && !!hand && CALLS.has(hand.pose);
    if (on && hand) {
      const p = anchor(hand, which);
      if (!call) { call = { power: 0, born: t, x: p.x, y: p.y, size: hand.size, on: true }; happened.push(which); }
      call.on = true;
      call.x = p.x; call.y = p.y; call.size = hand.size;
      call.power = Math.min(1, call.power + dt / TIMES.rise);
    } else if (call) {
      call.on = false;
      call.power -= dt / TIMES.fade;
      if (call.power <= 0) call = null;
    }
    return call;
  }

  /** @param {Call | null} c @returns {Force | null} */
  const forceOf = (c) => (c ? { x: c.x, y: c.y, r: c.size * 0.5 * (0.45 + 0.55 * smooth(c.power)), power: c.power, born: c.born } : null);

  /** The gap between the two fingers at which this person's V counts as closed, in hand sizes. */
  const closed = () => Math.min(Math.max(peakGap * 0.55, reach.near), reach.loose);
  /** @param {Hand} h */
  const fingerGap = (h) => dist(h.index, h.middle) / (h.size || 1);

  /** Drops everything that is being built, quietly. */
  function collapse() {
    blue = null; red = null; purple = null; joined = 0; impactAt = -1; needApart = true; resetHold(); peakGap = 0;
  }

  /** Where Purple would go from `from`, given where the fingers point. @param {Disc} from @param {Hand} hand @param {Point3} a @param {number} far */
  function course(from, hand, a, far) {
    const flat = Math.hypot(a.x, a.y);
    const dir = flat > 0.12 ? { x: a.x / flat, y: a.y / flat } : { x: 0, y: -1 };
    if (a.z > 0.5) return { goes: /** @type {const} */ ("at-camera"), to: { x: from.x, y: from.y, r: far > 1 ? 3 : from.r * 1.6 }, lasts: 900 };
    if (view === "mirror" && a.z > -0.5) {
      return { goes: /** @type {const} */ ("aside"), to: { x: from.x + dir.x * far, y: from.y + dir.y * far, r: from.r * 0.9 }, lasts: 800 };
    }
    // the ball opens in the middle of the picture, never on its edge
    const { w, h } = extent();
    const r = 0.22;
    const keep = (/** @type {number} */ v, /** @type {number} */ size) => Math.min(Math.max(v, size * 0.2 + r * 0.5), size * 0.8 - r * 0.5);
    return { goes: /** @type {const} */ ("away"), to: { x: keep(hand.tip.x + a.x * 0.6, w), y: keep(hand.tip.y + a.y * 0.6, h), r }, lasts: 700 };
  }

  return {
    step(hands, t) {
      /** @type {Happening[]} */
      const happened = [];
      const gap = lastT < 0 ? 0 : t - lastT;
      const dt = Math.min(Math.max(gap, 0), TIMES.maxStep);
      lastT = t;
      if (gap > TIMES.gap) {
        // the page was away: anything half built is stale
        if (gap > TIMES.lost && (purple || blue || red)) { if (purple) happened.push("lost"); collapse(); }
        else resetHold();
      }

      const left = handOf(hands, "left"), right = handOf(hands, "right");
      asOne = seenAsOne(left, right, dt, t);
      // Purple belongs to the right hand. While the two are seen as one, the hand that is seen stands in for it
      const carrier = right ?? (asOne ? left : null);
      const flying = shot !== null && t < shot.born + shot.lasts;

      if (shot && !flying && !landed) { landed = true; happened.push("landed"); }
      if (shot && t >= shot.born + shot.lasts + TIMES.heal) { shot = null; happened.push("healed"); }

      if (!purple) {
        const allowed = !flying;
        blue = tend(blue, left, "blue", dt, t, allowed, happened);
        red = tend(red, right, "red", dt, t, allowed, happened);

        // how close the two are, in hand sizes
        let target = 0;
        if (asOne && blue && red && blue.power === 1 && red.power === 1) target = 1;
        else if (blue && red && blue.on && red.on && left && right) {
          let d, far = reach.far, near = reach.near;
          if (view === "mirror") d = dist(left.tip, right.tip) / ((left.size + right.size) / 2 || 1);
          else {
            d = fingerGap(right);
            // how wide the V was, forgotten slowly, but not while it is closing
            peakGap = Math.max(joined > 0.25 ? peakGap : peakGap - dt * 0.00012, d, 0.4);
            far = Math.min(peakGap, 0.8);
            near = closed();
          }
          target = clamp01((far - d) / (far - near));
          if (needApart) { if (target < 0.5) needApart = false; else target = Math.min(target, 0.97); }
          if (Math.min(blue.power, red.power) < 1) target = Math.min(target, 0.97);
        } else if (!right) peakGap = 0;

        const before = joined;
        joined = target > joined ? Math.min(target, joined + dt * 0.0025) : Math.max(target, joined - dt * 0.0015);
        if (impactAt >= 0 && target < 1 && !(blue && red && blue.on && red.on)) { impactAt = -1; }
        if (impactAt < 0 && joined >= 1 && before < 1) { impactAt = t; happened.push("touch", "impact"); }
        if (impactAt >= 0) {
          joined = 1;
          if (t - impactAt >= TIMES.impact && carrier && (asOne || CALLS.has(carrier.pose)) && blue && red) {
            const mid = view === "mirror" ? { x: (blue.x + red.x) / 2, y: (blue.y + red.y) / 2 } : { x: carrier.tip.x, y: carrier.tip.y };
            purple = { x: mid.x, y: mid.y, r: 0, power: 0, born: t };
            purpleTarget = { x: carrier.tip.x, y: carrier.tip.y };
            happened.push("purple");
            blue = null; red = null; impactAt = -1; resetHold();
            lastSeen = t - carrier.unseen;
            prev = "two";
          }
        }
      } else if (asOne) {
        // the hands are still together and their fingers cannot be told apart: Purple waits, and nothing counts yet
        resetHold();
        if (carrier) { lastSeen = t - carrier.unseen; purpleTarget = { x: carrier.tip.x, y: carrier.tip.y }; }
      } else {
        holding(carrier, dt, t, happened);
      }

      if (purple) {
        purple.power = Math.min(1, purple.power + dt / 600);
        purple.r = PURPLE_R * (0.25 + 0.75 * smooth(purple.power));
        const k = 1 - Math.exp(-dt / SETTLE);
        purple.x += (purpleTarget.x - purple.x) * k;
        purple.y += (purpleTarget.y - purple.y) * k;
      }

      const reopen = needApart && !purple && !!blue && !!red && blue.on && red.on;
      const ready = !!purple && armed;
      const releasable = !!purple && eligible;
      const preview = purple && carrier ? course(purple, carrier, frozen ?? aim, 0.5) : null;
      const phase = shot && t < shot.born + shot.lasts ? "released"
        : purple ? "holding"
          : joined > 0 && blue && red ? "joining"
            : blue || red ? "calling"
              : shot ? "healing" : "looking";
      return {
        t, view, phase, hands,
        blue: forceOf(blue), red: forceOf(red), purple: purple ? { ...purple } : null,
        joined, reopen, asOne, aim: preview ? { ...preview.to } : null, ready, releasable,
        shot: shot ? { from: shot.from, to: shot.to, born: shot.born, lasts: shot.lasts, goes: shot.goes } : null,
        happened,
      };
    },
  };

  /** The held Purple: counting the hold, watching for the two ways of letting go. @param {Hand | null} hand @param {number} dt @param {number} t @param {Happening[]} happened */
  function holding(hand, dt, t, happened) {
    if (!purple) return;
    if (!hand) {
      resetHold();
      if (t - lastSeen >= TIMES.lost) { happened.push("lost"); collapse(); }
      return;
    }
    lastSeen = t - hand.unseen;
    purpleTarget = { x: hand.tip.x, y: hand.tip.y };
    // a frame the camera missed changes nothing and counts for nothing
    if (hand.unseen > 0) return;
    // the pose reader goes by the knuckles, and on narrow ones it can call closed fingers a V. They closed, so they are together
    const pose = hand.pose === "vee" && view === "window" && !armed && fingerGap(hand) < closed() + SLACK ? "two" : hand.pose;

    if (pose === "two") {
      if (prev !== "two" && prev !== "crossed" && !armed) { heldFor = 0; eligible = false; }
      samples.push({ t, aim: hand.aim });
      while (samples.length && t - samples[0].t > 600) samples.shift();
      if (!frozen) aim = hand.aim;
      crossedFor = 0; otherFor = 0; openFor = 0;
      twoFor += dt;
      if (armed) {
        uncrossedFor += dt;
        if (uncrossedFor >= TIMES.uncross) return release(hand, t, happened);
      } else {
        heldFor += dt;
        if (heldFor >= TIMES.hold) eligible = true;
        if (twoFor >= 150) frozen = null;
      }
    } else {
      if (prev === "two") frozen = freeze(t, hand);
      twoFor = 0;
      if (pose === "crossed") {
        otherFor = 0; openFor = 0; uncrossedFor = 0;
        if (eligible) {
          crossedFor += dt;
          if (!armed && crossedFor >= TIMES.armed) { armed = true; happened.push("ready"); }
        } else { heldFor = 0; crossedFor = 0; }
      } else if (pose === "open" && (eligible || armed)) {
        otherFor = 0;
        openFor += dt;
        if (openFor >= TIMES.open) return release(hand, t, happened);
      } else if (pose === "vee" && armed) {
        otherFor = 0;
        uncrossedFor += dt;
        if (uncrossedFor >= TIMES.uncross) return release(hand, t, happened);
      } else {
        // some other pose is allowed for a moment: it is the way from two fingers to an open hand
        openFor = 0; uncrossedFor = 0;
        if (!eligible && !armed) heldFor = 0;
        otherFor += dt;
        if (otherFor >= TIMES.wrongPose) { happened.push("lost", "wrong"); collapse(); return; }
      }
    }
    prev = pose;
  }

  /** The aim from a moment before the pose changed. @param {number} t @param {Hand} hand */
  function freeze(t, hand) {
    let pick = samples.length ? samples[0].aim : hand.aim;
    for (const s of samples) if (t - s.t >= 120) pick = s.aim;
    return pick;
  }

  /** @param {Hand} hand @param {number} t @param {Happening[]} happened */
  function release(hand, t, happened) {
    if (!purple) return;
    const a = frozen ?? aim;
    const from = { x: purple.x, y: purple.y, r: purple.r };
    const c = course(from, hand, a, 2.5);
    shot = { from, to: c.to, born: t, lasts: c.lasts, goes: c.goes };
    landed = false;
    happened.push("release");
    purple = null; joined = 0; needApart = true; resetHold();
  }
}
