// @ts-check
import test from "node:test";
import assert from "node:assert/strict";
import { createHands, LIMITS } from "../src/hands.js";
import { perform } from "../src/script.js";

/** @typedef {import("../src/types").View} View */
/** @typedef {import("../src/types").Side} Side */

/** A hand held still. @param {View} view @param {Side} side @param {string} pose @param {Partial<import("../src/script.js").Key>} [at] @param {number} [noise] */
const still = (view, side, pose, at = {}, noise = 0) =>
  perform(view, [{ side, keys: [{ t: 0, pose, tip: [view === "mirror" ? 0.9 : 0.5, 0.5], roll: 0, pitch: 0, size: 0.2, ...at }] }], { noise });

/** Runs a source for `ms` at `hz` and returns the last hands. @param {View} view @param {(t: number) => import("../src/types").Detection | null} source */
function settle(view, source, ms = 600, hz = 30) {
  const hands = createHands(view);
  let out = /** @type {ReturnType<typeof hands.update>} */ ([]);
  for (let t = 0; t <= ms; t += 1000 / hz) out = hands.update(source(t), t, false);
  return out;
}

for (const pose of ["two", "vee", "crossed", "open"]) {
  test(`a still ${pose} hand is read as ${pose}, with and without jitter, in both views`, () => {
    for (const view of /** @type {View[]} */ (["mirror", "window"])) {
      for (const noise of [0, 0.02]) {
        for (const side of /** @type {Side[]} */ (["left", "right"])) {
          const [h] = settle(view, still(view, side, pose, {}, noise));
          assert.equal(h.pose, pose, `${view} ${side} noise ${noise}`);
        }
      }
    }
  });
}

test("a fist, three fingers and a pointing finger are all 'other', and the straight fingers are named", () => {
  const [fist] = settle("mirror", still("mirror", "right", "fist"));
  assert.equal(fist.pose, "other");
  assert.deepEqual(Object.values(fist.straight), [false, false, false, false, false]);
  const [three] = settle("mirror", still("mirror", "right", "three"));
  assert.equal(three.pose, "other");
  assert.equal(three.straight.ring, true);
  assert.equal(three.straight.little, false);
  assert.equal(three.straight.index && three.straight.middle, true);
});

test("a finger half bent keeps whatever it was: entering and leaving a pose use different thresholds", () => {
  const dropFrom = (/** @type {string} */ before) => {
    const source = perform("mirror", [{ side: "right", keys: [{ t: 0, pose: before, tip: [0.9, 0.5], size: 0.2 }, { t: 600, pose: before }, { t: 1000, pose: "half-ring" }] }], { noise: 0.02 });
    const hands = createHands("mirror");
    /** @type {string[]} */ const seen = [];
    for (let t = 0; t <= 4000; t += 33) { const [h] = hands.update(source(t), t, false); if (t > 1200) seen.push(h.pose); }
    return seen;
  };
  const fromFolded = dropFrom("two"), fromStraight = dropFrom("three");
  assert.ok(fromFolded.every((p) => p === "two"), "stays two");
  assert.ok(fromStraight.every((p) => p === "other"), "stays three-fingered");
});

test("the pose does not flicker on a noisy hand held at a threshold", () => {
  const hands = createHands("mirror");
  const source = still("mirror", "right", "half-ring", {}, 0.03);
  let changes = 0, last = "";
  for (let t = 0; t <= 6000; t += 16) { const [h] = hands.update(source(t), t, false); if (h.pose !== last) changes++; last = h.pose; }
  assert.ok(changes <= 2, `${changes} changes`);
});

test("sides follow the hands, not the model's labels", () => {
  const swapped = perform("mirror", [
    { side: "left", keys: [{ t: 0, pose: "two", tip: [0.5, 0.5], size: 0.2 }, { t: 3000, tip: [0.7, 0.5] }] },
    { side: "right", keys: [{ t: 0, pose: "two", tip: [1.3, 0.5], size: 0.2 }, { t: 3000, tip: [1.1, 0.5] }] },
  ], { label: (s) => (s === "left" ? "right" : "left") });
  const hands = createHands("mirror");
  for (let t = 0; t <= 3000; t += 33) {
    const out = hands.update(swapped(t), t, false);
    assert.equal(out.length, 2);
    const l = out.find((h) => h.side === "left"), r = out.find((h) => h.side === "right");
    assert.ok(l && r && l.palm.x < r.palm.x, `at ${t}`);
  }
});

test("a label that flips for single frames does not swap the hands", () => {
  const source = perform("mirror", [
    { side: "left", keys: [{ t: 0, pose: "two", tip: [0.5, 0.5], size: 0.2 }] },
    { side: "right", keys: [{ t: 0, pose: "two", tip: [1.3, 0.5], size: 0.2 }] },
  ], { label: (s, t) => (Math.floor(t / 33) % 5 === 0 ? (s === "left" ? "right" : "left") : s) });
  const hands = createHands("mirror");
  for (let t = 0; t <= 2000; t += 33) {
    const out = hands.update(source(t), t, false);
    assert.deepEqual(out.map((h) => h.side), ["left", "right"]);
    assert.ok(out[0].palm.x < out[1].palm.x);
  }
});

test("one hand reported twice is one hand", () => {
  const source = still("mirror", "right", "two");
  const hands = createHands("mirror");
  const d = /** @type {NonNullable<ReturnType<typeof source>>} */ (source(0));
  const twin = { ...d.hands[0], label: /** @type {Side} */ ("left"), score: 0.8, points: d.hands[0].points.map((p) => ({ ...p, x: p.x + 0.004 })) };
  const out = hands.update({ t: 0, hands: [d.hands[0], twin] }, 0, false);
  assert.equal(out.length, 1);
});

test("a lost frame changes nothing; a hand lost longer than the grace is gone", () => {
  const source = still("mirror", "right", "two");
  const hands = createHands("mirror");
  let out = hands.update(source(0), 0, false), seen = 0;
  for (let t = 33; t <= 600; t += 33) { out = hands.update(source(t), t, false); seen = t; }
  const { pose, palm } = out[0];
  let t = seen + 33;
  for (; t - seen <= LIMITS.grace; t += 33) {
    const [h] = hands.update(null, t, false);
    assert.equal(h.pose, pose);
    assert.deepEqual(h.palm, palm);
    assert.equal(h.unseen, t - seen);
  }
  assert.equal(hands.update(null, t, false).length, 0);
  const [back] = hands.update(source(t + 40), t + 40, false);
  assert.equal(back.unseen, 0);
  assert.equal(back.side, "right");
});

test("the aim comes from the metres: towards the camera, sideways and up", () => {
  const aimOf = (/** @type {Partial<import("../src/script.js").Key>} */ at, world = true) => {
    const src = still("mirror", "right", "two", at);
    const hands = createHands("mirror");
    let out = hands.update(null, 0, false);
    for (let t = 0; t <= 400; t += 33) {
      const d = src(t);
      if (d && !world) d.hands[0].world = [];
      out = hands.update(d, t, false);
    }
    return out[0].aim;
  };
  for (const world of [true, false]) {
    const up = aimOf({}, world), at = aimOf({ pitch: 58 }, world), aside = aimOf({ roll: 75 }, world), away = aimOf({ pitch: -40 }, world);
    assert.ok(up.y < -0.8 && Math.abs(up.z) < 0.35, `up ${JSON.stringify(up)}`);
    assert.ok(at.z > 0.5, `at the camera, ${world ? "metres" : "no metres"}: ${at.z}`);
    assert.ok(aside.x > 0.85, `aside ${aside.x}`);
    assert.ok(away.z < (world ? -0.3 : -0.15), `away ${away.z}`);
    for (const a of [up, at, aside, away]) assert.ok(Math.abs(Math.hypot(a.x, a.y, a.z) - 1) < 1e-6);
  }
});

test("the window view follows one hand and keeps to it", () => {
  const source = perform("window", [
    { side: "right", keys: [{ t: 0, pose: "vee", tip: [0.3, 0.5], size: 0.3 }] },
    { side: "left", keys: [{ t: 0, pose: "two", tip: [0.45, 0.8], size: 0.1 }] },
  ]);
  const hands = createHands("window");
  for (let t = 0; t <= 600; t += 33) {
    const out = hands.update(source(t), t, false);
    assert.equal(out.length, 1);
    assert.equal(out[0].pose, "vee");
  }
});

test("garbage in does not throw", () => {
  const hands = createHands("mirror");
  const zero = Array.from({ length: 21 }, () => ({ x: 0, y: 0, z: 0 }));
  hands.update({ t: 0, hands: [{ label: "left", score: 1, points: zero, world: zero }] }, 0, false);
  hands.update({ t: 10, hands: [{ label: "left", score: 1, points: zero.slice(0, 5), world: [] }] }, 10, false);
  hands.update({ t: 5, hands: [] }, 5, false);
  hands.update(null, 5, false);
  assert.ok(true);
});

test("window: with two hands in view, the one that was being followed stays the one, whichever the model scores higher", () => {
  const near = still("window", "right", "two", { tip: [0.5, 0.5] });
  const far = still("window", "right", "two", { tip: [0.85, 0.5], size: 0.3 });
  const hands = createHands("window");
  /** @param {number} t @param {number} scoreNear */
  const both = (t, scoreNear) => {
    const a = near(t), b = far(t);
    if (!a || !b) return null;
    a.hands[0].score = scoreNear; b.hands[0].score = 0.9;
    return { t, hands: [a.hands[0], b.hands[0]] };
  };
  let x = 0;
  for (let t = 0; t <= 600; t += 33) hands.update(near(t), t, false);
  for (let t = 633; t <= 900; t += 33) x = hands.update(both(t, 0.6), t, false)[0].palm.x;
  assert.ok(x < 0.7, `followed the far hand: palm at ${x}`);
});

/** Two raised hands, left and right as the mirror shows them. @param {{ left?: number; right?: number; label?: (s: Side) => Side }} o when each comes up, and what the model calls it */
const raised = (o) => perform("mirror", [
  { side: "left", keys: [{ t: o.left ?? 0, pose: "two", tip: [0.5, 0.5], size: 0.2 }, { t: 4000 }] },
  { side: "right", keys: [{ t: o.right ?? 0, pose: "two", tip: [1.3, 0.5], size: 0.2 }, { t: 4000 }] },
], { label: o.label ?? ((s) => s) });

test("a hand the model called by the wrong name gets its own name when the other one comes up", () => {
  const source = raised({ left: 1000, label: (s) => (s === "left" ? "right" : "left") });
  const hands = createHands("mirror");
  for (let t = 0; t <= 2000; t += 33) {
    const out = hands.update(source(t), t, false);
    if (t <= 1050) continue;
    assert.deepEqual(out.map((h) => h.side), ["left", "right"], `at ${t}`);
    assert.ok(out[0].palm.x < out[1].palm.x, `at ${t}`);
  }
});

test("while a hand carries Purple no other hand takes its name", () => {
  const source = raised({ left: 1000, right: 0 });
  const across = (/** @type {number} */ t) => {
    // the other hand comes up on the far side of the one with Purple
    const d = source(t);
    return d && { ...d, hands: d.hands.map((h) => (h.label === "left" ? { ...h, points: h.points.map((p) => ({ ...p, x: p.x + 1.1 })) } : h)) };
  };
  const hands = createHands("mirror");
  for (let t = 0; t <= 2000; t += 33) {
    const right = hands.update(across(t), t, true).find((h) => h.side === "right");
    assert.ok(right && Math.abs(right.palm.x - 1.3) < 0.15, `at ${t}`);
  }
});

test("a lone hand is renamed when the model keeps disagreeing, not for a picture or two", () => {
  const source = still("mirror", "right", "two");
  const named = (/** @type {(k: number) => boolean} */ wrong) => {
    const hands = createHands("mirror");
    let side = "";
    for (let k = 0; k < 60; k++) {
      const d = /** @type {NonNullable<ReturnType<typeof source>>} */ (source(k * 33));
      side = hands.update({ ...d, hands: d.hands.map((h) => ({ ...h, label: wrong(k) ? "left" : "right" })) }, k * 33, false)[0].side;
    }
    return side;
  };
  assert.equal(named((k) => k < 3), "right", "called left at first, right ever since");
  assert.equal(named((k) => k % 4 === 3), "right", "one picture in four is wrong");
});

test("a tiny second hand beside the first is a ghost", () => {
  const source = still("mirror", "right", "two");
  const d = /** @type {NonNullable<ReturnType<typeof source>>} */ (source(0));
  const real = d.hands[0], palm = real.points[9];
  const ghost = { ...real, label: /** @type {Side} */ ("left"), points: real.points.map((p) => ({ ...p, x: palm.x - 0.15 + (p.x - palm.x) * 0.2, y: palm.y + (p.y - palm.y) * 0.2 })) };
  const out = createHands("mirror").update({ t: 0, hands: [ghost, real] }, 0, false);
  assert.equal(out.length, 1);
  assert.ok(Math.abs(out[0].size - 0.2) < 0.03);
});
