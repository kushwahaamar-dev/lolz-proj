// @ts-check
import test from "node:test";
import assert from "node:assert/strict";
import { createHands } from "../src/hands.js";
import { createRitual, TIMES } from "../src/ritual.js";
import { perform } from "../src/script.js";

/** @typedef {import("../src/types").Detection} Detection */
/** @typedef {import("../src/types").View} View */
/** @typedef {import("../src/types").Side} Side */

/** @param {number} seed */
function rng(seed) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

const POSES = ["two", "two", "two", "vee", "crossed", "open", "open", "fist", "three", "half-ring"];

/** A random performance: hands that mostly try to do the ritual, badly. @param {View} view @param {() => number} r */
function randomTracks(view, r) {
  const cx = view === "mirror" ? 0.89 : 0.5;
  const size = view === "mirror" ? 0.2 : 0.3;
  const touching = r() < 0.6;
  /** @type {import("../src/script.js").Track[]} */
  const tracks = [];
  for (const side of /** @type {Side[]} */ (view === "mirror" ? ["left", "right"] : ["right"])) {
    /** @type {import("../src/script.js").Key[]} */ const keys = [];
    let t = r() * 600;
    const dir = side === "left" ? -1 : 1;
    let pose = "two";
    for (let i = 0; i < 14; i++) {
      pose = r() < 0.25 ? pose : POSES[Math.floor(r() * POSES.length)];
      const spread = touching ? 0.035 + (i < 3 ? r() * 0.6 : 0) : r() * 0.7;
      keys.push({
        t, pose, size: size * (0.7 + r() * 0.6),
        tip: view === "mirror" ? [cx + dir * spread, 0.45 + r() * 0.2] : [cx + (r() - 0.5) * 0.1, 0.45 + r() * 0.2],
        roll: (r() - 0.5) * 70 + (view === "mirror" ? -dir * 15 : 0), pitch: (r() - 0.5) * 110,
      });
      t += 150 + r() * 1300;
    }
    /** @type {[number, number][]} */ const lost = [];
    for (let i = 0; i < 3; i++) if (r() < 0.6) { const a = r() * 6000; lost.push([a, a + 20 + r() * 700]); }
    tracks.push({ side, keys, lost, seed: Math.floor(r() * 1e6) });
  }
  return tracks;
}

/** @param {() => number} r @returns {Detection["hands"][number]} */
function garbageHand(r) {
  const p = () => ({ x: r() * 2, y: r(), z: (r() - 0.5) * 0.3 });
  const points = Array.from({ length: 21 }, p);
  const degenerate = r() < 0.2;
  return {
    label: r() < 0.5 ? "left" : "right", score: r(),
    points: degenerate ? points.map(() => ({ x: 0.5, y: 0.5, z: 0 })) : points,
    world: r() < 0.5 ? [] : Array.from({ length: 21 }, () => ({ x: (r() - 0.5) * 0.2, y: (r() - 0.5) * 0.2, z: (r() - 0.5) * 0.2 })),
  };
}

const RUNS = 120, FRAMES = 200;
let frames = 0, purples = 0, releases = 0, cases = 0;

for (const view of /** @type {View[]} */ (["mirror", "window"])) {
  test(`${view}: random detections never throw, and nothing fires without a 400 ms held pose`, () => {
    for (let run = 0; run < RUNS; run++) {
      const r = rng(1000 + run * 7 + (view === "mirror" ? 0 : 50000));
      const source = perform(view, randomTracks(view, r), {
        noise: r() * 0.04,
        label: (side, t) => (Math.sin(t * 12.9898 + run) * 43758.5453 % 1 > 0.85 ? (side === "left" ? "right" : "left") : side),
      });
      const hands = createHands(view), ritual = createRitual(view);
      let t = r() * 100, last = t;
      let alive = false, carried = false, held = 0, eligible = false, lastRelease = -1e9;
      for (let i = 0; i < FRAMES; i++) {
        t += 8 + r() * 62;
        const dt = Math.min(t - last, TIMES.maxStep);
        last = t;
        let detection = source(t);
        const dice = r();
        if (dice < 0.05) detection = { t, hands: [garbageHand(r), garbageHand(r)].slice(0, Math.floor(r() * 3)) };
        else if (dice < 0.08) detection = null;
        frames++;
        const scene = ritual.step(hands.update(detection, t, carried), t);
        carried = scene.phase === "holding";
        const carrier = view === "window" ? scene.hands[0] : scene.hands.find((h) => h.side === "right");

        // an independent count of how long Purple has been held in a clear pose
        /** @type {boolean} */ const couldGo = eligible;
        if (!scene.purple && !scene.happened.includes("release") || !carrier) { held = 0; eligible = false; }
        else if (carrier.unseen === 0) {
          if (carrier.pose === "two") { held += dt; if (held >= TIMES.hold) eligible = true; }
          else if (carrier.pose === "vee" || carrier.pose === "other") held = 0;
        }
        for (const what of scene.happened) {
          if (what === "purple") { alive = true; purples++; held = 0; eligible = false; }
          if (what === "lost") alive = false;
          if (what === "release") {
            assert.ok(alive, "a release without a Purple");
            assert.ok(carrier && carrier.unseen === 0, "released on a hand that was not seen");
            assert.ok(couldGo, `released before a 400 ms clear pose (run ${run}, t ${Math.round(t)})`);
            assert.ok(t - lastRelease > TIMES.heal / 3, "two releases too close together");
            lastRelease = t; alive = false; releases++;
          }
        }
        if (scene.releasable) assert.ok(scene.purple);
        if (scene.ready) assert.ok(scene.purple && scene.releasable);
        if (scene.shot) assert.ok(!scene.purple || scene.phase === "holding");
        assert.ok(scene.joined >= 0 && scene.joined <= 1);
        for (const f of [scene.blue, scene.red, scene.purple]) if (f) assert.ok(Number.isFinite(f.x) && Number.isFinite(f.y) && Number.isFinite(f.r) && f.power >= 0 && f.power <= 1);
        assert.ok(scene.hands.length <= (view === "mirror" ? 2 : 1));
      }
      cases++;
    }
  });
}

test("the random runs reached Purple and let it go, so the checks above had something to check", () => {
  assert.ok(frames >= 20000, `${frames} detections`);
  assert.ok(purples >= 20, `${purples} Purples`);
  assert.ok(releases >= 5, `${releases} releases`);
  assert.equal(cases, RUNS * 2);
  console.log(`fuzz: ${frames} detections, ${purples} Purples, ${releases} releases`);
});
