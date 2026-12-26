// What the stage decides from a scene, without a GPU: flashes, the key drawing, the shot's path, the cut.
import test from "node:test";
import assert from "node:assert/strict";
import { createRitual } from "../src/ritual.js";
import { SCRIPTS, scriptedHands, MOMENTS } from "../src/script.js";
import { createLook, shotAt, flashLevel, FLASH_GAP, KEY_MS, HEAL_SECONDS } from "../src/stage/look.js";

/**
 * Every frame of a script at `hz`, run through the look.
 * @param {import("../src/types").View} view @param {string} which @param {boolean} flashes
 */
function run(view, which, flashes, hz = 60) {
  const hands = scriptedHands(view, which), ritual = createRitual(view), look = createLook();
  const frames = [];
  for (let t = 0; t <= MOMENTS.end + 800; t += 1000 / hz) {
    const scene = ritual.step(hands(t), t);
    frames.push({ scene, f: look.frame(scene, flashes) });
  }
  return frames;
}

/** @type {[import("../src/types").View, string][]} */
const ALL = [...SCRIPTS.mirror.map((s) => /** @type {["mirror", string]} */ (["mirror", s])), ...SCRIPTS.window.map((s) => /** @type {["window", string]} */ (["window", s]))];

test("with flashes off there is never a flash or a key drawing", () => {
  for (const [v, s] of ALL) for (const { f } of run(v, s, false)) {
    assert.equal(f.flash, 0, `${v} ${s}`);
    assert.equal(f.key, 0, `${v} ${s}`);
  }
});

test("one flash for each release, and the key drawing once for each meeting", () => {
  for (const [v, s] of ALL) {
    const frames = run(v, s, true);
    const releases = frames.filter(({ scene }) => scene.happened.includes("release")).length;
    let flashes = 0, keys = 0, prevFlash = 0, prevKey = 0;
    for (const { f } of frames) {
      if (f.flash > 0.05 && prevFlash <= 0.05) flashes++;
      if (f.key && !prevKey) keys++;
      prevFlash = f.flash; prevKey = f.key;
    }
    const meetings = frames.filter(({ scene }) => scene.happened.includes("impact")).length;
    assert.equal(flashes, releases, `${v} ${s}`);
    assert.equal(keys, meetings, `${v} ${s}`);
  }
});

test("never more than three flashing events in any second, at any step rate", () => {
  for (const hz of [30, 60, 120]) for (const [v, s] of ALL) {
    const starts = [];
    let pf = 0, pk = 0;
    for (const { scene, f } of run(v, s, true, hz)) {
      if ((f.flash > 0.05 && pf <= 0.05) || (f.key && !pk)) starts.push(scene.t);
      pf = f.flash; pk = f.key;
    }
    for (const t0 of starts) assert.ok(starts.filter((t) => t >= t0 && t < t0 + 1000).length <= 3, `${v} ${s} ${hz}`);
    for (let i = 1; i < starts.length; i++) assert.ok(starts[i] - starts[i - 1] >= FLASH_GAP - 20, `${v} ${s} ${hz}`);
  }
});

test("a second release too soon after the first does not flash; a later one does", () => {
  const look = createLook();
  /** @type {import("../src/types").Scene} */
  const base = { t: 0, view: "mirror", phase: "released", shot: null, hands: [], blue: null, red: null, purple: null, joined: 0, aim: null, ready: false, releasable: false, reopen: false, asOne: false, happened: [] };
  const shot = (/** @type {number} */ born) => ({ from: { x: 1, y: 0.5, r: 0.125 }, to: { x: 3, y: 0.5, r: 0.1 }, born, lasts: 800, goes: /** @type {const} */ ("aside") });
  let starts = 0, prev = 0;
  for (let t = 0; t < 2000; t += 4) {
    const born = t < 100 ? 0 : t < 700 ? 100 : 700;
    const lit = look.frame({ ...base, t, shot: shot(born) }, true).flash;
    if (lit > 0.05 && prev <= 0.05) starts++;
    prev = lit;
  }
  assert.equal(starts, 2, "the one 100 ms after the first is dropped, the one 700 ms after it is kept");
  assert.ok(flashLevel(40) > 0.5 && flashLevel(500) < 0.02 && flashLevel(-5) === 0, "a quick rise and a fall to nothing");
});

test("the key drawing lasts three drawings at twelve a second", () => {
  assert.ok(KEY_MS >= 3 * (1000 / 12) - 10 && KEY_MS <= 3 * (1000 / 12) + 10);
  const frames = run("mirror", "uncross-aside", true);
  const on = frames.filter(({ f }) => f.key).map(({ scene }) => scene.t);
  assert.ok(on.length > 0);
  assert.ok((on.at(-1) ?? 0) - on[0] <= KEY_MS);
});

test("the shot: aside leaves the view, at-camera grows over it, away opens a ball at the target", () => {
  const from = { x: 1, y: 0.5, r: 0.125 };
  const aside = { from, to: { x: 3.4, y: -0.1, r: 0.11 }, born: 0, lasts: 800, goes: /** @type {const} */ ("aside") };
  const end = shotAt(aside, 800);
  assert.equal(end.orb, null);
  assert.ok(end.cut && end.cut.bx > 3, "the trench reaches the far end");
  assert.ok((shotAt(aside, 300).cut?.bx ?? 0) < (shotAt(aside, 600).cut?.bx ?? 0), "and grows as it flies");

  const cam = { from, to: { x: 1, y: 0.5, r: 3 }, born: 0, lasts: 900, goes: /** @type {const} */ ("at-camera") };
  assert.ok((shotAt(cam, 100).orb?.r ?? 9) < 0.3);
  assert.ok((shotAt(cam, 890).cut?.r ?? 0) > 2, "nearly everything is cut by the end");
  assert.ok((shotAt(cam, 900, true).orb?.r ?? 9) < 2, "slower when flashes are off");

  const away = { from, to: { x: 1.2, y: 0.3, r: 0.22 }, born: 0, lasts: 700, goes: /** @type {const} */ ("away") };
  assert.equal(shotAt(away, 300).cut, null, "no cut while it is still travelling");
  const open = shotAt(away, 700 + 230).cut;
  assert.ok(open && Math.abs(open.ax - 1.2) < 1e-9 && open.r > 0.18 && open.r < 0.3);
  assert.ok((shotAt(away, 600).orb?.r ?? 9) < from.r * 0.5, "it shrinks as it goes away");
  assert.equal(shotAt(away, 700).land, 700);
  assert.ok(HEAL_SECONDS > 2.5 && HEAL_SECONDS < 3.5);
});

test("lights never cut: a force that goes away fades, and the fade is slower with flashes off", () => {
  const power = (/** @type {boolean} */ flashes) => {
    const frames = run("mirror", "uncross-aside", flashes);
    let worst = 0, last = null;
    for (const { f } of frames) {
      const p = Math.max(f.blue?.[3] ?? 0, f.red?.[3] ?? 0);
      if (last !== null) worst = Math.max(worst, Math.abs(p - last));
      last = p;
    }
    return worst;
  };
  assert.ok(power(true) < 0.5);
  assert.ok(power(false) < power(true) + 1e-9 && power(false) < 0.1);
});

test("going back in time starts clean", () => {
  const look = createLook();
  const ritual = createRitual("mirror"), hands = scriptedHands("mirror", "uncross-aside");
  let last = look.frame(ritual.step([], -1), true);
  for (let t = 0; t <= 6500; t += 16) last = look.frame(ritual.step(hands(t), t), true);
  assert.ok(last.cut || last.flash >= 0);
  const fresh = createRitual("mirror");
  const again = look.frame(fresh.step([], 0), true);
  assert.equal(again.flash, 0);
  assert.equal(again.blue, null);
});
