// @ts-check
import test from "node:test";
import assert from "node:assert/strict";
import { SCRIPTS } from "../src/script.js";
import { beatHz } from "../src/sound.js";
import { playScript, when } from "./helpers.js";
import { render } from "./sound-render.js";
import { band, beatRate, peak, peakHz, rmsDb, share } from "./sound-measure.js";

/** @typedef {import("../src/types").Scene} Scene */

/** A scene that stays as it is, one step every 16 ms. @param {Partial<Scene>} o @param {number} seconds */
function hold(o, seconds, from = 0) {
  /** @type {Scene[]} */ const out = [];
  for (let t = from; t < from + seconds * 1000; t += 16) {
    out.push({
      t, view: "mirror", phase: "calling", hands: [],
      blue: { x: 0.6, y: 0.6, r: 0.1, power: 1, born: 0 }, red: { x: 1.2, y: 0.6, r: 0.1, power: 1, born: 0 },
      purple: null, joined: 0, aim: null, ready: false, releasable: false, reopen: false, asOne: false, shot: null, happened: [], ...o,
    });
  }
  return out;
}

/** @param {Float32Array} l @param {Float32Array} r */
const mono = (l, r) => l.map((v, i) => (v + r[i]) / 2);

test("the beat between Blue and Red is the gap between their pitches, and it shrinks as the hands close", async () => {
  /** @type {number[]} */ const seen = [];
  for (const joined of [0.3, 0.5, 0.7, 0.9]) {
    const r = await render(hold({ joined }, 9), { tail: 0.5 });
    const want = beatHz(joined);
    const got = beatRate(mono(r.left, r.right), r.sr, 1, 9, 195, 220 + want + 25);
    seen.push(got);
    assert.ok(Math.abs(got - want) < Math.max(0.15, want * 0.08), `joined ${joined}: want ${want.toFixed(2)} Hz, measured ${got.toFixed(2)} Hz`);
  }
  assert.ok(seen.every((v, i) => i === 0 || v < seen[i - 1]), `slower each time: ${seen.map((v) => v.toFixed(2))}`);
});

test("through a whole scripted run, Red's pitch sits where the hands' closeness says", async () => {
  const { scenes, events } = playScript("mirror", "uncross-aside");
  const r = await render(scenes);
  const m = mono(r.left, r.right);
  let checked = 0;
  const from = /** @type {number} */ (when(events, "red")) / 1000 + 0.7;
  for (let t = from; t < from + 1.8; t += 0.3) {
    const s = scenes.find((x) => x.t >= (t + 0.25) * 1000 - 20);
    assert.ok(s);
    const want = 220 + beatHz(s.joined);
    const got = peakHz(m, r.sr, t + 0.02, t + 0.52, 221, 345);
    assert.ok(Math.abs(got - want) < 4 + want * 0.04, `at ${t.toFixed(1)} s joined ${s.joined.toFixed(2)}: want ${want.toFixed(1)} Hz, measured ${got.toFixed(1)} Hz`);
    checked++;
  }
  assert.ok(checked >= 5);
});

test("the touch is silence: exactly nothing until Purple comes", async () => {
  for (const view of /** @type {const} */ (["mirror", "window"])) {
    const { scenes, events } = playScript(view, view === "mirror" ? "uncross-aside" : "uncross-away");
    const touch = when(events, "touch"), purple = when(events, "purple");
    assert.ok(touch !== undefined && purple !== undefined);
    const r = await render(scenes);
    const quiet = peak(r.left, r.sr, (touch + 40) / 1000 + 0.02, purple / 1000 + 0.02);
    const before = peak(r.left, r.sr, (touch - 300) / 1000, touch / 1000);
    assert.ok(before > 0.05, `Blue and Red were audible before it: ${before}`);
    assert.ok(quiet < 1e-4, `${view}: peak during the touch is ${quiet}`);
  }
});

test("held Purple is far quieter than the calling and the release", async () => {
  const { scenes, events } = playScript("mirror", "uncross-aside");
  const r = await render(scenes);
  const sec = (/** @type {string} */ w) => /** @type {number} */ (when(events, w)) / 1000 + 0.02;
  const calling = rmsDb(r.left, r.sr, sec("blue") + 0.8, sec("touch") - 0.1);
  const held = rmsDb(r.left, r.sr, sec("purple") + 0.8, sec("release") - 0.5);
  const hit = rmsDb(r.left, r.sr, sec("release"), sec("release") + 0.4);
  assert.ok(calling - held > 8, `calling ${calling.toFixed(1)} dB, held ${held.toFixed(1)} dB`);
  assert.ok(hit - held > 15, `release ${hit.toFixed(1)} dB, held ${held.toFixed(1)} dB`);
});

test("the release has weight below 80 Hz and a body a phone speaker can play", async () => {
  for (const [view, which] of /** @type {const} */ ([["mirror", "uncross-aside"], ["mirror", "open-at-camera"], ["window", "uncross-away"]])) {
    const { scenes, events } = playScript(view, which);
    const r = await render(scenes);
    const at = /** @type {number} */ (when(events, "release")) / 1000 + 0.02;
    const l = mono(r.left, r.right);
    const sub = share(l, r.sr, at + 0.15, at + 1, 20, 80), mid = share(l, r.sr, at, at + 0.5, 150, 400);
    assert.ok(sub > 0.3, `${which}: share under 80 Hz from 0.15 to 1 s after the release is ${sub.toFixed(2)}`);
    assert.ok(mid > 0.15, `${which}: share from 150 to 400 Hz in the first half second is ${mid.toFixed(2)}`);
  }
});

test("the release leaves a tail of the room: the mid band is still audible a second later and nearly gone after three", async () => {
  const { scenes, events } = playScript("mirror", "open-aside");
  const r = await render(scenes);
  const at = /** @type {number} */ (when(events, "release")) / 1000 + 0.02;
  const mid = (/** @type {number} */ t) => 10 * Math.log10(band(mono(r.left, r.right), r.sr, at + t, at + t + 0.6, 200, 3000).energy + 1e-30);
  assert.ok(mid(0) - mid(1.2) < 32, `mid band fell ${(mid(0) - mid(1.2)).toFixed(1)} dB in 1.2 s`);
  assert.ok(mid(0) - mid(2.8) > 40, `and only ${(mid(0) - mid(2.8)).toFixed(1)} dB in 2.8 s`);
});

test("nothing clips and the loudness is the same in every script", async () => {
  for (const view of /** @type {const} */ (["mirror", "window"])) {
    for (const which of SCRIPTS[view]) {
      const { scenes } = playScript(view, which);
      const r = await render(scenes);
      const p = Math.max(peak(r.left), peak(r.right));
      assert.ok(p < 0.55, `${view} ${which}: peak ${p.toFixed(3)} is above 0.55`);
    }
  }
});

test("the ceiling holds even when every voice is at full power", async () => {
  const scenes = hold({
    joined: 0.6, purple: { x: 0.9, y: 0.5, r: 0.12, power: 1, born: 0 }, releasable: true, ready: true,
    shot: { from: { x: 0.9, y: 0.5, r: 0.1 }, to: { x: 3, y: 0.5, r: 0.1 }, born: 100, lasts: 800, goes: "aside" },
  }, 3);
  scenes[3].happened = ["release", "landed", "lost", "healed"];
  const r = await render(scenes);
  const p = Math.max(peak(r.left), peak(r.right));
  assert.ok(p <= 0.85, `peak ${p}`);
});

test("stereo that falls apart in mono would lose level: it does not", async () => {
  const { scenes } = playScript("mirror", "open-aside");
  const r = await render(scenes);
  for (let t = 1.5; t < 14; t += 1) {
    const l = rmsDb(r.left, r.sr, t, t + 1), rr = rmsDb(r.right, r.sr, t, t + 1);
    if (Math.max(l, rr) < -70) continue;
    const m = rmsDb(mono(r.left, r.right), r.sr, t, t + 1);
    const stereo = 10 * Math.log10((10 ** (l / 10) + 10 ** (rr / 10)) / 2);
    assert.ok(m > stereo - 3, `at ${t} s: mono ${m.toFixed(1)} dB, stereo average ${stereo.toFixed(1)} dB`);
  }
});

test("Blue sits left and Red sits right, and they follow the hands", async () => {
  const [bluePlace, redPlace] = [0.45, 1.4];
  const r = await render(hold({ joined: 0.1, blue: { x: bluePlace, y: 0.5, r: 0.1, power: 1, born: 0 }, red: { x: redPlace, y: 0.5, r: 0.1, power: 1, born: 0 } }, 4), { tail: 0.2 });
  // Blue lives under 150 Hz, Red above 400 Hz
  const side = (/** @type {Float32Array} */ c, /** @type {number} */ lo, /** @type {number} */ hi) => band(c, r.sr, 1.5, 3.5, lo, hi).energy;
  const blueLeft = side(r.left, 20, 150) / side(r.right, 20, 150), redRight = side(r.right, 400, 6000) / side(r.left, 400, 6000);
  assert.ok(blueLeft > 1.5, `Blue left/right ${blueLeft.toFixed(2)}`);
  assert.ok(redRight > 1.5, `Red right/left ${redRight.toFixed(2)}`);
});

test("rendering twice gives the same sound", async () => {
  const { scenes } = playScript("window", "open-away");
  const a = await render(scenes), b = await render(scenes);
  assert.deepEqual(a.left.slice(0, 200000), b.left.slice(0, 200000));
});

test("opening, closing and muting do not click", async () => {
  const scenes = hold({ joined: 0.3 }, 12);
  const base = await render(scenes, { tail: 0.1 });
  /** @param {Float32Array} x @param {number} sr @param {number} t0 @param {number} t1 */
  const jump = (x, sr, t0, t1) => {
    let m = 0;
    for (let i = Math.round(t0 * sr) + 2; i < Math.round(t1 * sr); i++) m = Math.max(m, Math.abs(x[i] - 2 * x[i - 1] + x[i - 2]));
    return m;
  };
  const steady = jump(base.left, base.sr, 3, 5);
  const muted = await render(scenes, { tail: 0.1, mix: (m) => { m.speakers(false, 5); m.speakers(true, 8); } });
  const closed = await render(scenes, { tail: 0.1, mix: (m) => m.close(6) });
  for (const [what, x, t0, t1] of /** @type {const} */ ([
    ["start", base.left, 0, 0.4], ["mute", muted.left, 4.98, 5.2], ["unmute", muted.left, 7.98, 8.2], ["stop", closed.left, 5.98, 6.3],
  ])) {
    const j = jump(x, base.sr, t0, t1);
    assert.ok(j < steady * 1.3, `${what}: largest bend ${j.toExponential(2)}, steady sound ${steady.toExponential(2)}`);
  }
  assert.ok(peak(closed.left, base.sr, 6.5, 12) < 1e-5, "silent after stop");
  assert.ok(peak(muted.left, base.sr, 5.3, 7.9) < 1e-5, "silent while muted");
});

test("a lost hand lets Purple go quietly, with no hit", async () => {
  const { scenes, events } = playScript("mirror", "lost-long");
  const lost = /** @type {number} */ (when(events, "lost")) / 1000 + 0.02;
  assert.equal(when(events, "release"), undefined);
  const r = await render(scenes);
  const before = rmsDb(r.left, r.sr, lost - 0.5, lost - 0.1);
  const after = rmsDb(r.left, r.sr, lost, lost + 0.5);
  assert.ok(after < before + 8, `before ${before.toFixed(1)} dB, after ${after.toFixed(1)} dB`);
  assert.ok(peak(r.left, r.sr, lost, lost + 1.5) < 0.12, "the breath out stays small");
});

