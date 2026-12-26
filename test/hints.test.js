// @ts-check
import test from "node:test";
import assert from "node:assert/strict";
import { createRitual } from "../src/ritual.js";
import { scriptedHands } from "../src/script.js";
import { hintFor, fixFor } from "../src/page/hints.js";

/** The hints a take gives, in order, with repeats removed. @param {"mirror" | "window"} view @param {string} which */
function hintsOf(view, which) {
  const hands = scriptedHands(view, which), ritual = createRitual(view);
  const seen = /** @type {string[]} */ ([]);
  let lost = -Infinity;
  for (let t = 0; t <= 10600; t += 1000 / 30) {
    const s = ritual.step(hands(t), t);
    if (s.happened.includes("lost")) lost = t;
    const h = hintFor(s, t - lost);
    if (h && seen[seen.length - 1] !== h) seen.push(h);
  }
  return seen;
}

test("a wrong pose names the hand and the finger", () => {
  const seen = hintsOf("mirror", "wrong-pose").join("\n");
  assert.match(seen, /Right hand: fold your ring finger\./);
});

test("fixFor says which finger, and nothing when the pose is right", () => {
  const base = { side: /** @type {const} */ ("left"), pose: /** @type {const} */ ("other") };
  const hand = (/** @type {Partial<Record<string, boolean>>} */ s) => /** @type {any} */ ({ ...base, straight: { thumb: false, index: true, middle: true, ring: false, little: false, ...s } });
  assert.equal(fixFor(hand({}), "mirror"), null);
  assert.equal(fixFor(hand({ little: true }), "mirror"), "Left hand: fold your little finger.");
  assert.equal(fixFor(hand({ ring: true, little: true }), "mirror"), "Left hand: fold your ring and little fingers.");
  assert.equal(fixFor(hand({ middle: false }), "window"), "straighten your middle finger.");
  assert.equal(fixFor(hand({ index: false, middle: false }), "mirror"), "Left hand: raise your index and middle fingers.");
});

test("a good take is told what to do next, one thing at a time", () => {
  const seen = hintsOf("mirror", "uncross-aside");
  const at = (/** @type {RegExp} */ re) => seen.findIndex((h) => re.test(h));
  assert.ok(at(/Raise both hands/) >= 0);
  assert.ok(at(/Bring your fingertips together/) > at(/Raise both hands/));
  assert.ok(at(/Hold still/) > at(/Touch your fingertips|Bring your fingertips/));
  assert.ok(at(/Open your hand to let go/) > at(/Hold still/));
  assert.ok(at(/Now uncross/) > at(/Open your hand to let go/));
  for (const h of seen) assert.equal(h.split("\n").length, 1);
});

test("a lost hand says so", () => {
  assert.ok(hintsOf("mirror", "lost-long").some((h) => /Hand lost/.test(h)));
});

test("the one-hand view asks for a V", () => {
  const seen = hintsOf("window", "uncross-away");
  assert.ok(seen.some((h) => /V sign/.test(h)));
  assert.ok(seen.some((h) => /Close the V|closing the V|close the V/i.test(h)));
});

test("at the touch there is no hint, because the picture is drawing", () => {
  for (const view of /** @type {const} */ (["mirror", "window"])) {
    const hands = scriptedHands(view, view === "mirror" ? "uncross-aside" : "uncross-away"), ritual = createRitual(view);
    let silent = 0;
    for (let t = 0; t <= 6000; t += 1000 / 60) {
      const s = ritual.step(hands(t), t);
      if (s.phase === "joining" && s.joined >= 1) { assert.equal(hintFor(s, Infinity), ""); silent++; }
    }
    assert.ok(silent > 3, `${view}: ${silent}`);
  }
});

test("with one force lit in the front view, it asks for the other hand and never for a touch", () => {
  const scene = (/** @type {any} */ blue, /** @type {any} */ red) => /** @type {any} */ ({ view: "mirror", phase: "calling", hands: [], blue, red, joined: 0, reopen: false, ready: false, happened: [] });
  const force = { x: 0, y: 0, r: 0.1, power: 1, born: 0 };
  assert.equal(hintFor(scene(force, null), Infinity), "Now raise your right hand.");
  assert.equal(hintFor(scene(null, force), Infinity), "Now raise your left hand.");
  assert.equal(hintFor(scene(force, force), Infinity), "Bring your fingertips together.");
});

test("a wrong shape that drops Purple does not claim the hand was lost", () => {
  const looking = /** @type {any} */ ({ view: "mirror", phase: "looking", hands: [], happened: [] });
  assert.match(hintFor(looking, 100, true), /Keep two fingers up/);
  assert.match(hintFor(looking, 100, false), /Hand lost/);
});

test("a hand that stays in view in the wrong shape after Purple formed drops it as 'wrong', not only as 'lost'", () => {
  for (const view of /** @type {const} */ (["mirror", "window"])) {
    const hands = scriptedHands(view, view === "mirror" ? "uncross-aside" : "uncross-away"), ritual = createRitual(view);
    let purpleAt = -1;
    const seen = new Set();
    for (let t = 0; t <= 8000; t += 1000 / 30) {
      let hs = hands(t);
      if (purpleAt >= 0 && t > purpleAt + 900) hs = hs.map((h) => ({ ...h, pose: /** @type {const} */ ("other"), straight: { thumb: false, index: false, middle: false, ring: false, little: false } }));
      const sc = ritual.step(hs, t);
      if (sc.happened.includes("purple") && purpleAt < 0) purpleAt = t;
      for (const h of sc.happened) seen.add(h);
    }
    assert.ok(seen.has("wrong") && seen.has("lost"), `${view}: ${[...seen].join()}`);
  }
});

test("when the camera cannot tell the hands apart with Purple there, it asks for the left one to go", () => {
  const scene = /** @type {any} */ ({ view: "mirror", phase: "holding", hands: [], ready: false, releasable: false, asOne: true, happened: [] });
  assert.equal(hintFor(scene, Infinity), "Now take your left hand away.");
  assert.equal(hintFor({ ...scene, asOne: false }, Infinity), "Hold still. Purple is forming.");
});
