// @ts-check
import test from "node:test";
import assert from "node:assert/strict";
import { statSync } from "node:fs";
import { FILES } from "../src/tracker.js";
import { toDetection } from "../src/tracker-core.js";

test("the byte counts that drive the progress bar are the sizes of the files in vendor/", () => {
  for (const [name, file] of Object.entries(FILES)) {
    assert.equal(statSync(new URL(file.url, new URL("../src/tracker.js", import.meta.url))).size, file.bytes, name);
  }
});

/** A hand of 21 points on a diagonal, the way the model reports it. @param {number} dx */
const marks = (dx) => Array.from({ length: 21 }, (_, i) => ({ x: 0.2 + i * 0.01 + dx, y: 0.1 + i * 0.02, z: -0.001 * i }));
const result = /** @type {any} */ ({
  landmarks: [marks(0)],
  worldLandmarks: [Array.from({ length: 21 }, (_, i) => ({ x: 0.01 * i, y: 0.02 * i, z: -0.005 * i }))],
  handedness: [[{ categoryName: "Left", score: 0.9 }]],
});

test("a picture 1280 by 720 becomes view units with the short side as 1", () => {
  const d = toDetection(result, 40, { w: 1280, h: 720 }, false);
  const p = d.hands[0].points;
  assert.ok(Math.abs(p[0].x - 0.2 * (1280 / 720)) < 1e-9);
  assert.ok(Math.abs(p[0].y - 0.1) < 1e-9);
  assert.ok(Math.abs(p[20].z - -0.02 * (1280 / 720)) < 1e-9);
  assert.equal(d.t, 40);
});

test("a portrait picture is 1 wide and taller than 1", () => {
  const d = toDetection(result, 0, { w: 720, h: 1280 }, false);
  assert.ok(Math.abs(d.hands[0].points[0].x - 0.2) < 1e-9);
  assert.ok(Math.abs(d.hands[0].points[0].y - 0.1 * (1280 / 720)) < 1e-9);
});

test("mirror flips x in the picture and in metres, and leaves y and z alone", () => {
  const plain = toDetection(result, 0, { w: 1280, h: 720 }, false).hands[0];
  const flipped = toDetection(result, 0, { w: 1280, h: 720 }, true).hands[0];
  const width = 1280 / 720;
  assert.ok(Math.abs(flipped.points[5].x - (width - plain.points[5].x)) < 1e-9);
  assert.equal(flipped.points[5].y, plain.points[5].y);
  assert.equal(flipped.points[5].z, plain.points[5].z);
  assert.equal(flipped.world[5].x, -plain.world[5].x);
  assert.equal(flipped.world[5].z, plain.world[5].z);
});

test("the model's names are the person's own left and right, in both views", () => {
  const right = /** @type {any} */ ({ ...result, handedness: [[{ categoryName: "Right", score: 0.8 }]] });
  for (const mirror of [true, false]) {
    assert.equal(toDetection(result, 0, { w: 640, h: 480 }, mirror).hands[0].label, "left");
    assert.equal(toDetection(right, 0, { w: 640, h: 480 }, mirror).hands[0].label, "right");
  }
});

test("no hands is an empty list, not an error", () => {
  const none = /** @type {any} */ ({ landmarks: [], worldLandmarks: [], handedness: [] });
  assert.deepEqual(toDetection(none, 5, { w: 640, h: 480 }, true).hands, []);
});
