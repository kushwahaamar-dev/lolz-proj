import test from "node:test";
import assert from "node:assert/strict";
import { fitToView } from "../src/page/fit.js";

/** @param {number} x @param {number} y @returns {import("../src/types").Detection} */
const det = (x, y) => ({ t: 0, hands: [{ label: "left", score: 1, points: [{ x, y, z: 0.1 }], world: [] }] });
/** @param {import("../src/types").Detection} d */
const at = (d) => d.hands[0].points[0];

test("a view with the picture's own shape leaves points alone", () => {
  const d = det(0.7, 0.4);
  assert.equal(fitToView(d, { w: 1280, h: 720 }, { w: 1920, h: 1080 }), d);
});

test("the middle of the picture stays the middle of the view, whatever the shapes", () => {
  for (const view of [{ w: 390, h: 844 }, { w: 1000, h: 1000 }, { w: 2000, h: 600 }]) {
    const p = at(fitToView(det(1280 / 720 / 2, 0.5), { w: 1280, h: 720 }, view));
    const short = Math.min(view.w, view.h);
    assert.ok(Math.abs(p.x - view.w / 2 / short) < 1e-9 && Math.abs(p.y - view.h / 2 / short) < 1e-9, JSON.stringify([view, p]));
  }
});

test("a tall view shows a thin slice of a wide picture, so things grow", () => {
  // 16:9 picture in a 390 by 844 phone: the picture is scaled by 844/720 and cropped on both sides
  const p = at(fitToView(det(0.5, 0.5), { w: 1280, h: 720 }, { w: 390, h: 844 }));
  const q = at(fitToView(det(0.6, 0.5), { w: 1280, h: 720 }, { w: 390, h: 844 }));
  assert.ok(Math.abs((q.x - p.x) - 0.1 * (844 / 720) * 720 / 390) < 1e-9);
});

test("distances in hand sizes survive: points move and scale together, z with them", () => {
  const a = fitToView(/** @type {import("../src/types").Detection} */ ({ t: 0, hands: [{ label: "right", score: 1, points: [{ x: 0.2, y: 0.2, z: 0.05 }, { x: 0.4, y: 0.2, z: 0.1 }], world: [] }] }), { w: 640, h: 480 }, { w: 1920, h: 1080 });
  const [p, q] = a.hands[0].points;
  const k = 1920 / 640 * 480 / 1080;
  assert.ok(Math.abs((q.x - p.x) - 0.2 * k) < 1e-9);
  assert.ok(Math.abs((q.z - p.z) - 0.05 * k) < 1e-9);
});
