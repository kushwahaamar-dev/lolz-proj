// @ts-check
import test from "node:test";
import assert from "node:assert/strict";
import { LIMITS } from "../src/hands.js";
import { SCRIPTS } from "../src/script.js";
import { runNoisy, EARLIEST } from "./hands-noise.js";

const RUNS = 100;
const fires = (/** @type {string} */ w) => /^(uncross|open)|lost-brief/.test(w);

// Dropouts longer than LIMITS.grace are left out here on purpose: the ritual calls such a hand lost and starts over (see the
// lost-long script), so a run that has one is a different test. The next test counts how many runs that is.
for (const view of /** @type {const} */ (["mirror", "window"])) {
  for (const which of SCRIPTS[view].filter(fires)) {
    test(`${view} ${which}: succeeds at least 95 times in ${RUNS} under the measured noise`, () => {
      let ok = 0;
      for (let i = 0; i < RUNS; i++) {
        const { released, landed } = runNoisy(view, which, i, { maxBlink: LIMITS.grace });
        if (released.length === 1 && released[0].t >= EARLIEST(which) && landed) ok++;
      }
      assert.ok(ok >= 95, `${ok} of ${RUNS}`);
    });
  }
}

test("with every measured dropout, long ones included, most rituals still go through", () => {
  let ok = 0, n = 0;
  for (const view of /** @type {const} */ (["mirror", "window"])) {
    for (const which of SCRIPTS[view].filter(fires)) {
      for (let i = 0; i < 50; i++) {
        const { released, landed } = runNoisy(view, which, i, {});
        n++;
        if (released.length === 1 && released[0].t >= EARLIEST(which) && landed) ok++;
      }
    }
  }
  assert.ok(ok / n >= 0.8, `${ok} of ${n}`);
});
