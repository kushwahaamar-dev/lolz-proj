// @ts-check
import test from "node:test";
import assert from "node:assert/strict";
import { SCRIPTS } from "../src/script.js";
import { runNoisy, EARLIEST } from "./hands-noise.js";

const RUNS = 1000;
const fires = (/** @type {string} */ w) => /^(uncross|open)|lost-brief/.test(w);

// Under the full measured noise (jitter, hands that vanish and return, left and right swapped) the ritual may fail to finish,
// but it must never let go early or without being asked.

for (const view of /** @type {const} */ (["mirror", "window"])) {
  for (const which of SCRIPTS[view].filter((w) => !fires(w))) {
    test(`${view} ${which}: never releases in ${RUNS} noisy runs`, () => {
      let count = 0;
      for (let i = 0; i < RUNS; i++) count += runNoisy(view, which, i, {}).released.length;
      assert.equal(count, 0);
    });
  }
  for (const which of SCRIPTS[view].filter(fires)) {
    test(`${view} ${which}: never releases before it should in ${RUNS} noisy runs`, () => {
      let early = 0;
      for (let i = 0; i < RUNS; i++) early += runNoisy(view, which, i, {}).released.filter((e) => e.t < EARLIEST(which)).length;
      assert.equal(early, 0);
    });
  }
}

// The same with the disappearances of the signing videos, where hands cross and fly about (28 a minute instead of 4.7). This is
// not how people hold their hands in the ritual, so a few early releases are known and counted rather than denied: measured
// 2 in 2000 for these two scripts (mirror uncross-aside, open-aside), 0 in the other 16000.
test("with the dropouts of signing video, early releases stay rare", () => {
  let early = 0, runs = 0;
  for (const which of ["uncross-aside", "open-aside"]) {
    for (let i = 0; i < RUNS; i++, runs++) early += runNoisy("mirror", which, i, { blinks: "signing" }).released.filter((e) => e.t < EARLIEST(which)).length;
  }
  assert.ok(early <= 5, `${early} of ${runs}`);
});
