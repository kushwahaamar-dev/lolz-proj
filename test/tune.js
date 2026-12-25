// @ts-check
// Prints jitter, lag and motion kept for a grid of filter settings. Not part of `npm test`: node test/tune.js
import { FILTER, OneEuro } from "../src/hands.js";
import { measure, ema } from "./filter.js";

/** @param {number} hz @param {{ minCutoff: number; beta: number }} f */
const run = (hz, f) => { Object.assign(FILTER, f); return measure(() => new OneEuro(), hz); };
const row = (/** @type {string} */ name, /** @type {ReturnType<typeof measure>} */ m) =>
  console.log(name.padEnd(26), `jitter ${m.jitter.toFixed(4)}  lag ${String(m.lag).padStart(3)} ms  sweep kept ${m.sweep.toFixed(3)}  flick kept ${m.flick.toFixed(3)}`);

for (const hz of [30, 60]) {
  console.log(`--- ${hz} Hz, raw jitter 0.0200 hand sizes`);
  row("no filter", measure(() => ({ next: (v) => v }), hz));
  row("fixed alpha 0.25", measure(() => ema(0.25), hz));
  row("fixed alpha 0.5", measure(() => ema(0.5), hz));
  for (const minCutoff of [0.8, 1.2, 1.7, 2.5])
    for (const beta of [0.2, 0.6, 1.2, 2.5]) row(`1 Euro ${minCutoff} Hz, beta ${beta}`, run(hz, { minCutoff, beta }));
}
