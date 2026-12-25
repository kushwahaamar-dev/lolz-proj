// @ts-check
import test from "node:test";
import assert from "node:assert/strict";
import { FILTER, OneEuro } from "../src/hands.js";
import { measure, ema } from "./filter.js";

const euro = () => new OneEuro();

for (const hz of [30, 60]) {
  test(`the filter at ${hz} Hz removes jitter, lags little and keeps real motion`, () => {
    const m = measure(euro, hz);
    const raw = measure(() => ({ next: (v) => v }), hz);
    assert.ok(m.jitter < raw.jitter * (hz === 30 ? 0.65 : 0.25), `jitter ${m.jitter} against ${raw.jitter} raw`);
    assert.ok(m.lag <= 40, `lag ${m.lag} ms`);
    assert.ok(m.sweep >= 0.93, `a 1 Hz sweep keeps ${m.sweep} of its path`);
    assert.ok(m.flick >= 0.95, `a 200 ms flick keeps ${m.flick} of its size`);
  });
}

test("it beats the fixed-alpha smoothing of the old prototype on lag and motion kept", () => {
  const a = measure(euro, 30), old = measure(() => ema(0.25), 30);
  assert.ok(a.lag * 2 < old.lag, `${a.lag} ms against ${old.lag} ms`);
  assert.ok(a.sweep > old.sweep && a.flick > old.flick);
});

test("the settings in use are the ones the table in test/tune.js was read from", () => {
  assert.deepEqual(FILTER, { minCutoff: 0.3, beta: 1.5, derivativeCutoff: 2 });
});

test("a hand twice as far away is filtered the same: speed is in hand sizes", () => {
  const near = new OneEuro(), far = new OneEuro();
  for (let t = 0; t <= 500; t += 33) {
    const v = Math.sin(t / 80);
    assert.ok(Math.abs(near.next(v, t, 1) - far.next(v * 0.5, t, 0.5) * 2) < 1e-9);
  }
});
