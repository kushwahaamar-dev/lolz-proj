// @ts-check
// Measures a smoothing filter on one coordinate of a hand, in hand sizes: how much jitter is left on a still hand,
// how far behind it runs, and how much of real motion survives (a heavy filter flattens fast movement, as Peng et al.
// found for 1 Euro on MediaPipe output).
const ease = (/** @type {number} */ u) => { const x = Math.min(1, Math.max(0, u)); return x * x * x * (10 - 15 * x + 6 * x * x); };

/** One coordinate over time: still, a 1 Hz sweep, still, a 200 ms flick of three sizes, still. @param {number} t ms */
export function truth(t) {
  if (t < 1500) return 0;
  if (t < 3500) return 0.75 * Math.sin((2 * Math.PI * (t - 1500)) / 1000);
  if (t < 4500) return 0;
  if (t < 4700) return 3 * ease((t - 4500) / 200);
  return 3;
}
export const SWEEP = [1500, 3500], FLICK = [4500, 4700], STILL = [5200, 6000], END = 6000;

/** Gaussian noise, fixed seed. */
function noise(seed = 7) {
  let a = seed;
  const u = () => { a = (a * 16807) % 2147483647; return a / 2147483647; };
  return () => Math.sqrt(-2 * Math.log(u() + 1e-12)) * Math.cos(2 * Math.PI * u());
}

/**
 * @param {() => { next(v: number, t: number, scale: number): number }} make a new filter
 * @param {number} hz camera rate @param {number} sigma jitter of the raw value, in hand sizes (0.0085 is the median measured on real video, evals/hands/README.md)
 */
export function measure(make, hz, sigma = 0.0085) {
  const dt = 1000 / hz, g = noise();
  const clean = make(), noisy = make();
  let jitter = 0, n = 0, pathF = 0, pathT = 0, prevF = 0, prevT = 0, flick = 0;
  /** @type {number[]} */ const ts = [];
  /** @type {number[]} */ const got = [];
  for (let t = 0; t <= END; t += dt) {
    const x = truth(t), f = clean.next(x, t, 1), fn = noisy.next(x + g() * sigma, t, 1);
    if (t >= STILL[0]) { jitter += (fn - x) ** 2; n++; }
    if (t >= SWEEP[0] && t <= SWEEP[1]) { if (t > SWEEP[0]) { pathF += Math.abs(f - prevF); pathT += Math.abs(x - prevT); } ts.push(t); got.push(f); }
    if (t >= FLICK[0] && t <= FLICK[1] + 150) flick = Math.max(flick, f);
    prevF = f; prevT = x;
  }
  // the delay at which the filtered sweep best matches the true one
  let lag = 0, best = Infinity;
  for (let d = 0; d <= 150; d += 2) {
    let e = 0;
    ts.forEach((t, i) => { e += (got[i] - truth(t - d)) ** 2; });
    if (e < best) { best = e; lag = d; }
  }
  return { jitter: Math.sqrt(jitter / n), lag, sweep: pathF / pathT, flick: flick / 3 };
}

/** Fixed-alpha exponential smoothing, the way the old prototype did it. @param {number} a */
export const ema = (a) => { let x = 0, first = true; return { next: (/** @type {number} */ v) => { x = first ? v : x + a * (v - x); first = false; return x; } }; };
