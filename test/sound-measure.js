// @ts-check
// Small tools for looking at rendered audio.

/** In-place radix-2 FFT. @param {Float64Array} re @param {Float64Array} im @param {boolean} [inverse] */
export function fft(re, im, inverse = false) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = ((inverse ? 2 : -2) * Math.PI) / len, wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k, b = a + len / 2;
        const xr = re[b] * cr - im[b] * ci, xi = re[b] * ci + im[b] * cr;
        re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
        [cr, ci] = [cr * wr - ci * wi, cr * wi + ci * wr];
      }
    }
  }
  if (inverse) for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n; }
}

const pow2 = (/** @type {number} */ n) => 2 ** Math.ceil(Math.log2(n));

/** Power per bin of a Hann-windowed slice. @param {Float32Array | Float64Array} x @param {number} sr @param {number} t0 @param {number} t1 */
export function spectrum(x, sr, t0, t1) {
  const a = Math.round(t0 * sr), b = Math.round(t1 * sr), n = pow2(b - a);
  const re = new Float64Array(n), im = new Float64Array(n);
  for (let i = 0; i < b - a; i++) re[i] = x[a + i] * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (b - a - 1)));
  fft(re, im);
  const power = new Float64Array(n / 2);
  for (let i = 0; i < n / 2; i++) power[i] = re[i] * re[i] + im[i] * im[i];
  return { power, hz: sr / n };
}

/** Energy in a band, and its share of all the energy. @param {Float32Array | Float64Array} x @param {number} sr @param {number} t0 @param {number} t1 @param {number} lo @param {number} hi */
export function band(x, sr, t0, t1, lo, hi) {
  const { power, hz } = spectrum(x, sr, t0, t1);
  let all = 0, part = 0;
  for (let i = 1; i < power.length; i++) { all += power[i]; if (i * hz >= lo && i * hz < hi) part += power[i]; }
  return { energy: part, share: all > 0 ? part / all : 0 };
}

/** Share of the energy in a band. @param {Float32Array | Float64Array} x @param {number} sr @param {number} t0 @param {number} t1 @param {number} lo @param {number} hi */
export function share(x, sr, t0, t1, lo, hi) {
  const { power, hz } = spectrum(x, sr, t0, t1);
  let all = 0, part = 0;
  for (let i = 1; i < power.length; i++) { all += power[i]; if (i * hz >= lo && i * hz < hi) part += power[i]; }
  return all > 0 ? part / all : 0;
}

/** Strongest frequency in a band. @param {Float32Array | Float64Array} x @param {number} sr @param {number} t0 @param {number} t1 @param {number} lo @param {number} hi */
export function peakHz(x, sr, t0, t1, lo, hi) {
  const { power, hz } = spectrum(x, sr, t0, t1);
  let best = 0, at = 0;
  for (let i = Math.ceil(lo / hz); i < Math.min(power.length, hi / hz); i++) if (power[i] > best) { best = power[i]; at = i; }
  return at * hz;
}

/** Root mean square in dB. @param {Float32Array | Float64Array} x @param {number} sr @param {number} t0 @param {number} t1 */
export function rmsDb(x, sr, t0, t1) {
  let s = 0;
  const a = Math.round(t0 * sr), b = Math.round(t1 * sr);
  for (let i = a; i < b; i++) s += x[i] * x[i];
  return 10 * Math.log10(s / (b - a) + 1e-20);
}

/** Largest absolute sample. @param {Float32Array | Float64Array} x @param {number} [sr] @param {number} [t0] @param {number} [t1] */
export function peak(x, sr = 1, t0 = 0, t1 = x.length / sr) {
  let m = 0;
  for (let i = Math.round(t0 * sr); i < Math.round(t1 * sr); i++) m = Math.max(m, Math.abs(x[i]));
  return m;
}

/**
 * How fast the loudness inside a band rises and falls: the beat. Takes the band with an FFT mask, finds the envelope of
 * the analytic signal, and returns the strongest rate in it.
 * @param {Float32Array} x @param {number} sr @param {number} t0 @param {number} t1 @param {number} lo @param {number} hi
 */
export function beatRate(x, sr, t0, t1, lo, hi) {
  const a = Math.round(t0 * sr), len = Math.round((t1 - t0) * sr), n = pow2(len);
  const re = new Float64Array(n), im = new Float64Array(n);
  for (let i = 0; i < len; i++) re[i] = x[a + i];
  fft(re, im);
  const hz = sr / n;
  for (let i = 0; i < n; i++) {
    const f = i <= n / 2 ? i * hz : (n - i) * hz;
    const keep = f >= lo && f <= hi && i <= n / 2 && i > 0;
    re[i] = keep ? re[i] * 2 : 0; im[i] = keep ? im[i] * 2 : 0;
  }
  fft(re, im, true);
  const env = new Float64Array(n);
  let mean = 0;
  for (let i = 0; i < len; i++) { env[i] = Math.hypot(re[i], im[i]); mean += env[i] / len; }
  const r2 = new Float64Array(n), i2 = new Float64Array(n);
  for (let i = 0; i < len; i++) r2[i] = (env[i] - mean) * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (len - 1)));
  fft(r2, i2);
  let best = 0, at = 0;
  for (let i = 1; i < n / 2; i++) { const p = r2[i] * r2[i] + i2[i] * i2[i]; if (p > best) { best = p; at = i; } }
  return (at * sr) / n;
}
