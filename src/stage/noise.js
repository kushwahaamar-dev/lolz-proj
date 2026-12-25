// @ts-check
// A 64 cube of tiling noise, baked once on the CPU and read as a 3D texture. Four channels:
//   r  three octaves of gradient noise (the general purpose one)
//   g  one octave, eight cells across (thin contour lines come from this one)
//   b  cellular noise, bright in the cell middles
//   a  two cells across, for slow large shapes

export const NOISE_SIZE = 64;

/** @param {number} seed */
function rng(seed) {
  let s = seed >>> 0;
  return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
}

/** Gradient noise on a lattice of `cells` that wraps, sampled at x,y,z in 0..1. @param {number} cells @param {number} seed */
function perlin(cells, seed) {
  const rand = rng(seed);
  const n = cells * cells * cells;
  const g = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const z = rand() * 2 - 1, a = rand() * Math.PI * 2, r = Math.sqrt(1 - z * z);
    g[i * 3] = r * Math.cos(a); g[i * 3 + 1] = r * Math.sin(a); g[i * 3 + 2] = z;
  }
  const fade = (/** @type {number} */ t) => t * t * t * (t * (t * 6 - 15) + 10);
  return (/** @type {number} */ x, /** @type {number} */ y, /** @type {number} */ z) => {
    x *= cells; y *= cells; z *= cells;
    const x0 = Math.floor(x), y0 = Math.floor(y), z0 = Math.floor(z);
    const fx = x - x0, fy = y - y0, fz = z - z0;
    const u = fade(fx), v = fade(fy), w = fade(fz);
    let out = 0;
    for (let k = 0; k < 8; k++) {
      const dx = k & 1, dy = (k >> 1) & 1, dz = (k >> 2) & 1;
      const ix = (x0 + dx) % cells, iy = (y0 + dy) % cells, iz = (z0 + dz) % cells;
      const i = ((iz * cells + iy) * cells + ix) * 3;
      const d = g[i] * (fx - dx) + g[i + 1] * (fy - dy) + g[i + 2] * (fz - dz);
      out += d * (dx ? u : 1 - u) * (dy ? v : 1 - v) * (dz ? w : 1 - w);
    }
    return out;
  };
}

/** Distance to the nearest of one jittered point per cell, wrapping. @param {number} cells @param {number} seed */
function cellular(cells, seed) {
  const rand = rng(seed);
  const n = cells * cells * cells;
  const pts = new Float32Array(n * 3);
  for (let i = 0; i < n * 3; i++) pts[i] = rand();
  return (/** @type {number} */ x, /** @type {number} */ y, /** @type {number} */ z) => {
    x *= cells; y *= cells; z *= cells;
    const x0 = Math.floor(x), y0 = Math.floor(y), z0 = Math.floor(z);
    let best = 9;
    for (let dz = -1; dz <= 1; dz++) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const cx = x0 + dx, cy = y0 + dy, cz = z0 + dz;
      const i = (((cz + cells) % cells * cells + (cy + cells) % cells) * cells + (cx + cells) % cells) * 3;
      const ex = cx + pts[i] - x, ey = cy + pts[i + 1] - y, ez = cz + pts[i + 2] - z;
      best = Math.min(best, ex * ex + ey * ey + ez * ez);
    }
    return Math.sqrt(best);
  };
}

/** @type {Uint8Array | null} */
let baked = null;

/** The noise cube as RGBA bytes, made on first use. */
export function noiseBytes() {
  if (baked) return baked;
  const N = NOISE_SIZE;
  const p4 = perlin(4, 11), p8 = perlin(8, 23), p16 = perlin(16, 37), p2 = perlin(2, 51), cell = cellular(6, 71);
  baked = new Uint8Array(N * N * N * 4);
  const byte = (/** @type {number} */ v) => Math.max(0, Math.min(255, Math.round(v * 255)));
  for (let z = 0; z < N; z++) for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const u = x / N, v = y / N, w = z / N;
    const i = ((z * N + y) * N + x) * 4;
    baked[i] = byte(0.5 + 0.9 * (p4(u, v, w) + 0.5 * p8(u, v, w) + 0.25 * p16(u, v, w)) / 1.75);
    baked[i + 1] = byte(0.5 + 0.95 * p8(u, v, w));
    baked[i + 2] = byte(1 - Math.min(1, cell(u, v, w) * 1.15));
    baked[i + 3] = byte(0.5 + 0.95 * p2(u, v, w));
  }
  return baked;
}
