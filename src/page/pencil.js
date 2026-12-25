// @ts-check
// Pencil lines that look redrawn each time. A line is a list of points; every redraw (a "boil") of the same line wobbles
// a little differently, because the wobble is seeded by the line's own key and the boil number.

/** @typedef {{ x: number; y: number }} P */

/** Small, repeatable noise in -1..1. @param {number} n */
export function hash(n) {
  let a = (n | 0) + 0x9e3779b9;
  a = Math.imul(a ^ (a >>> 15), 0x85ebca6b);
  a = Math.imul(a ^ (a >>> 13), 0xc2b2ae35);
  return (((a ^ (a >>> 16)) >>> 0) / 4294967296) * 2 - 1;
}

/** Smooth 1D value noise. @param {number} x @param {number} seed */
export function noise(x, seed) {
  const i = Math.floor(x), f = x - i, u = f * f * (3 - 2 * f);
  return hash(i * 131 + seed) * (1 - u) + hash((i + 1) * 131 + seed) * u;
}

/** @param {P[]} pts @returns {number[]} cumulative length */
function lengths(pts) {
  const out = [0];
  for (let i = 1; i < pts.length; i++) out.push(out[i - 1] + Math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y));
  return out;
}

/**
 * Walk the line in steps of about `step` pixels and push each point sideways by noise.
 * @param {P[]} pts @param {number} key which line it is @param {number} boil which redraw
 * @param {number} amp pixels @param {number} [step]
 * @returns {P[]}
 */
export function wobble(pts, key, boil, amp, step = 6) {
  if (pts.length < 2) return pts;
  const cum = lengths(pts), total = cum[cum.length - 1];
  if (total < 0.5) return pts;
  const n = Math.max(2, Math.round(total / step));
  const seed = key * 977 + boil * 31;
  const out = [];
  let j = 0;
  for (let k = 0; k <= n; k++) {
    const d = (k / n) * total;
    while (j < pts.length - 2 && cum[j + 1] < d) j++;
    const seg = cum[j + 1] - cum[j] || 1, f = Math.min(1, Math.max(0, (d - cum[j]) / seg));
    const a = pts[j], b = pts[j + 1];
    const x = a.x + (b.x - a.x) * f, y = a.y + (b.y - a.y) * f;
    const nx = -(b.y - a.y) / seg, ny = (b.x - a.x) / seg;
    const w = noise(d / 22, seed) * amp;
    out.push({ x: x + nx * w, y: y + ny * w });
  }
  return out;
}

/** A smooth path through the points (quadratic curves between midpoints). @param {CanvasRenderingContext2D} ctx @param {P[]} p */
export function smoothPath(ctx, p) {
  if (!p.length) return;
  ctx.moveTo(p[0].x, p[0].y);
  if (p.length === 2) { ctx.lineTo(p[1].x, p[1].y); return; }
  for (let i = 1; i < p.length - 1; i++) ctx.quadraticCurveTo(p[i].x, p[i].y, (p[i].x + p[i + 1].x) / 2, (p[i].y + p[i + 1].y) / 2);
  ctx.lineTo(p[p.length - 1].x, p[p.length - 1].y);
}

/**
 * Stroke one pencil line: two light passes that do not quite agree, which is what a pencil does.
 * @param {CanvasRenderingContext2D} ctx @param {P[]} pts
 * @param {{ key: number; boil: number; color: string; width: number; alpha?: number; amp?: number; step?: number }} o
 */
export function pencil(ctx, pts, o) {
  const alpha = o.alpha ?? 1, amp = o.amp ?? 0.9;
  ctx.lineCap = "round"; ctx.lineJoin = "round"; ctx.strokeStyle = o.color;
  for (let pass = 0; pass < 2; pass++) {
    // the light pass stops a little short at both ends, so the line tapers
    const cut = pass && pts.length > 8 ? Math.floor(pts.length * 0.06) : 0;
    const w = wobble(cut ? pts.slice(cut, pts.length - cut) : pts, o.key + pass * 7, o.boil, amp * (pass ? 0.7 : 1), o.step);
    ctx.globalAlpha = alpha * (pass ? 0.45 : 0.85);
    ctx.lineWidth = o.width * (pass ? 0.75 : 1);
    ctx.beginPath(); smoothPath(ctx, w); ctx.stroke();
  }
  ctx.globalAlpha = 1;
}

/** Points on a circle, a little off round. @param {number} cx @param {number} cy @param {number} r @param {number} [n] @param {number} [from] @param {number} [to] */
export function arc(cx, cy, r, n = 28, from = 0, to = Math.PI * 2) {
  const out = [];
  for (let i = 0; i <= n; i++) { const a = from + ((to - from) * i) / n; out.push({ x: cx + Math.cos(a) * r, y: cy + Math.sin(a) * r }); }
  return out;
}
