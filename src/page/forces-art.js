// @ts-check
// Blue, Red and Purple as an effects animator draws them: spirals, rings and scribble in pencil, no glow.

import { arc, hash, pencil, wobble, smoothPath } from "./pencil.js";

/** @typedef {import("../types").Force} Force */
/** @typedef {import("../types").Disc} Disc */
/** @typedef {import("./hand-art.js").Palette} Palette */
/** @typedef {import("./hand-art.js").View2D} View2D */
/** @typedef {{ x: number; y: number }} P */

/** @param {Disc} d @param {View2D} v */
export const toPx = (d, v) => ({ x: (d.x - v.x0) * v.px, y: (d.y - v.y0) * v.px, r: d.r * v.px });

/**
 * @typedef {object} Ink
 * @property {Palette} pal @property {number} boil @property {number} dpr @property {number} now milliseconds
 */

/** Blue: lines wound inwards, a dense eye. @param {CanvasRenderingContext2D} ctx @param {Force} f @param {View2D} v @param {Ink} k */
export function drawBlue(ctx, f, v, k) {
  const { x, y, r } = toPx(f, v);
  const R = Math.max(r * (0.6 + 0.4 * f.power), 3);
  ctx.save();
  ctx.globalCompositeOperation = "multiply";
  const turn = Math.floor(k.now / 83) * 0.35;
  for (let arm = 0; arm < 4; arm++) {
    const pts = [];
    for (let i = 0; i <= 30; i++) {
      const t = i / 30, rr = R * (1.15 - 1.0 * t), a = turn + arm * (Math.PI / 2) + t * 4.2;
      pts.push({ x: x + Math.cos(a) * rr, y: y + Math.sin(a) * rr });
    }
    pencil(ctx, pts, { key: 100 + arm, boil: k.boil, color: k.pal.blue, width: k.dpr * (2.2 - arm * 0.3), alpha: 0.8, amp: k.dpr * 1.2 });
  }
  // dust dragged in
  ctx.strokeStyle = k.pal.blue; ctx.lineWidth = k.dpr * 1.2; ctx.globalAlpha = 0.55; ctx.beginPath();
  for (let i = 0; i < 14; i++) {
    const a = hash(i * 7 + k.boil * 13) * 3.14 + i, d0 = R * (1.3 + 0.5 * (hash(i + 40 + k.boil) * 0.5 + 0.5));
    ctx.moveTo(x + Math.cos(a) * d0, y + Math.sin(a) * d0); ctx.lineTo(x + Math.cos(a) * (d0 - R * 0.28), y + Math.sin(a) * (d0 - R * 0.28));
  }
  ctx.stroke(); ctx.globalAlpha = 1;
  // the eye
  scribble(ctx, x, y, R * 0.32, 18, k.pal.blue, k, 7, 0.7);
  pencil(ctx, arc(x, y, R, 28), { key: 150, boil: k.boil, color: k.pal.graphite, width: k.dpr * 1.1, alpha: 0.7, amp: k.dpr });
  ctx.restore();
}

/** Red: hot and small, rings running outwards. @param {CanvasRenderingContext2D} ctx @param {Force} f @param {View2D} v @param {Ink} k */
export function drawRed(ctx, f, v, k) {
  const { x, y, r } = toPx(f, v);
  const R = Math.max(r * (0.6 + 0.4 * f.power), 3);
  ctx.save();
  ctx.globalCompositeOperation = "multiply";
  for (let i = 0; i < 3; i++) {
    const t = (((k.now - f.born) / 640 + i / 3) % 1 + 1) % 1;
    pencil(ctx, arc(x, y, R * (0.7 + t * 1.1), 26), { key: 200 + i, boil: k.boil, color: k.pal.red, width: k.dpr * 1.8, alpha: 0.85 * (1 - t), amp: k.dpr });
  }
  ctx.strokeStyle = k.pal.red; ctx.lineWidth = k.dpr * 1.4; ctx.globalAlpha = 0.8; ctx.beginPath();
  for (let i = 0; i < 16; i++) {
    const a = (i / 16) * 6.283 + hash(i + k.boil * 9) * 0.1, a0 = R * 0.62, a1 = R * (1 + 0.45 * (hash(i * 3 + k.boil) * 0.5 + 0.5));
    ctx.moveTo(x + Math.cos(a) * a0, y + Math.sin(a) * a0); ctx.lineTo(x + Math.cos(a) * a1, y + Math.sin(a) * a1);
  }
  ctx.stroke(); ctx.globalAlpha = 1;
  scribble(ctx, x, y, R * 0.55, 22, k.pal.red, k, 9, 0.8);
  pencil(ctx, arc(x, y, R * 0.55, 20), { key: 230, boil: k.boil, color: k.pal.graphite, width: k.dpr, alpha: 0.7, amp: k.dpr * 0.8 });
  ctx.restore();
}

/** Chords across a disc, which is how one fills a circle with pencil. @param {CanvasRenderingContext2D} ctx */
function scribble(ctx, /** @type {number} */ x, /** @type {number} */ y, /** @type {number} */ R, /** @type {number} */ n, /** @type {string} */ color, /** @type {Ink} */ k, /** @type {number} */ seed, /** @type {number} */ alpha) {
  ctx.strokeStyle = color; ctx.lineWidth = k.dpr * 1.1; ctx.lineCap = "round";
  ctx.globalAlpha = alpha * 0.8;
  ctx.beginPath();
  for (let i = 0; i < n; i++) {
    const a = (hash(i * 3 + seed) + 1) * Math.PI + hash(i + k.boil * 5 + seed) * 0.12, b = a + Math.PI * (0.78 + 0.2 * hash(i * 5 + seed + 1));
    ctx.moveTo(x + Math.cos(a) * R, y + Math.sin(a) * R); ctx.lineTo(x + Math.cos(b) * R, y + Math.sin(b) * R);
  }
  ctx.stroke(); ctx.globalAlpha = 1;
}

/** Parallel pencil lines across a disc, as chords. @param {CanvasRenderingContext2D} ctx */
function chords(ctx, /** @type {number} */ x, /** @type {number} */ y, /** @type {number} */ R, /** @type {number} */ deg, /** @type {number} */ gap, /** @type {string} */ color, /** @type {Ink} */ k, /** @type {number} */ seed, /** @type {number} */ alpha, /** @type {number} */ width) {
  const a = (deg * Math.PI) / 180, ux = Math.cos(a), uy = Math.sin(a);
  ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineCap = "round";
  const n = Math.floor(R / gap);
  for (let i = -n; i <= n; i++) {
    const off = i * gap + hash(i * 7 + seed + k.boil * 3) * gap * 0.18, h = Math.sqrt(Math.max(0, R * R - off * off)) * (1.04 + 0.06 * hash(i + seed));
    ctx.globalAlpha = alpha * (0.7 + 0.3 * (hash(i * 3 + seed) * 0.5 + 0.5));
    ctx.beginPath(); ctx.moveTo(x - uy * off - ux * h, y + ux * off - uy * h); ctx.lineTo(x - uy * off + ux * h, y + ux * off + uy * h); ctx.stroke();
  }
  ctx.globalAlpha = 1;
}

/** Purple: a black heart of graphite under blue and red hatching that crosses into violet. @param {CanvasRenderingContext2D} ctx @param {number} x @param {number} y @param {number} R @param {Ink} k */
export function drawPurple(ctx, x, y, R, k) {
  const r = Math.max(R, 2);
  const gap = Math.max(2.6, r / 6.5);
  ctx.save();
  ctx.globalCompositeOperation = "multiply";
  chords(ctx, x, y, r, 38, gap, k.pal.blue, k, 2, 0.75, k.dpr * 1.3);
  chords(ctx, x, y, r, -38, gap, k.pal.red, k, 3, 0.75, k.dpr * 1.3);
  // the black heart: a soft pressed-down fill with graphite scribble on top
  const heart = wobble(arc(x, y, r * 0.44, 22), 9, k.boil, k.dpr * 1.6, 5);
  ctx.fillStyle = k.pal.graphite; ctx.globalAlpha = 0.62; ctx.beginPath(); smoothPath(ctx, heart); ctx.closePath(); ctx.fill(); ctx.globalAlpha = 1;
  chords(ctx, x, y, r * 0.44, 70, gap * 0.6, k.pal.graphite, k, 4, 0.55, k.dpr * 1.3);
  for (const [i, c] of [k.pal.blue, k.pal.red].entries()) pencil(ctx, arc(x, y, r * (1 + i * 0.035), 30), { key: 300 + i, boil: k.boil, color: c, width: k.dpr * 2.2, alpha: 0.9, amp: k.dpr * 1.2 });
  pencil(ctx, arc(x, y, r * 1.07, 30), { key: 310, boil: k.boil, color: k.pal.graphite, width: k.dpr * 1.2, alpha: 0.85, amp: k.dpr * 1.4 });
  // arcs jumping off the edge
  for (let i = 0; i < 4; i++) {
    const a = hash(i * 9 + k.boil * 17) * 3.14 + i * 1.6, pts = [];
    for (let j = 0; j <= 5; j++) { const rr = r * (1.1 + 0.24 * j / 5), aa = a + j * 0.1 * (i % 2 ? 1 : -1); pts.push({ x: x + Math.cos(aa) * rr, y: y + Math.sin(aa) * rr }); }
    pencil(ctx, pts, { key: 320 + i, boil: k.boil, color: k.pal.graphite, width: k.dpr * 1.1, alpha: 0.7, amp: k.dpr });
  }
  ctx.restore();
}

/** Focus lines (shuchusen) that animators draw at an impact. @param {CanvasRenderingContext2D} ctx @param {number} x @param {number} y @param {number} r0 @param {number} r1 @param {Ink} k @param {number} drawing */
export function focusLines(ctx, x, y, r0, r1, k, drawing) {
  ctx.save();
  ctx.strokeStyle = k.pal.graphite; ctx.lineCap = "round"; ctx.lineWidth = k.dpr * 1.3; ctx.globalAlpha = 0.85;
  ctx.beginPath();
  for (let i = 0; i < 44; i++) {
    const a = (i / 44) * 6.283 + hash(i + drawing * 101) * 0.07, a0 = r0 * (1 + 0.5 * (hash(i * 3 + drawing) * 0.5 + 0.5)), a1 = r1 * (0.5 + 0.5 * (hash(i * 5 + drawing * 7) * 0.5 + 0.5));
    ctx.moveTo(x + Math.cos(a) * a0, y + Math.sin(a) * a0); ctx.lineTo(x + Math.cos(a) * a1, y + Math.sin(a) * a1);
  }
  ctx.stroke();
  ctx.restore();
}

/** A dotted line and ring where Purple would go; the ring is marked in yellow once letting go works. @param {CanvasRenderingContext2D} ctx @param {P} from @param {P & { r: number }} to @param {boolean} ready @param {Ink} k */
export function drawAim(ctx, from, to, ready, k) {
  ctx.save();
  ctx.strokeStyle = k.pal.graphite; ctx.lineWidth = k.dpr * 1.2; ctx.globalAlpha = 0.75;
  ctx.setLineDash([k.dpr * 2, k.dpr * 7]); ctx.lineCap = "round";
  ctx.beginPath(); ctx.moveTo(from.x, from.y); ctx.lineTo(to.x, to.y); ctx.stroke();
  ctx.setLineDash([]);
  if (ready) {
    ctx.globalCompositeOperation = "multiply";
    ctx.globalAlpha = 0.8;
    pencil(ctx, arc(to.x, to.y, to.r * 1.15, 26), { key: 400, boil: k.boil, color: "#f2c200", width: k.dpr * 5, alpha: 0.8, amp: k.dpr * 1.5 });
    ctx.globalCompositeOperation = "source-over";
  }
  pencil(ctx, arc(to.x, to.y, to.r, 26), { key: 401, boil: k.boil, color: k.pal.graphite, width: k.dpr * 1.2, alpha: 0.8, amp: k.dpr });
  ctx.restore();
}

