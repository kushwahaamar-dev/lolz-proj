// @ts-check
// A hole burnt through the paper: a torn outline, a charred edge with a violet-white line, and a few sparks.

import { hash, noise } from "./pencil.js";
import { clamp01 } from "../math.js";

/** @typedef {{ x: number; y: number }} P */

/** @param {number} x */ export const ease = (x) => { const u = clamp01(x); return u * u * (3 - 2 * u); };

/**
 * The outline of a trench from `a` to `b`, which is a circle when they are the same place. The edge is torn: its distance
 * from the middle changes with noise that crawls over time.
 * @param {P} a @param {P} b @param {number} ra @param {number} rb radii in pixels @param {number} crawl changes the tear
 * @returns {P[]}
 */
export function torn(a, b, ra, rb, crawl) {
  const dx = b.x - a.x, dy = b.y - a.y, L = Math.hypot(dx, dy);
  const ux = L > 0.5 ? dx / L : 1, uy = L > 0.5 ? dy / L : 0;
  const nx = -uy, ny = ux;
  const out = /** @type {P[]} */ ([]);
  const jag = (/** @type {number} */ s, /** @type {number} */ side) => 1 + 0.09 * noise(s * 0.035 + side * 40, 7 + crawl * 3) + 0.05 * noise(s * 0.13, 19 + crawl * 5) + 0.018 * noise(s * 0.6, 3 + crawl * 11);
  const steps = Math.max(2, Math.min(140, Math.round(L / 9)));
  const R = (/** @type {number} */ t) => (ra + (rb - ra) * t) * (L > 0.5 ? 1 - 0.4 * t : 1);
  const tearCap = (/** @type {number} */ i, /** @type {number} */ seed) => 1 + 0.3 * noise(i * 2.3 + seed, 41 + crawl * 9);
  // a torn end round a, up one side, a torn end round b, back down the other
  const capA = Math.max(10, Math.round(ra / 8)), capB = Math.max(10, Math.round(rb / 8));
  const at = (/** @type {P} */ c, /** @type {number} */ q, /** @type {number} */ r) => ({ x: c.x + (ux * Math.cos(q) + nx * Math.sin(q)) * r, y: c.y + (uy * Math.cos(q) + ny * Math.sin(q)) * r });
  for (let i = 0; i <= capA; i++) out.push(at(a, Math.PI / 2 + (Math.PI * i) / capA, ra * jag(i * 20, 3) * tearCap(i, 0)));
  for (let i = 1; i < steps; i++) { const t = i / steps, r = R(t) * jag(t * L, 1); out.push({ x: a.x + dx * t - nx * r, y: a.y + dy * t - ny * r }); }
  for (let i = 0; i <= capB; i++) out.push(at(b, -Math.PI / 2 + (Math.PI * i) / capB, rb * jag(i * 20 + 500, 5) * tearCap(i, 60)));
  for (let i = steps - 1; i > 0; i--) { const t = i / steps, r = R(t) * jag(t * L, 2); out.push({ x: a.x + dx * t + nx * r, y: a.y + dy * t + ny * r }); }
  return out;
}

/** CSS clip-path that keeps the whole box except the hole. The box is padded so its shadow is not cut. @param {number} w @param {number} h @param {P[][]} holes */
export function clipWithHoles(w, h, holes) {
  const pad = 60;
  let d = `M${-pad} ${-pad}H${w + pad}V${h + pad}H${-pad}Z`;
  for (const hole of holes) {
    if (hole.length < 3) continue;
    d += "M" + hole.map((p) => `${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join("L") + "Z";
  }
  return `path(evenodd, "${d}")`;
}

/**
 * The charred edge and sparks over a hole, on a canvas the size of the sheet.
 * @param {CanvasRenderingContext2D} ctx @param {P[]} hole @param {number} glow 0..1 @param {number} tick @param {number} dpr
 */
export function drawEdge(ctx, hole, glow, tick, dpr) {
  if (hole.length < 3 || glow <= 0.01) return;
  ctx.save();
  ctx.lineJoin = "round";
  const path = () => { ctx.beginPath(); ctx.moveTo(hole[0].x, hole[0].y); for (const p of hole) ctx.lineTo(p.x, p.y); ctx.closePath(); };
  ctx.strokeStyle = "rgba(24,18,32,0.9)"; ctx.lineWidth = 9 * dpr * glow + 2 * dpr; path(); ctx.stroke();
  ctx.strokeStyle = "rgba(120,70,40,0.55)"; ctx.lineWidth = 15 * dpr * glow; ctx.globalCompositeOperation = "destination-over"; path(); ctx.stroke();
  ctx.globalCompositeOperation = "source-over";
  ctx.shadowColor = "#9a55ff"; ctx.shadowBlur = 24 * dpr * glow;
  ctx.strokeStyle = `rgba(240,228,255,${glow})`; ctx.lineWidth = 3 * dpr; path(); ctx.stroke();
  ctx.shadowBlur = 0;
  // a few pieces of char lifting off the edge
  ctx.fillStyle = `rgba(210,180,255,${0.9 * glow})`;
  for (let i = 0; i < 16; i++) {
    const p = hole[Math.floor((hash(i * 13 + Math.floor(tick / 3)) * 0.5 + 0.5) * hole.length)];
    const age = ((tick + i * 5) % 14) / 14;
    ctx.fillRect(p.x + hash(i * 3 + tick) * 6 * dpr, p.y - age * 26 * dpr, 2 * dpr * (1 - age), 2 * dpr * (1 - age));
  }
  ctx.restore();
}
