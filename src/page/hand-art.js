// @ts-check
// A hand drawn from the 21 landmarks the engine gives: graphite keyline on paper, a blue or red pencil along the
// shadow edge, and hatching clipped to the hand. Where the other hand's colour is hatched over it, it turns purple.

import { arc, pencil, hash, wobble, smoothPath } from "./pencil.js";

/** @typedef {import("../types").Hand} Hand */
/** @typedef {{ x: number; y: number }} P */
/** @typedef {{ paper: string; graphite: string; blue: string; red: string }} Palette */
/** @typedef {{ px: number; x0: number; y0: number }} View2D  pixels per unit, and the unit at the top left */
/** @typedef {{ pts: P[]; out: P[]; key: number; weight: number; alpha: number; crease: boolean }} Line */
/** @typedef {{ poly: P[]; lines: Line[] }} Part */
/** @typedef {{ parts: Part[]; centre: P; forward: P; across: P; s: number }} Drawing */

const CHAINS = /** @type {const} */ ({ thumb: [1, 2, 3, 4], index: [5, 6, 7, 8], middle: [9, 10, 11, 12], ring: [13, 14, 15, 16], little: [17, 18, 19, 20] });
/** Finger width as a fraction of wrist-to-knuckle. */
const WIDTH = { thumb: 0.3, index: 0.235, middle: 0.245, ring: 0.225, little: 0.19 };
/** Fingers are widest at the middle joint and narrow to the tip. */
const SWELL = { thumb: [1, 1.06, 0.95, 0.84], finger: [1, 1.07, 0.96, 0.84] };
const FINGERS = /** @type {const} */ (["index", "middle", "ring", "little"]);
/** The shadow edge is the one facing away from the upper left. */
const TO_LIGHT = { x: -0.55, y: -0.83 };

/** @param {P} a @param {P} b */ const sub = (a, b) => ({ x: a.x - b.x, y: a.y - b.y });
/** @param {P} a @param {number} k */ const mul = (a, k) => ({ x: a.x * k, y: a.y * k });
/** @param {P} a @param {P} b @param {number} [k] */ const add = (a, b, k = 1) => ({ x: a.x + b.x * k, y: a.y + b.y * k });
/** @param {P} a */ const unit = (a) => mul(a, 1 / (Math.hypot(a.x, a.y) || 1e-6));
/** @param {P} a @param {P} b @param {number} k */ const lerp = (a, b, k) => ({ x: a.x + (b.x - a.x) * k, y: a.y + (b.y - a.y) * k });
/** @param {P} a @param {number} deg */ const rot = (a, deg) => { const r = (deg * Math.PI) / 180, c = Math.cos(r), s = Math.sin(r); return { x: a.x * c - a.y * s, y: a.x * s + a.y * c }; };
/** @param {P} a @param {P} b */ const dot = (a, b) => a.x * b.x + a.y * b.y;
/** @param {P[]} poly */ const area = (poly) => poly.reduce((s, p, i) => { const q = poly[(i + 1) % poly.length]; return s + (p.x * q.y - q.x * p.y); }, 0) / 2;

/** Catmull-Rom through the points, `n` samples per segment. @param {P[]} p @param {number} n */
function spline(p, n) {
  const out = [];
  for (let i = 0; i < p.length - 1; i++) {
    const a = p[Math.max(0, i - 1)], b = p[i], c = p[i + 1], d = p[Math.min(p.length - 1, i + 2)];
    for (let k = 0; k < n; k++) {
      const t = k / n, t2 = t * t, t3 = t2 * t;
      const f = (/** @type {number} */ A, /** @type {number} */ B, /** @type {number} */ C, /** @type {number} */ D) => 0.5 * (2 * B + (-A + C) * t + (2 * A - 5 * B + 4 * C - D) * t2 + (-A + 3 * B - 3 * C + D) * t3);
      out.push({ x: f(a.x, b.x, c.x, d.x), y: f(a.y, b.y, c.y, d.y), k: (i + t) / (p.length - 1) });
    }
  }
  const l = p[p.length - 1];
  out.push({ x: l.x, y: l.y, k: 1 });
  return out;
}

/** @param {P[]} pts */
function hull(pts) {
  const p = pts.slice().sort((a, b) => a.x - b.x || a.y - b.y);
  /** @param {P} o @param {P} a @param {P} b */
  const cross = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  const lo = /** @type {P[]} */ ([]), up = /** @type {P[]} */ ([]);
  for (const q of p) { while (lo.length > 1 && cross(lo[lo.length - 2], lo[lo.length - 1], q) <= 0) lo.pop(); lo.push(q); }
  for (const q of p.slice().reverse()) { while (up.length > 1 && cross(up[up.length - 2], up[up.length - 1], q) <= 0) up.pop(); up.push(q); }
  return lo.slice(0, -1).concat(up.slice(0, -1));
}

/**
 * Work out the parts of a hand, back to front, in pixels.
 * @param {Hand} hand @param {View2D} v
 * @returns {Drawing}
 */
export function layout(hand, v) {
  const L = hand.points.map((p) => ({ x: (p.x - v.x0) * v.px, y: (p.y - v.y0) * v.px }));
  const s = Math.max(hand.size * v.px, 8);
  const wrist = L[0];
  const forward = unit(sub(L[9], wrist));
  let across = unit(sub(L[17], L[5]));
  if (Math.abs(dot(across, forward)) > 0.9) across = { x: -forward.y, y: forward.x };
  const centre = lerp(wrist, L[9], 0.6);
  /** @type {Drawing} */
  const d = { parts: [], centre, forward, across, s };
  let key = 0;
  /** @param {P[]} pts @param {P[]} out @param {Partial<Line>} [o] @returns {Line} */
  const line = (pts, out, o = {}) => ({ pts, out, key: key++, weight: 1, alpha: 0.9, crease: false, ...o });
  const same = (/** @type {P[]} */ pts, /** @type {P} */ n) => pts.map(() => n);
  const straight = /** @type {Record<string, boolean>} */ (hand.straight);

  /** A finger as a ribbon along its joints. @param {keyof typeof CHAINS} name */
  function ribbon(name) {
    const ids = CHAINS[name];
    const swell = name === "thumb" ? SWELL.thumb : SWELL.finger;
    const r = swell.map((k) => (WIDTH[name] * s * k) / 2);
    const c = ids.map((i) => L[i]);
    const dir = unit(sub(c[3], c[2]));
    c[3] = add(c[3], dir, -r[3] * 0.7);
    const start = add(c[0], unit(sub(c[1], c[0])), -0.18 * s);
    const centre = spline([start, ...c], 5);
    // the radius follows the joints; the first sample is the hidden start inside the palm
    const radius = centre.map((p) => {
      const t = Math.max(0, (p.k - 1 / 4) / (3 / 4)) * 3, i = Math.min(2, Math.floor(t));
      return r[i] + (r[i + 1] - r[i]) * (t - i);
    });
    const tan = centre.map((_, i) => unit(sub(centre[Math.min(centre.length - 1, i + 1)], centre[Math.max(0, i - 1)])));
    const nrm = tan.map((t) => ({ x: -t.y, y: t.x }));
    const A = centre.map((p, i) => add(p, nrm[i], radius[i])), B = centre.map((p, i) => add(p, nrm[i], -radius[i]));
    const last = centre.length - 1, aTip = Math.atan2(nrm[last].y, nrm[last].x);
    const cap = arc(centre[last].x, centre[last].y, radius[last], 10, aTip, aTip - Math.PI);
    const capN = cap.map((p) => unit(sub(p, centre[last])));
    const first = centre.findIndex((p) => p.k >= (name === "thumb" ? 2 / 4 : 1 / 4) - 1e-6);
    // the keyline starts at the knuckle, not at the hidden start
    const outline = [...A.slice(first), ...cap, ...B.slice(first).reverse()];
    const normals = [...nrm.slice(first), ...capN, ...nrm.slice(first).reverse().map((n) => mul(n, -1))];
    return { c, r, centre, radius, nrm, tan, A, B, cap, first, poly: [...A, ...cap, ...B.slice().reverse()], outline, normals };
  }
  const rb = { thumb: ribbon("thumb"), index: ribbon("index"), middle: ribbon("middle"), ring: ribbon("ring"), little: ribbon("little") };

  /** A curled finger seen from the palm side is a rounded lump. @param {typeof FINGERS[number]} f */
  function lump(f) {
    const ids = CHAINS[f], g = rb[f];
    const pts = [];
    for (const [i, r] of /** @type {[number, number][]} */ ([[0, g.r[0]], [1, g.r[1] * 0.95], [3, g.r[3] * 1.1]])) {
      const p = i === 3 ? L[ids[3]] : L[ids[i]];
      for (const q of arc(p.x, p.y, r, 10)) pts.push(q);
    }
    const poly = hull(pts);
    const mid = poly.reduce((a, p) => add(a, p), { x: 0, y: 0 });
    const m = mul(mid, 1 / poly.length);
    const closed = [...poly, poly[0]];
    return { poly, outline: closed, normals: closed.map((p) => unit(sub(p, m))) };
  }

  // the palm
  const wl = add(wrist, across, -0.31 * s), wr = add(wrist, across, 0.3 * s);
  const mcp = FINGERS.map((f) => L[CHAINS[f][0]]);
  const tb = rb.thumb;
  const littleOuter = add(mcp[3], across, rb.little.r[0] * 0.95);
  const indexOuter = add(mcp[0], across, -rb.index.r[0] * 0.95);
  const palmPoly = [wl, add(wl, forward, 0.3 * s), add(tb.centre[Math.floor(tb.centre.length * 0.3)], across, -tb.r[0] * 0.5), indexOuter,
    ...mcp.map((p) => add(p, forward, 0.1 * s)), littleOuter, add(wr, forward, 0.35 * s), wr];
  /** @type {Line[]} */
  const palmLines = [];
  const thenarA = add(tb.c[1], across, -tb.r[1] * 0.95), thenarB = add(tb.c[2], across, -tb.r[2] * 0.9);
  const thenar = [wl, add(lerp(wl, thenarA, 0.5), across, -0.05 * s), thenarA, thenarB, add(lerp(thenarB, indexOuter, 0.55), forward, -0.04 * s), indexOuter];
  palmLines.push(line(spline(thenar, 4), spline(thenar, 4).map(() => mul(across, -1)), { weight: 1.05 }));
  const hypo = [littleOuter, add(lerp(littleOuter, wr, 0.5), across, 0.13 * s), add(lerp(littleOuter, wr, 0.85), across, 0.07 * s), wr];
  palmLines.push(line(spline(hypo, 4), spline(hypo, 4).map(() => across), { weight: 1.1 }));
  // forearm
  const arm = mul(forward, -1);
  for (const sign of [-1, 1]) {
    const p0 = sign < 0 ? wl : wr;
    const pts = spline([p0, add(add(p0, arm, 0.55 * s), across, sign * 0.04 * s), add(add(p0, arm, 1.5 * s), across, sign * 0.1 * s)], 5);
    palmLines.push(line(pts, same(pts, mul(across, sign)), { alpha: 0.55 }));
  }
  const armPoly = [wl, wr, add(add(wr, arm, 1.5 * s), across, 0.1 * s), add(add(wl, arm, 1.5 * s), across, -0.1 * s)];
  // creases in the palm
  const heartA = add(mcp[0], forward, -0.42 * s), heartB = add(mcp[3], forward, -0.2 * s);
  const heart = spline([heartA, add(lerp(heartA, heartB, 0.5), forward, -0.1 * s), heartB], 5);
  palmLines.push(line(heart, same(heart, forward), { weight: 0.65, alpha: 0.55, crease: true }));
  const lifeC = add(tb.c[1], across, 0.2 * s);
  const life = spline([add(mcp[0], forward, -0.28 * s), add(lerp(add(mcp[0], forward, -0.28 * s), lifeC, 0.6), across, 0.1 * s), lifeC, add(wrist, across, -0.06 * s)], 5);
  palmLines.push(line(life, same(life, across), { weight: 0.65, alpha: 0.5, crease: true }));
  d.parts.push({ poly: armPoly, lines: [] }, { poly: palmPoly, lines: palmLines });

  // webs between neighbouring fingers, and between thumb and index
  /** @type {Line[]} */
  const webs = [];
  for (let i = 0; i < 3; i++) {
    const f1 = FINGERS[i], f2 = FINGERS[i + 1];
    if (!straight[f1] && !straight[f2]) continue;
    const p1 = add(rb[f1].c[0], across, rb[f1].r[0]), p2 = add(rb[f2].c[0], across, -rb[f2].r[0]);
    const web = spline([p1, add(lerp(p1, p2, 0.5), forward, -0.07 * s), p2], 4);
    webs.push(line(web, same(web, forward), { weight: 0.9 }));
  }
  d.parts.push({ poly: [], lines: webs });

  const extended = FINGERS.filter((f) => straight[f]);
  for (const f of extended) {
    const g = rb[f];
    /** @type {Line[]} */
    const lines = [line(g.outline, g.normals, { weight: 1.15 })];
    for (const j of [1, 2]) {
      const i = g.centre.findIndex((p) => p.k >= j / 4 + 0.07);
      const w = g.radius[i] * 0.72, m = g.centre[i], n = g.nrm[i], t = g.tan[i];
      const pts = [add(m, n, w), add(add(m, t, g.radius[i] * 0.18), n, 0), add(m, n, -w)];
      lines.push(line(spline(pts, 4), same(spline(pts, 4), t), { weight: 0.6, alpha: 0.6, crease: true }));
    }
    d.parts.push({ poly: g.poly, lines });
  }
  for (const f of FINGERS.filter((f) => !straight[f])) {
    const lp = lump(f);
    d.parts.push({ poly: lp.poly, lines: [line(lp.outline, lp.normals, { weight: 1.05 })] });
  }
  d.parts.push({ poly: tb.poly, lines: [line(tb.outline, tb.normals, { weight: 1.15 })] });
  return d;
}

/** @param {CanvasRenderingContext2D} ctx @param {P[]} poly */
function polyPath(ctx, poly) {
  if (poly.length < 3) return;
  const p = area(poly) < 0 ? poly.slice().reverse() : poly;
  ctx.moveTo(p[0].x, p[0].y);
  for (let i = 1; i < p.length; i++) ctx.lineTo(p[i].x, p[i].y);
  ctx.closePath();
}

/** Runs of points whose outward normal faces away from the light, nudged inside the line. @param {Line} l @returns {P[][]} */
function shadowRuns(l) {
  const runs = /** @type {P[][]} */ ([]);
  let cur = /** @type {P[]} */ ([]);
  l.pts.forEach((p, i) => {
    const n = l.out[i];
    if (dot(n, TO_LIGHT) < -0.1) cur.push({ x: p.x - n.x * 1.8, y: p.y - n.y * 1.8 });
    else { if (cur.length > 2) runs.push(cur); cur = []; }
  });
  if (cur.length > 2) runs.push(cur);
  return runs;
}

/**
 * Draw one hand into ctx, which already holds the paper.
 * @param {CanvasRenderingContext2D} ctx @param {Drawing} d @param {Palette} pal
 * @param {{ side: "left" | "right"; boil: number; seed: number; mixIn: number; dpr: number }} o mixIn 0..1 is how much of the other colour is hatched in
 */
export function drawHand(ctx, d, pal, o) {
  const own = o.side === "left" ? pal.blue : pal.red, other = o.side === "left" ? pal.red : pal.blue;
  const w = (/** @type {number} */ k) => k * o.dpr;
  ctx.save();
  ctx.fillStyle = pal.paper;
  // each part: paper first, so it hides what is behind it, then its own keyline
  for (const part of d.parts) {
    if (part.poly.length) { ctx.beginPath(); polyPath(ctx, part.poly); ctx.fill(); }
    ctx.globalCompositeOperation = "source-over";
    for (const l of part.lines) {
      pencil(ctx, l.pts, { key: o.seed * 60 + l.key, boil: o.boil, color: pal.graphite, width: w(1.3 * l.weight), alpha: l.alpha, amp: w(0.9) });
    }
  }
  // hatching is clipped to the whole hand
  ctx.save();
  ctx.beginPath();
  for (const part of d.parts) polyPath(ctx, part.poly);
  ctx.clip("nonzero");
  ctx.globalCompositeOperation = "multiply";
  hatch(ctx, d, own, o.side === "left" ? 38 : -38, 1, o.seed + o.boil, w(1.1), 0.5, false);
  if (o.mixIn > 0.02) hatch(ctx, d, other, o.side === "left" ? -42 : 42, o.mixIn, o.seed + 500 + o.boil, w(1.1), 0.6, { x: o.side === "left" ? 1 : -1, y: 0 });
  ctx.restore();
  // the coloured pencil traces the shadow edge, with short strokes leaning in from it
  ctx.globalCompositeOperation = "multiply";
  for (const part of d.parts) {
    for (const l of part.lines) {
      if (l.crease) continue;
      shadowRuns(l).forEach((run, i) => {
        pencil(ctx, run, { key: o.seed * 60 + l.key * 5 + i + 900, boil: o.boil, color: own, width: w(2), alpha: 0.65, amp: w(1) });
        ctx.strokeStyle = own; ctx.lineWidth = w(1); ctx.globalAlpha = 0.5; ctx.beginPath();
        for (let k = 1; k < run.length - 1; k += 2) {
          const n = l.out[0] && unit(sub(run[k], run[k - 1]));
          const inward = { x: n.y, y: -n.x };
          const dirIn = dot(inward, TO_LIGHT) > 0 ? inward : mul(inward, -1);
          const len = (0.05 + 0.04 * (hash(k + o.seed + o.boil * 3) * 0.5 + 0.5)) * d.s;
          ctx.moveTo(run[k].x, run[k].y); ctx.lineTo(run[k].x + dirIn.x * len, run[k].y + dirIn.y * len);
        }
        ctx.stroke(); ctx.globalAlpha = 1;
      });
    }
  }
  ctx.restore();
}

/**
 * Parallel pencil lines across the hand, denser on the shadow side.
 * @param {CanvasRenderingContext2D} ctx @param {Drawing} d @param {string} color @param {number} deg
 * @param {number} strength 0..1 @param {number} seed @param {number} width @param {number} alpha
 * @param {P | false} toward the other hand's colour is hatched mostly on the side that faces this way
 */
function hatch(ctx, d, color, deg, strength, seed, width, alpha, toward) {
  const dir = rot(d.forward, deg), perp = { x: -dir.y, y: dir.x };
  const gap = Math.max(3.4, d.s * 0.07);
  const half = d.s * 2.1;
  ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineCap = "round";
  for (let i = -Math.ceil(half / gap); i <= Math.ceil(half / gap); i++) {
    const c = add(d.centre, perp, i * gap);
    const sf = Math.min(1, Math.max(0, 0.5 - dot(sub(c, d.centre), TO_LIGHT) / (1.4 * d.s)));
    const want = toward ? strength * Math.min(1, Math.max(0, 0.25 + dot(sub(c, d.centre), toward) / (0.9 * d.s))) : 0.12 + 1.0 * sf;
    if (hash(i * 17 + 3) * 0.5 + 0.5 > want) continue;
    const jitter = hash(i * 11 + seed) * gap * 0.12;
    const a = add(add(c, dir, -half), perp, jitter), b = add(add(c, dir, half), perp, jitter * 0.6 + hash(i + seed * 3) * 0.6);
    ctx.globalAlpha = alpha * (0.65 + 0.35 * (hash(i * 5 + seed * 7) * 0.5 + 0.5));
    ctx.beginPath(); smoothPath(ctx, wobble([a, b], i + 31, seed, 0.7, 14)); ctx.stroke();
  }
  ctx.globalAlpha = 1;
}
