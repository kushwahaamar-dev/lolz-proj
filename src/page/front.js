// @ts-check
// The front page performs the ritual by itself: the real engine, two drawn hands, a time sheet, and a hole burnt in the paper.

import { layout, drawHand } from "./hand-art.js";
import { drawBlue, drawRed, drawPurple, drawAim, focusLines, toPx } from "./forces-art.js";
import { torn, clipWithHoles, drawEdge, ease } from "./burn.js";
import { buildRun, FPS, stamp } from "./run.js";
import { fill, drawSheet } from "./timesheet.js";

/** @typedef {import("./run.js").Run} Run */
/** @typedef {import("../types").Scene} Scene */

/** The takes the front page plays in turn. */
const TAKES = /** @type {{ view: import("../types").View; which: string }[]} */ ([{ view: "mirror", which: "uncross-aside" }, { view: "mirror", which: "open-at-camera" }]);
/** Where in the take to stand when motion is off: Purple held, aim shown. */
const STILL = 5 * FPS;
/** The page opens a moment before the fingertips touch, which is also where the poster in the CSS was drawn. */
const OPENING = 90;
/** Later takes start with the hands already coming up, so the sheet is never empty. */
const START = 30;
const HEAL = 3000;
const CX = 16 / 18;
/** The frame shows a window one unit wide, centred where the hands meet; this is how far it is zoomed in. @param {number} aspect */
const zoomFor = (aspect) => Math.min(1.8, Math.max(1.1, aspect));
const CENTRE_Y = 0.55;

/** @param {Element} el @returns {{ paper: string; graphite: string; blue: string; red: string; violet: string; line: string }} */
function palette(el) {
  const c = getComputedStyle(el), g = (/** @type {string} */ n) => c.getPropertyValue(n).trim();
  return { paper: g("--paper"), graphite: g("--graphite"), blue: g("--pencil-blue"), red: g("--pencil-red"), violet: g("--pencil-violet"), line: g("--sheet-line") };
}

/**
 * @param {{ sheet: HTMLElement; frame: HTMLElement; art: HTMLCanvasElement; edge: HTMLCanvasElement; times: HTMLCanvasElement; clock: HTMLElement; cuts: HTMLElement[]; still: boolean }} dom
 */
export function createFront(dom) {
  const ctx = /** @type {CanvasRenderingContext2D} */ (dom.art.getContext("2d"));
  const ectx = /** @type {CanvasRenderingContext2D} */ (dom.edge.getContext("2d"));
  const tctx = /** @type {CanvasRenderingContext2D} */ (dom.times.getContext("2d"));
  let pal = palette(dom.sheet);
  let dpr = 1, fw = 0, fh = 0, tw = 0, th = 0;
  let takeNo = -1, run = /** @type {Run} */ (buildRun("mirror", "uncross-aside")), cells = fill(run);
  let playing = !dom.still, raf = 0, origin = 0, held = 0, lastKey = "", burning = false;

  /** The take is over once the hole has healed: no blank sheet between takes. */
  let playUntil = 0;
  function nextTake() {
    takeNo = (takeNo + 1) % TAKES.length;
    run = buildRun(TAKES[takeNo].view, TAKES[takeNo].which);
    const lastShot = run.scenes.findLastIndex((x) => x.shot);
    playUntil = lastShot < 0 ? run.length : Math.min(run.length, lastShot + Math.round(0.3 * FPS));
    cells = fill(run);
    for (const c of dom.cuts) c.textContent = String(takeNo + 1);
  }
  nextTake();
  held = dom.still ? STILL : OPENING;

  function resize() {
    dpr = Math.min(2, window.devicePixelRatio || 1);
    const f = dom.frame.getBoundingClientRect(), s = dom.sheet.getBoundingClientRect(), t = dom.times.getBoundingClientRect();
    fw = Math.round(f.width); fh = Math.round(f.height); tw = Math.round(t.width); th = Math.round(t.height);
    dom.art.width = Math.round(fw * dpr); dom.art.height = Math.round(fh * dpr);
    dom.edge.width = Math.round(s.width * dpr); dom.edge.height = Math.round(s.height * dpr);
    dom.times.width = Math.round(tw * dpr); dom.times.height = Math.round(th * dpr);
    lastKey = "";
    pal = palette(dom.sheet);
    draw(Math.floor(held));
  }

  /** The step to show is the latest even one: drawings are made on twos. @param {number} n */
  function draw(n) {
    n = Math.min(Math.max(0, n), run.length - 1);
    const boil = Math.floor(n / 3) % 3;
    const shown = n - (n % 2);
    const key = `${takeNo}.${shown}.${boil}.${n}.${fw}.${tw}`;
    if (key === lastKey) return;
    lastKey = key;
    const s = run.scenes[shown];
    if (fw && fh) paintFrame(s, boil, n);
    if (tw && th) drawSheet(tctx, tw, th, dpr, run, cells, n, pal);
    dom.clock.textContent = stamp(n);
    paintHole(run.scenes[n], n);
  }

  /** @param {Scene} s @param {number} boil @param {number} n */
  function paintFrame(s, boil, n) {
    const zoom = zoomFor(fw / fh), px = fh * zoom * dpr;
    const v = { px, x0: CX - fw / (fh * zoom) / 2, y0: CENTRE_Y - 0.5 / zoom };
    const ink = { pal: { paper: pal.paper, graphite: pal.graphite, blue: pal.blue, red: pal.red }, boil, dpr, now: s.t };
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalCompositeOperation = "source-over";
    ctx.fillStyle = pal.paper; ctx.fillRect(0, 0, dom.art.width, dom.art.height);
    // what the room looks like once Purple has gone: nothing is drawn where the hole is, the sheet clips it
    const mix = s.joined * (s.phase === "joining" || s.phase === "holding" ? 1 : 0.3);
    for (const h of s.hands) {
      drawHand(ctx, layout(h, v), ink.pal, { side: h.side, boil, seed: h.side === "left" ? 1 : 2, mixIn: s.blue || s.red || s.purple ? mix : 0, dpr });
    }
    if (s.aim && s.purple && s.phase === "holding") {
      const a = toPx(s.aim, v), p = toPx(s.purple, v);
      drawAim(ctx, p, a, s.releasable, ink);
    }
    if (s.blue) drawBlue(ctx, s.blue, v, ink);
    if (s.red) drawRed(ctx, s.red, v, ink);
    if (s.purple) { const p = toPx(s.purple, v); drawPurple(ctx, p.x, p.y, p.r, ink); }
    if (run.impact >= 0 && n >= run.impact && n < run.impact + 6) {
      const b = s.blue ?? run.scenes[run.impact].blue, r = s.red ?? run.scenes[run.impact].red;
      const at = b && r ? toPx({ x: (b.x + r.x) / 2, y: (b.y + r.y) / 2, r: 0 }, v) : null;
      if (at) focusLines(ctx, at.x, at.y, 0.2 * fh, 0.8 * fh, ink, Math.floor((n - run.impact) / 2));
    }
    if (s.shot && s.t < s.shot.born + s.shot.lasts) {
      const k = ease((s.t - s.shot.born) / s.shot.lasts);
      const a = toPx(s.shot.from, v), b = toPx(s.shot.to, v);
      const x = a.x + (b.x - a.x) * k, y = a.y + (b.y - a.y) * k, r = a.r + (b.r - a.r) * k;
      for (let i = 1; i <= 6; i++) {
        const back = k - i * 0.025;
        if (back < 0) break;
        const bx = a.x + (b.x - a.x) * back, by = a.y + (b.y - a.y) * back;
        ctx.strokeStyle = pal.graphite; ctx.globalAlpha = 0.5 - i * 0.07; ctx.lineWidth = dpr * 1.3;
        ctx.beginPath(); ctx.moveTo(bx, by - a.r * 0.5 * (i % 2 ? 1 : -1)); ctx.lineTo(bx - (b.x - a.x) * 0.02, by - a.r * 0.5 * (i % 2 ? 1 : -1)); ctx.stroke();
      }
      ctx.globalAlpha = 1;
      drawPurple(ctx, x, y, Math.min(r, fh * 1.6), ink);
    }
  }

  /** The hole in the whole sheet, where Purple went. @param {Scene} s @param {number} n */
  function paintHole(s, n) {
    const e = ectx;
    e.setTransform(1, 0, 0, 1, 0, 0); e.clearRect(0, 0, dom.edge.width, dom.edge.height);
    const sh = s.shot;
    if (!sh || burning) { if (!burning) dom.sheet.style.clipPath = ""; return; }
    const f = dom.frame.getBoundingClientRect(), sr = dom.sheet.getBoundingClientRect();
    const ox = f.left - sr.left, oy = f.top - sr.top;
    const zoom = zoomFor(fw / fh), px = fh * zoom, x0 = CX - fw / px / 2, y0 = CENTRE_Y - 0.5 / zoom;
    const to = (/** @type {{x:number;y:number;r:number}} */ d) => ({ x: (d.x - x0) * px + ox, y: (d.y - y0) * px + oy, r: d.r * px });
    const age = s.t - sh.born, k = ease(age / sh.lasts);
    // the burn stays in the drawing frame and does not reach the words
    const right = ox + fw, cap = fh * 0.9;
    const a = to(sh.from), b = to(sh.to);
    for (const d of [a, b]) { d.x = Math.min(d.x, right - d.r * 0.2); d.r = Math.min(d.r, cap); }
    const head = { x: a.x + (b.x - a.x) * k, y: a.y + (b.y - a.y) * k, r: a.r + (b.r - a.r) * k };
    const heal = ease((s.t - (sh.born + sh.lasts)) / HEAL);
    if (heal >= 1) { dom.sheet.style.clipPath = ""; return; }
    const grow = Math.min(1, age / 140);
    const scale = (1 - heal) * 1.12 * grow;
    const hole = torn(a, head, Math.max(a.r, 4) * scale, Math.max(head.r, 4) * scale, Math.floor(n / 3));
    dom.sheet.style.clipPath = clipWithHoles(sr.width, sr.height, [hole]);
    e.setTransform(1, 0, 0, 1, 0, 0); e.scale(dpr, dpr);
    drawEdge(e, hole, 1 - heal * 0.8, n, 1);
  }

  /** @param {number} now */
  function loop(now) {
    raf = requestAnimationFrame(loop);
    if (!playing || burning) return;
    if (!origin) origin = now - (held / FPS) * 1000;
    held = ((now - origin) / 1000) * FPS;
    if (held >= playUntil) { nextTake(); origin = now - (START / FPS) * 1000; held = START; lastKey = ""; }
    const n = Math.floor(held);
    if (n % 2 === 0 || n % 3 === 0 || Math.floor(held - 0.0001) !== n) draw(n);
  }

  function start() {
    if (!raf) raf = requestAnimationFrame(loop);
  }

  new ResizeObserver(() => requestAnimationFrame(resize)).observe(dom.sheet);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) { cancelAnimationFrame(raf); raf = 0; }
    else if (playing) { origin = 0; start(); }
  });
  resize();
  if (playing) start();

  return {
    get playing() { return playing; },
    /** @param {boolean} on */
    set(on) {
      playing = on;
      if (on) { origin = 0; start(); } else { cancelAnimationFrame(raf); raf = 0; }
    },
    resize,
    /**
     * The paper is burnt away from a point until nothing is left of it.
     * @param {{ x: number; y: number }} at viewport pixels
     * @returns {Promise<void>}
     */
    burnAway(at) {
      burning = true;
      const sr = dom.sheet.getBoundingClientRect();
      const cx = at.x - sr.left, cy = at.y - sr.top;
      const reach = Math.hypot(Math.max(cx, sr.width - cx), Math.max(cy, sr.height - cy)) + 80;
      return new Promise((resolve) => {
        const t0 = performance.now(), D = 1100;
        const step = (/** @type {number} */ now) => {
          const k = ease((now - t0) / D), r = 10 + (reach - 10) * k;
          const hole = torn({ x: cx, y: cy }, { x: cx, y: cy }, r, r, Math.floor(now / 125));
          dom.sheet.style.clipPath = clipWithHoles(sr.width, sr.height, [hole]);
          ectx.setTransform(1, 0, 0, 1, 0, 0); ectx.clearRect(0, 0, dom.edge.width, dom.edge.height); ectx.scale(dpr, dpr);
          drawEdge(ectx, hole, 1, Math.floor(now / 42), 1);
          if (now - t0 < D) requestAnimationFrame(step);
          else { ectx.clearRect(0, 0, dom.edge.width, dom.edge.height); resolve(); }
        };
        requestAnimationFrame(step);
      });
    },
    /** Put the paper back. */
    restore() {
      burning = false; origin = 0; lastKey = "";
      dom.sheet.style.clipPath = "";
      ectx.setTransform(1, 0, 0, 1, 0, 0); ectx.clearRect(0, 0, dom.edge.width, dom.edge.height);
      resize();
    },
    /** @param {number} step show this step of the current take, with motion off */
    show(step) { held = step; lastKey = ""; draw(step); },
    /** @returns {Run} */
    get take() { return run; },
  };
}
