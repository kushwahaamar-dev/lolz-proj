// @ts-check
// Traces each hand the camera sees as a pencil drawing laid on the picture, so the person can tell what the model is
// looking at. The whole hand is one closed graphite outline. The two raised fingers are drawn over it in pencil colour with
// hatching inside: blue for the left hand and red for the right in `mirror`; in `window` the index finger is blue and the
// middle finger red, the two forces that sit on them. Lines are redrawn three ways, eight times a second, like the front page.
import { hash } from "./pencil.js";

/** @typedef {import("../types").Scene} Scene */
/** @typedef {import("../types").Hand} Hand */

const BLUE = "rgb(96, 156, 255)", RED = "rgb(255, 104, 130)", GRAPHITE = "rgb(226, 228, 238)";
const BOIL_PER_SECOND = 8;
const CHAINS = { thumb: [1, 2, 3, 4], index: [5, 6, 7, 8], middle: [9, 10, 11, 12], ring: [13, 14, 15, 16], little: [17, 18, 19, 20] };
/** Finger thickness as a share of the hand size (wrist to middle knuckle). */
const THICK = { thumb: 0.25, index: 0.21, middle: 0.22, ring: 0.2, little: 0.17 };
const PALM = [0, 1, 5, 9, 13, 17];
const LINE = 0.055;

/** @typedef {{ x: number; y: number }} P */
/** @typedef {{ names: (keyof typeof CHAINS)[]; palm: boolean; colour: string }} Group */

/** @param {HTMLCanvasElement} canvas @param {boolean} still no boiling */
export function createTrace(canvas, still) {
  const ctx = /** @type {CanvasRenderingContext2D} */ (canvas.getContext("2d"));
  const layer = document.createElement("canvas"), g = /** @type {CanvasRenderingContext2D} */ (layer.getContext("2d"));
  const hatch = document.createElement("canvas"), hg = /** @type {CanvasRenderingContext2D} */ (hatch.getContext("2d"));

  /**
   * The thick strokes of some fingers (and the palm), `extra` pixels fatter than the finger itself.
   * @param {CanvasRenderingContext2D} c @param {P[]} p @param {number} size @param {Group} group @param {number} extra
   */
  function paint(c, p, size, group, extra) {
    c.lineCap = "round"; c.lineJoin = "round";
    for (const name of group.names) {
      c.lineWidth = THICK[name] * size + extra;
      c.beginPath();
      CHAINS[name].forEach((id, n) => (n ? c.lineTo(p[id].x, p[id].y) : c.moveTo(p[id].x, p[id].y)));
      c.stroke();
    }
    if (group.palm) {
      c.beginPath();
      PALM.forEach((id, n) => (n ? c.lineTo(p[id].x, p[id].y) : c.moveTo(p[id].x, p[id].y)));
      c.closePath();
      c.fill();
      c.lineWidth = 0.17 * size + extra;
      c.stroke();
    }
  }

  /**
   * One outline of a group of fingers drawn into `layer`, in one colour, with the wrist end faded out.
   * @param {P[]} p @param {number} size @param {Group} group @param {number} line
   */
  function outline(p, size, group, line) {
    g.globalCompositeOperation = "source-over";
    g.fillStyle = g.strokeStyle = "#fff";
    paint(g, p, size, group, 2 * line);
    g.globalCompositeOperation = "destination-out";
    paint(g, p, size, group, 0);
    if (!group.palm) {
      // a finger starts at its knuckle: take the round ends out of the palm
      for (const name of group.names) {
        const k = p[CHAINS[name][0]];
        g.beginPath(); g.arc(k.x, k.y, THICK[name] * size * 0.62 + line, 0, 7); g.fill();
      }
    } else {
      // no box at the wrist: the line fades out toward it
      const w = p[0], m = p[9];
      const fade = g.createLinearGradient(w.x, w.y, w.x + (m.x - w.x) * 0.55, w.y + (m.y - w.y) * 0.55);
      fade.addColorStop(0, "rgba(0,0,0,1)"); fade.addColorStop(1, "rgba(0,0,0,0)");
      g.fillStyle = fade; g.fillRect(0, 0, layer.width, layer.height);
    }
    g.globalCompositeOperation = "source-over";
  }

  /** Diagonal pencil hatching inside the fingers of a group. @param {P[]} p @param {number} size @param {Group} group @param {number} take */
  function hatching(p, size, group, take) {
    hg.globalCompositeOperation = "source-over";
    hg.clearRect(0, 0, hatch.width, hatch.height);
    hg.strokeStyle = "#fff"; hg.lineCap = "round"; hg.lineJoin = "round";
    paint(hg, p, size, { ...group, palm: false }, -0.045 * size);
    hg.globalCompositeOperation = "source-in";
    hg.strokeStyle = group.colour; hg.lineWidth = Math.max(1, size * 0.014);
    const gap = size * 0.07, shift = (take % 3) * gap / 3;
    hg.beginPath();
    for (let x = -hatch.height + shift; x < hatch.width; x += gap) { hg.moveTo(x, hatch.height); hg.lineTo(x + hatch.height * 0.7, 0); }
    hg.stroke();
    hg.globalCompositeOperation = "source-over";
  }

  return {
    /** @param {Scene} scene @param {number} now */
    draw(scene, now) {
      const dpr = Math.min(devicePixelRatio || 1, 2);
      const w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      ctx.clearRect(0, 0, w, h);
      if (scene.phase === "released" || scene.phase === "healing") return;
      const short = Math.min(w, h);
      const take = still ? 0 : Math.floor((now / 1000) * BOIL_PER_SECOND);
      const dim = scene.purple ? 0.38 : 1;
      for (const hand of scene.hands) {
        const size = hand.size * short;
        const line = Math.max(1.5, LINE * size);
        let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
        for (const q of hand.points) { x0 = Math.min(x0, q.x); y0 = Math.min(y0, q.y); x1 = Math.max(x1, q.x); y1 = Math.max(y1, q.y); }
        const pad = size * 0.5;
        const bx = Math.max(0, Math.floor(x0 * short - pad)), by = Math.max(0, Math.floor(y0 * short - pad));
        const bw = Math.min(w, Math.ceil(x1 * short + pad)) - bx, bh = Math.min(h, Math.ceil(y1 * short + pad)) - by;
        if (bw < 4 || bh < 4) continue;
        for (const c of [layer, hatch]) { if (c.width < bw) c.width = bw; if (c.height < bh) c.height = bh; }

        /** @type {Group[]} */
        const groups = scene.view === "mirror"
          ? [{ names: ["index", "middle"], palm: false, colour: hand.side === "left" ? BLUE : RED }]
          : [{ names: ["index"], palm: false, colour: BLUE }, { names: ["middle"], palm: false, colour: RED }];
        /** @type {Group} */
        const whole = { names: ["thumb", "index", "middle", "ring", "little"], palm: true, colour: GRAPHITE };

        // each of the last two drawings, the older one faint: the line looks drawn twice
        for (const [age, alpha] of /** @type {const} */ ([[1, 0.22], [0, 1]])) {
          const k = take - age;
          const p = hand.points.map((q, id) => ({
            x: q.x * short - bx + hash(id * 7 + k * 31) * size * 0.012,
            y: q.y * short - by + hash(id * 13 + k * 17) * size * 0.012,
          }));
          const wid = line * (1 + 0.25 * hash(k * 5 + 3));
          const a = alpha * dim * (hand.unseen > 0 ? 0.45 : 1);
          g.clearRect(0, 0, layer.width, layer.height);
          outline(p, size, whole, wid * 0.8);
          ctx.globalAlpha = a * 0.6;
          ctx.drawImage(layer, 0, 0, bw, bh, bx, by, bw, bh);
          for (const group of scene.purple ? [] : groups) {
            g.clearRect(0, 0, layer.width, layer.height);
            outline(p, size, group, wid);
            g.globalCompositeOperation = "source-in"; g.fillStyle = group.colour; g.fillRect(0, 0, layer.width, layer.height); g.globalCompositeOperation = "source-over";
            ctx.globalAlpha = a;
            ctx.drawImage(layer, 0, 0, bw, bh, bx, by, bw, bh);
            if (age === 0) {
              hatching(p, size, group, take);
              ctx.globalAlpha = a * 0.55;
              ctx.drawImage(hatch, 0, 0, bw, bh, bx, by, bw, bh);
            }
          }
        }
      }
      ctx.globalAlpha = 1;
      // Purple is an absence: no outline shows through its heart
      if (scene.purple) {
        ctx.globalCompositeOperation = "destination-out";
        ctx.beginPath(); ctx.arc(scene.purple.x * short, scene.purple.y * short, scene.purple.r * short * 0.95, 0, 7); ctx.fill();
        ctx.globalCompositeOperation = "source-over";
      }
    },
    clear() { ctx.clearRect(0, 0, canvas.width, canvas.height); },
  };
}
