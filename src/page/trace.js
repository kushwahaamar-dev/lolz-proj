// @ts-check
// Traces each hand the camera sees in its own pencil colour, so the person can tell what the model is looking at.
// Left is blue and right is red. With one hand in `window` the index finger is blue and the middle finger red, the two
// forces that sit on them. Lines are redrawn three ways, eight times a second, like the front page.

/** @typedef {import("../types").Scene} Scene */
/** @typedef {import("../types").Hand} Hand */

const BLUE = "rgb(96, 156, 255)", RED = "rgb(255, 104, 130)", GRAPHITE = "rgb(235, 235, 240)";
const FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];
const PALM = [0, 1, 5, 9, 13, 17, 0];
const BOIL_PER_SECOND = 8;

/** @param {HTMLCanvasElement} canvas @param {boolean} still no boiling */
export function createTrace(canvas, still) {
  const ctx = /** @type {CanvasRenderingContext2D} */ (canvas.getContext("2d"));

  /** @param {number} seed */
  const wobble = (seed) => Math.sin(seed * 12.9898) * 43758.5453 % 1;

  return {
    /** @param {Scene} scene @param {number} now */
    draw(scene, now) {
      const dpr = Math.min(devicePixelRatio || 1, 2);
      const w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      ctx.clearRect(0, 0, w, h);
      if (scene.phase === "released" || scene.phase === "healing" || scene.purple) return;
      const short = Math.min(w, h);
      const take = still ? 0 : Math.floor((now / 1000) * BOIL_PER_SECOND) % 3;
      ctx.lineCap = "round"; ctx.lineJoin = "round";
      ctx.lineWidth = Math.max(2, short * 0.005);
      for (const hand of scene.hands) {
        ctx.globalAlpha = hand.unseen > 0 ? 0.4 : 0.9;
        const body = scene.view === "mirror" ? (hand.side === "left" ? BLUE : RED) : GRAPHITE;
        const p = hand.points;
        /** @param {number[]} ids @param {string} colour @param {number} k */
        const line = (ids, colour, k) => {
          ctx.strokeStyle = colour; ctx.beginPath();
          ids.forEach((id, n) => {
            const jx = wobble(id * 7 + take * 31 + k) * short * 0.003, jy = wobble(id * 13 + take * 17 + k) * short * 0.003;
            const x = p[id].x * short + jx, y = p[id].y * short + jy;
            if (n === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          });
          ctx.stroke();
        };
        line(PALM, body, 0);
        FINGERS.forEach((ids, f) => {
          const colour = scene.view === "window" ? (f === 1 ? BLUE : f === 2 ? RED : GRAPHITE) : body;
          line(ids, colour, f + 1);
        });
      }
      ctx.globalAlpha = 1;
    },
    clear() { ctx.clearRect(0, 0, canvas.width, canvas.height); },
  };
}
