// @ts-check
// A time sheet: one row for every 1/24 second, a heavy line at each second, drawing numbers written on twos, long holds
// drawn as a line. It is filled in from the take the engine just made.

import { pencil } from "./pencil.js";
import { FPS, stamp } from "./run.js";

/** @typedef {import("./run.js").Run} Run */
/** @typedef {import("../types").Scene} Scene */

const ROW = 15;
const COLS = [
  { name: "A", w: 30 },
  { name: "B", w: 30 },
  { name: "C", w: 30 },
];
const FRAME_COL = 30;

/** @param {Scene} s @param {number} i 0 left hand, 1 right hand, 2 the forces */
function pose(s, i) {
  if (i === 2) {
    const f = s.purple ?? s.blue ?? s.red;
    return f ? `${(f.x * 200) | 0},${(f.y * 200) | 0},${(f.r * 400) | 0}${s.blue ? "b" : ""}${s.red ? "r" : ""}${s.purple ? "p" : ""}` : "";
  }
  const h = s.hands.find((x) => x.side === (i === 0 ? "left" : "right"));
  return h ? `${(h.tip.x * 300) | 0},${(h.tip.y * 300) | 0},${h.pose}` : "";
}

/**
 * For each column and step: the drawing number to write, "-" for a hold, "x" when nothing is drawn.
 * @param {Run} run
 */
export function fill(run) {
  /** @type {string[][]} */
  const cells = [[], [], []];
  for (let c = 0; c < 3; c++) {
    let n = 0, prev = "-";
    for (let step = 0; step < run.length; step++) {
      const key = pose(run.scenes[step - (step % 2)], c);
      if (!key) { cells[c].push(prev === "x" || prev === "xx" ? "xx" : "x"); prev = cells[c][step]; continue; }
      if (step % 2 === 0) {
        const before = pose(run.scenes[Math.max(0, step - 2)], c);
        if (key !== before || prev === "x" || prev === "xx") n++;
        cells[c].push(key !== before || step === 0 || prev === "x" || prev === "xx" ? String(n) : "-");
      } else cells[c].push("-");
      prev = cells[c][step];
    }
  }
  return cells;
}

/** @param {Run} run @param {number} step */
function notes(run, step) {
  const out = [];
  for (const h of run.scenes[step].happened) {
    if (h === "blue") out.push("蒼");
    else if (h === "red") out.push("赫");
    else if (h === "purple") out.push("茈");
    else if (h === "impact") out.push("!");
    else if (h === "release") out.push("止め");
  }
  return out.join(" ");
}

/**
 * @param {CanvasRenderingContext2D} ctx @param {number} w css pixels @param {number} h css pixels @param {number} dpr
 * @param {Run} run @param {string[][]} cells @param {number} step the row being shown
 * @param {{ paper: string; line: string; graphite: string; blue: string; red: string; violet: string }} pal
 */
export function drawSheet(ctx, w, h, dpr, run, cells, step, pal) {
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const top = h * 0.36;
  const first = Math.floor(step - top / ROW) - 1, last = Math.ceil(step + (h - top) / ROW) + 1;
  const x0 = 4, grid = FRAME_COL + COLS.reduce((a, c) => a + c.w, 0), actionX = x0 + grid;
  const font = '600 10px "Zen Kaku Gothic New", system-ui, sans-serif';
  ctx.textBaseline = "middle"; ctx.font = font;
  for (let n = first; n <= last; n++) {
    if (n < 0 || n >= run.length) continue;
    const y = top + (n - step) * ROW;
    const sec = n % FPS === 0;
    ctx.strokeStyle = pal.line; ctx.lineWidth = sec ? 1.6 : 0.6;
    ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(w - 4, y); ctx.stroke();
    if (sec) { ctx.fillStyle = pal.graphite; ctx.textAlign = "left"; ctx.fillText(`${n / FPS}s`, x0 + 2, y + ROW / 2); }
    else if (n % 6 === 0) { ctx.fillStyle = pal.line; ctx.textAlign = "right"; ctx.fillText(String(n % FPS), x0 + FRAME_COL - 4, y + ROW / 2); }
    let x = x0 + FRAME_COL;
    for (let c = 0; c < 3; c++) {
      const v = cells[c][n];
      const colour = c === 0 ? pal.blue : c === 1 ? pal.red : pal.violet;
      ctx.fillStyle = colour; ctx.strokeStyle = colour; ctx.textAlign = "center";
      if (v === "x") { ctx.fillText("×", x + COLS[c].w / 2, y + ROW / 2); }
      else if (v === "-" || v === "xx") {
        if (v === "-" && cells[c][n - 1] !== "x" ) { ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x + COLS[c].w / 2, y); ctx.lineTo(x + COLS[c].w / 2, y + ROW); ctx.stroke(); }
      } else if (v) ctx.fillText(v, x + COLS[c].w / 2, y + ROW / 2);
      x += COLS[c].w;
    }
    const note = notes(run, n);
    if (note) { ctx.fillStyle = pal.graphite; ctx.textAlign = "left"; ctx.font = '700 12px "Zen Kaku Gothic New", system-ui, sans-serif'; ctx.fillText(note, actionX + 6, y + ROW / 2); ctx.font = font; }
  }
  // column lines
  ctx.strokeStyle = pal.line; ctx.lineWidth = 0.8;
  let x = x0 + FRAME_COL;
  for (let c = 0; c <= 3; c++) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); x += COLS[c]?.w ?? 0; }
  ctx.beginPath(); ctx.moveTo(x0, 0); ctx.lineTo(x0, h); ctx.stroke();
  // a red pencil box round the row being shown
  const y = top, box = [{ x: x0 - 1, y: y - 1 }, { x: w - 3, y: y - 1.5 }, { x: w - 3, y: y + ROW + 1 }, { x: x0 - 1.5, y: y + ROW + 1.5 }, { x: x0 - 1, y: y - 2 }];
  pencil(ctx, box, { key: 77, boil: step % 3, color: pal.red, width: 1.8, alpha: 0.9, amp: 0.8 });
  void stamp;
}
