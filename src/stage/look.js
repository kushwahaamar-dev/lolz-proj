// @ts-check
// From a Scene to the numbers the shaders need. No GL in here, so it can be tested in node.
import { clamp01 } from "../math.js";

/** @typedef {import("../types").Scene} Scene */
/** @typedef {import("../types").Shot} Shot */

export const HEAL_SECONDS = 3;
export const KEY_MS = 250;           // the key drawing lasts three drawings at twelve a second, about this long
const IMPACT_TO_PURPLE = 250;        // ritual.js TIMES.impact
export const FLASH_GAP = 334;        // events that can flash are at least this far apart, so never more than three a second
const OPEN_BEFORE = 90, OPEN_AFTER = 230; // `away`: the ball opens around the moment of landing

/** @param {number} x */ const smooth = (x) => { const u = clamp01(x); return u * u * (3 - 2 * u); };
/** @param {number} a @param {number} b @param {number} k */ const mix = (a, b, k) => a + (b - a) * k;
/** @param {number} x */ const easeOutBack = (x) => { const c = 1.9; const u = x - 1; return 1 + (c + 1) * u * u * u + c * u * u; };

/**
 * Where a released Purple is, how big, and what it has cut out so far.
 * @param {Shot} shot @param {number} t milliseconds
 * @param {boolean} [slow] swallowing the view takes almost twice as long, for people who asked for no flashes
 * @returns {{ orb: { x: number; y: number; r: number; power: number } | null; cut: { ax: number; ay: number; bx: number; by: number; r: number } | null; land: number }}
 */
export function shotAt(shot, t, slow = false) {
  const { from, to, born, goes } = shot;
  const lasts = slow && goes === "at-camera" ? shot.lasts * 1.8 : shot.lasts;
  const land = born + lasts;
  const u = clamp01((t - born) / lasts);
  if (goes === "aside") {
    const e = Math.pow(u, 2.4);
    const x = mix(from.x, to.x, e), y = mix(from.y, to.y, e), r = from.r * (1 + 0.18 * u);
    return { orb: u < 1 ? { x, y, r, power: 1 } : null, cut: { ax: from.x, ay: from.y, bx: x, by: y, r: r * 0.92 }, land };
  }
  if (goes === "at-camera") {
    const r = mix(from.r, to.r, Math.pow(u, 2.6));
    return { orb: u < 1 ? { x: from.x, y: from.y, r, power: 1 } : null, cut: { ax: from.x, ay: from.y, bx: from.x, by: from.y, r: r * 0.97 }, land };
  }
  const e = 1 - Math.pow(1 - u, 2.2);
  const small = from.r * 0.28;
  const x = mix(from.x, to.x, e), y = mix(from.y, to.y, e);
  const o = smooth((t - (land - OPEN_BEFORE)) / (OPEN_BEFORE + OPEN_AFTER));
  const ball = o > 0 ? small * 0.6 + (to.r - small * 0.6) * easeOutBack(o) : 0;
  const fade = 1 - smooth((t - land) / 380);
  const orb = t < land + 380 ? { x, y, r: o > 0 ? Math.max(ball * 0.9, small) : mix(from.r, small, e), power: fade } : null;
  return { orb, cut: o > 0 && t < land + OPEN_AFTER + 40 ? { ax: to.x, ay: to.y, bx: to.x, by: to.y, r: ball } : null, land };
}

/** A short bright burst: up in a few milliseconds, gone in about 350. @param {number} ms since it began */
export function flashLevel(ms) {
  if (ms < 0 || ms > 700) return 0;
  return 0.85 * (1 - Math.exp(-ms / 12)) * Math.exp(-ms / 105);
}

export function createLook() {
  let impactAt = -1e9, impactX = 0, impactY = 0;
  let seenShot = -1e9, flashAt = -1e9, keyAllowed = true, flashX = 0, flashY = 0;
  const starts = /** @type {number[]} */ ([]);
  let lastT = -1e9, blueP = 0, redP = 0, lastJoined = 0, dimP = 0.94, drainP = 0, drainAt = [0, 0, 0.16];
  /** @type {number[] | null} */ let lastBlue = null;
  /** @type {number[] | null} */ let lastRed = null;
  let landShock = { t: -1e9, x: 0, y: 0 };

  /** Whether an event that flashes may start now: at least FLASH_GAP after the last one. @param {number} t */
  const may = (t) => starts.every((s) => t - s >= FLASH_GAP);
  /** @param {number} t */ const note = (t) => { starts.push(t); if (starts.length > 6) starts.shift(); };

  return {
    reset() { impactAt = -1e9; seenShot = -1e9; flashAt = -1e9; starts.length = 0; lastT = -1e9; blueP = redP = 0; lastJoined = 0; dimP = 0.94; drainP = 0; lastBlue = lastRed = null; landShock = { t: -1e9, x: 0, y: 0 }; },

    /**
     * @param {Scene} s @param {boolean} flashes
     */
    frame(s, flashes) {
      const t = s.t;
      if (t < lastT - 50) this.reset();
      const dt = lastT < -1e8 ? 0 : Math.min(100, t - lastT);
      lastT = t;

      const b0 = s.blue, r0 = s.red;
      // impact: the ritual says so, or Purple has just been born, which happened 250 ms after it
      const touched = s.joined >= 1 && lastJoined < 1;
      lastJoined = s.joined;
      if ((s.happened.includes("impact") || touched) && t - impactAt > 100) {
        impactAt = t;
        const bx = b0 && r0 ? (b0.x + r0.x) / 2 : s.purple?.x ?? 0, by = b0 && r0 ? (b0.y + r0.y) / 2 : s.purple?.y ?? 0;
        impactX = bx; impactY = by;
        keyAllowed = flashes && may(t);
        if (keyAllowed) note(t);
      } else if (s.purple && s.purple.born - IMPACT_TO_PURPLE > impactAt + 100) {
        impactAt = s.purple.born - IMPACT_TO_PURPLE;
        impactX = s.purple.x; impactY = s.purple.y;
        keyAllowed = flashes && may(impactAt);
        if (keyAllowed) note(impactAt);
      }
      const impactAge = t - impactAt;
      const key = keyAllowed && flashes && impactAge >= 0 && impactAge < KEY_MS ? 1 : 0;

      if (s.shot && s.shot.born !== seenShot) {
        seenShot = s.shot.born;
        if (flashes && may(s.shot.born)) { flashAt = s.shot.born; flashX = s.shot.from.x; flashY = s.shot.from.y; note(s.shot.born); }
        landShock = s.shot.goes === "away" ? { t: s.shot.born + s.shot.lasts, x: s.shot.to.x, y: s.shot.to.y } : { t: -1e9, x: 0, y: 0 };
      }
      const flash = flashes ? flashLevel(t - flashAt) : 0;

      // lights never cut: when a force goes (at the meeting it is replaced by Purple) it fades, slowly with flashes off
      const tau = flashes ? 70 : 550;
      const ease = (/** @type {number} */ cur, /** @type {number} */ target) => (dt === 0 ? target : target > cur && flashes ? target : cur + (target - cur) * (1 - Math.exp(-dt / tau)));
      blueP = ease(blueP, b0?.power ?? 0);
      redP = ease(redP, r0?.power ?? 0);

      // the picture is darkened while a force lights it, and comes back when nothing does
      const lit = !!(s.blue || s.red || s.purple) || blueP > 0.05 || redP > 0.05;
      dimP = dt === 0 ? (lit ? 0.74 : 0.94) : dimP + ((lit ? 0.74 : 0.94) - dimP) * (1 - Math.exp(-dt / (lit ? 200 : 500)));
      /** @type {number[] | null} */ let blue = null, red = null;
      const j = s.joined;
      let spiral = null;
      if (b0 && r0) {
        const mx = (b0.x + r0.x) / 2, my = (b0.y + r0.y) / 2;
        const phi = 7.5 * j * j + 0.6 * j;
        const c = Math.cos(phi), sn = Math.sin(phi);
        const bx = b0.x - mx, by = b0.y - my;
        const grow = 1 + 0.35 * j * j;
        lastBlue = [mx + bx * c - by * sn, my + bx * sn + by * c, b0.r * 1.15 * grow];
        lastRed = [mx - (bx * c - by * sn), my - (bx * sn + by * c), r0.r * 0.9 * grow];
        spiral = [mx, my, phi, (b0.r + r0.r) * 0.5];
      } else {
        if (b0) lastBlue = [b0.x, b0.y, b0.r * 1.15];
        if (r0) lastRed = [r0.x, r0.y, r0.r * 0.9];
      }
      if (lastBlue && blueP > 0.01) blue = [lastBlue[0], lastBlue[1], lastBlue[2], blueP];
      if (lastRed && redP > 0.01) red = [lastRed[0], lastRed[1], lastRed[2], redP];

      /** @type {number[] | null} */ let purple = null;
      /** @type {ReturnType<typeof shotAt>["cut"]} */ let cut = null;
      let land = 0;
      if (s.purple) purple = [s.purple.x, s.purple.y, s.purple.r, s.purple.power];
      if (s.shot) {
        const a = shotAt(s.shot, t, !flashes);
        land = a.land;
        if (a.orb) purple = [a.orb.x, a.orb.y, a.orb.r, a.orb.power];
        if (t < a.land + OPEN_AFTER + 60) cut = a.cut;
      }

      // the room is taken while Purple is there, and comes back over about half a second after it goes
      if (purple) drainAt = [purple[0], purple[1], purple[2]];
      const drainTo = purple ? purple[3] : 0;
      drainP = dt === 0 ? drainTo : drainTo > drainP ? drainTo : drainP + (drainTo - drainP) * (1 - Math.exp(-dt / (flashes ? 260 : 600)));

      /** @type {number[] | null} */ let shock = null;
      if (impactAge >= 0 && impactAge < 700) shock = [impactX, impactY, impactAge / 1000, 1];
      else if (t - landShock.t >= 0 && t - landShock.t < 900) shock = [landShock.x, landShock.y, (t - landShock.t) / 1000, 0.8];

      const aim = s.aim && s.purple && !s.shot ? [s.aim.x, s.aim.y, s.aim.r, s.releasable ? (s.ready ? 1 : 0.8) : 0.3] : null;
      return {
        t: (t / 1000) % 4096, tAbs: t / 1000,
        blue, red, purple, spiral, joined: j, dim: dimP, drain: drainP, drainAt, dark: flashes && s.joined < 1 ? 0.15 * smooth((s.joined - 0.88) / 0.12) : 0,
        key, impactAge: impactAge / 1000, impact: [impactX, impactY],
        flash, flashAt: [flashX, flashY], shock, aim, cut, land: land / 1000,
        holes: !!s.shot,
      };
    },
  };
}
