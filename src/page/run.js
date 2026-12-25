// @ts-check
// One take of the ritual, worked out in advance at 24 steps a second with the real engine, so the page can play it,
// pause it, and write it on the time sheet.

import { createRitual } from "../ritual.js";
import { scriptedHands, MOMENTS } from "../script.js";

/** @typedef {import("../types").Scene} Scene */
/** @typedef {import("../types").View} View */

export const FPS = 24;
/** Seconds of calm at the end, so a loop does not start on the last frame. */
const REST = 0.8;

/**
 * @typedef {object} Run
 * @property {string} which @property {View} view
 * @property {Scene[]} scenes one per 1/24 s
 * @property {number} impact the step where Blue and Red meet, or -1
 * @property {number} held the step where Purple is first held and ready to let go
 * @property {number} length steps
 */

/** @param {View} view @param {string} which @returns {Run} */
export function buildRun(view, which) {
  const hands = scriptedHands(view, which), ritual = createRitual(view);
  const length = Math.ceil(((MOMENTS.end / 1000) + REST) * FPS);
  /** @type {Scene[]} */
  const scenes = [];
  let impact = -1, held = -1;
  for (let n = 0; n < length; n++) {
    const t = (n * 1000) / FPS;
    const s = ritual.step(hands(t), t);
    scenes.push(s);
    if (impact < 0 && s.happened.includes("impact")) impact = n;
    if (held < 0 && s.releasable) held = n;
  }
  return { which, view, scenes, impact, held, length };
}

/** Seconds and frames the way a time sheet writes them. @param {number} n */
export const stamp = (n) => `${Math.floor(n / FPS)}+${String(n % FPS).padStart(2, "0")}`;
