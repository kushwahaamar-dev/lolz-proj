// @ts-check
import { createHands } from "../src/hands.js";
import { createRitual } from "../src/ritual.js";
import { scriptedDetections, MOMENTS } from "../src/script.js";

/** @typedef {import("../src/types").Scene} Scene */
/** @typedef {import("../src/types").Detection} Detection */
/** @typedef {import("../src/types").View} View */

/**
 * Plays a detection source through hands and ritual.
 * @param {View} view @param {(t: number) => Detection | null} source
 * @param {{ from?: number; to?: number; hz?: number; jitter?: number; seed?: number }} [o] jitter is the share of a frame by which the times wobble
 */
export function play(view, source, o = {}) {
  const hands = createHands(view), ritual = createRitual(view);
  const from = o.from ?? 0, to = o.to ?? MOMENTS.end, step = 1000 / (o.hz ?? 60);
  let seed = o.seed ?? 1;
  const rand = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  /** @type {Scene[]} */ const scenes = [];
  /** @type {{ t: number; what: string }[]} */ const events = [];
  let prev = -1;
  for (let k = 0; ; k++) {
    let t = from + k * step;
    if (o.jitter) t += (rand() - 0.5) * step * o.jitter;
    if (t <= prev) t = prev + 0.5;
    if (t > to) break;
    prev = t;
    const scene = ritual.step(hands.update(source(t), t), t);
    scenes.push(scene);
    for (const what of scene.happened) events.push({ t, what });
  }
  return { scenes, events };
}

/** @param {{ t: number; what: string }[]} events @param {string} what */
export const when = (events, what) => events.find((e) => e.what === what)?.t;

/** @param {View} view @param {string} which @param {Parameters<typeof play>[2] & { noise?: number }} [o] */
export const playScript = (view, which, o = {}) => play(view, scriptedDetections(view, which, { noise: o.noise ?? 0 }), o);
