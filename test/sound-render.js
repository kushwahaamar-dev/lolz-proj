// @ts-check
// Renders scenes through the real sound graph, offline, with the same ceiling the page uses.
import { OfflineAudioContext } from "node-web-audio-api";
import { createVoices, createMix } from "../src/sound.js";

/** @typedef {import("../src/types").Scene} Scene */

export const SR = 48000;

/**
 * @param {Scene[]} scenes in time order
 * @param {{ from?: number; to?: number; tail?: number; mix?: (m: ReturnType<typeof createMix>) => void }} [o] from and to are scene times in ms
 * @returns {Promise<{ left: Float32Array; right: Float32Array; sr: number; secondsPerSecond: number }>}
 */
export async function render(scenes, o = {}) {
  const from = o.from ?? scenes[0].t, to = o.to ?? scenes[scenes.length - 1].t;
  const seconds = (to - from) / 1000 + (o.tail ?? 4);
  const ctx = /** @type {OfflineAudioContext} */ (/** @type {unknown} */ (new OfflineAudioContext(2, Math.ceil(seconds * SR), SR)));
  const mix = createMix(ctx, ctx.destination);
  mix.open(0);
  o.mix?.(mix);
  const voices = createVoices(ctx, mix.input);
  for (const s of scenes) if (s.t >= from && s.t <= to) voices.follow(s, (s.t - from) / 1000 + 0.02);
  const began = performance.now();
  const b = await ctx.startRendering();
  const took = (performance.now() - began) / 1000;
  return { left: b.getChannelData(0), right: b.getChannelData(1), sr: SR, secondsPerSecond: took / seconds };
}

/** 32-bit float WAV, two channels. @param {Float32Array} l @param {Float32Array} r @param {number} sr */
export function wav(l, r, sr = SR) {
  const n = l.length, out = Buffer.alloc(44 + n * 8);
  out.write("RIFF", 0); out.writeUInt32LE(36 + n * 8, 4); out.write("WAVEfmt ", 8);
  out.writeUInt32LE(16, 16); out.writeUInt16LE(3, 20); out.writeUInt16LE(2, 22); out.writeUInt32LE(sr, 24);
  out.writeUInt32LE(sr * 8, 28); out.writeUInt16LE(8, 32); out.writeUInt16LE(32, 34); out.write("data", 36); out.writeUInt32LE(n * 8, 40);
  for (let i = 0; i < n; i++) { out.writeFloatLE(l[i], 44 + i * 8); out.writeFloatLE(r[i], 48 + i * 8); }
  return out;
}
