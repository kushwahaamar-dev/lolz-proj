// @ts-check
// The sound of the ritual: oscillators and noise only, no files, no microphone.
//
// Blue is a dark stack of sines on 110 Hz with filtered noise drawn inwards. Red is a bright tone that starts a fifth
// above Blue's second partial and crackles. The further the hands have closed (`scene.joined`), the nearer Red's
// pitch comes to Blue's, so the two beat against each other, and the beat gets slower: the beat in hertz is the
// distance between the two pitches, and the pitches are one exponential function of `joined`. At the touch everything
// stops, to exact zero. A held Purple is a pressure far below the music. A release is a pitched drop with its own
// harmonics (so a phone speaker that cannot make 40 Hz still has something), torn noise and a synthesised room.
//
// The graph is built on whatever context it is given, so tests render the same graph offline.

import { defaultSize } from "./script.js";

/** @typedef {import("./types").Scene} Scene */
/** @typedef {import("./types").Shot} Shot */

const BLUE_HZ = 110;
const RED_HZ = 220;
const FAR_BEAT = 110;   // Hz between the two pitches when the hands are apart: Red is a perfect fifth over 220
const NEAR_BEAT = 0.3;  // Hz when they have met: one beat every three seconds
const HOLLOW = 600;     // ms after the touch that Blue and Red may not come back, unless Purple comes first

/** Linear gains, set by measuring renders. */
export const LEVEL = { blue: 0.065, red: 0.045, purple: 0.02, release: 0.22, land: 0.18, embers: 0.08, room: 0.5 };

/** @param {number} x */ const clamp01 = (x) => Math.min(1, Math.max(0, x));
/** How far apart Red and Blue sound, in hertz, when the hands have closed `joined` of the way. @param {number} joined */
export const beatHz = (joined) => FAR_BEAT * (NEAR_BEAT / FAR_BEAT) ** clamp01(joined);

/** @param {number} seed */
function rng(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** @param {BaseAudioContext} ctx @param {number} seconds @param {(i: number, r: () => number) => number} sample */
function buffer(ctx, seconds, sample, seed = 1) {
  const b = ctx.createBuffer(1, Math.round(seconds * ctx.sampleRate), ctx.sampleRate);
  const d = b.getChannelData(0), r = rng(seed);
  for (let i = 0; i < d.length; i++) d[i] = sample(i, r);
  return b;
}

const white = (/** @type {BaseAudioContext} */ ctx, seconds = 4, seed = 1) => buffer(ctx, seconds, (_, r) => r() * 2 - 1, seed);

/** Short clicks at random, each with a quick decay: fire in a pan. @param {BaseAudioContext} ctx @param {number} seconds @param {number} perSecond @param {number} seed @param {boolean} signed */
function crackle(ctx, seconds, perSecond, seed, signed) {
  const sr = ctx.sampleRate;
  const b = buffer(ctx, seconds, () => 0, seed);
  const d = b.getChannelData(0), r = rng(seed + 7);
  for (let i = 0; i < d.length; i++) {
    if (r() > perSecond / sr) continue;
    const amp = 0.25 + 0.75 * r(), sign = signed && r() < 0.5 ? -1 : 1, len = Math.round(sr * (0.0006 + 0.002 * r()));
    for (let k = 0; k < len && i + k < d.length; k++) d[i + k] += sign * amp * Math.exp((-5 * k) / len);
  }
  return b;
}

/** Random levels held for a while each: what tears a noise into pieces. */
const steps = (/** @type {BaseAudioContext} */ ctx, perSecond = 45) => {
  const hold = Math.round(ctx.sampleRate / perSecond);
  /** @type {number[]} */ const cache = [];
  return buffer(ctx, 2, (i, r) => (cache[Math.floor(i / hold)] ??= 0.1 + 0.9 * r()), 11);
};

/** A room that is bright at first and darkens as it dies, different in each ear. @param {BaseAudioContext} ctx @param {number} rt60 */
function room(ctx, rt60) {
  const sr = ctx.sampleRate, len = Math.round(sr * rt60 * 1.1);
  const b = ctx.createBuffer(2, len, sr);
  for (let c = 0; c < 2; c++) {
    const d = b.getChannelData(c), r = rng(21 + c * 5);
    let y = 0;
    const pre = Math.round(sr * (0.014 + 0.003 * c));
    for (let i = pre; i < len; i++) {
      const t = (i - pre) / sr;
      y += (0.6 - 0.56 * Math.min(1, t / rt60)) * ((r() * 2 - 1) - y);
      d[i] = y * Math.exp((-6.9 * t) / rt60);
    }
    let e = 0;
    for (let i = 0; i < len; i++) e += d[i] * d[i];
    for (let i = 0; i < len; i++) d[i] /= Math.sqrt(e);
  }
  return b;
}

/** The soft ceiling: close to a straight line up to 0.5 and never above 0.84. @param {BaseAudioContext} ctx */
export function ceiling(ctx) {
  const shaper = ctx.createWaveShaper();
  const curve = new Float32Array(2049);
  for (let i = 0; i < curve.length; i++) { const u = (i / 1024) - 1; curve[i] = u / (1 + Math.abs(u) ** 4) ** 0.25; }
  shaper.curve = curve;
  shaper.oversample = "2x";
  return shaper;
}

/**
 * @param {BaseAudioContext} ctx
 * @param {AudioNode} out
 */
export function createVoices(ctx, out) {
  /** @param {number} v */ const gain = (v = 0) => { const g = ctx.createGain(); g.gain.value = v; return g; };
  /** @param {OscillatorType} type @param {number} hz */
  const osc = (type, hz) => { const o = ctx.createOscillator(); o.type = type; o.frequency.value = hz; o.start(); return o; };
  /** @param {AudioBuffer} b @param {number} [offset] */
  const loop = (b, offset = 0) => { const s = ctx.createBufferSource(); s.buffer = b; s.loop = true; s.start(0, offset); return s; };
  /** @param {BiquadFilterType} type @param {number} hz @param {number} [q] */
  const filter = (type, hz, q = 0.7) => { const f = ctx.createBiquadFilter(); f.type = type; f.frequency.value = hz; f.Q.value = q; return f; };
  /** @param {number} v */ const pan = (v = 0) => { const p = ctx.createStereoPanner(); p.pan.value = v; return p; };
  /** @param {AudioParam} p @param {number} v @param {number} at @param {number} tc */
  const ease = (p, v, at, tc) => p.setTargetAtTime(v, at, tc);

  const noise = white(ctx);
  const sparks = crackle(ctx, 2, 38, 2, false), embers = crackle(ctx, 3, 26, 3, true), torn = steps(ctx);

  // the room only hears releases
  const verb = ctx.createConvolver();
  verb.buffer = room(ctx, 3.2);
  const send = gain(LEVEL.room);
  send.connect(verb).connect(out);

  // Blue
  const blueGain = gain(), bluePan = pan();
  const blueLow = filter("lowpass", 600);
  for (const [k, a] of [[0.5, 0.5], [1, 1], [2, 0.5], [3, 0.22]]) osc("sine", BLUE_HZ * k).connect(gain(a)).connect(blueLow);
  blueLow.connect(blueGain);
  const suck = filter("bandpass", 900, 3), suckLevel = gain(0.2), suckRate = osc("sawtooth", 0.35);
  suckRate.connect(gain(-600)).connect(suck.frequency);
  loop(noise).connect(suck).connect(suckLevel).connect(blueGain);
  blueGain.connect(bluePan).connect(out);

  // Red
  const redGain = gain(), redPan = pan();
  const redSine = osc("sine", RED_HZ + FAR_BEAT), redSaw = osc("sawtooth", 2 * (RED_HZ + FAR_BEAT));
  const redBright = filter("lowpass", 3200), redTone = gain(0.7);
  redSine.connect(redTone);
  redSaw.connect(filter("highpass", 500)).connect(gain(0.12)).connect(redBright).connect(redTone);
  loop(sparks).connect(gain(0.55)).connect(redTone.gain);
  redTone.connect(redGain);
  loop(embers, 0.3).connect(filter("bandpass", 3000, 1)).connect(gain(0.5)).connect(redGain);
  redGain.connect(redPan).connect(out);

  // held Purple: a pressure, the unison of the two with a floor under it
  const hold = gain(), holdPan = pan();
  osc("sine", 41).connect(gain(0.6)).connect(hold);
  osc("sine", 82).connect(gain(0.3)).connect(hold);
  osc("sine", 123).connect(gain(0.15)).connect(hold);
  const breath = filter("lowpass", 700);
  osc("sine", RED_HZ).connect(gain(0.6)).connect(breath);
  osc("sine", RED_HZ + NEAR_BEAT).connect(gain(0.6)).connect(breath);
  osc("sine", 2 * RED_HZ).connect(gain(0.15)).connect(breath);
  breath.connect(hold);
  hold.connect(holdPan).connect(out);
  const whine = osc("sine", 600), whineGain = gain();
  whine.connect(whineGain).connect(out);

  // the torn edges of the room while it heals
  const edgeGain = gain();
  loop(embers, 1.1).connect(filter("bandpass", 2400, 2)).connect(edgeGain).connect(out);

  let hollowSince = -Infinity;
  let lastPan = { blue: 0, red: 0 };

  /**
   * One noise sweep that goes through a tearing stage and an envelope.
   * @param {number} at @param {number} from @param {number} to @param {number} over
   * @param {{ level: number; rise: number; tc: number; wet: number; panFrom: number; panTo: number; q?: number }} o
   */
  function rush(at, from, to, over, o) {
    const src = ctx.createBufferSource();
    src.buffer = noise; src.loop = true; src.start(at, (at * 7.3) % 3);
    const band = filter("bandpass", from, o.q ?? 1.4);
    band.frequency.setValueAtTime(from, at);
    band.frequency.exponentialRampToValueAtTime(to, at + over);
    const tear = gain(0);
    const pieces = ctx.createBufferSource();
    pieces.buffer = torn; pieces.loop = true; pieces.start(at, (at * 3.1) % 1.5);
    pieces.connect(tear.gain);
    const env = gain(0), p = pan(o.panFrom);
    p.pan.setValueAtTime(o.panFrom, at);
    p.pan.linearRampToValueAtTime(o.panTo, at + over);
    env.gain.setValueAtTime(0, at);
    env.gain.linearRampToValueAtTime(o.level, at + o.rise);
    ease(env.gain, 0, at + o.rise, o.tc);
    src.connect(band).connect(tear).connect(env).connect(p).connect(out);
    p.connect(wetOf(o.wet));
    src.stop(at + o.rise + o.tc * 9);
  }

  /** @param {number} amount */
  function wetOf(amount) { const g = gain(amount); g.connect(send); return g; }

  /**
   * A sine that falls, with two harmonics that die sooner, so there is weight and a body above 150 Hz.
   * `fall` is the time constant of the drop in pitch.
   * @param {number} at @param {number} from @param {number} to @param {number} fall @param {number} tc @param {number} level @param {number} wet
   */
  function thump(at, from, to, fall, tc, level, wet) {
    const w = wetOf(wet);
    for (const [k, a, decay] of [[1, 0.8, 1], [2, 0.6, 0.55], [3, 0.35, 0.3]]) {
      const o = ctx.createOscillator();
      o.frequency.setValueAtTime(from * k, at);
      ease(o.frequency, to * k, at, fall);
      const g = gain(0);
      g.gain.setValueAtTime(0, at);
      g.gain.linearRampToValueAtTime(level * a, at + 0.006);
      ease(g.gain, 0, at + 0.006, tc * decay);
      o.connect(g); g.connect(out); g.connect(w);
      o.start(at); o.stop(at + 0.006 + tc * decay * 9);
    }
  }

  /** The part of a hit a small speaker can play: a fall through 340 to 185 Hz and a knock that the room keeps ringing. @param {number} at @param {number} level */
  function body(at, level) {
    const o = ctx.createOscillator(), g = gain(0), w = wetOf(0.7);
    o.frequency.setValueAtTime(340, at);
    o.frequency.exponentialRampToValueAtTime(185, at + 0.7);
    g.gain.setValueAtTime(0, at);
    g.gain.linearRampToValueAtTime(level * 0.9, at + 0.006);
    ease(g.gain, 0, at + 0.006, 0.3);
    o.connect(g); g.connect(out); g.connect(w);
    o.start(at); o.stop(at + 3);
    rush(at, 280, 200, 0.4, { level: level * 0.8, rise: 0.004, tc: 0.14, wet: 1.2, panFrom: 0, panTo: 0, q: 1.6 });
  }

  /** @param {Shot} shot @param {number} at */
  function release(at, shot) {
    const side = (/** @type {number} */ x) => Math.max(-1, Math.min(1, (x / defaultSize("mirror")[0] - 0.5) * 2));
    const secs = shot.lasts / 1000;
    thump(at, 135, 38, 0.13, 0.55, LEVEL.release, 0.15);
    body(at, LEVEL.release);
    if (shot.goes === "at-camera") {
      rush(at, 350, 3600, secs, { level: LEVEL.release * 0.7, rise: secs * 0.95, tc: 0.7, wet: 0.5, panFrom: 0, panTo: 0 });
    } else if (shot.goes === "aside") {
      rush(at, 4200, 260, secs * 1.3, { level: LEVEL.release * 0.8, rise: 0.015, tc: 0.45, wet: 0.35, panFrom: side(shot.from.x) * 0.5, panTo: Math.sign(shot.to.x - shot.from.x) || 1 });
    } else {
      rush(at, 5200, 300, secs * 1.4, { level: LEVEL.release * 0.8, rise: 0.012, tc: 0.35, wet: 0.7, panFrom: 0, panTo: 0 });
    }
  }

  /** @param {Shot} shot @param {number} at */
  function land(at, shot) {
    if (shot.goes === "at-camera") {
      thump(at, 75, 28, 0.25, 0.5, LEVEL.land, 0.6);
      rush(at, 2500, 120, 1.6, { level: LEVEL.land * 0.8, rise: 0.02, tc: 0.7, wet: 0.7, panFrom: 0, panTo: 0, q: 0.8 });
    } else if (shot.goes === "away") {
      thump(at, 90, 36, 0.15, 0.4, LEVEL.land * 0.8, 0.8);
      rush(at, 1800, 150, 0.8, { level: LEVEL.land * 0.5, rise: 0.01, tc: 0.25, wet: 0.8, panFrom: 0, panTo: 0 });
    }
  }

  /** The air going out of something. @param {number} at */
  function breathOut(at) {
    rush(at, 1400, 130, 0.5, { level: 0.1, rise: 0.02, tc: 0.18, wet: 0.2, panFrom: 0, panTo: 0, q: 0.7 });
  }

  /** @param {number} at */
  function settle(at) {
    for (const hz of [164.8, 247.2]) {
      const o = ctx.createOscillator();
      o.frequency.value = hz;
      const g = gain(0);
      g.gain.setValueAtTime(0, at);
      g.gain.linearRampToValueAtTime(0.012, at + 0.5);
      ease(g.gain, 0, at + 0.5, 0.35);
      o.connect(g).connect(out);
      o.start(at); o.stop(at + 4);
    }
  }

  return {
    /** Moves every sound to the scene. @param {Scene} scene @param {number} [at] time on the context, in seconds */
    follow(scene, at = ctx.currentTime) {
      const [w] = defaultSize(scene.view);
      const place = (/** @type {number} */ x) => Math.max(-1, Math.min(1, (x / w - 0.5) * 2)) * 0.6;
      const { blue, red, purple, shot } = scene;

      for (const h of scene.happened) {
        if (h === "touch") hollowSince = at;
        else if (h === "purple") hollowSince = -Infinity;
        else if (h === "release" && shot) release(at, shot);
        else if (h === "landed" && shot) land(at, shot);
        else if (h === "lost") breathOut(at);
        else if (h === "healed") settle(at);
      }
      if (at - hollowSince > HOLLOW / 1000) hollowSince = -Infinity;
      const hollow = hollowSince > -Infinity;

      const hz = beatHz(scene.joined);
      const sound = (/** @type {AudioParam} */ p, /** @type {number} */ v) => ease(p, hollow ? 0 : v, at, hollow ? 0.004 : 0.03);
      sound(blueGain.gain, blue ? LEVEL.blue * blue.power ** 2 : 0);
      sound(redGain.gain, red ? LEVEL.red * red.power ** 2 : 0);
      if (blue) lastPan.blue = place(blue.x);
      if (red) lastPan.red = place(red.x);
      ease(bluePan.pan, lastPan.blue, at, 0.05);
      ease(redPan.pan, lastPan.red, at, 0.05);
      ease(redSine.frequency, RED_HZ + hz, at, 0.04);
      ease(redSaw.frequency, 2 * (RED_HZ + hz), at, 0.04);
      ease(redBright.frequency, 2200 + 2600 * scene.joined, at, 0.1);
      ease(blueLow.frequency, 420 + 600 * scene.joined, at, 0.1);
      ease(suckRate.frequency, 0.35 + 1.6 * scene.joined, at, 0.1);
      ease(suckLevel.gain, 0.2 + 0.8 * scene.joined ** 2, at, 0.05);
      if (hollow) { blueGain.gain.setValueAtTime(0, at + 0.03); redGain.gain.setValueAtTime(0, at + 0.03); }

      ease(hold.gain, purple ? LEVEL.purple * purple.power ** 2 * (scene.releasable ? 1 : 0.6) : 0, at, purple ? 0.12 : 0.02);
      if (purple) ease(holdPan.pan, place(purple.x) * 0.5, at, 0.1);
      ease(whineGain.gain, purple && scene.ready ? 0.018 : 0, at, 0.1);
      ease(whine.frequency, purple && scene.ready ? 1300 : 600, at, scene.ready ? 0.9 : 0.1);

      const healing = scene.phase === "healing" && shot ? clamp01(1 - (scene.t - shot.born - shot.lasts) / 3000) : 0;
      ease(edgeGain.gain, LEVEL.embers * healing ** 1.5, at, 0.08);
    },
  };
}

/**
 * What every sound goes through: a fade for opening and closing, the ceiling, then the speakers' switch. The saved take
 * is fed from `tap`, before the switch, so muting the speakers does not empty the video.
 * @param {BaseAudioContext} ctx @param {AudioNode} to
 */
export function createMix(ctx, to) {
  const input = ctx.createGain(), master = ctx.createGain(), tap = ceiling(ctx);
  input.gain.value = 0;
  input.connect(tap);
  tap.connect(master).connect(to);
  return {
    input, tap,
    /** @param {number} at */ open(at) { input.gain.setTargetAtTime(1, at, 0.03); },
    /** @param {number} at */ close(at) { input.gain.setTargetAtTime(0, at, 0.02); },
    /** @param {boolean} on @param {number} at */ speakers(on, at) { master.gain.setTargetAtTime(on ? 1 : 0, at, 0.02); },
  };
}

/** The sound on the page. start() has to run inside a click or a tap. */
export function createSound() {
  /** @type {{ ctx: AudioContext; voices: ReturnType<typeof createVoices>; mix: ReturnType<typeof createMix>; tap: MediaStreamAudioDestinationNode; timer: number } | null} */
  let live = null;
  let on = true;
  let lastFollow = 0;

  const onVisibility = () => {
    if (!live) return;
    if (document.hidden) live.ctx.suspend(); else live.ctx.resume();
  };

  return {
    start() {
      if (live) { live.ctx.resume(); return; }
      const ctx = new AudioContext({ latencyHint: "interactive" });
      const mix = createMix(ctx, ctx.destination), tap = ctx.createMediaStreamDestination();
      mix.tap.connect(tap);
      mix.speakers(on, ctx.currentTime);
      mix.open(ctx.currentTime);
      const voices = createVoices(ctx, mix.input);
      lastFollow = performance.now();
      // if the page stops following, the sound dies away instead of humming on
      const timer = window.setInterval(() => {
        if (performance.now() - lastFollow > 500) mix.close(ctx.currentTime);
      }, 250);
      live = { ctx, voices, mix, tap, timer };
      document.addEventListener("visibilitychange", onVisibility);
      ctx.resume();
    },
    /** @param {Scene} scene */
    follow(scene) {
      if (!live) return;
      const { ctx, mix, voices } = live;
      if (performance.now() - lastFollow > 500) mix.open(ctx.currentTime);
      lastFollow = performance.now();
      voices.follow(scene, ctx.currentTime + 0.015);
    },
    /** Only the speakers: the saved take keeps its sound. @param {boolean} value */
    set(value) {
      on = value;
      if (live) live.mix.speakers(value, live.ctx.currentTime);
    },
    stop() {
      if (!live) return;
      const { ctx, mix, tap, timer } = live;
      live = null;
      clearInterval(timer);
      document.removeEventListener("visibilitychange", onVisibility);
      mix.close(ctx.currentTime);
      setTimeout(() => { for (const t of tap.stream.getTracks()) t.stop(); ctx.close(); }, 150);
    },
    get stream() { return live ? live.tap.stream : null; },
  };
}
