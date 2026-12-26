// @ts-check
// The picture. Raw WebGL 2: the camera image is bent, lit, torn and erased by what the ritual says.
//
// Passes: stamp holes (only while something is being cut), scene (the room plus the forces, in half floats),
// bloom (down, then back up), composite (tone, key drawing, dither) to the canvas.

import { StageError, program, target } from "./gl.js";
import { NOISE_SIZE, noiseBytes } from "./noise.js";
import { createLook, HEAL_SECONDS } from "./look.js";
import { STAMP, SCENE, BLOOM_DOWN, BLOOM_UP, COMPOSITE } from "./shaders.js";

export { StageError };

/** @typedef {import("../types").Scene} Scene */
/** @typedef {HTMLVideoElement | HTMLImageElement | HTMLCanvasElement | ImageBitmap} Picture */

/** Rendering sizes and costs, from cheapest to full. */
const LEVELS = [
  { scale: 0.4, bloom: 3, oct: 2, steps: 6, taps: 3, hole: 256 },
  { scale: 0.7, bloom: 4, oct: 2, steps: 10, taps: 4, hole: 384 },
  { scale: 1, bloom: 5, oct: 3, steps: 14, taps: 6, hole: 512 },
  { scale: 1, bloom: 6, oct: 4, steps: 20, taps: 8, hole: 512 },
];

/** @param {Picture} p @returns {[number, number]} */
function sizeOf(p) {
  if (p instanceof HTMLVideoElement) return [p.videoWidth, p.videoHeight];
  if (p instanceof HTMLImageElement) return [p.naturalWidth, p.naturalHeight];
  return [p.width, p.height];
}

/**
 * @param {HTMLCanvasElement} canvas
 * @throws {StageError} when the device cannot do WebGL 2 with float render targets
 */
export function createStage(canvas) {
  const opts = { alpha: false, antialias: false, depth: false, stencil: false, powerPreference: /** @type {const} */ ("high-performance") };
  const context = canvas.getContext("webgl2", opts);
  if (!context) throw new StageError("no-webgl2", "This browser has no WebGL 2.");
  const gl = /** @type {WebGL2RenderingContext} */ (context);
  /** Extensions have to be asked for again on a restored context. */
  function enable() {
    if (!gl.getExtension("EXT_color_buffer_float") && !gl.getExtension("EXT_color_buffer_half_float")) {
      throw new StageError("no-float-targets", "This graphics chip cannot draw into float textures.");
    }
    return gl.getExtension("EXT_disjoint_timer_query_webgl2");
  }
  let timer = enable();
  const coarse = typeof matchMedia === "function" && matchMedia("(pointer: coarse)").matches;
  const calmByDefault = typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;

  const look = createLook();
  let flashes = !calmByDefault;
  /** @type {number | "auto"} */ let wanted = "auto";
  let level = coarse ? 1 : 3;
  let lost = false;

  // everything below is made again after a lost context
  /** @type {ReturnType<typeof makePrograms>} */ let progs;
  /** @type {WebGLTexture} */ let picTex;
  /** @type {WebGLTexture} */ let noiseTex;
  /** @type {WebGLVertexArrayObject} */ let vao;
  /** @type {WebGLBuffer} */ let corners;
  /** @type {ReturnType<typeof target> | null} */ let hole = null;
  /** @type {ReturnType<typeof target> | null} */ let sceneT = null;
  /** @type {ReturnType<typeof target>[]} */ let bloom = [];
  let picW = 0, picH = 0, lastSrc = "", lastTime = -1, lastPic = /** @type {Picture | null} */ (null);
  let holeEpoch = 0, holeUntil = -1, lastT = -1e9;
  let sceneW = 0, sceneH = 0, holeKey = "";

  const q = /** @type {WebGLQuery[]} */ ([]);
  let gpuMs = 0, lastMs = 0, draws = 0, cooldown = 0, frameGap = 16, lastDraw = 0;

  function makePrograms() {
    return {
      stamp: program(gl, STAMP, "stamp"), scene: program(gl, SCENE, "scene"),
      down: program(gl, BLOOM_DOWN, "bloom down"), up: program(gl, BLOOM_UP, "bloom up"),
      composite: program(gl, COMPOSITE, "composite"),
    };
  }

  function build() {
    timer = enable();
    q.length = 0;
    progs = makePrograms();
    vao = /** @type {WebGLVertexArrayObject} */ (gl.createVertexArray());
    corners = /** @type {WebGLBuffer} */ (gl.createBuffer());
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, corners);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 2, 0, 0, 2]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    picTex = /** @type {WebGLTexture} */ (gl.createTexture());
    gl.bindTexture(gl.TEXTURE_2D, picTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.SRGB8_ALPHA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([20, 20, 24, 255]));
    for (const [k, v] of /** @type {[number, number][]} */ ([[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]])) gl.texParameteri(gl.TEXTURE_2D, k, v);
    picW = picH = 1; lastPic = null; lastSrc = ""; lastTime = -1;
    noiseTex = /** @type {WebGLTexture} */ (gl.createTexture());
    gl.bindTexture(gl.TEXTURE_3D, noiseTex);
    gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, NOISE_SIZE, NOISE_SIZE, NOISE_SIZE, 0, gl.RGBA, gl.UNSIGNED_BYTE, noiseBytes());
    for (const [k, v] of /** @type {[number, number][]} */ ([[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.REPEAT], [gl.TEXTURE_WRAP_T, gl.REPEAT], [gl.TEXTURE_WRAP_R, gl.REPEAT]])) gl.texParameteri(gl.TEXTURE_3D, k, v);
    hole = null; sceneT = null; bloom = []; holeKey = ""; holeUntil = -1;
    resizeTargets();
  }

  function disposeTargets() {
    hole?.dispose(); sceneT?.dispose(); for (const b of bloom) b.dispose();
    hole = null; sceneT = null; bloom = [];
  }

  /** The view in units: short side 1. */
  function viewSize() {
    const s = Math.min(canvas.width, canvas.height) || 1;
    return /** @type {[number, number]} */ ([canvas.width / s, canvas.height / s]);
  }

  function resizeTargets() {
    const lv = LEVELS[level];
    const w = Math.max(2, Math.round(canvas.width * lv.scale)), h = Math.max(2, Math.round(canvas.height * lv.scale));
    if (!sceneT || w !== sceneW || h !== sceneH || bloom.length !== lv.bloom) {
      sceneT?.dispose(); for (const b of bloom) b.dispose();
      sceneW = w; sceneH = h;
      sceneT = target(gl, w, h, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT);
      bloom = [];
      for (let i = 0; i < lv.bloom; i++) bloom.push(target(gl, Math.max(2, w >> (i + 1)), Math.max(2, h >> (i + 1)), gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT));
    }
    const [vw, vh] = viewSize();
    const key = `${Math.round(vw * lv.hole)}x${Math.round(vh * lv.hole)}`;
    if (key !== holeKey) {
      hole?.dispose();
      hole = target(gl, Math.max(2, Math.round(vw * lv.hole)), Math.max(2, Math.round(vh * lv.hole)), gl.RG16F, gl.RG, gl.HALF_FLOAT);
      gl.bindFramebuffer(gl.FRAMEBUFFER, hole.fbo); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      holeKey = key; holeUntil = -1;
    }
    for (const t of [sceneT, hole, ...bloom]) if (t && !t.ok) throw new StageError("no-float-targets", "A float render target is not complete on this device.");
  }

  /** @param {Picture} p */
  function upload(p) {
    if (p instanceof HTMLVideoElement) {
      if (p.readyState < 2 || !p.videoWidth) return;
      if (p === lastPic && p.currentTime === lastTime) return;
      lastTime = p.currentTime;
    } else if (p instanceof HTMLImageElement) {
      if (!p.complete || !p.naturalWidth) return;
      if (p === lastPic && p.currentSrc === lastSrc) return;
      lastSrc = p.currentSrc;
    }
    const [w, h] = sizeOf(p);
    if (!w || !h) return;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, picTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    if (w === picW && h === picH && lastPic === p) gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, p);
    else gl.texImage2D(gl.TEXTURE_2D, 0, gl.SRGB8_ALPHA8, gl.RGBA, gl.UNSIGNED_BYTE, p);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    picW = w; picH = h; lastPic = p;
  }

  function fullscreen() { gl.drawArrays(gl.TRIANGLES, 0, 3); }

  /** @param {ReturnType<typeof program>} pr @param {number} resX @param {number} resY @param {boolean} mirror @param {number} t */
  function common(pr, resX, resY, mirror, t) {
    const [vw, vh] = viewSize();
    const pa = picW / picH, va = vw / vh;
    pr.tex("uPic", 0); pr.tex("uNoise", 1);
    pr.v2("uRes", resX, resY); pr.v2("uView", vw, vh);
    pr.v2("uCrop", pa > va ? va / pa : 1, pa > va ? 1 : pa / va);
    pr.f("uMirror", mirror ? 1 : 0); pr.f("uT", t);
  }

  /** @param {number[] | null} v @returns {[number, number, number, number]} */
  const v4 = (v) => (v ? [v[0], v[1], v[2], v[3]] : [0, 0, 0, 0]);

  const api = {
    /**
     * Draw one frame. Call once per ritual step, with the scene it made and the camera picture.
     * @param {Scene} scene @param {Picture} picture
     * @returns {boolean} false when nothing was drawn (context lost, canvas without size)
     */
    draw(scene, picture) {
      if (lost || gl.isContextLost() || !canvas.width || !canvas.height) return false;
      const now = performance.now();
      frameGap += (Math.min(now - lastDraw, 100) - frameGap) * 0.1; lastDraw = now;
      collect();
      if (wanted === "auto") govern();

      const f = look.frame(scene, flashes);
      if (f.tAbs < lastT - 0.05) { clearHole(); holeEpoch = f.tAbs; }
      lastT = f.tAbs;
      upload(picture);
      if (!sceneT || !hole) return false;

      const lv = LEVELS[level];
      const mirror = scene.view === "mirror";
      const [vw, vh] = viewSize();
      let begun = false;
      if (timer && q.length < 4) { const query = /** @type {WebGLQuery} */ (gl.createQuery()); gl.beginQuery(timer.TIME_ELAPSED_EXT, query); q.push(query); begun = true; }

      gl.bindVertexArray(vao);
      gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, picTex);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_3D, noiseTex);

      // holes
      if (f.cut) {
        if (f.tAbs - holeEpoch > 25 && f.tAbs - 1 > holeEpoch + holeUntil) { clearHole(); holeEpoch = f.tAbs - 0.5; }
        const c = f.cut, land = f.land - holeEpoch;
        const rmax = Math.max(...[[0, 0], [vw, 0], [0, vh], [vw, vh]].map(([x, y]) => Math.max(Math.hypot(x - c.ax, y - c.ay), Math.hypot(x - c.bx, y - c.by))));
        gl.bindFramebuffer(gl.FRAMEBUFFER, hole.fbo); gl.viewport(0, 0, hole.w, hole.h);
        progs.stamp.use(); progs.stamp.tex("uNoise", 1);
        progs.stamp.v2("uView", vw, vh); progs.stamp.v4("uA", c.ax, c.ay, c.bx, c.by);
        progs.stamp.v2("uCap", c.r, rmax); progs.stamp.v2("uLand", land, HEAL_SECONDS);
        fullscreen();
        holeUntil = Math.max(holeUntil, land + HEAL_SECONDS + 0.2);
      }
      const holeT = f.tAbs - holeEpoch;
      const holeOn = holeUntil > holeT;

      // scene
      gl.bindFramebuffer(gl.FRAMEBUFFER, sceneT.fbo); gl.viewport(0, 0, sceneT.w, sceneT.h);
      const sp = progs.scene; sp.use();
      common(sp, sceneT.w, sceneT.h, mirror, f.t);
      sp.tex("uHole", 2); gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, hole.tex);
      sp.v4("uBlue", ...v4(f.blue)); sp.v4("uRed", ...v4(f.red)); sp.v4("uPurple", ...v4(f.purple));
      const spiral = f.spiral ?? [0, 0, 0, 0];
      sp.v4("uSpiral", spiral[0], spiral[1], spiral[2], spiral[3]);
      sp.f("uJoin", f.joined);
      sp.v4("uShock", ...v4(f.shock));
      sp.v4("uAim", ...v4(f.aim));
      sp.f("uDim", f.dim); sp.f("uDrain", f.drain); sp.v3("uDrainAt", f.drainAt[0], f.drainAt[1], f.drainAt[2]); sp.f("uHoleT", holeT); sp.f("uHoleOn", holeOn ? 1 : 0);
      sp.f("uFlash", f.flash); sp.v2("uFlashAt", f.flashAt[0], f.flashAt[1]); sp.f("uCalm", flashes ? 0 : 1);
      sp.f("uImpactAge", f.impactAge); sp.v2("uImpact", f.impact[0], f.impact[1]);
      sp.i("uSteps", lv.steps); sp.i("uOct", lv.oct); sp.i("uTaps", lv.taps);
      fullscreen();

      // bloom
      gl.activeTexture(gl.TEXTURE0);
      progs.down.use(); progs.down.tex("uSrc", 0);
      for (let i = 0; i < bloom.length; i++) {
        const src = i === 0 ? sceneT : bloom[i - 1];
        gl.bindTexture(gl.TEXTURE_2D, src.tex);
        gl.bindFramebuffer(gl.FRAMEBUFFER, bloom[i].fbo); gl.viewport(0, 0, bloom[i].w, bloom[i].h);
        progs.down.v2("uTexel", 1 / src.w, 1 / src.h); progs.down.f("uFirst", i === 0 ? 1 : 0);
        fullscreen();
      }
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
      progs.up.use(); progs.up.tex("uSrc", 0);
      for (let i = bloom.length - 2; i >= 0; i--) {
        gl.bindTexture(gl.TEXTURE_2D, bloom[i + 1].tex);
        gl.bindFramebuffer(gl.FRAMEBUFFER, bloom[i].fbo); gl.viewport(0, 0, bloom[i].w, bloom[i].h);
        progs.up.v2("uTexel", 1 / bloom[i + 1].w, 1 / bloom[i + 1].h); progs.up.f("uWeight", 1);
        fullscreen();
      }
      gl.disable(gl.BLEND);

      // to the canvas
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, picTex);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, canvas.width, canvas.height);
      const cp = progs.composite; cp.use();
      common(cp, canvas.width, canvas.height, mirror, f.t);
      cp.tex("uScene", 2); gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, sceneT.tex);
      cp.tex("uBloom", 3); gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, bloom[0].tex);
      cp.f("uBloomAmount", 0.16);
      cp.f("uKey", f.key); cp.v2("uImpact", f.impact[0], f.impact[1]); cp.f("uImpactAge", f.impactAge);
      cp.f("uDark", f.dark);
      cp.f("uBoil", Math.floor(scene.t / 1000 * 12) % 3);
      cp.v2("uHand", f.spiral ? f.spiral[3] : 0.1, 0);
      fullscreen();

      if (begun && timer) gl.endQuery(timer.TIME_ELAPSED_EXT);
      draws++;
      return true;
    },

    /** Call when the canvas changes size. */
    resize() {
      if (lost) return;
      const cw = canvas.clientWidth, ch = canvas.clientHeight;
      if (cw && ch) {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        canvas.width = Math.round(cw * dpr); canvas.height = Math.round(ch * dpr);
      }
      resizeTargets();
    },

    /** @param {{ flashes?: boolean; quality?: "auto" | 0 | 1 | 2 | 3 }} o */
    set(o) {
      if (o.flashes !== undefined) flashes = o.flashes;
      if (o.quality !== undefined) {
        wanted = o.quality;
        if (wanted !== "auto") { level = wanted; if (!lost) resizeTargets(); }
      }
    },

    /** Forget holes and flash history, for a clock that jumps. */
    reset() { look.reset(); clearHole(); },

    get lost() { return lost; },
    get stats() { return { gpuMs, lastMs, level, width: sceneW, height: sceneH, draws, flashes }; },

    /** Give the graphics memory back. */
    dispose() {
      canvas.removeEventListener("webglcontextlost", onLost);
      canvas.removeEventListener("webglcontextrestored", onRestored);
      if (!lost) {
        disposeTargets(); for (const p of Object.values(progs)) p.dispose();
        gl.deleteTexture(picTex); gl.deleteTexture(noiseTex); gl.deleteVertexArray(vao); gl.deleteBuffer(corners);
        for (const x of q) gl.deleteQuery(x);
        gl.getExtension("WEBGL_lose_context")?.loseContext();
      }
    },
  };

  function clearHole() {
    if (!hole || lost) return;
    gl.bindFramebuffer(gl.FRAMEBUFFER, hole.fbo); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
    holeUntil = -1;
  }

  function collect() {
    if (!timer) return;
    const disjoint = gl.getParameter(timer.GPU_DISJOINT_EXT);
    while (q.length && gl.getQueryParameter(q[0], gl.QUERY_RESULT_AVAILABLE)) {
      const x = /** @type {WebGLQuery} */ (q.shift());
      if (!disjoint) { const ms = gl.getQueryParameter(x, gl.QUERY_RESULT) / 1e6; lastMs = ms; gpuMs = gpuMs ? gpuMs + (ms - gpuMs) * 0.12 : ms; }
      gl.deleteQuery(x);
    }
  }

  /** Steps quality down when the picture costs more than the frame allows, and slowly back up. */
  function govern() {
    if (draws % 20 !== 0) return;
    const cost = timer ? gpuMs : frameGap * 0.5;
    const budget = coarse ? 20 : 10;
    if (cooldown > 0) { cooldown--; return; }
    if (cost > budget && level > 0) { level--; cooldown = 8; resizeTargets(); }
    else if (cost && cost < budget * 0.4 && level < (coarse ? 2 : 3)) { level++; cooldown = 30; resizeTargets(); }
  }

  /** @param {Event} e */ function onLost(e) { e.preventDefault(); lost = true; }
  function onRestored() { lost = false; try { build(); } catch { lost = true; } }
  canvas.addEventListener("webglcontextlost", onLost);
  canvas.addEventListener("webglcontextrestored", onRestored);

  build();
  return api;
}
