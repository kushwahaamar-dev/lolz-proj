// @ts-check
// Finds hands in the camera picture without ever making the page wait. The model runs in a worker; if there is none
// (or it keeps dying) it runs on the main thread, slower for the page but still working.
import { startEngine, warmUp } from "./tracker-core.js";

/** @typedef {import("./types").Detection} Detection */
/** @typedef {import("./types").View} View */
/** @typedef {import("./tracker-core.js").Assets} Assets */
/** @typedef {import("./tracker-core.js").Engine} Engine */

/** Bytes of each download, so progress is real whatever the server does with compression. test/tracker.test.js checks them. */
export const FILES = /** @type {const} */ ({
  loader: { url: "../vendor/mediapipe/vision_wasm_module_internal.js", bytes: 345266, type: "text/javascript" },
  wasm: { url: "../vendor/mediapipe/vision_wasm_module_internal.wasm", bytes: 13793942, type: "application/wasm" },
  model: { url: "../vendor/mediapipe/hand_landmarker.task", bytes: 7819105, type: "application/octet-stream" },
});

const STALL = 3000;       // ms a picture may stay with the model before the worker counts as dead
const MAX_RESTARTS = 2;
const START_LIMIT = 60000;
const DOWNLOAD_SHARE = 0.95; // the rest of the bar is the warm-up

/**
 * @param {(fraction: number, stage: "download" | "warm-up") => void} progress
 * @returns {Promise<Assets>}
 */
async function download(progress) {
  const total = Object.values(FILES).reduce((n, f) => n + f.bytes, 0);
  /** @type {Record<string, number>} */
  const got = {};
  const report = () => progress(Math.min(1, Object.values(got).reduce((a, b) => a + b, 0) / total) * DOWNLOAD_SHARE, "download");
  const entries = await Promise.all(Object.entries(FILES).map(async ([name, file]) => {
    const res = await fetch(new URL(file.url, import.meta.url));
    if (!res.ok || !res.body) throw new Error(`${name}: ${res.status}`);
    const parts = [];
    got[name] = 0;
    const reader = res.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value);
      got[name] += value.length;
      report();
    }
    return [name, new Blob(parts, { type: file.type })];
  }));
  return /** @type {Assets} */ (Object.fromEntries(entries));
}

/**
 * @param {View} [view]
 * @returns {{
 *   load(progress?: (fraction: number, stage: "download" | "warm-up") => void): Promise<void>;
 *   detect(video: HTMLVideoElement, t: number): Promise<Detection | undefined>;
 *   close(): void;
 *   readonly mode: "none" | "worker" | "main" | "restarting" | "closed";
 *   readonly delegate: string;
 * }}
 * `detect` answers `undefined` when there is nothing new to say: no new camera picture, the model still busy, or not
 * ready. An answer with no hands means the model looked and saw none.
 */
export function createTracker(view = "mirror") {
  const mirror = view === "mirror";
  /** @type {"none" | "worker" | "main" | "restarting" | "closed"} */
  let mode = "none";
  let delegate = "";
  /** @type {Assets | null} */
  let assets = null;
  /** @type {Worker | null} */
  let worker = null;
  /** @type {Engine | null} */
  let engine = null;
  let restarts = 0;
  let busySince = 0;
  let nextId = 1;
  let mainCost = 0;
  let mainLast = 0;
  /** @type {Map<number, (d: Detection | undefined) => void>} */
  const waiting = new Map();
  /** @type {WeakMap<HTMLVideoElement, { frames: number; used: number }>} */
  const pictures = new WeakMap();

  /** True once per new camera picture. */
  function fresh(/** @type {HTMLVideoElement} */ video) {
    if (video.readyState < 2) return false;
    const hasCallback = typeof video.requestVideoFrameCallback === "function";
    let s = pictures.get(video);
    if (!s) {
      s = { frames: 0, used: -1 };
      pictures.set(video, s);
      const state = s;
      if (hasCallback) {
        const tick = (/** @type {number} */ _now, /** @type {VideoFrameCallbackMetadata} */ meta) => {
          state.frames = meta.presentedFrames;
          video.requestVideoFrameCallback(tick);
        };
        video.requestVideoFrameCallback(tick);
      }
    }
    if (hasCallback) {
      if (s.frames === s.used) return false;
      s.used = s.frames;
      return true;
    }
    if (s.frames === video.currentTime) return false;
    s.frames = video.currentTime;
    return true;
  }

  function stopWorker() {
    if (worker) { worker.onmessage = null; worker.onerror = null; worker.terminate(); worker = null; }
    for (const resolve of waiting.values()) resolve(undefined);
    waiting.clear();
    busySince = 0;
  }

  /** @returns {Promise<void>} resolves when the worker has warmed up, rejects when it cannot */
  function startWorker() {
    return new Promise((resolve, reject) => {
      if (typeof Worker === "undefined" || typeof OffscreenCanvas === "undefined" || typeof createImageBitmap === "undefined") {
        reject(new Error("no worker support"));
        return;
      }
      const w = new Worker(new URL("./tracker-worker.js", import.meta.url), { type: "module" });
      worker = w;
      const timer = setTimeout(() => { stopWorker(); reject(new Error("worker took too long to start")); }, START_LIMIT);
      w.onerror = (e) => { clearTimeout(timer); stopWorker(); reject(new Error(e.message || "worker failed")); };
      w.onmessage = (e) => {
        const m = e.data;
        if (m.type === "ready") {
          clearTimeout(timer);
          delegate = m.delegate;
          w.onmessage = onWorkerMessage;
          w.onerror = recover;
          resolve();
        } else if (m.type === "failed") {
          clearTimeout(timer);
          stopWorker();
          reject(new Error(m.error));
        }
      };
      w.postMessage({ type: "start", assets });
    });
  }

  /** @param {MessageEvent} e */
  function onWorkerMessage(e) {
    const m = e.data;
    if (m.type !== "result") return;
    const resolve = waiting.get(m.id);
    waiting.delete(m.id);
    busySince = 0;
    resolve?.(m.detection ?? undefined);
  }

  async function startMain() {
    const a = /** @type {Assets} */ (assets);
    engine = await startEngine(a, { module: false }, "GPU").catch(() => startEngine(a, { module: false }, "CPU"));
    delegate = engine.delegate;
    warmUp(engine, document.createElement("canvas"));
    mode = "main";
  }

  /** The worker died or stalled: start a new one, or give up on workers. */
  async function recover() {
    if (mode === "closed" || mode === "restarting") return;
    mode = "restarting";
    stopWorker();
    try {
      if (restarts++ >= MAX_RESTARTS) throw new Error("worker keeps dying");
      await startWorker();
      if (/** @type {string} */ (mode) !== "closed") mode = "worker";
    } catch {
      stopWorker();
      if (/** @type {string} */ (mode) !== "closed") await startMain().catch(() => { mode = "none"; });
    }
  }

  return {
    get mode() { return mode; },
    get delegate() { return delegate; },

    async load(progress = () => {}) {
      assets = await download(progress);
      progress(DOWNLOAD_SHARE, "warm-up");
      try {
        await startWorker();
        mode = "worker";
      } catch {
        await startMain();
      }
      progress(1, "warm-up");
    },

    async detect(video, t) {
      if (mode === "main" && engine) {
        const now = performance.now();
        // on the main thread, never spend more than a third of the time on the model
        if (now - mainLast < mainCost * 2 || !fresh(video)) return undefined;
        mainLast = now;
        const out = engine.detect(video, t, mirror);
        mainCost = performance.now() - now;
        return out;
      }
      if (mode !== "worker" || !worker) return undefined;
      if (busySince) return undefined;
      if (!fresh(video)) return undefined;
      const id = nextId++;
      /** @type {ImageBitmap | VideoFrame} */
      let frame;
      try {
        frame = typeof VideoFrame === "function" ? new VideoFrame(video) : await createImageBitmap(video);
      } catch {
        return undefined;
      }
      if (!worker || busySince) { frame.close(); return undefined; }
      busySince = performance.now();
      return new Promise((resolve) => {
        // a worker that never answers would leave this promise, and the caller's loop, hanging
        const timer = setTimeout(() => { if (waiting.has(id)) void recover(); }, STALL);
        waiting.set(id, (d) => { clearTimeout(timer); resolve(d); });
        /** @type {Worker} */ (worker).postMessage({ type: "detect", id, frame, t, mirror }, [/** @type {Transferable} */ (/** @type {unknown} */ (frame))]);
      });
    },

    close() {
      if (mode === "closed") return;
      mode = "closed";
      const w = worker;
      if (w) {
        w.onmessage = null;
        w.onerror = null;
        w.postMessage({ type: "close" });
        setTimeout(() => w.terminate(), 500);
        worker = null;
      }
      for (const resolve of waiting.values()) resolve(undefined);
      waiting.clear();
      engine?.close();
      engine = null;
      assets = null;
    },
  };
}
