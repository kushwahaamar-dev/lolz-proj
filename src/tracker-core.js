// @ts-check
// The part of tracking that runs wherever the hand model runs, in the worker or on the main thread when there is no
// worker: start the model from bytes already downloaded, and turn its answer into a Detection.

/** @typedef {import("./types").Detection} Detection */

/** What the page downloads and hands over. Blobs, so a restarted worker needs no second copy. */
/** @typedef {{ loader: Blob; wasm: Blob; model: Blob }} Assets */

/**
 * @typedef {object} Engine
 * @property {(frame: ImageBitmap | VideoFrame | OffscreenCanvas | HTMLVideoElement, t: number, mirror: boolean) => Detection} detect
 * @property {string} delegate which one is really running
 * @property {() => void} close
 */

/**
 * @param {Assets} assets
 * @param {{ module: boolean; canvas?: OffscreenCanvas | HTMLCanvasElement }} where the loader script flavour, and the GL canvas
 * @param {"GPU" | "CPU"} delegate
 * @returns {Promise<Engine>}
 */
export async function startEngine(assets, where, delegate) {
  const { HandLandmarker } = await import("../vendor/mediapipe/vision_bundle.mjs");
  const urls = [URL.createObjectURL(assets.loader), URL.createObjectURL(assets.wasm)];
  let loaderUrl = urls[0];
  if (!where.module) {
    // The page cannot run a module loader as a classic script, so load it here and give MediaPipe an empty script.
    await import(/* @vite-ignore */ loaderUrl);
    urls.push(loaderUrl = URL.createObjectURL(new Blob([""], { type: "text/javascript" })));
  }
  const model = new Uint8Array(await assets.model.arrayBuffer());
  const fileset = { wasmLoaderPath: loaderUrl, wasmBinaryPath: urls[1] };
  const landmarker = await HandLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetBuffer: model, delegate },
    canvas: where.canvas,
    runningMode: "VIDEO",
    numHands: 2,
  });
  for (const u of urls) URL.revokeObjectURL(u);
  let last = 0;
  return {
    delegate,
    close: () => landmarker.close(),
    detect(frame, t, mirror) {
      // the model wants whole, rising milliseconds
      last = Math.max(last + 1, Math.round(t));
      const r = landmarker.detectForVideo(frame, last);
      return toDetection(r, t, sizeOf(frame), mirror);
    },
  };
}

/** @param {any} frame @returns {{ w: number; h: number }} */
function sizeOf(frame) {
  return {
    w: frame.videoWidth ?? frame.displayWidth ?? frame.width,
    h: frame.videoHeight ?? frame.displayHeight ?? frame.height,
  };
}

/**
 * The model answers in fractions of the picture, from the camera's own point of view. The page shows `mirror` flipped.
 * This version names hands correctly on the camera's own picture (evals/hands: the hand it calls right is on the left of
 * the picture in 94% of 7,756 pictures of people using both hands). Older versions had it the other way round.
 * @param {import("../vendor/mediapipe/vision_bundle.mjs").HandLandmarkerResult} r
 * @param {number} t @param {{ w: number; h: number }} size @param {boolean} mirror flip left and right, as the page does
 * @returns {Detection}
 */
export function toDetection(r, t, { w, h }, mirror) {
  const short = Math.min(w, h), ax = w / short, ay = h / short;
  return {
    t,
    hands: r.landmarks.map((marks, i) => {
      const best = r.handedness[i][0];
      return {
        label: best.categoryName === "Left" ? "left" : "right",
        score: best.score,
        points: marks.map((p) => ({ x: (mirror ? 1 - p.x : p.x) * ax, y: p.y * ay, z: p.z * ax })),
        world: (r.worldLandmarks[i] ?? []).map((p) => ({ x: mirror ? -p.x : p.x, y: p.y, z: p.z })),
      };
    }),
  };
}

/**
 * Runs a drawn hand through the model a few times, so the palm detector and the landmark model have both run, and
 * their shaders and buffers exist, before the first real hand shows up. A crude drawing is enough for the model.
 * @param {Engine} engine @param {OffscreenCanvas | HTMLCanvasElement} canvas
 */
export function warmUp(engine, canvas) {
  canvas.width = 640; canvas.height = 480;
  const g = /** @type {CanvasRenderingContext2D} */ (canvas.getContext("2d"));
  g.fillStyle = "#fff"; g.fillRect(0, 0, 640, 480);
  g.fillStyle = g.strokeStyle = "#d9a07f";
  g.lineCap = "round";
  g.beginPath(); g.ellipse(320, 330, 70, 85, 0, 0, 7); g.fill();
  for (const [x1, y1, x2, y2, w] of [[-55, 300, -105, 215, 34], [-27, 270, -40, 150, 30], [2, 262, 6, 135, 31], [32, 268, 52, 150, 29], [58, 285, 100, 205, 26]]) {
    g.lineWidth = w; g.beginPath(); g.moveTo(320 + x1, y1); g.lineTo(320 + x2, y2); g.stroke();
  }
  g.lineWidth = 90; g.beginPath(); g.moveTo(320, 380); g.lineTo(320, 470); g.stroke();
  g.strokeStyle = "#b07050"; g.lineWidth = 2;
  for (const [x1, y1, x2, y2] of [[-55, 292, -105, 225], [-27, 262, -40, 160], [2, 254, 6, 145], [32, 260, 52, 160], [58, 277, 100, 215]]) {
    g.beginPath(); g.moveTo(320 + x1, y1); g.lineTo(320 + x2, y2); g.stroke();
  }
  // MediaPipe takes canvases at run time though its types leave HTMLCanvasElement out
  for (let i = 0; i < 4; i++) engine.detect(/** @type {OffscreenCanvas} */ (canvas), performance.now(), false);
}
