// @ts-check
// Runs the hand model away from the page. The page sends assets once, then one picture at a time.
import { startEngine, warmUp } from "./tracker-core.js";

/** @typedef {import("./tracker-core.js").Engine} Engine */

/** @type {{ postMessage(m: unknown): void; close(): void; onmessage: ((e: MessageEvent) => void) | null }} */
const me = /** @type {any} */ (self);

/** @type {Engine | null} */
let engine = null;

/** @param {import("./tracker-core.js").Assets} assets */
async function start(assets) {
  /** @type {("GPU" | "CPU")[]} */
  const order = ["GPU", "CPU"];
  let failure = "";
  for (const delegate of order) {
    try {
      const canvas = new OffscreenCanvas(1, 1);
      engine = await startEngine(assets, { module: true, canvas }, delegate);
      warmUp(engine, new OffscreenCanvas(1, 1));
      me.postMessage({ type: "ready", delegate });
      return;
    } catch (e) {
      failure = String(e);
      engine?.close();
      engine = null;
    }
  }
  me.postMessage({ type: "failed", error: failure });
}

me.onmessage = async (/** @type {MessageEvent} */ e) => {
  const m = e.data;
  if (m.type === "start") await start(m.assets);
  else if (m.type === "detect") {
    const began = performance.now();
    try {
      const detection = engine ? engine.detect(m.frame, m.t, m.mirror) : null;
      me.postMessage({ type: "result", id: m.id, detection, ms: performance.now() - began });
    } catch (err) {
      me.postMessage({ type: "result", id: m.id, detection: null, ms: 0, error: String(err) });
    } finally {
      m.frame.close();
    }
  } else if (m.type === "close") {
    engine?.close();
    engine = null;
    me.postMessage({ type: "closed" });
    me.close();
  }
};
