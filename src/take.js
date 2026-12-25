// @ts-check
// The take: the stage canvas and the sound, recorded on this device while the ritual runs. The last finished one stays
// in memory so it can be watched and saved; the next finished one replaces it, a cancelled one is never kept, and
// forget() lets everything go. Nothing is sent anywhere.

import { fixWebm } from "./take-webm.js";

/** Phones and chat apps open MP4 with H.264 and AAC; WebM is the way out where the browser cannot write that. */
const TYPES = [
  "video/mp4;codecs=avc1.42E01E,mp4a.40.2",
  "video/mp4;codecs=avc1,mp4a.40.2",
  "video/mp4",
  "video/webm;codecs=vp9,opus",
  "video/webm;codecs=vp8,opus",
  "video/webm",
];
const FPS = 30;
const LONGEST = 30000; // a ritual lasts about ten seconds; anything this long is stuck and is thrown away

/** The first type this browser can record, or null. */
export function pickType(recorder = globalThis.MediaRecorder) {
  return recorder?.isTypeSupported ? TYPES.find((t) => recorder.isTypeSupported(t)) ?? null : null;
}

/** @param {Date} d @param {string} ext */
export function fileName(d, ext) {
  const p = (/** @type {number} */ n) => String(n).padStart(2, "0");
  return `hollow-purple-${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}.${ext}`;
}

/**
 * @typedef {object} Finished
 * @property {Blob} blob
 * @property {string} name
 * @property {string} type plain container type, such as video/mp4
 * @property {number} seconds
 * @property {string} url to play it back; revoked when the take is replaced or forgotten
 */

/**
 * @param {HTMLCanvasElement} canvas the stage
 * @param {MediaStream | null} sound the audio to record; the video of the canvas is added to it
 */
export function createTake(canvas, sound) {
  const type = typeof canvas.captureStream === "function" ? pickType() : null;
  /** @type {Finished | null} */ let last = null;
  /** @type {{ rec: MediaRecorder; video: MediaStreamTrack; chunks: Blob[]; began: number; kept: boolean; failed: boolean; timer: number; done: Promise<void> } | null} */
  let running = null;

  const forget = () => {
    if (last) URL.revokeObjectURL(last.url);
    last = null;
  };

  /** @param {boolean} keep */
  function stop(keep) {
    const r = running;
    if (!r) return Promise.resolve();
    running = null;
    clearTimeout(r.timer);
    r.kept = keep;
    r.video.stop();
    if (r.rec.state !== "inactive") r.rec.stop();
    return r.done;
  }

  return {
    /** False where this browser cannot record a canvas: the page then offers no Save. */
    supported: !!type,

    /** Starts a take. One that was still running is thrown away. */
    begin() {
      if (!type) return false;
      stop(false);
      const video = canvas.captureStream(FPS).getVideoTracks()[0];
      const stream = new MediaStream([video, ...(sound?.getAudioTracks() ?? [])]);
      const bits = Math.min(8e6, Math.max(1.5e6, canvas.width * canvas.height * FPS * 0.07));
      const rec = new MediaRecorder(stream, { mimeType: type, videoBitsPerSecond: bits, audioBitsPerSecond: 128000 });
      /** @type {Blob[]} */ const chunks = [];
      rec.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
      /** @type {NonNullable<typeof running>} */
      const r = { rec, video, chunks, began: performance.now(), kept: false, failed: false, timer: window.setTimeout(() => stop(false), LONGEST), done: Promise.resolve() };
      r.done = new Promise((resolve) => {
        rec.onstop = async () => {
          const seconds = (performance.now() - r.began) / 1000;
          const mine = r.kept && !r.failed ? chunks.splice(0) : (chunks.length = 0, []);
          if (mine.length) await finish(mine, rec.mimeType, seconds);
          resolve();
        };
        rec.onerror = () => { r.failed = true; if (rec.state !== "inactive") rec.stop(); };
      });
      running = r;
      rec.start();
      return true;
    },

    /** Stops and keeps the take. Resolves with it, or null when nothing was being recorded. @returns {Promise<Blob | null>} */
    async end() {
      if (!running) return null;
      const before = last;
      await stop(true);
      return last && last !== before ? last.blob : null;
    },

    /** Stops and throws the take away. */
    drop() { stop(false); },

    /** The last finished take. */
    get last() { return last; },

    /** Lets go of the finished take as well. */
    forget() { stop(false); forget(); },

    /**
     * Hands the take to the person: the share sheet where there is one and the device is a phone or tablet, a download
     * otherwise. Call it straight from a click.
     * @returns {Promise<"shared" | "downloaded" | "cancelled" | "nothing">}
     */
    async save() {
      if (!last) return "nothing";
      const { blob, name, type: kind, url } = last;
      const file = new File([blob], name, { type: kind });
      if (matchMedia("(pointer: coarse)").matches && navigator.canShare?.({ files: [file] })) {
        try { await navigator.share({ files: [file] }); return "shared"; }
        catch (e) { if (e instanceof DOMException && e.name === "AbortError") return "cancelled"; }
      }
      const a = document.createElement("a");
      a.href = url; a.download = name;
      document.body.append(a); a.click(); a.remove();
      return "downloaded";
    },
  };

  /** @param {Blob[]} chunks @param {string} mime @param {number} seconds */
  async function finish(chunks, mime, seconds) {
    const webm = mime.startsWith("video/webm");
    const kind = webm ? "video/webm" : "video/mp4";
    let blob = new Blob(chunks, { type: kind });
    if (webm) {
      const fixed = fixWebm(new Uint8Array(await blob.arrayBuffer()));
      if (fixed) { blob = new Blob([fixed.bytes], { type: kind }); seconds = fixed.seconds; }
    }
    forget();
    last = { blob, name: fileName(new Date(), webm ? "webm" : "mp4"), type: kind, seconds, url: URL.createObjectURL(blob) };
  }
}
