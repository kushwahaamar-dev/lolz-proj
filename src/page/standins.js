// @ts-check
// Small stand-ins for the stage, sound, tracker and take, so the page runs before the real ones are merged.
// main.js tries the real files first. The tracker stand-in can play a script (add ?demo=uncross-aside to the address).

import { scriptedDetections } from "../script.js";

/** @typedef {import("./contracts").Parts} Parts */

/** @type {Parts} */
export const standins = {
  createTracker(view) {
    const demo = new URLSearchParams(location.search).get("demo");
    let t0 = 0;
    return {
      async load(progress) {
        if (new URLSearchParams(location.search).get("fail") === "load") throw new Error("download failed");
        for (let i = 1; i <= 5; i++) { await new Promise((r) => setTimeout(r, 60)); progress(i / 5); } },
      detect(_video, t) {
        if (new URLSearchParams(location.search).get("fail") === "detect") throw new Error("model crashed");
        if (!demo) return null;
        if (!t0) t0 = t;
        return scriptedDetections(view, demo)(t - t0);
      },
      close() {},
    };
  },
  createStage(canvas) {
    const ctx = /** @type {CanvasRenderingContext2D} */ (canvas.getContext("2d"));
    let flashes = true, flash = 0, seen = "";
    return {
      draw(scene, picture) {
        const w = canvas.width, h = canvas.height;
        const pw = picture instanceof HTMLVideoElement ? picture.videoWidth : w, ph = picture instanceof HTMLVideoElement ? picture.videoHeight : h;
        ctx.globalAlpha = 1;
        if (pw && ph) {
          const k = Math.max(w / pw, h / ph);
          ctx.drawImage(picture, (w - pw * k) / 2, (h - ph * k) / 2, pw * k, ph * k);
        } else { ctx.fillStyle = "#222"; ctx.fillRect(0, 0, w, h); }
        ctx.fillStyle = "#0006"; ctx.fillRect(0, 0, w, h);
        const [ux, uy] = scene.view === "mirror" ? [h, h] : [w, w];
        const ox = scene.view === "mirror" ? (w - h * (16 / 9)) / 2 : 0;
        for (const [f, c] of /** @type {const} */ ([[scene.blue, "#3d8bff"], [scene.red, "#ff4a5e"], [scene.purple, "#9a4dff"]])) {
          if (!f) continue;
          ctx.fillStyle = c; ctx.beginPath(); ctx.arc(ox + f.x * ux, f.y * uy, Math.max(2, f.r * ux), 0, 7); ctx.fill();
        }
        if (scene.shot && scene.t < scene.shot.born + scene.shot.lasts + 3000) {
          ctx.fillStyle = "#000"; const d = scene.shot.to; ctx.beginPath(); ctx.arc(ox + d.x * ux, d.y * uy, d.r * ux, 0, 7); ctx.fill();
        }
        const id = scene.happened.includes("release") ? String(scene.t) : seen;
        if (id !== seen) { seen = id; flash = flashes ? 1 : 0; }
        if (flash > 0) { ctx.fillStyle = `rgba(255,255,255,${flash})`; ctx.fillRect(0, 0, w, h); flash = Math.max(0, flash - 0.08); }
      },
      resize() {
        const dpr = Math.min(2, devicePixelRatio || 1);
        canvas.width = Math.round(canvas.clientWidth * dpr); canvas.height = Math.round(canvas.clientHeight * dpr);
      },
      set(o) { if (o.flashes !== undefined) flashes = o.flashes; },
    };
  },
  createSound() {
    return { start() {}, follow() {}, set() {}, stop() {}, stream: null };
  },
  createTake(canvas, stream) {
    /** @type {MediaRecorder | null} */ let rec = null;
    /** @type {Blob[]} */ let chunks = [];
    const make = () => {
      const s = canvas.captureStream(30);
      for (const a of stream?.getAudioTracks() ?? []) s.addTrack(a);
      return new MediaRecorder(s);
    };
    return {
      begin() {
        if (typeof MediaRecorder === "undefined") return;
        chunks = []; rec = make();
        rec.ondataavailable = (e) => chunks.push(e.data);
        rec.start(250);
      },
      end() {
        const r = rec;
        if (!r || r.state === "inactive") return Promise.resolve(new Blob(chunks));
        return new Promise((resolve) => { r.onstop = () => resolve(new Blob(chunks, { type: r.mimeType })); r.stop(); });
      },
      drop() { if (rec && rec.state !== "inactive") { rec.onstop = null; rec.stop(); } rec = null; chunks = []; },
    };
  },
};
