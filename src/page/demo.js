// @ts-check
// A stand-in hand tracker for looking at the page without hands and without the model download.
//   ?demo=uncross-aside   plays that script from src/script.js as if a person were doing it
//   ?fail=load            the tracker fails to load      ?fail=detect   it fails while running
// Nothing here is used unless one of those is in the address.

import { scriptedDetections } from "../script.js";

/** @param {import("../types").View} view */
export function demoTracker(view) {
  const q = new URLSearchParams(location.search);
  const demo = q.get("demo"), fail = q.get("fail");
  let t0 = 0;
  return {
    async load(/** @type {(f: number) => void} */ progress) {
      for (let i = 1; i <= 5; i++) { await new Promise((r) => setTimeout(r, 60)); progress(i / 5); }
      if (fail === "load") throw new Error("download failed");
    },
    detect(/** @type {HTMLVideoElement} */ _video, /** @type {number} */ t) {
      if (fail === "detect") throw new Error("model crashed");
      if (!demo) return null;
      if (!t0) t0 = t;
      return scriptedDetections(view, demo)(t - t0);
    },
    close() {},
  };
}

/** True when the address asks for the stand-in. */
export const wantsDemo = () => /[?&](demo|fail)=/.test(location.search);
