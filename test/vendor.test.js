// @ts-check
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const bundle = readFileSync(new URL("../vendor/mediapipe/vision_bundle.mjs", import.meta.url), "utf8");

test("the vendored MediaPipe usage logger can no longer send anything", () => {
  assert.ok(bundle.includes("flush(t,e){this.j=[],t?.()}"), "flush must drop the queue and return");
  assert.ok(!bundle.includes("odml.pa.googleapis.com"), "the logging address must be gone");
  assert.ok(!bundle.includes("setInterval(()=>{this.flush()}"), "the logger's timer must not start");
});

test("the page tells the browser to talk to nobody but itself", () => {
  const html = readFileSync(new URL("../index.html", import.meta.url), "utf8");
  const csp = /http-equiv="Content-Security-Policy" content="([^"]+)"/.exec(html)?.[1] ?? "";
  assert.match(csp, /connect-src 'self' blob:/);
  assert.ok(!/https?:/.test(csp), "no outside host may be named");
  assert.match(csp, /script-src [^;]*blob:/, "the main-thread tracker fallback loads its loader from a blob");
});
