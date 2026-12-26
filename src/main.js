// @ts-check
// Wires the page to the camera, the engine and the parts other people write (stage, sound, tracker, take).

import { createFront } from "./page/front.js";
import { createSession } from "./page/session.js";
import { createHands } from "./hands.js";
import { createRitual } from "./ritual.js";
import { demoTracker, wantsDemo } from "./page/demo.js";
import { fitToView } from "./page/fit.js";
import { cameraProblem, noWebGL, downloadFailed, cameraLost, trackerFailed } from "./page/errors.js";

/** @typedef {import("./types").View} View */
/** @typedef {import("./types").Hand} Hand */
/** @typedef {import("./page/contracts").Parts} Parts */
/** @typedef {import("./page/contracts").Tracker} Tracker */
/** @typedef {import("./page/contracts").Stage} Stage */
/** @typedef {import("./page/contracts").Sound} Sound */
/** @typedef {import("./page/contracts").Take} Take */

const $ = (/** @type {string} */ id) => /** @type {HTMLElement} */ (document.getElementById(id));
const query = new URLSearchParams(location.search);
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const phone = matchMedia("(pointer: coarse), (hover: none)").matches;

const soundBox = /** @type {HTMLInputElement} */ ($("sound"));
const flashBox = /** @type {HTMLInputElement} */ ($("flash"));
const pauseBtn = $("pause");
const goBtn = /** @type {HTMLButtonElement} */ ($("go"));
flashBox.checked = !reduced;
if (reduced) $("flashnote").textContent = "Flash is off because your device asked for less motion. You can tick it to turn it on.";

const front = createFront({
  sheet: $("sheet"), frame: $("frame"), art: /** @type {HTMLCanvasElement} */ ($("art")), edge: /** @type {HTMLCanvasElement} */ ($("edge")),
  times: /** @type {HTMLCanvasElement} */ ($("times")), clock: $("clock"), cuts: [$("cut"), $("cut2")], still: reduced || query.has("still"),
});
if (query.has("step")) front.show(Number(query.get("step")));

// the drawing can be paused (it moves for longer than five seconds)
let paused = !front.playing;
function showPause() {
  pauseBtn.textContent = paused ? "Play the drawing" : "Pause the drawing";
  pauseBtn.setAttribute("aria-pressed", String(paused));
}
showPause();
pauseBtn.addEventListener("click", () => { paused = !paused; front.set(!paused); showPause(); });

/** Loaded as soon as the person shows interest in the button, so the sound can start inside their click. @returns {Promise<Parts>} */
async function loadParts() {
  const [tracker, stage, sound, take] = await Promise.all([import("./tracker.js"), import("./stage/stage.js"), import("./sound.js"), import("./take.js")]);
  return /** @type {Parts} */ ({ createTracker: tracker.createTracker, createStage: stage.createStage, createSound: sound.createSound, createTake: take.createTake });
}
/** @type {Promise<Parts> | null} */ let warming = null;
/** @type {Parts | null} */ let warm = null;
function warmUp() { warming ??= loadParts().then((p) => (warm = p)); }
for (const ev of ["pointerenter", "focusin", "touchstart"]) $("start").addEventListener(ev, warmUp, { once: true, passive: true });

const say = $("say");
const live = $("live");
const session = createSession(live, say, {
  leave: () => leave(),
  again: () => { session.showAfter(false); run?.take.forget(); },
  watch: () => { const url = run?.take.last?.url; if (url) session.play(url); },
  save: () => void run?.take.save(),
  sound: (on) => run?.sound.set(on),
  flash: (on) => run?.stage.set({ flashes: on }),
  retry: () => void start(view),
  other: () => {
    view = view === "window" ? "mirror" : "window";
    const radio = /** @type {HTMLInputElement | null} */ (document.querySelector(`input[name=view][value=${view}]`));
    if (radio) radio.checked = true;
    void start(view);
  },
});

/** @type {View} */
let view = "mirror";
/** Counts the tries to start. Cancel counts too, so whatever an older try still has coming is ignored. */
let attempt = 0, inFlight = 0;
/** @type {(() => void) | null} */
let release = null;
/**
 * @type {null | { stream: MediaStream; video: HTMLVideoElement; tracker: Tracker; stage: Stage; sound: Sound; take: Take; raf: number; running: boolean; stopGestureListener: () => void }}
 */
let run = null;

/** @param {boolean} on @param {string} [text] @param {number} [fraction] */
function setLoading(on, text = "", fraction = 0) {
  $("loading").hidden = !on;
  $("what").textContent = text;
  /** @type {HTMLProgressElement} */ ($("bar")).value = fraction;
  goBtn.disabled = on;
  goBtn.textContent = on ? "Starting" : "Use my hands";
}

function chosenView() {
  if (!phone) return /** @type {View} */ ("mirror");
  const r = /** @type {HTMLInputElement | null} */ (document.querySelector("input[name=view]:checked"));
  return /** @type {View} */ (r?.value ?? "window");
}

function hasWebGL2() {
  try { return !!document.createElement("canvas").getContext("webgl2"); } catch { return false; }
}

/** @param {View} which */
async function start(which) {
  if (inFlight) return;
  const mine = inFlight = ++attempt;
  view = which;
  const stale = () => mine !== attempt;
  let settled = false;
  /** @type {MediaStream | null} */ let stream = null;
  // sound has to start inside the click; the parts are ready by now when the pointer was over the button first
  /** @type {Sound | null} */
  let earlySound = null;
  if (warm) { earlySound = warm.createSound(); earlySound.set(soundBox.checked); void earlySound.start(); }
  /** @param {import("./page/errors.js").Problem | null} p */
  const fail = (p) => {
    settled = true; stopMine();
    if (stale()) return;
    setLoading(false);
    if (p) session.problem(p);
  };
  // Cancel stops the camera and the sound at once, even while the browser's own prompt is still open
  const stopMine = () => { stream?.getTracks().forEach((t) => t.stop()); earlySound?.stop(); if (release === stopMine) release = null; };
  release = stopMine;
  try {
    setLoading(true, "Waiting for the camera. Your browser will ask first.", 0);
    if (!hasWebGL2()) return fail(noWebGL);
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new TypeError("no mediaDevices");
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: which === "window" ? { ideal: "environment" } : "user", width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false,
      });
    } catch (err) { return fail(cameraProblem(err, which, isSecureContext && !!navigator.mediaDevices)); }
    if (stale()) return fail(null);
    const video = document.createElement("video");
    video.muted = true; video.playsInline = true; video.srcObject = stream;
    await video.play().catch(() => {});
    if (stale()) return fail(null);

    setLoading(true, "Loading hand tracking", 0);
    warmUp();
    const parts = /** @type {Parts} */ (await warming);
    if (stale()) return fail(null);
    /** @type {Tracker} */
    const tracker = wantsDemo() ? demoTracker(which) : parts.createTracker(which);
    const slow = setTimeout(() => { if (!settled && !stale()) $("what").textContent += ". This is slow. You can cancel and try again."; }, 10000);
    try {
      await tracker.load((f, stage) => !settled && !stale() && setLoading(true, stage === "warm-up" ? "Getting the hand model ready" : `Loading hand tracking, ${Math.round(f * 100)} percent`, f));
    } catch (err) { console.error(err); tracker.close(); return fail(downloadFailed); } finally { clearTimeout(slow); }
    if (stale()) { tracker.close(); return fail(null); }

    settled = true;
    session.start(reduced);
    session.setSwitches(soundBox.checked, flashBox.checked);
    /** @type {Stage} */
    let stage;
    try { stage = parts.createStage(session.canvas); } catch (err) { console.error(err); session.stop(); earlySound?.stop(); return fail(noWebGL); }
    stage.set({ flashes: flashBox.checked });
    const sound = earlySound ?? parts.createSound();
    sound.set(soundBox.checked);
    const take = parts.createTake(session.canvas, sound.stream);
    stage.resize();
    const onGesture = () => { void sound.start(); };
    if (!earlySound) onGesture();
    live.addEventListener("pointerdown", onGesture, { once: true });
    run = { stream, video, tracker, stage, sound, take, raf: 0, running: true, stopGestureListener: () => live.removeEventListener("pointerdown", onGesture) };
    release = null;
    stream.getVideoTracks()[0].addEventListener("ended", () => { if (run) { stopRun(); session.stop(); showFront(); session.problem(cameraLost); } });
    loop(run, which);
    setLoading(false);
    const b = goBtn.getBoundingClientRect();
    if (!reduced) await front.burnAway({ x: b.left + b.width / 2, y: b.top + b.height / 2 });
    $("desk").hidden = true;
    front.set(false);
  } catch (err) {
    console.error(err);
    fail(trackerFailed);
  } finally {
    if (inFlight === mine) inFlight = 0;
  }
}

/** A camera picture that does not change for this long, in ms, is no longer evidence of anything. */
const FROZEN = 500;

/** A frame gap longer than this, in ms, is a stall of the page and not the person's doing. */
const STALL = 300;

/** @param {NonNullable<typeof run>} r @param {View} which */
function loop(r, which) {
  const extent = () => { const c = session.canvas; const k = Math.min(c.clientWidth, c.clientHeight) || 1; return { w: c.clientWidth / k, h: c.clientHeight / k }; };
  let hands = createHands(which), ritual = createRitual(which, extent);
  let current = /** @type {Hand[]} */ ([]);
  let busy = false, errors = 0, last = 0, skipped = 0, held = false;
  let recording = false, released = false, landedAt = 0;
  let pictureAt = performance.now(), pictureTime = -1;
  // a recording cannot change its picture size half way (a phone turned on its side), so that take is dropped
  let takeSize = "";
  const sizeNow = () => `${session.canvas.clientWidth}x${session.canvas.clientHeight}`;
  const ro = new ResizeObserver(() => {
    r.stage.resize();
    if (recording && sizeNow() !== takeSize) { r.take.drop(); recording = false; }
  });
  ro.observe(session.canvas);

  const onVisible = () => {
    if (document.hidden) return;
    hands = createHands(which); ritual = createRitual(which, extent); current = []; r.stage.reset?.();
    if (recording) { r.take.drop(); recording = false; }
    session.notice(which === "window" ? "Welcome back. Raise your hand to start again." : "Welcome back. Raise your hands to start again.");
  };
  document.addEventListener("visibilitychange", onVisible);
  r.stopGestureListener = ((prev) => () => { prev(); ro.disconnect(); document.removeEventListener("visibilitychange", onVisible); })(r.stopGestureListener);

  const frame = () => {
    if (!r.running) return;
    r.raf = requestAnimationFrame(frame);
    if (document.hidden || r.video.readyState < 2) return;
    const raw = performance.now();
    // A frame that comes seconds late (a slow phone, a software renderer) would look like a hand lost for that long. Hand time skips such stalls.
    if (last && raw - last > STALL) skipped += raw - last - STALL / 3;
    last = raw;
    const now = raw - skipped;
    // A camera that stops delivering pictures (a phone call, a muted track) keeps its last picture on the video. That is no
    // evidence the hands are still there: after half a second the hands count as lost.
    if (r.video.currentTime !== pictureTime) { pictureTime = r.video.currentTime; pictureAt = raw; }
    else if (raw - pictureAt > FROZEN && current.length) current = hands.update(null, now, held);
    if (!busy) {
      busy = true;
      Promise.resolve().then(() => r.tracker.detect(r.video, now)).then((det) => {
        errors = 0;
        if (det === undefined) return;
        const c = session.canvas;
        // the demo's hands are already in view units
        current = hands.update(det && !wantsDemo() ? fitToView(det, { w: r.video.videoWidth, h: r.video.videoHeight }, { w: c.clientWidth, h: c.clientHeight }) : det, now, held);
      }).catch(() => { if (++errors >= 5 && r.running) { stopRun(); session.stop(); showFront(); session.problem(trackerFailed); } }).finally(() => { busy = false; });
    }
    const scene = ritual.step(current, now);
    held = scene.phase === "holding";
    r.stage.draw(scene, r.video);
    r.sound.follow(scene);
    session.update(scene, now);

    const h = scene.happened;
    if (!recording && (h.includes("blue") || h.includes("red"))) {
      session.showAfter(false); r.take.forget();
      r.take.begin(); recording = true; takeSize = sizeNow(); released = false; landedAt = 0;
    }
    if (h.includes("release")) released = true;
    if (h.includes("landed")) landedAt = now;
    if (recording && !released && scene.phase === "looking") { r.take.drop(); recording = false; }
    if (recording && landedAt && now - landedAt > 1800) {
      recording = false;
      void r.take.end().then((blob) => { if (run && blob) session.showAfter(true); }).catch(() => {});
    }
  };
  r.raf = requestAnimationFrame(frame);
}

function stopRun() {
  if (!run) return;
  run.running = false;
  cancelAnimationFrame(run.raf);
  run.stopGestureListener();
  run.take.forget(); run.sound.stop(); run.tracker.close(); run.stage.dispose?.();
  run.stream.getTracks().forEach((t) => t.stop());
  run.video.srcObject = null;
  run = null;
}

function showFront() {
  $("desk").hidden = false;
  front.restore(); front.set(!paused);
}

function leave() {
  stopRun(); session.stop(); showFront(); setLoading(false);
  goBtn.focus();
}

$("start").addEventListener("submit", (e) => { e.preventDefault(); void start(chosenView()); });
$("cancel").addEventListener("click", () => { attempt++; inFlight = 0; release?.(); setLoading(false); });
