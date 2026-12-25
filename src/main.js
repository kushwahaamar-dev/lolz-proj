// @ts-check
// Wires the page to the camera, the engine and the parts other people write (stage, sound, tracker, take).

import { createFront } from "./page/front.js";
import { createSession } from "./page/session.js";
import { createHands } from "./hands.js";
import { createRitual } from "./ritual.js";
import { standins } from "./page/standins.js";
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

/** The real parts when their files exist, the stand-ins when not. @returns {Promise<Parts>} */
async function loadParts() {
  /** @param {string[]} files @param {string} name */
  const pick = async (files, name) => {
    for (const file of files) {
      try { return (await import(/* webpackIgnore: true */ new URL(file, import.meta.url).href))[name]; } catch { /* not written yet, try the next */ }
    }
    return undefined;
  };
  const [tracker, stage, sound, take] = await Promise.all([
    pick(["./tracker.js"], "createTracker"), pick(["./stage/index.js", "./stage/stage.js"], "createStage"),
    pick(["./sound.js"], "createSound"), pick(["./take.js"], "createTake"),
  ]);
  return {
    createTracker: tracker ?? standins.createTracker, createStage: stage ?? standins.createStage,
    createSound: sound ?? standins.createSound, createTake: take ?? standins.createTake,
  };
}
/** Loaded as soon as the person shows interest in the button, so the sound can start inside their click. */
/** @type {Promise<Parts> | null} */ let warming = null;
/** @type {Parts | null} */ let warm = null;
function warmUp() { warming ??= loadParts().then((p) => (warm = p)); }
for (const ev of ["pointerenter", "focusin", "touchstart"]) $("start").addEventListener(ev, warmUp, { once: true, passive: true });

const say = $("say");
const live = $("live");
const session = createSession(live, say, {
  leave: () => leave(),
  again: () => { session.showAfter(false); dropTake(); },
  watch: () => { if (lastTake) session.play(lastTake.url); },
  save: () => void save(),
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
let starting = false, cancelled = false;
/** @type {{ blob: Blob; url: string } | null} */
let lastTake = null;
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

/** @param {unknown} v */
const wait = (v) => Promise.resolve(v);

/** @param {View} which */
async function start(which) {
  if (starting) return;
  starting = true; cancelled = false; view = which;
  /** @type {MediaStream | null} */ let stream = null;
  /** @param {import("./page/errors.js").Problem | null} p */
  const fail = (p) => { stream?.getTracks().forEach((t) => t.stop()); earlySound?.stop(); setLoading(false); starting = false; if (p) session.problem(p); };
  // sound has to start inside the click; the parts are ready by now when the pointer was over the button first
  /** @type {Sound | null} */
  let earlySound = null;
  if (warm) { earlySound = warm.createSound(); earlySound.set(soundBox.checked); void wait(earlySound.start()); }
  try {
    setLoading(true, "Waiting for the camera. Your browser will ask first.", 0);
    if (!hasWebGL2()) return fail(noWebGL);
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new TypeError("no mediaDevices");
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: which === "window" ? { ideal: "environment" } : "user", width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false,
      });
    } catch (err) { return fail(cameraProblem(err, which)); }
    if (cancelled) return fail(null);
    const video = document.createElement("video");
    video.muted = true; video.playsInline = true; video.srcObject = stream;
    await video.play().catch(() => {});

    setLoading(true, "Loading hand tracking", 0);
    warmUp();
    const parts = await warming ?? standins;
    const tracker = parts.createTracker(which);
    try { await tracker.load((f) => { setLoading(true, `Loading hand tracking, ${Math.round(f * 100)} percent`, f); }); } catch { return fail(downloadFailed); }
    if (cancelled) { tracker.close(); return fail(null); }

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
    const onGesture = () => { void wait(sound.start()); };
    if (!earlySound) onGesture();
    live.addEventListener("pointerdown", onGesture, { once: true });
    run = { stream, video, tracker, stage, sound, take, raf: 0, running: true, stopGestureListener: () => live.removeEventListener("pointerdown", onGesture) };
    stream.getVideoTracks()[0].addEventListener("ended", () => { if (run) { stopRun(); session.stop(); showFront(); session.problem(cameraLost); } });
    loop(run, which);
    setLoading(false);
    $("desk").classList.add("leaving");
    const b = goBtn.getBoundingClientRect();
    if (!reduced) await front.burnAway({ x: b.left + b.width / 2, y: b.top + b.height / 2 });
    $("desk").hidden = true;
    front.set(false);
  } catch (err) {
    console.error(err);
    fail(trackerFailed);
  } finally {
    starting = false;
  }
}

/** @param {NonNullable<typeof run>} r @param {View} which */
function loop(r, which) {
  let hands = createHands(which), ritual = createRitual(which);
  let current = /** @type {Hand[]} */ ([]);
  let busy = false, errors = 0;
  let recording = false, released = false, landedAt = 0;
  const ro = new ResizeObserver(() => r.stage.resize());
  ro.observe(session.canvas);

  const onVisible = () => {
    if (document.hidden) return;
    hands = createHands(which); ritual = createRitual(which); current = []; r.stage.reset?.();
    if (recording) { r.take.drop(); recording = false; }
    session.notice("Welcome back. Raise your hands to start again.");
  };
  document.addEventListener("visibilitychange", onVisible);
  r.stopGestureListener = ((prev) => () => { prev(); ro.disconnect(); document.removeEventListener("visibilitychange", onVisible); })(r.stopGestureListener);

  const frame = () => {
    if (!r.running) return;
    r.raf = requestAnimationFrame(frame);
    if (document.hidden || r.video.readyState < 2) return;
    const now = performance.now();
    if (!busy) {
      busy = true;
      Promise.resolve().then(() => r.tracker.detect(r.video, now)).then((det) => {
        errors = 0;
        current = hands.update(/** @type {import("./types").Detection | null} */ (det), performance.now());
      }).catch(() => { if (++errors >= 5 && r.running) { stopRun(); session.stop(); showFront(); session.problem(trackerFailed); } }).finally(() => { busy = false; });
    }
    const scene = ritual.step(current, now);
    r.stage.draw(scene, r.video);
    r.sound.follow(scene);
    session.update(scene, now);

    const h = scene.happened;
    if (!recording && (h.includes("blue") || h.includes("red"))) {
      session.showAfter(false); dropTake();
      r.take.begin(); recording = true; released = false; landedAt = 0;
    }
    if (h.includes("release")) released = true;
    if (h.includes("landed")) landedAt = now;
    if (recording && !released && scene.phase === "looking") { r.take.drop(); recording = false; }
    if (recording && landedAt && now - landedAt > 1800) {
      recording = false;
      void r.take.end().then((blob) => { if (!run || !blob.size) return; lastTake = { blob, url: URL.createObjectURL(blob) }; session.showAfter(true); }).catch(() => {});
    }
  };
  r.raf = requestAnimationFrame(frame);
}

function dropTake() {
  if (lastTake) URL.revokeObjectURL(lastTake.url);
  lastTake = null;
}

async function save() {
  if (!lastTake) return;
  const type = lastTake.blob.type || "video/webm";
  const file = new File([lastTake.blob], `hollow-purple.${type.includes("mp4") ? "mp4" : "webm"}`, { type });
  if (navigator.canShare?.({ files: [file] })) {
    try { await navigator.share({ files: [file], title: "Hollow Purple" }); } catch { /* the person closed the share sheet */ }
    return;
  }
  const a = document.createElement("a");
  a.href = lastTake.url; a.download = file.name; a.click();
}

function stopRun() {
  if (!run) return;
  run.running = false;
  cancelAnimationFrame(run.raf);
  run.stopGestureListener();
  run.take.drop(); run.sound.stop(); run.tracker.close(); run.stage.dispose?.();
  run.stream.getTracks().forEach((t) => t.stop());
  run.video.srcObject = null;
  run = null;
  dropTake();
}

function showFront() {
  $("desk").hidden = false; $("desk").classList.remove("leaving");
  front.restore(); front.set(!paused);
}

function leave() {
  stopRun(); session.stop(); showFront(); setLoading(false);
  goBtn.focus();
}

$("start").addEventListener("submit", (e) => { e.preventDefault(); void start(chosenView()); });
$("cancel").addEventListener("click", () => { cancelled = true; setLoading(false); });
