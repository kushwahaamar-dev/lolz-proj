// @ts-check
// Everything on screen during a session apart from the picture: the controls, the one hint, the three big words, what to
// do afterwards, and the failure messages. Nothing here touches the camera or the engine.

import { hintFor } from "./hints.js";
import { createTrace } from "./trace.js";

/** @typedef {import("../types").Scene} Scene */
/** @typedef {import("./errors.js").Problem} Problem */

const HINT_HOLD = 350;
/** @type {Record<"blue" | "red" | "purple", { kanji: string; reading: string; english: string }>} */
const WORDS = {
  blue: { kanji: "蒼", reading: "あお", english: "Blue" },
  red: { kanji: "赫", reading: "あか", english: "Red" },
  purple: { kanji: "茈", reading: "むらさき", english: "Purple" },
};

/**
 * @param {string} tag @param {Record<string, string>} [attrs] @param {(Node | string)[]} [kids]
 * @returns {HTMLElement}
 */
function h(tag, attrs = {}, kids = []) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  el.append(...kids);
  return el;
}

/**
 * @param {HTMLElement} root @param {HTMLElement} say the page's one polite live region
 * @param {{ leave(): void; again(): void; watch(): void; save(): void; sound(on: boolean): void; flash(on: boolean): void; retry(): void; other(): void }} on
 */
export function createSession(root, say, on) {
  const stagehost = h("div", { class: "stagehost" });

  const soundState = h("span", { class: "state", "aria-hidden": "true" }, ["on"]);
  const flashState = h("span", { class: "state", "aria-hidden": "true" }, ["on"]);
  const soundBtn = h("button", { type: "button", class: "chip", "aria-pressed": "true" }, ["Sound ", soundState]);
  const flashBtn = h("button", { type: "button", class: "chip", "aria-pressed": "true" }, ["Flash ", flashState]);
  const leaveBtn = h("button", { type: "button", class: "chip leave" }, ["Leave"]);
  const bar = h("div", { class: "bar" }, [soundBtn, flashBtn, leaveBtn]);

  const traceCanvas = /** @type {HTMLCanvasElement} */ (h("canvas", { class: "trace", "aria-hidden": "true" }));
  let trace = createTrace(traceCanvas, false);
  const hint = h("p", { class: "hint", hidden: "" });
  const words = h("div", { class: "words-live", "aria-hidden": "true" });

  const keep = h("p", { class: "keep" }, ["This take is kept on this device only. It is deleted when you start another or leave."]);
  const watchBtn = h("button", { type: "button", class: "chip" }, ["Watch again"]);
  const saveBtn = h("button", { type: "button", class: "chip" }, ["Save"]);
  const againBtn = h("button", { type: "button", class: "big go-again" }, ["Again"]);
  const after = h("div", { class: "after", hidden: "" }, [h("div", { class: "row" }, [watchBtn, saveBtn, againBtn]), keep]);

  // the player is made when it is wanted: a hidden video with controls makes some browsers log errors
  const closeBtn = h("button", { type: "button", class: "chip" }, ["Close"]);
  const replay = h("div", { class: "replay", hidden: "" }, [closeBtn]);

  const slip = h("div", { class: "slip", role: "alertdialog", "aria-modal": "true", "aria-labelledby": "problem-title", "aria-describedby": "problem-text" });
  const problemBox = h("div", { class: "problem", hidden: "" }, [slip]);
  root.append(stagehost, traceCanvas, bar, hint, words, after, replay);
  document.body.append(problemBox);

  /** Everything behind the dialog is out of reach while it shows. @param {boolean} on */
  function freezeBehind(on) { root.inert = on; const desk = document.getElementById("desk"); if (desk) desk.inert = on; }
  /** What Escape does: the dialog's own way back if it has one, else it just closes. @type {(() => void) | null} */
  let escape = null;
  function closeProblem() { problemBox.hidden = true; freezeBehind(false); escape = null; }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !problemBox.hidden) { const go = escape; closeProblem(); if (go) go(); else back?.focus(); }
  });

  let sound = true, flash = true;
  let shown = "", pending = "", since = 0, lostAt = -Infinity, noticeUntil = 0, noticeFresh = false, lostWrong = false;
  /** @type {HTMLElement | null} */ let back = null;

  /** @param {string} text */
  function speak(text) { if (say.textContent !== text) say.textContent = text; }

  /** @param {boolean} s @param {boolean} f */
  function showSwitches(s, f) {
    sound = s; flash = f;
    soundBtn.setAttribute("aria-pressed", String(s)); soundState.textContent = s ? "on" : "off";
    flashBtn.setAttribute("aria-pressed", String(f)); flashState.textContent = f ? "on" : "off";
  }
  soundBtn.onclick = () => { showSwitches(!sound, flash); on.sound(sound); };
  flashBtn.onclick = () => { showSwitches(sound, !flash); on.flash(flash); };
  leaveBtn.onclick = () => on.leave();
  watchBtn.onclick = () => on.watch();
  saveBtn.onclick = () => on.save();
  againBtn.onclick = () => on.again();
  closeBtn.onclick = () => closeReplay();
  root.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !replay.hidden) closeReplay();
  });

  function hideReplay() { replay.hidden = true; replay.querySelector("video")?.remove(); }
  function closeReplay() {
    hideReplay();
    saveBtn.focus();
  }

  /** @param {"blue" | "red" | "purple"} which */
  function word(which) {
    const w = WORDS[which];
    const el = h("div", { class: `word ${which}` }, [h("ruby", { lang: "ja" }, [w.kanji, h("rt", {}, [w.reading])]), h("span", { class: "en" }, [w.english])]);
    words.append(el);
    setTimeout(() => el.remove(), 1100);
  }

  return {
    /** A fresh canvas for every session, because a canvas keeps the kind of context it first gave. */
    get canvas() { return /** @type {HTMLCanvasElement} */ (stagehost.querySelector("canvas")); },
    /** @param {boolean} reduced */
    start(reduced) {
      stagehost.replaceChildren(h("canvas", { "aria-hidden": "true" }));
      root.hidden = false; root.classList.toggle("calm", reduced);
      trace = createTrace(traceCanvas, reduced);
      showSwitches(true, !reduced);
      shown = pending = ""; hint.hidden = true; hint.textContent = "";
      words.replaceChildren(); after.hidden = true; closeProblem(); hideReplay();
      leaveBtn.focus();
    },
    stop() { trace.clear(); root.hidden = true; words.replaceChildren(); after.hidden = true; closeProblem(); hideReplay(); },
    /** Set the two switches to the choices made on the front page. @param {boolean} s @param {boolean} f */
    setSwitches: showSwitches,
    /** @param {Scene} scene @param {number} now */
    update(scene, now) {
      trace.draw(scene, now);
      // the notice is timed on the hand clock, which skips the time the tab was hidden
      if (noticeFresh) { noticeFresh = false; noticeUntil = now + 2500; }
      if (scene.happened.includes("lost")) { lostAt = now; lostWrong = scene.happened.includes("wrong"); }
      for (const w of /** @type {const} */ (["blue", "red", "purple"])) if (scene.happened.includes(w)) word(w);
      if (now < noticeUntil) return;
      const want = after.hidden ? hintFor(scene, now - lostAt, lostWrong) : "";
      if (want !== pending) { pending = want; since = now; }
      if (pending !== shown && (pending === "" || now - since >= HINT_HOLD)) {
        shown = pending; hint.textContent = shown; hint.hidden = shown === "";
        if (shown) { speak(shown); hint.animate?.([{ opacity: 0 }, { opacity: 1 }], 120); }
      }
    },
    /** A message that is not about the scene, such as coming back to the tab. @param {string} text */
    notice(text) { shown = pending = text; noticeFresh = true; noticeUntil = Infinity; hint.textContent = text; hint.hidden = false; speak(text); },
    /** @param {boolean} on */
    showAfter(on) {
      after.hidden = !on;
      if (on) { speak("Your take is ready. You can watch it again, save it, or go again."); }
    },
    /** @param {string} url */
    play(url) {
      const video = /** @type {HTMLVideoElement} */ (h("video", { controls: "", playsinline: "", loop: "", "aria-label": "Your take, played again" }));
      video.src = url;
      replay.prepend(video); replay.hidden = false;
      void video.play().catch(() => {});
      closeBtn.focus();
    },
    /** @param {Problem} p */
    problem(p) {
      back = /** @type {HTMLElement | null} */ (document.activeElement);
      const label = { again: "Try again", other: "Use the other camera", back: "Back to the drawing" };
      const buttons = p.actions.map((a) => {
        const b = h("button", { type: "button", class: a === "back" ? "big quiet" : "big" }, [label[a]]);
        b.onclick = () => { closeProblem(); if (a === "again") on.retry(); else if (a === "other") on.other(); else on.leave(); };
        return b;
      });
      slip.replaceChildren(h("h2", { id: "problem-title" }, [p.title]), h("p", { id: "problem-text" }, [p.text]), h("div", { class: "row" }, buttons));
      escape = p.actions.includes("back") ? on.leave : null;
      problemBox.hidden = false; freezeBehind(true);
      buttons[0].focus();
    },
  };
}
