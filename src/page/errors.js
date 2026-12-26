// @ts-check
// Every way it can fail has a sentence and a way on.

/**
 * @typedef {object} Problem
 * @property {string} title
 * @property {string} text
 * @property {("again" | "other" | "back")[]} actions "other" tries the other camera on a phone
 */

/** @param {unknown} err @returns {string} */
const nameOf = (err) => (err && typeof err === "object" && "name" in err ? String(err.name) : "");

/**
 * What went wrong when the camera was asked for.
 * @param {unknown} err @param {"mirror" | "window"} view @param {boolean} [secure] false when the page was not opened over https
 * @returns {Problem}
 */
export function cameraProblem(err, view, secure = true) {
  const name = nameOf(err);
  if (name === "NotAllowedError" || name === "PermissionDeniedError") {
    return { title: "The camera is blocked.", text: "Your browser did not let this page use the camera. Allow it from the lock icon next to the address, then try again. Nothing was recorded.", actions: ["again", "back"] };
  }
  if (name === "NotFoundError" || name === "DevicesNotFoundError") {
    return { title: "No camera found.", text: "This device has no camera that the browser can see. Plug one in and try again.", actions: ["again", "back"] };
  }
  if (name === "OverconstrainedError" || name === "ConstraintNotSatisfiedError") {
    return { title: view === "window" ? "There is no back camera." : "There is no front camera.", text: "Try the other camera.", actions: ["other", "back"] };
  }
  if (name === "NotReadableError" || name === "TrackStartError" || name === "AbortError") {
    return { title: "The camera is busy.", text: "Another app or tab is using it. Close that one and try again.", actions: ["again", "back"] };
  }
  if (!secure) {
    return { title: "The camera needs a secure address.", text: "Browsers only give cameras to pages opened with https. Open this page from its https address.", actions: ["back"] };
  }
  return { title: "The camera did not start.", text: "The browser gave an error this page does not know. Try again, or try another browser.", actions: ["again", "back"] };
}

/** @type {Problem} */
export const noWebGL = { title: "This browser cannot draw the effect.", text: "Hollow Purple needs WebGL 2. A recent Chrome, Edge, Firefox or Safari has it. Switching on hardware acceleration in the browser settings can help.", actions: ["back"] };
/** @type {Problem} */
export const downloadFailed = { title: "The hand tracking did not load.", text: "The files did not finish downloading. Check the connection and try again. The camera is off.", actions: ["again", "back"] };
/** @type {Problem} */
export const cameraLost = { title: "The camera stopped.", text: "It was unplugged, or another app took it. Plug it back in, or close the other app, then try again.", actions: ["again", "back"] };
/** @type {Problem} */
export const trackerFailed = { title: "The hand tracking stopped.", text: "It hit an error and the page cannot read your hands. Try again. If it keeps happening, try another browser.", actions: ["again", "back"] };
