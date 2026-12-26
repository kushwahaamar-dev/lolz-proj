// @ts-check
// The one line the person reads from two metres away. It names the hand and the finger that is wrong.

/** @typedef {import("../types").Scene} Scene */
/** @typedef {import("../types").Hand} Hand */
/** @typedef {import("../types").View} View */

/** @param {Hand} hand @param {View} view @returns {string | null} what to change, or null when the hand is fine */
export function fixFor(hand, view) {
  const s = hand.straight;
  const name = view === "mirror" ? `${hand.side === "left" ? "Left" : "Right"} hand: ` : "";
  if (!s.index && !s.middle) return `${name}raise your index and middle fingers.`;
  if (!s.index) return `${name}straighten your index finger.`;
  if (!s.middle) return `${name}straighten your middle finger.`;
  if (s.ring && s.little) return `${name}fold your ring and little fingers.`;
  if (s.ring) return `${name}fold your ring finger.`;
  if (s.little) return `${name}fold your little finger.`;
  return null;
}

/** @param {string} s */ const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

/**
 * The hint for this moment, or an empty string when there is nothing to say.
 * @param {Scene} scene @param {number} sinceLost ms since a hand was lost, Infinity if none lately
 * @param {boolean} [wrongPose] the last loss was a hand that stayed in view with the wrong shape
 * @returns {string}
 */
export function hintFor(scene, sinceLost, wrongPose = false) {
  const { view, phase, hands } = scene;
  const mirror = view === "mirror";
  if (phase === "released" || phase === "healing") return "";
  if (sinceLost < 2200 && phase === "looking") return wrongPose ? "Purple dropped. Keep two fingers up, or open your hand to let go." : "Hand lost. Raise it again and start over.";
  if (phase === "holding") {
    if (scene.ready) return "Now uncross your fingers.";
    if (scene.asOne) return "Now take your left hand away.";
    if (!scene.releasable) return "Hold still. Purple is forming.";
    return mirror ? "Point it where you want. Open your hand to let go." : "Point at the room. Open your hand to let go.";
  }
  if (phase === "joining" || phase === "calling") {
    if (mirror && (!scene.blue || !scene.red)) return scene.blue ? "Now raise your right hand." : "Now raise your left hand.";
    if (scene.reopen) return mirror ? "Move your hands apart, then touch again." : "Open the V wide, then close it.";
    if (scene.joined >= 1) return ""; // the touch itself: the picture is drawing, nothing to tell
    if (scene.joined < 0.5) return mirror ? "Bring your fingertips together." : "Slowly close the V.";
    return mirror ? "Touch your fingertips together." : "Close the V all the way.";
  }
  // looking
  if (hands.length === 0) return mirror ? "Raise both hands with two fingers up." : "Hold up one hand and make a V sign.";
  for (const h of hands) {
    const fix = fixFor(h, view);
    if (fix) return cap(fix);
  }
  if (!mirror) {
    const h = hands[0];
    return h.pose === "two" ? "Spread your index and middle fingers into a V." : "Make a V sign with your index and middle fingers.";
  }
  if (hands.length === 1) return `Now raise your ${hands[0].side === "left" ? "right" : "left"} hand.`;
  return "Hold both hands up, two fingers each.";
}
