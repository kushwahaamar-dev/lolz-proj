// @ts-check
// The tracker reports points in units of the camera picture's short side. The stage shows that picture cropped to fill the
// screen, and everything else is in units of the screen's short side. This moves the points from the first to the second,
// so a fingertip in the picture and the light drawn on it are in the same place on a phone, a tall window or a wide one.

/** @typedef {import("../types").Detection} Detection */

/**
 * @param {Detection} d @param {{ w: number; h: number }} picture pixels @param {{ w: number; h: number }} view CSS pixels
 * @returns {Detection}
 */
export function fitToView(d, picture, view) {
  if (!picture.w || !picture.h || !view.w || !view.h) return d;
  const cover = Math.max(view.w / picture.w, view.h / picture.h);   // view pixels per picture pixel
  const k = (cover * Math.min(picture.w, picture.h)) / Math.min(view.w, view.h);
  const dx = (view.w - cover * picture.w) / 2 / Math.min(view.w, view.h);
  const dy = (view.h - cover * picture.h) / 2 / Math.min(view.w, view.h);
  if (Math.abs(k - 1) < 1e-9 && dx === 0 && dy === 0) return d;
  return { ...d, hands: d.hands.map((h) => ({ ...h, points: h.points.map((p) => ({ x: p.x * k + dx, y: p.y * k + dy, z: p.z * k })) })) };
}
