// Plays the films of two hands meeting (meet.py) through src/hands.js and src/ritual.js. node meet.mjs DIR [--list]
import { readFileSync, readdirSync } from "node:fs";
import { createHands } from "../../src/hands.js";
import { createRitual } from "../../src/ritual.js";

const PARTED = 4990; // the right hand opens at 5000 ms, so a release before that is a mistake
const dir = process.argv[2];
const films = readdirSync(dir).filter((f) => f.startsWith("meet-")).flatMap((f) => JSON.parse(readFileSync(`${dir}/${f}`, "utf8")));
const point = ([x, y, z]) => ({ x, y, z });
const total = { films: 0, purple: 0, release: 0, early: 0 }, byHand = {};
for (const { scene, frames } of films) {
  const hands = createHands("mirror"), ritual = createRitual("mirror"), happened = [];
  let held = false;
  frames.forEach((seen, i) => {
    const t = 1000 + i * (1000 / 30);
    const detection = { t, hands: seen.map((h) => ({ ...h, points: h.points.map(point), world: h.world.map(point) })) };
    const s = ritual.step(hands.update(detection, t, held), t);
    held = s.phase === "holding";
    for (const what of s.happened) happened.push({ what, t: t - 1000 });
  });
  const release = happened.find((e) => e.what === "release")?.t ?? -1;
  const got = { films: 1, purple: +happened.some((e) => e.what === "purple"), release: +(release >= PARTED), early: +(release >= 0 && release < PARTED) };
  const row = (byHand[scene.hand] ??= { films: 0, purple: 0, release: 0, early: 0 });
  for (const k of Object.keys(total)) { total[k] += got[k]; row[k] += got[k]; }
  if (process.argv[3] && !got.release) console.log(JSON.stringify(scene), happened.map((e) => `${e.what}@${Math.round(e.t)}`).join(" "));
}
console.table({ ...Object.fromEntries(Object.entries(byHand).map(([h, r]) => [`hand ${h}`, r])), all: total });
