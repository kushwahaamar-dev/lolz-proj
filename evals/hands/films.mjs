// Plays the films of real hands (films.py) through src/hands.js and src/ritual.js. node films.mjs DIR [--list]
import { readFileSync, readdirSync } from "node:fs";
import { createHands } from "../../src/hands.js";
import { createRitual } from "../../src/ritual.js";

// when the hand opens, and when the fingers or the hands start to close: anything earlier is a mistake
const KINDS = { meet: { view: "mirror", closes: 900, opens: 5000 }, close: { view: "window", closes: 1600, opens: 4600 } };
const dir = process.argv[2], list = process.argv[3] === "--list";
const point = ([x, y, z]) => ({ x, y, z });
const rows = {};
for (const file of readdirSync(dir).filter((f) => /^(meet|close)-\d+\.json$/.test(f))) {
  const kind = file.split("-")[0], { view, closes, opens } = KINDS[kind];
  for (const { scene, frames } of JSON.parse(readFileSync(`${dir}/${file}`, "utf8"))) {
    const row = (rows[kind === "meet" ? `two hands, ${scene.hand}` : "one hand"] ??= { films: 0, "no hand in a photo": 0, "no V seen": 0, purple: 0, release: 0, early: 0 });
    row.films++;
    if (!frames) { row["no hand in a photo"]++; continue; }
    const hands = createHands(view), ritual = createRitual(view), happened = [];
    let held = false;
    frames.forEach((seen, i) => {
      const t = 1000 + i * (1000 / 30);
      const detection = { t, hands: seen.map((h) => ({ ...h, points: h.points.map(point), world: h.world.map(point) })) };
      const s = ritual.step(hands.update(detection, t, held), t);
      held = s.phase === "holding";
      for (const what of s.happened) happened.push({ what, t: t - 1000 });
    });
    const at = (what) => happened.find((e) => e.what === what)?.t ?? -1;
    if (kind === "close" && !(at("blue") >= 0 && at("blue") < closes)) row["no V seen"]++;
    if (at("purple") >= closes) row.purple++;
    if (at("release") >= opens - 10) row.release++;
    if ((at("purple") >= 0 && at("purple") < closes) || (at("release") >= 0 && at("release") < opens - 10)) row.early++;
    if (list && at("release") < opens - 10) console.log(JSON.stringify(scene), happened.map((e) => `${e.what}@${Math.round(e.t)}`).join(" "));
  }
}
console.table(rows);
