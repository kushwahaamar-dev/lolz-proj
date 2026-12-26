// @ts-check
import test from "node:test";
import assert from "node:assert/strict";
import { SCRIPTS, scriptedHands } from "../src/script.js";
import { layout } from "../src/page/hand-art.js";
import { torn, clipWithHoles } from "../src/page/burn.js";
import { buildRun, stamp } from "../src/page/run.js";
import { fill } from "../src/page/timesheet.js";

test("every hand in every script lays out into finite shapes", () => {
  let hands = 0;
  for (const view of /** @type {const} */ (["mirror", "window"])) {
    for (const which of SCRIPTS[view]) {
      const at = scriptedHands(view, which);
      for (let t = 0; t <= 10600; t += 250) {
        for (const h of at(t)) {
          const d = layout(h, { px: 500, x0: 0.4, y0: 0.1 });
          hands++;
          assert.ok(d.parts.length >= 7, `${view}/${which} at ${t}: too few parts`);
          for (const part of d.parts) {
            for (const p of [...part.poly, ...part.lines.flatMap((l) => l.pts)]) assert.ok(Number.isFinite(p.x) && Number.isFinite(p.y), `${view}/${which} at ${t}: ${JSON.stringify(p)}`);
          }
        }
      }
    }
  }
  assert.ok(hands > 300);
});

test("a hole is one closed outline and the clip path keeps the rest of the paper", () => {
  const round = torn({ x: 100, y: 100 }, { x: 100, y: 100 }, 40, 40, 0);
  const trench = torn({ x: 100, y: 100 }, { x: 600, y: 160 }, 30, 50, 2);
  for (const hole of [round, trench]) {
    assert.ok(hole.length > 20);
    assert.ok(hole.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y)));
  }
  assert.ok(round.every((p) => Math.hypot(p.x - 100, p.y - 100) > 20 && Math.hypot(p.x - 100, p.y - 100) < 65));
  assert.ok(Math.max(...trench.map((p) => p.x)) > 640 && Math.min(...trench.map((p) => p.x)) < 80);
  // along the trench the edge sits one radius from the line between the two ends: 30 to 50, narrowing by up to 40 percent, with some tear
  const away = (/** @type {{x:number;y:number}} */ p) => Math.abs((500 * (p.y - 100) - 60 * (p.x - 100)) / Math.hypot(500, 60));
  const middle = trench.filter((p) => p.x > 250 && p.x < 450);
  assert.ok(middle.length > 6 && middle.every((p) => away(p) > 20 && away(p) < 52), JSON.stringify(middle.map(away)));
  const clip = clipWithHoles(800, 600, [round]);
  assert.match(clip, /^path\(evenodd, "M-60 -60H860V660H-60ZM/);
  assert.equal(clipWithHoles(800, 600, []).split("M").length, 2);
});

test("the time sheet is filled in from the take and holds are lines, not repeated numbers", () => {
  const run = buildRun("mirror", "uncross-aside");
  const cells = fill(run);
  assert.equal(cells.length, 3);
  for (const col of cells) assert.equal(col.length, run.length);
  assert.ok(run.impact > 80 && run.impact < 100, `impact at step ${run.impact}`);
  // on twos: a new drawing number never lands on an odd step
  for (const col of cells) col.forEach((c, i) => { if (/^\d+$/.test(c)) assert.equal(i % 2, 0); });
  // the right hand is held still for a while after Purple forms, which is written as a hold
  assert.ok(cells[1].slice(120, 140).includes("-"));
  assert.equal(stamp(0), "0+00");
  assert.equal(stamp(127), "5+07");
});
