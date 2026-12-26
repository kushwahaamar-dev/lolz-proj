// @ts-check
import test from "node:test";
import assert from "node:assert/strict";
import { SCRIPTS, scriptedDetections, scriptedHands, perform } from "../src/script.js";
import { createHands } from "../src/hands.js";
import { createRitual, TIMES, REACH } from "../src/ritual.js";
import { play, playScript, when, without, scaled, first } from "./helpers.js";

/** @typedef {import("../src/types").View} View */

/** The events a complete ritual makes, in order. */
const FULL = ["touch", "impact", "purple", "ready", "release", "landed", "healed"];
const OPEN = ["touch", "impact", "purple", "release", "landed", "healed"];

/** @param {{ what: string }[]} events @param {string[]} names */
const named = (events, names) => events.filter((e) => names.includes(e.what)).map((e) => e.what);

for (const view of /** @type {View[]} */ (["mirror", "window"])) {
  for (const which of SCRIPTS[view]) {
    if (/^(uncross|open)/.test(which)) {
      test(`${view} ${which}: the whole ritual happens, once, in order`, () => {
        const { events, scenes } = playScript(view, which, { noise: 0.02 });
        assert.deepEqual(named(events, [...FULL]), which.startsWith("open") ? OPEN : FULL);
        const shot = scenes.find((s) => s.shot)?.shot;
        const goes = which.endsWith("at-camera") ? "at-camera" : view === "window" ? "away" : "aside";
        assert.equal(shot?.goes, goes);
        assert.equal(scenes.at(-1)?.phase, "looking");
        assert.equal(scenes.at(-1)?.shot, null);
      });
    }
  }
}

test("mirror: Blue comes from the left hand, Red from the right, and only the two together make Purple", () => {
  const { scenes } = playScript("mirror", "uncross-aside");
  const only = scenes.find((s) => s.blue && !s.red);
  assert.ok(only?.blue && only.hands.length === 1 && only.hands[0].side === "left");
  assert.ok(Math.hypot(only.blue.x - only.hands[0].tip.x, only.blue.y - only.hands[0].tip.y) < 1e-9);
  const both = scenes.find((s) => s.blue && s.red);
  assert.ok(both?.blue && both.red && both.blue.x < both.red.x);
  const purple = scenes.find((s) => s.phase === "holding");
  assert.ok(purple?.purple && purple.purple.r > 0.02);
});

test("window: Blue sits on the index fingertip and Red on the middle one", () => {
  const { scenes } = playScript("window", "uncross-away");
  const s = scenes.find((x) => x.blue && x.red && x.joined === 0);
  assert.ok(s?.blue && s.red);
  const h = s.hands[0];
  assert.deepEqual([s.blue.x, s.blue.y], [h.index.x, h.index.y]);
  assert.deepEqual([s.red.x, s.red.y], [h.middle.x, h.middle.y]);
});

test("the black heart of Purple is about a quarter of the short side across when it is held", () => {
  const { scenes } = playScript("mirror", "uncross-aside");
  const held = scenes.filter((s) => s.phase === "holding").at(-1)?.purple;
  // the shader draws the heart at 0.84 of the radius
  assert.ok(held && held.r * 2 * 0.84 > 0.22 && held.r * 2 * 0.84 < 0.3, `heart diameter ${held && held.r * 1.68}`);
});

for (const view of /** @type {View[]} */ (["mirror", "window"])) {
  test(`${view}: the same events at 30, 60 and 120 steps a second and with irregular times`, () => {
    for (const which of SCRIPTS[view].filter((w) => w.startsWith("uncross-a") || w.startsWith("open-a") || w === "lost-brief" || w === "wrong-pose")) {
      const ref = playScript(view, which, { hz: 120 }).events;
      for (const o of [{ hz: 30 }, { hz: 60 }, { hz: 45, jitter: 1.4, seed: 3 }, { hz: 90, jitter: 1.9, seed: 9 }]) {
        const got = playScript(view, which, o).events;
        assert.deepEqual(got.map((e) => e.what), ref.map((e) => e.what), `${which} ${JSON.stringify(o)}`);
        got.forEach((e, i) => assert.ok(Math.abs(e.t - ref[i].t) <= 120, `${which} ${e.what}: ${e.t} against ${ref[i].t} at ${JSON.stringify(o)}`));
      }
    }
  });
}

test("a wrong pose does nothing until it is put right, and the right hand then answers at once", () => {
  for (const view of /** @type {View[]} */ (["mirror", "window"])) {
    const { scenes, events } = playScript(view, "wrong-pose");
    const right = first(scenes, (s) => !!s.red);
    assert.ok(right && right > 3000, "nothing is called before the pose is right");
    assert.equal(named(events, ["touch", "purple", "release"]).length, 0);
    const three = scenes.find((s) => s.t > 2000 && s.t < 3000);
    assert.equal(three?.hands[0].pose, "other");
    assert.equal(three?.hands[0].straight.ring, true);
    assert.equal(three?.phase, "looking");
  }
});

test("crossing the fingers before there is any Purple never arms or fires anything", () => {
  for (const view of /** @type {View[]} */ (["mirror", "window"])) {
    const { scenes, events } = playScript(view, "crossing");
    assert.equal(named(events, ["ready", "touch", "purple", "release"]).length, 0);
    assert.ok(scenes.every((s) => !s.ready && !s.releasable && !s.purple && !s.shot));
  }
});

test("Purple cannot go before it has been held for 400 ms, even when the fingers cross at once", () => {
  for (const view of /** @type {View[]} */ (["mirror", "window"])) {
    const { events, scenes } = playScript(view, "early-cross", { hz: 120 });
    assert.equal(named(events, ["release", "ready"]).length, 0);
    const born = when(events, "purple");
    assert.ok(born);
    const afterwards = scenes.filter((s) => s.t > born && s.phase === "holding");
    assert.ok(afterwards.every((s) => !s.ready));
    // and it does become releasable once the pose has been clear for 400 ms
    const releasable = first(scenes, (s) => s.releasable);
    assert.ok(releasable && releasable >= born + TIMES.hold, `${releasable} after ${born}`);
  }
});

test("opening the hand early does not fire either", () => {
  const born = 4050;
  const source = perform("mirror", [
    { side: "left", keys: [{ t: 800, pose: "two", tip: [0.5, 1.5], roll: 6, size: 0.2 }, { t: 1500, tip: [0.5, 0.55] }, { t: 3000, tip: [0.65, 0.52], roll: 10 }, { t: 3900, tip: [0.85, 0.47], roll: 28 }, { t: 5500 }] },
    { side: "right", keys: [{ t: 1800, pose: "two", tip: [1.3, 1.5], roll: -6, size: 0.2 }, { t: 2600, tip: [1.3, 0.55] }, { t: 3000, tip: [1.2, 0.52], roll: -10 }, { t: 3900, tip: [0.925, 0.47], roll: -28 },
      { t: born + 100 }, { t: born + 200, pose: "open" }, { t: born + 600 }, { t: born + 900, pose: "two" }, { t: 6500 }] },
  ]);
  const { events } = play("mirror", source, { to: 7000 });
  assert.ok(when(events, "purple"));
  assert.equal(when(events, "release"), undefined);
});

test("defect 1: crossed fingers held for three seconds never fire; uncrossing fires once, soon", () => {
  const source = perform("mirror", [
    { side: "left", keys: [{ t: 800, pose: "two", tip: [0.5, 1.5], roll: 6, size: 0.2 }, { t: 1500, tip: [0.5, 0.55] }, { t: 3000, tip: [0.65, 0.52], roll: 10 }, { t: 3900, tip: [0.85, 0.47], roll: 28 }, { t: 12000 }] },
    { side: "right", keys: [{ t: 1800, pose: "two", tip: [1.3, 1.5], roll: -6, size: 0.2 }, { t: 2600, tip: [1.3, 0.55] }, { t: 3000, tip: [1.2, 0.52], roll: -10 }, { t: 3900, tip: [0.925, 0.47], roll: -28 },
      { t: 5000, roll: -8 }, { t: 5300, pose: "crossed" }, { t: 8300 }, { t: 8550, pose: "two" }, { t: 9500 }] },
  ]);
  const { events, scenes } = play("mirror", source, { to: 11000 });
  const releases = events.filter((e) => e.what === "release");
  assert.equal(releases.length, 1);
  assert.ok(releases[0].t > 8300 && releases[0].t < 8550 + 250, `released at ${releases[0].t}`);
  const crossedLong = scenes.filter((s) => s.t > 5700 && s.t < 8300);
  assert.ok(crossedLong.every((s) => s.ready && !s.shot && s.purple), "armed, waiting, Purple still there");
});

test("the aim before the fingers cross is the aim that goes, not the one the crossing makes", () => {
  const { scenes } = playScript("mirror", "uncross-aside", { noise: 0.02 });
  const before = scenes.filter((s) => s.phase === "holding" && s.t > 5100 && s.t < 5300).at(-1);
  const shot = scenes.find((s) => s.shot)?.shot;
  assert.ok(before?.purple && before.aim && shot);
  const a = Math.atan2(before.aim.y - before.purple.y, before.aim.x - before.purple.x);
  const b = Math.atan2(shot.to.y - shot.from.y, shot.to.x - shot.from.x);
  const diff = Math.abs(Math.atan2(Math.sin(a - b), Math.cos(a - b))) * (180 / Math.PI);
  assert.ok(diff < 8, `${diff} degrees apart`);
});

test("defect 2: a dropped frame, or a few, never changes the ritual", () => {
  for (const view of /** @type {View[]} */ (["mirror", "window"])) {
    const which = view === "mirror" ? "uncross-aside" : "uncross-away";
    const base = scriptedDetections(view, which);
    const ref = play(view, base).events;
    for (let at = 800; at < 7500; at += 110) {
      for (const len of [17, 50, 120, 180]) {
        const got = play(view, without(base, "all", at, at + len)).events;
        assert.deepEqual(got.map((e) => e.what), ref.map((e) => e.what), `${view}: ${len} ms lost at ${at}`);
      }
    }
  }
});

test("defect 2: one wrong label for one frame does not turn Blue into Red", () => {
  const base = scriptedDetections("mirror", "uncross-aside");
  const ref = play("mirror", base).events.map((e) => e.what);
  for (let at = 1000; at < 6500; at += 97) {
    const flipped = (/** @type {number} */ t) => {
      const d = base(t);
      if (!d || t < at || t >= at + 34) return d;
      return { t, hands: d.hands.map((h) => ({ ...h, label: h.label === "left" ? /** @type {"right"} */ ("right") : /** @type {"left"} */ ("left") })) };
    };
    assert.deepEqual(play("mirror", flipped).events.map((e) => e.what), ref, `flipped at ${at}`);
  }
});

test("defect 9: a hand lost for half a second drops Purple quietly, and when it comes back nothing fires", () => {
  for (const view of /** @type {View[]} */ (["mirror", "window"])) {
    const { events, scenes } = playScript(view, "lost-long");
    const ready = when(events, "ready"), lost = when(events, "lost");
    assert.ok(ready && lost);
    assert.ok(lost - 5700 >= TIMES.lost - 40 && lost - 5700 <= TIMES.lost + 60, `lost ${lost - 5700} ms after the hand went`);
    assert.equal(when(events, "release"), undefined);
    assert.ok(scenes.every((s) => !s.shot));
    const after = scenes.filter((s) => s.t > lost);
    assert.ok(after.every((s) => !s.purple && !s.ready && !s.releasable));
  }
});

test("a hand that comes back after a gap longer than the grace has to hold again", () => {
  const base = scriptedDetections("mirror", "uncross-aside");
  // the hand is gone from just before the cross until after it would have been uncrossed
  const gone = without(base, "right", 5380, 5380 + 330);
  const { events, scenes } = play("mirror", gone, { to: 9000 });
  assert.equal(when(events, "release"), undefined, "no release from a crossing that was only half seen");
  const back = first(scenes, (s) => s.t > 5750 && s.hands.some((h) => h.side === "right" && h.unseen === 0));
  assert.ok(back);
  const held = scenes.filter((s) => s.t > back && s.releasable)[0];
  assert.ok(!held || held.t >= back + TIMES.hold - 40, `releasable again ${held && held.t - back} ms after the hand came back`);
});

test("a gap inside the grace costs no hold time; a longer one starts the count again", () => {
  const base = scriptedDetections("mirror", "uncross-aside");
  const releasableAt = (/** @type {number} */ ms) => {
    const { scenes } = play("mirror", without(base, "right", 4200, 4200 + ms));
    return first(scenes, (s) => s.releasable);
  };
  const plain = releasableAt(0), short = releasableAt(150), long = releasableAt(300);
  assert.ok(plain && short && long);
  assert.ok(short - plain <= 150 + 40, `a 150 ms gap moved it by ${short - plain} ms`);
  assert.ok(long - plain >= 300, `a 300 ms gap moved it by ${long - plain} ms`);
});

test("Blue and Red are forces you hold: no shot ever comes from them", () => {
  for (const view of /** @type {View[]} */ (["mirror", "window"])) {
    const { scenes } = playScript(view, "crossing");
    assert.ok(scenes.every((s) => !s.shot && !s.purple));
  }
});

test("defect 12: pulling the hands apart before they touch runs the join back, and Purple never forms", () => {
  const apart = [3000, 3500, 4500, 5000];
  const source = perform("mirror", [
    { side: "left", keys: [{ t: 800, pose: "two", tip: [0.5, 1.5], roll: 6, size: 0.2 }, { t: 1500, tip: [0.5, 0.55] }, { t: apart[0], tip: [0.5, 0.55] }, { t: apart[1], tip: [0.72, 0.5], roll: 20 }, { t: apart[2] }, { t: apart[3], tip: [0.5, 0.55], roll: 6 }, { t: 6000 }] },
    { side: "right", keys: [{ t: 800, pose: "two", tip: [1.3, 1.5], roll: -6, size: 0.2 }, { t: 1500, tip: [1.3, 0.55] }, { t: apart[0], tip: [1.3, 0.55] }, { t: apart[1], tip: [1.06, 0.5], roll: -20 }, { t: apart[2] }, { t: apart[3], tip: [1.3, 0.55], roll: -6 }, { t: 6000 }] },
  ]);
  const { scenes, events } = play("mirror", source, { to: 6500 });
  const peak = Math.max(...scenes.map((s) => s.joined));
  assert.ok(peak > 0.4 && peak < 0.97, `most of the way, not all: ${peak}`);
  assert.equal(named(events, ["touch", "impact", "purple"]).length, 0);
  const end = scenes.at(-1);
  assert.ok(end && end.joined < 0.05, `joined ${end?.joined} at the end`);
  const parting = scenes.filter((s) => s.t > 4500 && s.t < 5600);
  assert.ok(parting.some((s, i) => i > 0 && s.joined < parting[i - 1].joined - 0.001), "it ran backwards");
});

test("defect 9: armed, the hand is lost for half a second and comes back uncrossed and pointing aside: it does not fire", () => {
  const base = scriptedDetections("mirror", "uncross-aside");
  const { events, scenes } = play("mirror", without(base, "right", 5750, 6300), { to: 9000 });
  assert.ok(when(events, "ready"));
  assert.ok(when(events, "lost"));
  assert.equal(when(events, "release"), undefined);
  assert.ok(scenes.every((s) => !s.shot));
});

test("defect 12: hands raised already touching still show Blue and Red for 400 ms before they can join", () => {
  const source = perform("mirror", [
    { side: "left", keys: [{ t: 500, pose: "two", tip: [0.85, 1.5], roll: 28, size: 0.2 }, { t: 1100, tip: [0.85, 0.47] }, { t: 4000 }] },
    { side: "right", keys: [{ t: 500, pose: "two", tip: [0.925, 1.5], roll: -28, size: 0.2 }, { t: 1100, tip: [0.925, 0.47] }, { t: 4000 }] },
  ]);
  const { events, scenes } = play("mirror", source, { to: 4500 });
  const touch = when(events, "touch"), blue = when(events, "blue"), red = when(events, "red");
  assert.ok(touch && blue && red);
  assert.ok(touch - Math.max(blue, red) >= TIMES.rise - 20, `${touch - Math.max(blue, red)} ms between both being there and the touch`);
  const before = scenes.filter((s) => s.t < touch && s.blue && s.red);
  assert.ok(before.length > 10 && (before.at(-1)?.blue?.power ?? 0) > 0.9);
});

test("defect 12: how far apart the hands must be is measured in hand sizes: smaller and bigger hands give the same ritual", () => {
  const base = scriptedDetections("mirror", "uncross-aside");
  const ref = play("mirror", base).events;
  for (const k of [0.55, 0.8, 1.4]) {
    const got = play("mirror", scaled(base, k, 16 / 18)).events;
    assert.deepEqual(got.map((e) => e.what), ref.map((e) => e.what), `scale ${k}`);
    got.forEach((e, i) => assert.ok(Math.abs(e.t - ref[i].t) < 150, `${e.what} at scale ${k}`));
  }
});

test("the window view joins by closing the V, and the join runs back when it opens", () => {
  const source = perform("window", [{ side: "right", keys: [
    { t: 0, pose: "vee", tip: [0.5, 1.5], size: 0.3 }, { t: 900, tip: [0.5, 0.5] }, { t: 2000 },
    { t: 2600, pose: "half-vee" }, { t: 3400 }, { t: 4000, pose: "vee" }, { t: 5200 },
    { t: 5800, pose: "two" }, { t: 7000 },
  ] }]);
  const { scenes, events } = play("window", source, { to: 7500 });
  const half = scenes.filter((s) => s.t > 3300 && s.t < 3400).at(-1);
  assert.ok(half && half.joined > 0.25 && half.joined < 0.9, `half closed: ${half?.joined}`);
  const open = scenes.filter((s) => s.t > 5000 && s.t < 5200).at(-1);
  assert.ok(open && open.joined < 0.05, `open again: ${open?.joined}`);
  assert.equal(events.filter((e) => e.what === "purple").length, 1);
  assert.ok((when(events, "purple") ?? 0) > 5800);
});

test("after a release nothing new can be called until Purple has landed, and the same hands do not make another", () => {
  const { scenes, events } = playScript("mirror", "uncross-aside");
  const rel = when(events, "release"), landed = when(events, "landed");
  assert.ok(rel && landed);
  for (const s of scenes.filter((x) => x.t >= rel && x.t < landed)) assert.ok(!s.blue && !s.red && !s.purple && s.phase === "released");
  assert.equal(events.filter((e) => e.what === "purple").length, 1);
});

test("a long hole in time (the tab was hidden) drops what was half built, and nothing fires on the way back", () => {
  const base = scriptedDetections("mirror", "uncross-aside");
  const hands = createHands("mirror"), ritual = createRitual("mirror");
  /** @type {string[]} */ const happened = [];
  let purpleBefore = false, purpleAfter = false, held = false;
  const times = [...Array.from({ length: 313 }, (_, i) => i * 16), ...Array.from({ length: 200 }, (_, i) => 13000 + i * 16)];
  for (const t of times) {
    const scene = ritual.step(hands.update(base(t < 5100 ? t : t - 8000), t, held), t);
    held = scene.phase === "holding";
    happened.push(...scene.happened);
    if (t < 5100 && scene.purple) purpleBefore = true;
    if (t >= 13000 && scene.purple) purpleAfter = true;
  }
  assert.ok(purpleBefore);
  assert.ok(happened.includes("lost"));
  assert.ok(!happened.includes("release"));
  assert.ok(!purpleAfter);
});

test("every moment a person can see has a phase, and the numbers stay in range", () => {
  for (const view of /** @type {View[]} */ (["mirror", "window"])) {
    for (const which of SCRIPTS[view]) {
      const { scenes } = playScript(view, which, { noise: 0.02 });
      for (const s of scenes) {
        assert.ok(s.joined >= 0 && s.joined <= 1);
        for (const f of [s.blue, s.red, s.purple]) if (f) assert.ok(f.power >= 0 && f.power <= 1 && Number.isFinite(f.x + f.y + f.r) && f.r > 0 || f?.power === 0 || f?.r === 0);
        assert.ok(["looking", "calling", "joining", "holding", "released", "healing"].includes(s.phase));
        assert.equal(s.view, view);
      }
    }
  }
});

test("scriptedHands, the front page's source, drives the ritual to the same end as the raw detections do", () => {
  for (const view of /** @type {View[]} */ (["mirror", "window"])) {
    const which = view === "mirror" ? "open-at-camera" : "uncross-away";
    const hands = scriptedHands(view, which), ritual = createRitual(view);
    /** @type {string[]} */ const got = [];
    for (let t = 0; t <= 10600; t += 1000 / 60) got.push(...ritual.step(hands(t), t).happened);
    const ref = playScript(view, which).events.map((e) => e.what);
    assert.deepEqual(got, ref);
  }
});

test("window: two fingers raised already closed do nothing until the V has been seen open", () => {
  const source = perform("window", [{ side: "right", keys: [
    { t: 0, pose: "two", tip: [0.5, 1.5], size: 0.3 }, { t: 800, tip: [0.5, 0.5] }, { t: 3500 },
    { t: 4100, pose: "vee" }, { t: 5000 }, { t: 5600, pose: "two" }, { t: 7000 },
  ] }]);
  const { scenes, events } = play("window", source, { to: 7500 });
  const closed = scenes.filter((s) => s.t > 1500 && s.t < 3400);
  assert.ok(closed.every((s) => !s.purple && s.joined < 1), "closed from the start never joins");
  assert.ok(closed.some((s) => s.reopen), "and the page is told to ask for the V to open");
  assert.ok(scenes.some((s) => s.t > 4500 && s.t < 5000 && !s.reopen));
  assert.equal(when(events, "purple") === undefined, false, "closing the V after it was seen open still works");
  assert.ok((when(events, "purple") ?? 0) > 5600);
});

test("a second try with the fingers already together asks for the V to open instead of staying silent", () => {
  const first = playScript("window", "open-away").scenes;
  assert.ok(first.some((s) => s.shot));
  const source = perform("window", [{ side: "right", keys: [
    { t: 0, pose: "vee", tip: [0.5, 1.5], size: 0.3 }, { t: 900, tip: [0.5, 0.5] }, { t: 2000 }, { t: 2500, pose: "two" }, { t: 3200 },
    { t: 3500, pose: "open" }, { t: 4000 }, { t: 4300, tip: [0.5, 1.5] }, { t: 5200 },
    { t: 5800, pose: "two", tip: [0.5, 0.5] }, { t: 8000 },
  ] }]);
  const { scenes } = play("window", source, { to: 8500 });
  const late = scenes.filter((s) => s.t > 6600);
  assert.ok(late.some((s) => s.reopen) && late.every((s) => !s.purple));
});

/**
 * One hand in the window view, its two fingertips `gap` hand sizes apart, as hands.js would report it.
 * @param {number} gap @param {import("../src/types").Pose} pose @returns {import("../src/types").Hand}
 */
const fingers = (gap, pose) => {
  const point = (/** @type {number} */ x) => ({ x, y: 0.8, z: 0 });
  return { side: "right", pose, straight: { thumb: false, index: true, middle: true, ring: false, little: false }, points: [], palm: { x: 0.5, y: 1 }, size: 0.3, index: point(0.5 - gap * 0.15), middle: point(0.5 + gap * 0.15), tip: point(0.5), aim: { x: 0, y: -1, z: 0 }, unseen: 0 };
};
/** Plays a list of [until, gap, pose] and gives back what happened. @param {[number, number, import("../src/types").Pose][]} keys */
const fingerPlay = (keys) => {
  const ritual = createRitual("window");
  /** @type {{ t: number; what: string }[]} */ const events = [];
  let k = 0;
  for (let t = 0; k < keys.length; t += 33) {
    if (t >= keys[k][0]) { k++; continue; }
    for (const what of ritual.step([fingers(keys[k][1], keys[k][2])], t).happened) events.push({ t, what });
  }
  return events;
};

test("window: closing is judged against the person's own V, so fingers that do not close all the way still join", () => {
  // the narrowest and widest V and the loosest closed fingers measured on 87 real hands of each
  assert.ok(REACH.window.near > 0.29 && REACH.window.loose >= 0.39 && REACH.window.loose < 0.42);
  for (const [open, close] of [[0.42, 0.29], [0.67, 0.33], [0.9, 0.39]]) {
    const events = fingerPlay([[1500, open, "vee"], [4000, close, "two"], [5000, 0.9, "open"]]);
    assert.deepEqual(named(events, ["purple", "release", "lost"]), ["purple", "release"], `a V of ${open} closed to ${close}`);
  }
  for (const open of [0.42, 0.67, 0.9]) assert.ok(!when(fingerPlay([[6000, open, "two"]]), "purple"), `a V of ${open} held open does not join, even when it is read as closed`);
  assert.ok(!when(fingerPlay([[1500, 0.67, "vee"], [6000, 0.45, "vee"]]), "purple"), "a V that only relaxes does not join");
});

test("window: closed fingers that the pose reader still calls a V keep Purple, and a real V drops it", () => {
  const kept = fingerPlay([[1500, 0.67, "vee"], [4000, 0.26, "vee"], [5000, 0.9, "open"]]);
  assert.deepEqual(named(kept, ["purple", "release", "lost"]), ["purple", "release"]);
  const dropped = fingerPlay([[1500, 0.67, "vee"], [3000, 0.26, "vee"], [4500, 0.67, "vee"]]);
  assert.deepEqual(named(dropped, ["purple", "release", "lost"]), ["purple", "lost"]);
});

/** Hands that come together, touch from 3900 on and part again at 6000. */
const meet = perform("mirror", [
  { side: "left", keys: [{ t: 0, pose: "two", tip: [0.5, 0.55], roll: 10, size: 0.2 }, { t: 3000 }, { t: 3900, tip: [0.86, 0.47], roll: 28 }, { t: 6000 }, { t: 6600, tip: [0.4, 0.9], roll: 0 }, { t: 9000 }] },
  { side: "right", keys: [{ t: 0, pose: "two", tip: [1.3, 0.55], roll: -10, size: 0.2 }, { t: 3000 }, { t: 3900, tip: [0.92, 0.47], roll: -28 }, { t: 7600 }, { t: 7750, pose: "open" }, { t: 9000 }] },
]);

test("hands that the camera sees as one hand from just before they touch still make Purple, and it waits until they part", () => {
  for (const hidden of /** @type {const} */ (["left", "right"])) {
    const { events, scenes } = play("mirror", without(meet, hidden, 3650, 6100), { to: 9000 });
    const born = when(events, "purple");
    assert.ok(born && born < 4500, `${hidden} hidden: Purple at ${born}`);
    assert.equal(when(events, "lost"), undefined, `${hidden} hidden`);
    if (hidden === "right") assert.ok(scenes.filter((s) => s.t > born + 100 && s.t < 6000).every((s) => s.asOne && !s.releasable));
    const gone = when(events, "release");
    assert.ok(gone && gone > 7600 && gone < 8100, `${hidden} hidden: let go at ${gone}`);
  }
});

test("a hand that turns back before touching and is lost on the way does not make Purple", () => {
  const back = perform("mirror", [
    { side: "left", keys: [{ t: 0, pose: "two", tip: [0.5, 0.55], size: 0.2 }, { t: 1500 }, { t: 2300, tip: [0.84, 0.5] }, { t: 3000, tip: [0.5, 0.55] }, { t: 6000 }] },
    { side: "right", keys: [{ t: 0, pose: "two", tip: [1.3, 0.55], size: 0.2 }, { t: 1500 }, { t: 2300, tip: [1.0, 0.5] }, { t: 6000 }] },
  ]);
  for (let at = 2560; at < 2800; at += 20) {
    const { events } = play("mirror", without(back, "left", at, at + 3000), { to: 6000 });
    assert.equal(when(events, "touch"), undefined, `lost at ${at}`);
  }
});
