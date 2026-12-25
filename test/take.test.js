// @ts-check
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fixWebm } from "../src/take-webm.js";
import { fileName, pickType } from "../src/take.js";

// Two real recordings of a small canvas and the sound, made by MediaRecorder: Chromium's has sizes but no duration,
// Firefox's has no sizes at all (as if it were being streamed).
const fixture = (/** @type {string} */ name) => new Uint8Array(readFileSync(new URL(`./take-fixtures/${name}`, import.meta.url)));
const FILES = ["chromium_webm_vp8.webm", "firefox_webm_vp8.webm"];

/** A reader written apart from the one under test: one level of elements. @param {Uint8Array} b @param {number} from @param {number} to */
function walk(b, from, to) {
  /** @type {{ id: number; start: number; data: number; end: number; unknown: boolean }[]} */ const out = [];
  let p = from;
  while (p < to) {
    let l = Math.clz32(b[p]) - 23, id = 0;
    for (let i = 0; i < l; i++) id = id * 256 + b[p + i];
    let q = p + l, sl = Math.clz32(b[q]) - 23, v = b[q] & (0xff >> sl), ones = v === 0xff >> sl;
    for (let i = 1; i < sl; i++) { v = v * 256 + b[q + i]; ones = ones && b[q + i] === 0xff; }
    const data = q + sl;
    out.push({ id, start: p, data, end: ones ? to : data + v, unknown: ones });
    p = ones ? to : data + v;
  }
  return out;
}

for (const name of FILES) {
  test(`${name}: duration, sizes and an index are written`, () => {
    const file = fixture(name);
    const fixed = fixWebm(file);
    assert.ok(fixed);
    assert.ok(fixed.seconds > 1.3 && fixed.seconds < 1.8, `duration ${fixed.seconds}`);

    const out = fixed.bytes;
    const [, seg] = walk(out, 0, out.length);
    assert.equal(seg.unknown, false);
    assert.equal(seg.end, out.length, "the segment size is the file's size");
    const parts = walk(out, seg.data, seg.end);
    const ids = parts.map((p) => p.id.toString(16));
    assert.equal(ids[0], "114d9b74", "seek head first");
    assert.equal(ids.at(-1), "1c53bb6b", "cues last");
    assert.ok(parts.filter((p) => p.id === 0x1f43b675).every((p) => !p.unknown));

    // each pointer in the seek head lands on what it says
    const head = walk(out, parts[0].data, parts[0].end);
    for (const s of head) {
      const [idEl, posEl] = walk(out, s.data, s.end);
      let id = 0, pos = 0;
      for (let i = idEl.data; i < idEl.end; i++) id = id * 256 + out[i];
      for (let i = posEl.data; i < posEl.end; i++) pos = pos * 256 + out[i];
      assert.equal(walk(out, seg.data + pos, seg.end)[0].id, id);
    }

    // every cue lands on a cluster, and on a block inside it
    const cues = walk(out, parts.at(-1)?.data ?? 0, parts.at(-1)?.end ?? 0);
    assert.ok(cues.length >= 1, "at least the first key frame is indexed");
    let lastTime = -1;
    for (const cue of cues) {
      const [time, pos] = walk(out, cue.data, cue.end);
      const kids = walk(out, pos.data, pos.end);
      const num = (/** @type {{ data: number; end: number }} */ e) => { let v = 0; for (let i = e.data; i < e.end; i++) v = v * 256 + out[i]; return v; };
      const t = num(time);
      assert.ok(t >= lastTime, "cue times rise");
      lastTime = t;
      const cluster = seg.data + num(/** @type {*} */ (kids.find((k) => k.id === 0xf1)));
      assert.equal(walk(out, cluster, cluster + 12)[0].id, 0x1f43b675);
      const c = walk(out, cluster, seg.end)[0];
      const block = walk(out, c.data, c.end).find((e) => e.start - c.data === num(/** @type {*} */ (kids.find((k) => k.id === 0xf0))));
      assert.ok(block && (block.id === 0xa3 || block.id === 0xa0), "the relative position names a block");
    }
  });

  test(`${name}: the frames and sound are not touched`, () => {
    const file = fixture(name), fixed = fixWebm(file);
    assert.ok(fixed);
    /** @param {Uint8Array} b */
    const blocks = (b) => {
      const [, seg] = walk(b, 0, b.length);
      /** @type {string[]} */ const out = [];
      for (const cl of walk(b, seg.data, seg.end).filter((e) => e.id === 0x1f43b675)) {
        for (const e of walk(b, cl.data, cl.end)) if (e.id === 0xa3 || e.id === 0xa0) out.push(Buffer.from(b.subarray(e.data, e.end)).toString("base64"));
      }
      return out;
    };
    const was = blocks(file), now = blocks(fixed.bytes);
    assert.ok(was.length > 30);
    assert.deepEqual(now, was);
  });

  test(`${name}: running it on its own result changes nothing that matters`, () => {
    const once = fixWebm(fixture(name));
    assert.ok(once);
    const twice = fixWebm(once.bytes);
    assert.ok(twice);
    assert.ok(Math.abs(twice.seconds - once.seconds) < 0.05);
    assert.equal(twice.bytes.length, once.bytes.length);
  });
}

/**
 * A recording that is being streamed: no sizes on the segment or the clusters, several clusters, each opened with a time
 * code of its own. Made from the Chromium fixture's header, tracks and blocks.
 * @param {number} count
 */
function streamed(count) {
  const file = fixture(FILES[0]);
  const [ebml, seg] = walk(file, 0, file.length);
  const parts = walk(file, seg.data, seg.end);
  const pick = (/** @type {number} */ id) => /** @type {NonNullable<typeof parts[number]>} */ (parts.find((e) => e.id === id));
  const cluster = pick(0x1f43b675);
  const inner = walk(file, cluster.data, cluster.end);
  const blocks = file.subarray(inner[1].start, cluster.end); // everything after the time code
  const unknown = [1, 255, 255, 255, 255, 255, 255, 255];
  /** @type {number[]} */ const out = [...file.subarray(ebml.start, ebml.end), 0x18, 0x53, 0x80, 0x67, ...unknown];
  for (const e of [pick(0x1549a966), pick(0x1654ae6b)]) out.push(...file.subarray(e.start, e.end));
  for (let k = 0; k < count; k++) out.push(0x1f, 0x43, 0xb6, 0x75, ...unknown, 0xe7, 0x82, (k * 2000) >> 8, (k * 2000) & 255, ...blocks);
  return new Uint8Array(out);
}

test("a streamed file with several clusters of unknown size is read to the end", () => {
  const fixed = fixWebm(streamed(3));
  assert.ok(fixed);
  assert.ok(fixed.seconds > 4 + 1.3 && fixed.seconds < 4 + 1.8, `duration ${fixed.seconds}`);
  const [, seg] = walk(fixed.bytes, 0, fixed.bytes.length);
  const parts = walk(fixed.bytes, seg.data, seg.end);
  assert.equal(parts.filter((p) => p.id === 0x1f43b675).length, 3);
  const cues = walk(fixed.bytes, parts.at(-1)?.data ?? 0, parts.at(-1)?.end ?? 0);
  assert.equal(cues.length, 3, "one key frame at the head of each cluster");
});

test("anything that is not a WebM comes back as null, never an error", () => {
  assert.equal(fixWebm(new Uint8Array(0)), null);
  assert.equal(fixWebm(new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8])), null);
  const file = fixture(FILES[0]);
  for (const cut of [10, 60, 200, 5000, file.length - 7]) {
    const r = fixWebm(file.subarray(0, cut));
    assert.ok(r === null || r.seconds > 0);
  }
});

test("the file name has no spaces or colons and the right ending", () => {
  assert.equal(fileName(new Date(2026, 11, 25, 4, 5, 6), "mp4"), "hollow-purple-2026-12-25-040506.mp4");
});

test("MP4 is chosen before WebM when both can be recorded, WebM when only it can", () => {
  /** @param {string[]} ok */
  const rec = (ok) => /** @type {typeof MediaRecorder} */ (/** @type {unknown} */ ({ isTypeSupported: (/** @type {string} */ t) => ok.includes(t) }));
  assert.equal(pickType(rec(["video/mp4", "video/webm", "video/webm;codecs=vp9,opus"])), "video/mp4");
  assert.equal(pickType(rec(["video/mp4;codecs=avc1.42E01E,mp4a.40.2", "video/mp4"])), "video/mp4;codecs=avc1.42E01E,mp4a.40.2");
  assert.equal(pickType(rec(["video/webm;codecs=vp8,opus", "video/webm"])), "video/webm;codecs=vp8,opus");
  assert.equal(pickType(rec([])), null);
  assert.equal(pickType(undefined), null);
});
