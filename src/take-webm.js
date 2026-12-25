// @ts-check
// MediaRecorder writes WebM as if it were live: no duration, no index. A player then reports an endless length and
// cannot jump. This reads the file's structure and writes it again with the length filled in, the clusters sized, and
// an index (Cues) of the video's key frames at the end, found through a SeekHead at the start.

const ID = {
  ebml: 0x1a45dfa3, segment: 0x18538067, seekHead: 0x114d9b74, seek: 0x4dbb, seekId: 0x53ab, seekPos: 0x53ac,
  info: 0x1549a966, tracks: 0x1654ae6b, cluster: 0x1f43b675, cues: 0x1c53bb6b, tags: 0x1254c367, chapters: 0x1043a770,
  attachments: 0x1941a469, timecode: 0xe7, simpleBlock: 0xa3, blockGroup: 0xa0, block: 0xa1, reference: 0xfb,
  timecodeScale: 0x2ad7b1, duration: 0x4489, trackEntry: 0xae, trackNumber: 0xd7, trackType: 0x83,
  cuePoint: 0xbb, cueTime: 0xb3, cueTrackPositions: 0xb7, cueTrack: 0xf7, cueClusterPosition: 0xf1, cueRelativePosition: 0xf0,
};
const TOP = new Set([ID.seekHead, ID.info, ID.tracks, ID.cluster, ID.cues, ID.tags, ID.chapters, ID.attachments, 0xec]);

/** @typedef {{ id: number; start: number; data: number; end: number }} Element */

/** @param {Uint8Array} b @param {number} pos @returns {{ id: number; len: number } | null} */
function readId(b, pos) {
  const first = b[pos];
  if (first === undefined || first === 0) return null;
  const len = Math.clz32(first) - 23;
  if (len > 4 || pos + len > b.length) return null;
  let id = 0;
  for (let i = 0; i < len; i++) id = id * 256 + b[pos + i];
  return { id, len };
}

/** Size of an element, -1 when unknown. @param {Uint8Array} b @param {number} pos @returns {{ size: number; len: number } | null} */
function readSize(b, pos) {
  const first = b[pos];
  if (first === undefined || first === 0) return null;
  const len = Math.clz32(first) - 23;
  if (pos + len > b.length) return null;
  let v = first & (0xff >> len), allOnes = v === 0xff >> len;
  for (let i = 1; i < len; i++) { v = v * 256 + b[pos + i]; if (b[pos + i] !== 0xff) allOnes = false; }
  return { size: allOnes ? -1 : v, len };
}

/** A cluster of unknown size ends where the next top-level element begins. @param {Uint8Array} b @param {number} from @param {number} to */
function clusterEnd(b, from, to) {
  let pos = from;
  while (pos < to) {
    const id = readId(b, pos);
    if (!id || TOP.has(id.id)) break;
    const sz = readSize(b, pos + id.len);
    if (!sz || sz.size < 0) break;
    pos += id.len + sz.len + sz.size;
  }
  return Math.min(pos, to);
}

/** The elements one level down in [from, to). @param {Uint8Array} b @param {number} from @param {number} to */
function children(b, from, to) {
  /** @type {Element[]} */ const out = [];
  let pos = from;
  while (pos < to) {
    const id = readId(b, pos);
    if (!id) break;
    const sz = readSize(b, pos + id.len);
    if (!sz) break;
    const data = pos + id.len + sz.len;
    const end = sz.size >= 0 ? data + sz.size : id.id === ID.cluster ? clusterEnd(b, data, to) : to;
    if (end > b.length) break;
    out.push({ id: id.id, start: pos, data, end });
    pos = end;
  }
  return out;
}

/** @param {Uint8Array} b @param {Element} e */
const uint = (b, e) => { let v = 0; for (let i = e.data; i < e.end; i++) v = v * 256 + b[i]; return v; };

/** @param {number} n minimal big-endian bytes */
function uintBytes(n, min = 1) {
  const bytes = [];
  for (; n > 0 || bytes.length < min; n = Math.floor(n / 256)) bytes.unshift(n % 256);
  return Uint8Array.from(bytes);
}

/** @param {number} id @param {Uint8Array[]} parts */
function make(id, parts) {
  const size = parts.reduce((s, p) => s + p.length, 0);
  const head = [...uintBytes(id)];
  // sizes always take 8 bytes: easy to keep fixed while offsets are worked out
  const sz = new Uint8Array(8);
  sz[0] = 1;
  for (let i = 7, v = size; i >= 1; i--, v = Math.floor(v / 256)) sz[i] = v % 256;
  return concat([Uint8Array.from(head), sz, ...parts]);
}

/** @param {Uint8Array[]} parts @returns {Uint8Array<ArrayBuffer>} */
function concat(parts) {
  const out = new Uint8Array(new ArrayBuffer(parts.reduce((s, p) => s + p.length, 0)));
  let at = 0;
  for (const p of parts) { out.set(p, at); at += p.length; }
  return out;
}

/** @param {number} id @param {number} v @param {number} [width] */
const makeUint = (id, v, width = 1) => make(id, [uintBytes(v, width)]);

/**
 * @param {Uint8Array} file a WebM as MediaRecorder wrote it
 * @returns {{ bytes: Uint8Array<ArrayBuffer>; seconds: number } | null} null when the file is not shaped as expected
 */
export function fixWebm(file) {
  const top = children(file, 0, file.length);
  const header = top[0], segment = top[1];
  if (!header || header.id !== ID.ebml || !segment || segment.id !== ID.segment) return null;
  const parts = children(file, segment.data, segment.end);
  const info = parts.find((e) => e.id === ID.info), tracks = parts.find((e) => e.id === ID.tracks);
  const clusters = parts.filter((e) => e.id === ID.cluster);
  if (!info || !tracks || !clusters.length) return null;

  const infoKids = children(file, info.data, info.end);
  const scaleEl = infoKids.find((e) => e.id === ID.timecodeScale);
  const scale = scaleEl ? uint(file, scaleEl) : 1e6;
  const videoTrack = children(file, tracks.data, tracks.end)
    .filter((e) => e.id === ID.trackEntry)
    .map((e) => children(file, e.data, e.end))
    .find((k) => { const t = k.find((x) => x.id === ID.trackType); return t && uint(file, t) === 1; })
    ?.find((x) => x.id === ID.trackNumber);
  if (!videoTrack) return null;
  const video = uint(file, videoTrack);

  /** @type {{ time: number; cluster: number; relative: number }[]} */ const keys = [];
  /** @type {number[]} */ const videoTimes = [];
  let last = 0;
  for (let c = 0; c < clusters.length; c++) {
    const cl = clusters[c];
    const kids = children(file, cl.data, cl.end);
    const tc = kids.find((e) => e.id === ID.timecode);
    if (!tc) return null;
    const base = uint(file, tc);
    for (const k of kids) {
      let block = null, key = false;
      if (k.id === ID.simpleBlock) { block = k; key = (file[k.data + 1 + 2] & 0x80) !== 0; }
      else if (k.id === ID.blockGroup) {
        const inner = children(file, k.data, k.end);
        block = inner.find((e) => e.id === ID.block) ?? null;
        key = !inner.some((e) => e.id === ID.reference);
      }
      if (!block) continue;
      const num = readSize(file, block.data);
      if (!num) return null;
      const at = block.data + num.len;
      const rel = (file[at] << 8 | file[at + 1]) << 16 >> 16;
      const time = base + rel;
      last = Math.max(last, time);
      if (num.size === video) {
        videoTimes.push(time);
        if (key) keys.push({ time, cluster: c, relative: k.start - cl.data });
      }
    }
  }
  const frame = videoTimes.length > 1 ? (videoTimes[videoTimes.length - 1] - videoTimes[0]) / (videoTimes.length - 1) : 33;
  const ticks = last + frame;

  const infoBody = infoKids.filter((e) => e.id !== ID.duration).map((e) => file.subarray(e.start, e.end));
  const duration = new Uint8Array(8);
  new DataView(duration.buffer).setFloat64(0, ticks);
  const newInfo = make(ID.info, [...infoBody, make(ID.duration, [duration])]);
  const newTracks = file.subarray(tracks.start, tracks.end);
  const newClusters = clusters.map((cl) => make(ID.cluster, [file.subarray(cl.data, cl.end)]));

  /** @param {number} id @param {number} at */
  const seek = (id, at) => make(ID.seek, [make(ID.seekId, [uintBytes(id)]), make(ID.seekPos, [uintBytes(at, 8)])]);
  const seekLength = make(ID.seekHead, [seek(ID.info, 0), seek(ID.tracks, 0), seek(ID.cues, 0)]).length;
  const infoAt = seekLength, tracksAt = infoAt + newInfo.length;
  let at = tracksAt + newTracks.length;
  const clusterAt = newClusters.map((c) => { const p = at; at += c.length; return p; });
  const cuesAt = at;

  const cues = make(ID.cues, keys.map((k) => make(ID.cuePoint, [
    makeUint(ID.cueTime, k.time),
    make(ID.cueTrackPositions, [makeUint(ID.cueTrack, video), makeUint(ID.cueClusterPosition, clusterAt[k.cluster], 8), makeUint(ID.cueRelativePosition, k.relative, 4)]),
  ])));
  const seekHead = make(ID.seekHead, [seek(ID.info, infoAt), seek(ID.tracks, tracksAt), seek(ID.cues, cuesAt)]);
  const body = concat([seekHead, newInfo, newTracks, ...newClusters, cues]);
  const bytes = concat([file.subarray(header.start, header.end), make(ID.segment, [body])]);
  return { bytes, seconds: (ticks * scale) / 1e9 };
}
