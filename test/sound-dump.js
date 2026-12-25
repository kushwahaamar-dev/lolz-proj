// @ts-check
// node test/sound-dump.js <view> <script> <out.wav>   writes the sound of one scripted run
import { writeFileSync } from "node:fs";
import { playScript } from "./helpers.js";
import { render, wav } from "./sound-render.js";

const [view, script, file] = process.argv.slice(2);
const { scenes, events } = playScript(/** @type {import("../src/types").View} */ (view), script);
const r = await render(scenes, { tail: 4 });
writeFileSync(file, wav(r.left, r.right, r.sr));
writeFileSync(file.replace(/\.wav$/, ".json"), JSON.stringify(events.map((e) => ({ at: e.t / 1000 + 0.02, what: e.what }))));
console.log(`${file}: ${(r.left.length / r.sr).toFixed(1)} s, rendered at ${(1 / r.secondsPerSecond).toFixed(0)}x real time`);
