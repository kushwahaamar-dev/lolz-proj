// Repeatable micro/workload benchmark for core per-frame hot paths in experience.js and combat.mjs.
// Measures: (1) particle emit+update+draw frame loop, (2) hand landmark processing, (3) combat stepArena.
const fs = require('node:fs');
const vm = require('node:vm');
const { performance } = require('node:perf_hooks');
const { createArena, cast, stepArena, aimDirection, TECHNIQUES } = require('./combat.mjs');

const elements = new Map();
let drawOps = 0;
const noop = () => { drawOps++; };
const grad = { addColorStop() {} };
const ctx = new Proxy({}, {
  get(_, key) {
    if (key === 'createRadialGradient' || key === 'createLinearGradient') return () => grad;
    return noop;
  },
  set() { return true; }
});
const element = id => {
  if (!elements.has(id)) {
    elements.set(id, {
      id, style: {}, dataset: {}, hidden: false, srcObject: null,
      videoWidth: 1280, videoHeight: 720, width: 1280, height: 720,
      getContext: () => ctx, setAttribute() {}, focus() {}, addEventListener() {}, getTracks: () => []
    });
  }
  return elements.get(id);
};

const box = {
  createArena, cast, stepArena, aimDirection, TECHNIQUES,
  console, Math, Float32Array, Uint8Array, Int32Array,
  performance: { now: () => 1000 },
  innerWidth: 1280, innerHeight: 720,
  matchMedia: () => ({ matches: false }),
  requestAnimationFrame: () => 1, cancelAnimationFrame() {},
  setTimeout, clearTimeout, navigator: {},
  document: {
    getElementById: element,
    body: { classList: { add() {}, toggle() {}, remove() {} }, dataset: {} },
    addEventListener() {}
  },
  window: { innerWidth: 1280, innerHeight: 720, addEventListener() {} }
};

vm.createContext(box);
vm.runInContext(
  fs.readFileSync(__dirname + '/experience.js', 'utf8').replace(/^import .*;\n/, ''),
  box
);

// Build realistic 2-hand MediaPipe landmark payloads (21 landmarks each)
function makeHand(cx, cy, crossed) {
  const lm = Array.from({ length: 21 }, () => ({ x: cx, y: cy, z: 0 }));
  lm[0] = { x: cx, y: cy + 0.12, z: 0 };       // wrist
  lm[5] = { x: cx - 0.03, y: cy + 0.02, z: 0 }; // index MCP
  lm[6] = { x: cx - 0.03, y: cy - 0.03, z: 0 }; // index PIP
  lm[8] = { x: cx + (crossed ? 0.02 : -0.04), y: cy - 0.10, z: 0 }; // index tip
  lm[9] = { x: cx + 0.01, y: cy + 0.02, z: 0 }; // middle MCP
  lm[10] = { x: cx + 0.01, y: cy - 0.03, z: 0 }; // middle PIP
  lm[12] = { x: cx + (crossed ? -0.02 : 0.02), y: cy - 0.11, z: 0 }; // middle tip
  lm[13] = { x: cx + 0.04, y: cy + 0.03, z: 0 };
  lm[14] = { x: cx + 0.04, y: cy + 0.06, z: 0 };
  lm[16] = { x: cx + 0.04, y: cy + 0.09, z: 0 }; // ring curled
  lm[17] = { x: cx + 0.07, y: cy + 0.04, z: 0 };
  lm[18] = { x: cx + 0.07, y: cy + 0.07, z: 0 };
  lm[20] = { x: cx + 0.07, y: cy + 0.10, z: 0 }; // pinky curled
  lm[4] = { x: cx - 0.06, y: cy + 0.06, z: 0 };
  return lm;
}

const handPayloadA = {
  landmarks: [makeHand(0.35, 0.5, false), makeHand(0.65, 0.5, true)],
  handedness: [[{ categoryName: 'Left' }], [{ categoryName: 'Right' }]]
};
const handPayloadB = {
  landmarks: [makeHand(0.36, 0.5, false), makeHand(0.64, 0.5, false)],
  handedness: [[{ categoryName: 'Left' }], [{ categoryName: 'Right' }]]
};
box.__handPayloadA = handPayloadA;
box.__handPayloadB = handPayloadB;

const RUNS = 11;
const WARMUP = 2;

function measure(name, fn) {
  for (let i = 0; i < WARMUP; i++) fn();
  const times = [];
  for (let i = 0; i < RUNS; i++) {
    const t0 = performance.now();
    fn();
    times.push(performance.now() - t0);
  }
  times.sort((a, b) => a - b);
  const median = times[Math.floor(times.length / 2)];
  const min = times[0];
  const max = times[times.length - 1];
  const iqr = times[Math.floor(times.length * 0.75)] - times[Math.floor(times.length * 0.25)];
  console.log(`${name.padEnd(32)} median=${median.toFixed(2)}ms  min=${min.toFixed(2)}ms  max=${max.toFixed(2)}ms  iqr=${iqr.toFixed(2)}ms  (n=${RUNS})`);
  return { name, median, min, max, iqr };
}

// 1. Particle pipeline: 300 frames at full saturation (~1400 particles) emit + update + draw
const runParticles = vm.runInContext(`(function(){
  resetTechnique();
  state = State.CHARGING;
  leftPalm = {x: 0.35, y: 0.5};
  rightPalm = {x: 0.65, y: 0.5};
  mergeCenter = {x: 0.5, y: 0.5};
  emitImpactBurst(0.5, 0.5, 1400);
  for (let f = 0; f < 300; f++) {
    emitFrame(0.016, f * 0.016);
    updateParticles(0.016);
    drawParticles(fx, 1280, 720);
  }
  return particles.length;
})`, box);

// 2. Hand landmark processing: 5000 frames of 2-hand MediaPipe output
const runHands = vm.runInContext(`(function(){
  for (let f = 0; f < 5000; f++) {
    processHands((f & 1) ? __handPayloadA : __handPayloadB);
  }
  return rightCrossFrames;
})`, box);

// 3. Combat arena physics: 1000 frames with active Blue, Red, and Purple projectiles
function runCombat() {
  const a = createArena();
  for (let f = 0; f < 1000; f++) {
    if (f % 35 === 0) cast(a, 'blue', { x: 0.2, y: 0.5 }, { x: 0.5, y: 0.5 }, 1280, 720);
    if (f % 35 === 12) cast(a, 'red', { x: 0.8, y: 0.5 }, { x: 0.5, y: 0.5 }, 1280, 720);
    if (f % 35 === 24) cast(a, 'purple', { x: 0.1, y: 0.45 }, { x: 0.9, y: 0.55 }, 1280, 720);
    stepArena(a, 0.016, 1280, 720);
  }
  return a.stats.purple;
}

// 4. Full frame loop (processHands + updateState + stepArena + emitFrame + updateParticles + renderFX + renderHUD)
const runFullFrame = vm.runInContext(`(function(){
  resetTechnique();
  state = State.HOLDING;
  holdingHand = 'right';
  holdPurplePos = {x: 0.5, y: 0.5};
  leftPalm = {x: 0.35, y: 0.5};
  rightPalm = {x: 0.65, y: 0.5};
  rightFingerDir = {x: 0.8, y: -0.6};
  emitImpactBurst(0.5, 0.5, 1400);
  for (let f = 0; f < 240; f++) {
    const now = f * 0.016;
    processHands((f & 1) ? __handPayloadA : __handPayloadB);
    updateState(0.016, now);
    stepArena(arena, 0.016, 1280, 720);
    emitFrame(0.016, now);
    updateParticles(0.016);
    renderFX(now);
    renderHUD();
  }
  return particles.length;
})`, box);

console.log('=== Benchmark (Node ' + process.version + ') ===');
measure('particles (300f @ 1400)', runParticles);
measure('processHands (5000f x 2h)', runHands);
measure('combat stepArena (1000f)', runCombat);
measure('full frame loop (240f)', runFullFrame);
