// Randomized property-based tests (node --test) for gojo_hollow_purple.
// Git history note: repository has 5 commits total and 0 bug-fix commits; these tests
// target core domain properties plus edge-case bugs exposed during formal analysis.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const { createArena, cast, stepArena, aimDirection, segmentDistance, TECHNIQUES } = require('./combat.mjs');

function makeRng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6D2B79F5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function createSandbox() {
  const elements = new Map();
  let nanObserved = false;
  const grad = { addColorStop() {} };
  const ctx = new Proxy({}, {
    get(_, key) {
      if (key === 'createRadialGradient' || key === 'createLinearGradient') return () => grad;
      return (...args) => {
        for (const a of args) if (typeof a === 'number' && !Number.isFinite(a)) nanObserved = true;
      };
    },
    set(_, key, val) {
      if (typeof val === 'number' && !Number.isFinite(val)) nanObserved = true;
      return true;
    }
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
    window: { innerWidth: 1280, innerHeight: 720, addEventListener() {} },
    hasNaN: () => nanObserved,
    resetNaN: () => { nanObserved = false; }
  };
  vm.createContext(box);
  vm.runInContext(
    fs.readFileSync(__dirname + '/experience.js', 'utf8').replace(/^import .*;\n/, ''),
    box
  );
  return box;
}

test('property: screenLandmark preserves center and mirrors X monotonically across aspect ratios', () => {
  const box = createSandbox();
  const rng = makeRng(0x101);
  for (let i = 0; i < 300; i++) {
    const W = Math.floor(200 + rng() * 2400);
    const H = Math.floor(200 + rng() * 1800);
    const vw = Math.floor(320 + rng() * 1600);
    const vh = Math.floor(240 + rng() * 1200);
    box.innerWidth = W;
    box.innerHeight = H;
    const video = box.document.getElementById('cam');
    video.videoWidth = vw;
    video.videoHeight = vh;

    const c = vm.runInContext('screenLandmark({x:0.5,y:0.5})', box);
    assert.ok(Math.abs(c.x - 0.5) < 1e-9, `center x drift: ${c.x}`);
    assert.ok(Math.abs(c.y - 0.5) < 1e-9, `center y drift: ${c.y}`);

    const x1 = rng() * 0.45, x2 = x1 + 0.05 + rng() * 0.45;
    const y1 = rng() * 0.45, y2 = y1 + 0.05 + rng() * 0.45;
    const p1 = vm.runInContext(`screenLandmark({x:${x1},y:${y1}})`, box);
    const p2 = vm.runInContext(`screenLandmark({x:${x2},y:${y2}})`, box);
    assert.ok(Number.isFinite(p1.x) && Number.isFinite(p1.y));
    assert.ok(p1.x > p2.x, 'mirrored X must be strictly decreasing');
    assert.ok(p1.y < p2.y, 'Y must be strictly increasing');
  }
  // Zero viewport dimensions must not produce NaN/Infinity
  box.innerWidth = 0;
  box.innerHeight = 0;
  const z = vm.runInContext('screenLandmark({x:0.3,y:0.7})', box);
  assert.ok(Number.isFinite(z.x) && Number.isFinite(z.y));
});

test('property: gesture debounce stays in [0, 6] and crossed/released are mutually exclusive', () => {
  const box = createSandbox();
  const rng = makeRng(0x202);
  for (let i = 0; i < 400; i++) {
    const empty = rng() < 0.15;
    if (empty) {
      vm.runInContext('processHands({landmarks:[]})', box);
      const [lc, rc, lr, rr] = vm.runInContext('[leftCrossFrames,rightCrossFrames,leftReleaseFrames,rightReleaseFrames]', box);
      assert.deepEqual([lc, rc, lr, rr], [0, 0, 0, 0]);
      continue;
    }
    const mkHand = () => Array.from({ length: 21 }, () => ({ x: rng(), y: rng(), z: 0 }));
    const lm = mkHand();
    box.__lm = lm;
    const [sign, cs] = vm.runInContext('[twoFingersUp(__lm), crossingSign(__lm)]', box);
    const crossed = sign && cs < 0;
    const released = sign && cs >= 0;
    assert.ok(!(crossed && released), 'crossed and released must be mutually exclusive');

    box.__payload = {
      landmarks: [lm, mkHand()],
      handedness: [[{ categoryName: 'Left' }], [{ categoryName: 'Right' }]]
    };
    vm.runInContext('processHands(__payload)', box);
    const frames = vm.runInContext('[leftCrossFrames,rightCrossFrames,leftReleaseFrames,rightReleaseFrames]', box);
    for (const f of frames) {
      assert.ok(Number.isInteger(f) && f >= 0 && f <= 6, `debounce out of bounds: ${f}`);
    }
  }
});

test('property: aimDirection is unit-length and aimTarget always aims upward when dir is null', () => {
  const box = createSandbox();
  const rng = makeRng(0x303);
  for (let i = 0; i < 400; i++) {
    const W = 200 + rng() * 2000;
    const H = 200 + rng() * 1400;
    const o = { x: rng() * 1.4 - 0.2, y: rng() * 1.4 - 0.2 };
    const t = rng() < 0.1 ? { ...o } : { x: rng() * 1.4 - 0.2, y: rng() * 1.4 - 0.2 };
    const d = aimDirection(o, t, W, H);
    assert.ok(Number.isFinite(d.x) && Number.isFinite(d.y));
    assert.ok(Math.abs(Math.hypot(d.x, d.y) - 1) < 1e-9, 'aimDirection must be unit length');

    box.innerWidth = W;
    box.innerHeight = H;
    box.__o = o;
    // Null dir fallback must ALWAYS aim upward (target.y < origin.y), even for origin.y <= 0.05
    vm.runInContext('rightFingerDir = null', box);
    const upTarget = vm.runInContext('aimTarget(__o)', box);
    assert.ok(Number.isFinite(upTarget.x) && Number.isFinite(upTarget.y));
    assert.ok(upTarget.y < o.y, `null-dir aimTarget reversed downward for origin.y=${o.y}: target.y=${upTarget.y}`);

    // Non-null dir must place target at least 30px away in pixel space
    const angle = rng() * Math.PI * 2;
    box.__dir = { x: Math.cos(angle), y: Math.sin(angle) };
    vm.runInContext('rightFingerDir = __dir', box);
    const dirTarget = vm.runInContext('aimTarget(__o)', box);
    assert.ok(Number.isFinite(dirTarget.x) && Number.isFinite(dirTarget.y));
    const pxDist = Math.hypot((dirTarget.x - o.x) * W, (dirTarget.y - o.y) * H);
    assert.ok(pxDist >= 30 - 1e-6, `aimTarget too close: ${pxDist}px`);
  }
});

test('property: particle pool conserves capacity, never exceeds cap, and never emits NaN', () => {
  const box = createSandbox();
  const rng = makeRng(0x404);
  for (const isReduced of [false, true]) {
    const cap = isReduced ? 250 : 1400;
    vm.runInContext(`reduced = ${isReduced}; resetTechnique();`, box);
    for (let step = 0; step < 150; step++) {
      const burst = Math.floor(rng() * 120);
      for (let k = 0; k < burst; k++) {
        const life = rng() < 0.05 ? 0 : 0.05 + rng() * 0.4;
        vm.runInContext(`spawn(${rng()}, ${rng()}, ${(rng()-0.5)*2}, ${(rng()-0.5)*2}, ${life}, 120, 80, 255, ${1+rng()*4}, 'blue')`, box);
      }
      const [active, pooled] = vm.runInContext('[particles.length, particlePool.length]', box);
      assert.ok(active <= cap, `active ${active} exceeded cap ${cap}`);
      assert.ok(active + pooled <= 1400, `pool leaked: active=${active}, pooled=${pooled}`);

      vm.runInContext('updateParticles(0.03); drawParticles(fx, 1280, 720);', box);
      assert.equal(box.hasNaN(), false, 'drawParticles emitted NaN');

      const trailOk = vm.runInContext('particles.every(p => p.tLen >= 0 && p.tLen <= 8 && p.tHead >= 0 && p.tHead < 8)', box);
      assert.equal(trailOk, true, 'particle ring buffer bounds violated');
    }
    // Drain all particles
    vm.runInContext('for (let i = 0; i < 60; i++) updateParticles(0.1);', box);
    assert.equal(vm.runInContext('particles.length', box), 0, 'particles failed to drain');
  }
});

test('property: segmentDistance satisfies metric/projection invariants and is div-by-zero free', () => {
  const rng = makeRng(0x505);
  for (let i = 0; i < 500; i++) {
    const W = 100 + rng() * 2000;
    const H = 100 + rng() * 1500;
    const a = { x: rng(), y: rng() };
    const b = rng() < 0.1 ? { ...a } : { x: rng(), y: rng() };
    const p = { x: rng(), y: rng() };

    const dAB = segmentDistance(p, a, b, W, H);
    const dBA = segmentDistance(p, b, a, W, H);
    const dPA = Math.hypot((p.x - a.x) * W, (p.y - a.y) * H);
    const dPB = Math.hypot((p.x - b.x) * W, (p.y - b.y) * H);

    assert.ok(Number.isFinite(dAB) && dAB >= 0);
    assert.ok(Math.abs(dAB - dBA) < 1e-9, 'segmentDistance must be symmetric');
    assert.ok(dAB <= Math.min(dPA, dPB) + 1e-9, 'segmentDistance must not exceed endpoint distances');

    const u = rng();
    const onSeg = { x: a.x + (b.x - a.x) * u, y: a.y + (b.y - a.y) * u };
    assert.ok(segmentDistance(onSeg, a, b, W, H) < 1e-9, 'point on segment must have distance 0');
  }
});

test('property: combat stepArena preserves target bounds, shot capacity, and finiteness', () => {
  const rng = makeRng(0x606);
  const types = ['blue', 'red', 'purple'];
  const arena = createArena();
  const W = 1280, H = 720;

  for (let step = 0; step < 600; step++) {
    if (rng() < 0.35) {
      const type = types[Math.floor(rng() * types.length)];
      const prevLen = arena.shots.length;
      const prevLast = arena.lastCast[type];
      const shot = cast(arena, type, { x: rng(), y: rng() }, { x: rng(), y: rng() }, W, H);
      if (prevLen >= 8 || arena.time - prevLast < 0.45) {
        assert.equal(shot, null, 'cast must respect shot cap and cooldown');
      }
    }
    const dt = 0.005 + rng() * 0.08;
    stepArena(arena, dt, W, H);
    assert.ok(arena.shots.length <= 8, `shot cap exceeded: ${arena.shots.length}`);
    for (const t of arena.targets) {
      assert.ok(Number.isFinite(t.x) && Number.isFinite(t.y) && Number.isFinite(t.vx) && Number.isFinite(t.vy));
      if (!t.dead) {
        assert.ok(t.x >= 0.04 - 1e-12 && t.x <= 0.96 + 1e-12, `target x out of bounds: ${t.x}`);
        assert.ok(t.y >= 0.22 - 1e-12 && t.y <= 0.80 + 1e-12, `target y out of bounds: ${t.y}`);
      }
    }
  }
});

test('property: merge hysteresis deadband prevents oscillation between BOTH and MERGING', () => {
  const box = createSandbox();
  const rng = makeRng(0x707);
  for (let i = 0; i < 200; i++) {
    const d = 0.13 + rng() * (0.195 - 0.13); // strictly inside [0.13, 0.195]
    vm.runInContext(`
      resetTechnique();
      mode = 'camera';
      state = State.MERGING;
      mergeStart = 10;
      leftPalm = {x: 0.4, y: 0.5};
      rightPalm = {x: ${0.4 + d}, y: 0.5};
      leftTips = [];
      rightTips = [];
      leftSign = true;
      rightSign = true;
      updateState(0.016, 10.05);
    `, box);
    assert.equal(vm.runInContext('state', box), vm.runInContext('State.MERGING', box), `oscillated out of MERGING at d=${d}`);
  }
});
