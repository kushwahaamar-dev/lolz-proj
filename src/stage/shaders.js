// @ts-check
// The GLSL, in four programs: the hole stamp, the scene, the bloom steps and the final composite.

const HEAD = `#version 300 es
precision highp float;
precision highp sampler3D;
in vec2 vUv;
`;

// Reading the camera picture: view units to picture coordinates, cover-cropped, mirrored in `mirror`.
const PICTURE = `
uniform sampler2D uPic;
uniform sampler3D uNoise;
uniform vec2 uRes;      // pixels of the target being drawn
uniform vec2 uView;     // view size in units, the short side is 1
uniform vec2 uCrop;     // part of the picture that is visible, 0..1 each way
uniform float uMirror;
uniform float uT;       // seconds, wraps
const float TAU = 6.2831853;

vec2 viewOf(vec2 uv) { return vec2(uv.x, 1.0 - uv.y) * uView; }
vec2 picUv(vec2 p) {
  vec2 uv = p / uView;
  uv = (uv - 0.5) * uCrop + 0.5;
  if (uMirror > 0.5) uv.x = 1.0 - uv.x;
  return vec2(uv.x, 1.0 - uv.y);
}
vec3 pic(vec2 p) { return texture(uPic, picUv(p)).rgb; }
float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
float px() { return 1.0 / min(uRes.x, uRes.y); }
mat2 rot(float a) { float s = sin(a), c = cos(a); return mat2(c, -s, s, c); }
float nR(vec3 p) { return texture(uNoise, p).r; }
float nG(vec3 p) { return texture(uNoise, p).g; }
float h21(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
`;

/** Stamps a shape into the hole texture. The value written is the time the pixel comes back. */
export const STAMP = HEAD + `
uniform vec2 uView;
uniform sampler3D uNoise;
uniform vec4 uA;      // capsule start xy, end zw
uniform vec2 uCap;    // radius, largest radius that counts for the healing front
uniform vec2 uLand;   // time of landing (seconds, hole clock), healing seconds
out vec4 o;
float nz1(vec3 p) { return texture(uNoise, p).r; }
void main() {
  vec2 p = vec2(vUv.x, 1.0 - vUv.y) * uView;
  vec2 ab = uA.zw - uA.xy;
  float len = length(ab);
  bool trench = len * len > 1e-5;
  float tear = nz1(vec3(p * 5.0, 0.3)) - 0.5;
  float rad = uCap.x, d, s = 0.0;
  if (trench) {
    vec2 ax = ab / len, pa = p - uA.xy;
    s = dot(pa, ax);
    float l = abs(dot(pa, vec2(-ax.y, ax.x)));
    // widest where Purple left, narrower and wavering further on; the numbers use distance, not the length so far, so a
    // pixel written early is written again with the same value
    float wob = texture(uNoise, vec3(s * 2.3, uA.x * 3.1 + uA.y * 1.7, 0.45)).g - 0.5;
    rad = uCap.x * mix(1.0, 0.42, smoothstep(0.0, 1.8, s)) * (1.0 + 0.55 * wob);
    d = l + tear * 0.16 * min(uCap.x, 0.3);
    // the start is torn, not capped
    float ragged = (texture(uNoise, vec3(p * 8.0, 0.7)).g - 0.5) * 1.7 * uCap.x + (texture(uNoise, vec3(p * 29.0, 0.2)).r - 0.5) * 0.7 * uCap.x;
    if (s < -0.05 * uCap.x + ragged) discard;
    // the leading end, which the ball hides while it flies, is torn too
    if (s > len) d = length(pa - ab) + (texture(uNoise, vec3(p * 13.0, 0.7)).g - 0.35) * 0.32 * uCap.x;
  } else {
    d = length(p - uA.xy) + tear * 0.16 * min(uCap.x, 0.3);
  }
  if (d >= rad) discard;
  float depth = clamp(1.0 - d / min(rad, uCap.y), 0.0, 1.0);
  // the picture comes back from the lip in ragged patches, the end nearest the hand first
  float chunk = smoothstep(0.2, 0.8, 0.65 * nz1(vec3(p * 2.6, 0.15)) + 0.35 * texture(uNoise, vec3(p * 6.5, 0.5)).g);
  float along = trench ? clamp(s / 1.8, 0.0, 1.0) : 0.0;
  float v = 0.1 + 0.9 * (0.34 * depth + 0.5 * chunk + 0.16 * along);
  // red: the second the picture comes back, green: how far inside the edge this is, in view units
  o = vec4(uLand.x + v * uLand.y * 0.86, rad - d, 0.0, 1.0);
}`;

export const SCENE = HEAD + PICTURE + `
uniform sampler2D uHole;
uniform vec4 uBlue, uRed, uPurple;  // x, y, radius, power; power 0 means it is not there
uniform vec4 uSpiral;               // middle x, y, turn, hand size
uniform float uJoin;
uniform vec4 uShock;                // x, y, seconds since, strength
uniform vec4 uAim;                  // x, y, radius, level
uniform float uHoleT;               // hole clock now
uniform float uHoleOn;
uniform float uDim;
uniform vec3 uDrainAt;              // where it is taken to: x, y, radius
uniform float uDrain;               // how much of the room Purple has taken, 0..1
uniform float uFlash;
uniform vec2 uFlashAt;
uniform float uCalm;
uniform float uImpactAge;
uniform vec2 uImpact;
uniform int uSteps, uOct, uTaps;
out vec4 o;

float fbm(vec3 p) {
  float a = 0.55, s = 0.0;
  for (int i = 0; i < 4; i++) { if (i >= uOct) break; s += a * (nR(p) - 0.5); p = p * 2.07 + 11.3; a *= 0.5; }
  return s + 0.5;
}

vec3 spectrum(float s) {
  return vec3(exp(-pow((s - 0.85) / 0.30, 2.0)), exp(-pow((s - 0.5) / 0.30, 2.0)), exp(-pow((s - 0.15) / 0.30, 2.0)));
}

const vec3 VIOLET = vec3(0.50, 0.16, 1.0);

// Where the picture is read for a pixel near Purple, like light bent around something heavy.
vec2 purpleFetch(vec2 p, float disp, float pull) {
  vec2 d = p - uPurple.xy;
  float r = length(d) + 1e-5;
  float R = uPurple.z;
  float E = R * 1.7 * disp * sqrt(uPurple.w);
  float beta = r - E * E * r / (r * r + 0.02 * R * R);
  beta = mix(r, beta, 1.0 - smoothstep(5.0 * R, 14.0 * R, r));
  return uPurple.xy + d / r * beta * pull;
}

// An orb is read as a ball of glowing fog: march straight through it and add up light and shadow.
vec4 blueBall(vec2 l, float pw, vec2 toward, float stretch) {
  l -= toward * dot(l, toward) * stretch;
  float rho2 = dot(l, l);
  float zmax = sqrt(max(1.0 - rho2, 0.0));
  if (zmax <= 0.0) return vec4(0.0);
  float dz = 2.0 * zmax / float(uSteps);
  float jit = h21(gl_FragCoord.xy + fract(uT) * 31.0);
  vec3 acc = vec3(0.0); float tr = 1.0;
  float spin = uT * (0.55 - 0.3 * uCalm);
  for (int i = 0; i < 24; i++) {
    if (i >= uSteps) break;
    float z = zmax - (float(i) + jit) * dz;
    vec3 P = vec3(l, z);
    float rr = length(P);
    float ang = atan(P.y, P.x);
    float twist = 2.6 / (rr + 0.3);
    float u = (ang + twist + spin) / TAU * 5.0;
    float f = nG(vec3(u * 0.5, rr * 1.1 - uT * 0.5, z * 0.55));
    float g2 = nG(vec3(u * 1.0 + 0.37, rr * 2.4 - uT * 0.8, z * 0.8 + 2.0));
    float f2 = nR(vec3(u * 0.25 + 0.3, rr * 2.3 - uT * 0.3, z * 0.9 + 1.7));
    float fil = pow(clamp(1.0 - abs(f * 2.0 - 1.0) * 1.25, 0.0, 1.0), 4.0) + 0.6 * pow(clamp(1.0 - abs(g2 * 2.0 - 1.0) * 1.4, 0.0, 1.0), 5.0);
    float shell = smoothstep(1.0, 0.7, rr);
    float skin = 0.35 * exp(-pow((rr - 0.86) / 0.2, 2.0));
    float arms = pow(0.5 + 0.5 * cos(4.0 * (ang + 2.4 * log(rr + 0.04)) + uT * 1.9), 7.0) * smoothstep(1.0, 0.55, rr) * smoothstep(0.03, 0.2, rr);
    float dens = shell * (0.22 + 2.6 * fil * (0.35 + f2) + 2.2 * arms) + skin * 0.8;
    float hot = exp(-rr * rr * 14.0);
    vec3 c = mix(vec3(0.002, 0.03, 0.4), vec3(0.02, 0.25, 1.2), smoothstep(0.95, 0.3, rr)) * (0.4 + 0.8 * f2);
    c += fil * vec3(0.3, 1.1, 2.8) + arms * vec3(0.45, 1.3, 3.0);
    c += skin * vec3(0.1, 0.45, 1.4);
    c += hot * vec3(0.9, 1.8, 2.8) * 3.5;
    acc += tr * c * dens * dz * 1.5;
    tr *= exp(-dens * dz * 3.4);
  }
  return vec4(acc * pw, (1.0 - tr) * pw);
}

vec4 redBall(vec2 l, float pw, vec2 toward, float stretch) {
  l -= toward * dot(l, toward) * stretch;
  float rho2 = dot(l, l);
  float zmax = sqrt(max(1.0 - rho2, 0.0));
  if (zmax <= 0.0) return vec4(0.0);
  float dz = 2.0 * zmax / float(uSteps);
  float jit = h21(gl_FragCoord.xy + fract(uT) * 31.0);
  vec3 acc = vec3(0.0); float tr = 1.0;
  float speed = 1.15 - 0.5 * uCalm;
  for (int i = 0; i < 24; i++) {
    if (i >= uSteps) break;
    float z = zmax - (float(i) + jit) * dz;
    vec3 P = vec3(l, z);
    float rr = length(P);
    float n = nR(P * 2.2 + vec3(0.0, uT * 0.5, 0.0));
    float n2 = nG(P * 3.5 - vec3(0.0, uT * 0.9, 0.0));
    float shells = 0.0;
    for (int k = 0; k < 3; k++) {
      float ph = fract(uT * speed + float(k) / 3.0);
      float rk = 0.18 + 0.85 * ph;
      shells += exp(-pow((rr - rk) / (0.1 + 0.06 * ph), 2.0)) * (1.0 - ph) * (1.0 - ph);
    }
    float core = exp(-rr * rr * 30.0);
    float mantle = smoothstep(1.0, 0.15, rr);
    float tongues = pow(clamp(1.0 - abs(n2 * 2.0 - 1.0) * 1.3, 0.0, 1.0), 3.0);
    float dens = mantle * (0.18 + 1.0 * n + 1.2 * tongues) + shells * 1.2;
    vec3 c = mix(vec3(0.7, 0.03, 0.02), vec3(1.9, 0.34, 0.08), smoothstep(0.9, 0.2, rr)) * (0.55 + 0.9 * n);
    c += tongues * vec3(1.6, 0.5, 0.15);
    c += shells * vec3(1.6, 0.5, 0.25);
    c += core * vec3(3.2, 2.6, 2.2) * 4.6;
    acc += tr * c * dens * dz * 3.0;
    tr *= exp(-dens * dz * 2.4);
  }
  return vec4(acc * pw, (1.0 - tr) * pw);
}

void main() {
  vec2 p = viewOf(vUv);
  float pxl = px();
  float calm = uCalm;
  vec2 dQ = vec2(0.0);
  float jn = smoothstep(0.15, 1.0, uJoin);
  float lightB = 0.0, lightR = 0.0;
  vec3 add = vec3(0.0);

  // Blue pulls the picture in and turns it
  float dB = 0.0, xB = 9.0;
  vec2 toRed = vec2(1.0, 0.0), toBlue = vec2(-1.0, 0.0);
  if (uBlue.w > 0.0) {
    vec2 d = p - uBlue.xy; float R = uBlue.z; float r = length(d) + 1e-4; float x = r / R;
    xB = x; dB = r;
    float pw = uBlue.w;
    float m = (1.9 + 1.4 * jn) * R * pw * x / (1.0 + x * x) * exp(-x * 0.1);
    float ang = pw * 1.5 * exp(-pow(x / 1.9, 2.0));
    vec2 f = rot(ang) * (d + d / r * m);
    dQ += uBlue.xy + f - p;
    if (uRed.w > 0.0) toRed = normalize(uRed.xy - uBlue.xy + 1e-5);
  }
  // Red pushes it away, in rings
  float xR = 9.0;
  if (uRed.w > 0.0) {
    vec2 d = p - uRed.xy; float R = uRed.z; float r = length(d) + 1e-4; float x = r / R;
    xR = x;
    float pw = uRed.w;
    float m = -(1.1 + 0.9 * jn) * R * pw * x / (1.0 + x * x * 0.8) * exp(-x * 0.1);
    float rings = 0.0;
    for (int k = 0; k < 3; k++) {
      float ph = fract(uT * (0.95 - 0.5 * calm) + float(k) / 3.0);
      float rr = R * (1.0 + 7.0 * ph);
      float w = 0.3 * R * (1.0 + 1.5 * ph);
      rings += (1.0 - ph) * (1.0 - ph) * exp(-pow((r - rr) / w, 2.0));
    }
    m -= 1.1 * R * pw * rings;
    dQ += d / r * m;
    if (uBlue.w > 0.0) toBlue = normalize(uBlue.xy - uRed.xy + 1e-5);
  }
  // the meeting sends a ring through the room
  if (uShock.w > 0.0) {
    vec2 d = p - uShock.xy; float r = length(d) + 1e-4;
    float rr = 0.04 + uShock.z * 1.9;
    float w = 0.025 + 0.05 * uShock.z;
    float k = exp(-pow((r - rr) / w, 2.0)) * exp(-uShock.z * 3.2) * uShock.w;
    dQ -= d / r * k * 0.07;
    add += vec3(0.55, 0.35, 1.0) * k * 0.6;
  }

  vec3 base; vec2 fm;
  float heart = 0.0, taken = 0.0, rP = 9.0;
  vec2 dP = vec2(0.0);
  float Rp = uPurple.z;
  if (uPurple.w > 0.0) { dP = p - uPurple.xy; rP = length(dP); }
  bool inHeart = uPurple.w > 0.0 && rP < 0.78 * Rp;
  if (inHeart) {
    fm = p; base = vec3(0.0);
  } else if (uPurple.w > 0.0 && rP < 14.0 * Rp) {
    vec3 acc = vec3(0.0), ws = vec3(0.0);
    float sm = (0.16 + 0.3 * uDrain) * smoothstep(7.0 * Rp, 1.0 * Rp, rP);
    fm = p;
    for (int k = 0; k < 8; k++) {
      if (k >= uTaps) break;
      float s = (float(k) + 0.5 + (h21(gl_FragCoord.xy + float(k)) - 0.5) * 0.9) / float(uTaps);
      vec3 w = spectrum(s);
      vec2 f = purpleFetch(p, 1.0 + 0.09 * (s - 0.5), 1.0 - sm * s) + dQ;
      acc += pic(f) * w; ws += w;
      if (k == uTaps / 2) fm = f;
    }
    base = acc / ws;
  } else {
    fm = p + dQ;
    base = pic(fm);
  }

  // a little relief from the picture's own light and dark so the lights rake across it
  float e = 2.2 * pxl;
  vec3 N = vec3(0.0, 0.0, 1.0);
  if (!inHeart && (uBlue.w > 0.0 || uRed.w > 0.0)) {
    float lx = luma(pic(fm + vec2(e, 0.0))) - luma(pic(fm - vec2(e, 0.0)));
    float ly = luma(pic(fm + vec2(0.0, e))) - luma(pic(fm - vec2(0.0, e)));
    N = normalize(vec3(-lx * 5.0, -ly * 5.0, 1.0));
  }

  vec3 lit = base * uDim;
  // Purple takes the light and the colour of the room towards itself, and keeps a little of both near its rim
  if (uDrain > 0.001) {
    float near = exp(-max(length(p - uDrainAt.xy) / uDrainAt.z - 1.0, 0.0) * 0.9);
    lit = mix(vec3(luma(lit)), lit, mix(1.0, mix(0.4, 1.0, near), uDrain));
    lit *= mix(1.0, mix(0.42, 0.85, near * near), uDrain);
  }
  // Blue is a sink: a dark ring just outside it. Red sends thin white rings outward.
  if (uBlue.w > 0.0) lit *= 1.0 - 0.42 * uBlue.w * exp(-pow((xB - 1.3) / 0.35, 2.0));
  if (uRed.w > 0.0) {
    float Rr = uRed.z, rr0 = length(p - uRed.xy);
    for (int k = 0; k < 3; k++) {
      float ph = fract(uT * (0.95 - 0.5 * calm) + float(k) / 3.0);
      float ringR = Rr * (1.0 + 6.5 * ph), w = (0.03 + 0.05 * ph) * Rr + 1.2 * pxl;
      add += vec3(1.5, 1.3, 1.25) * exp(-pow((rr0 - ringR) / w, 2.0)) * (1.0 - ph) * (1.0 - ph) * uRed.w * 0.9;
    }
  }
  if (uBlue.w > 0.0) {
    vec2 d = uBlue.xy - p; float R = uBlue.z; float dist = length(d);
    vec3 L = normalize(vec3(d, R * 1.3));
    float att = 1.0 / pow(1.0 + pow(dist / (3.0 * R), 2.0), 1.25);
    float dif = 0.3 + 0.95 * max(dot(N, L), 0.0);
    lit += base * vec3(0.07, 0.4, 1.35) * uBlue.w * att * dif * 0.8 * (1.0 - 0.4 * calm);
    add += vec3(0.02, 0.1, 0.4) * att * att * uBlue.w * 0.35;
  }
  if (uRed.w > 0.0) {
    vec2 d = uRed.xy - p; float R = uRed.z; float dist = length(d);
    vec3 L = normalize(vec3(d, R * 0.9));
    float att = 1.0 / pow(1.0 + pow(dist / (1.7 * R), 2.0), 1.7);
    float dif = 0.25 + 1.1 * max(dot(N, L), 0.0);
    lit += base * vec3(1.9, 0.32, 0.09) * uRed.w * att * dif * 1.35 * (1.0 - 0.4 * calm);
    add += vec3(0.5, 0.06, 0.02) * att * uRed.w * 0.3;
  }

  // Purple: takes the light away, lights the edge of the room violet
  float edgeMask = 1.0;
  if (uPurple.w > 0.0) {
    float x = rP / Rp;
    float h = 0.84;
    float aa = 1.3 * pxl / Rp;
    heart = 1.0 - smoothstep(h - aa, h + aa, x);
    taken = uPurple.w * smoothstep(3.6, 0.85, x);
    lit *= 1.0 - 0.9 * pow(taken, 1.2);
    lit += base * VIOLET * 0.3 * uPurple.w * exp(-max(x - 1.0, 0.0) * 2.4) * smoothstep(0.84, 1.1, x);
    float pw = uPurple.w;
    float ang = atan(dP.y, dP.x);
    // the rim: thin, white on the side the light turns to, violet on the other
    float side = 0.5 + 0.5 * cos(ang - uT * (0.9 - 0.6 * calm) - 0.8);
    float rimW = 0.022 + 0.006 * sin(uT * 3.0 + ang * 3.0);
    float rim = exp(-pow((x - 0.88) / rimW, 2.0));
    vec3 rimCol = mix(vec3(0.7, 0.4, 1.4), vec3(1.8, 1.55, 2.3), side * side);
    add += rim * rimCol * (2.6 + 5.0 * side) * pw;
    add += exp(-pow((x - 0.8) / 0.012, 2.0)) * vec3(0.6, 0.3, 1.2) * 1.2 * pw * (0.4 + 0.6 * side);
    add += exp(-pow((x - 0.93) / 0.07, 2.0)) * VIOLET * 0.45 * pw;
    // a few long arcs that walk around it, each born, wandering and fading in turn
    for (int k = 0; k < 6; k++) {
      if (inHeart) break;
      float fk = float(k);
      float life = uT * (0.7 - 0.4 * calm) + fk * 0.37;
      float cyc = floor(life), ph = fract(life);
      float seed = h21(vec2(fk, cyc));
      float a0 = seed * TAU + ph * (seed - 0.5) * 2.0;
      float da = abs(mod(ang - a0 + 3.14159, TAU) - 3.14159);
      float len = 0.35 + 0.5 * h21(vec2(cyc, fk + 4.0));
      float win = smoothstep(len, len * 0.25, da);
      float t = da / len;
      float jag = (nR(vec3(ang * 5.0 + fk, x * 4.0, cyc * 0.7 + uT * 1.5)) - 0.5) * 0.09;
      float rc = 0.98 + 0.5 * h21(vec2(fk, cyc + 9.0)) * (1.0 - t * t) + jag;
      float line = exp(-pow((x - rc) / (0.016 + 0.01 * (1.0 - t)), 2.0));
      float fade = smoothstep(0.0, 0.15, ph) * (1.0 - smoothstep(0.65, 1.0, ph));
      add += line * win * fade * mix(vec3(0.9, 0.55, 2.0), vec3(2.0, 1.8, 2.6), 1.0 - t) * 2.6 * pw;
    }
    // the wide halo
    add += VIOLET * 0.035 * pw * exp(-max(x - 0.9, 0.0) * 1.2) * smoothstep(0.7, 0.92, x);
    // things pulled in
    int np = 8 + 4 * uOct;
    if (x < 5.0 && !inHeart) {
      for (int i = 0; i < 24; i++) {
        if (i >= np) break;
        float id = float(i);
        float sp = 0.22 + 0.2 * h21(vec2(id, 3.1));
        float ph = fract(uT * sp * (1.0 - 0.5 * calm) + h21(vec2(id, 9.7)));
        float a0 = id * 2.39996 + ph * 2.4;
        float r0 = Rp * (0.95 + 3.9 * (1.0 - ph) * (1.0 - ph));
        float ph2 = max(ph - 0.012, 0.0);
        float a1 = id * 2.39996 + ph2 * 2.4;
        float r1 = Rp * (0.95 + 3.9 * (1.0 - ph2) * (1.0 - ph2));
        vec2 A = uPurple.xy + r0 * vec2(cos(a0), sin(a0)), B = uPurple.xy + r1 * vec2(cos(a1), sin(a1));
        vec2 pa = p - A, ba = B - A;
        float hh = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-8), 0.0, 1.0);
        float dd = length(pa - ba * hh);
        float life = smoothstep(0.0, 0.12, ph) * (1.0 - smoothstep(0.82, 1.0, ph));
        add += exp(-pow(dd / (0.0024 + 0.001 * hh), 2.0)) * mix(vec3(1.4, 1.0, 2.4), vec3(0.7, 0.35, 1.5), hh) * 2.2 * life * pw;
      }
    }
    // dark filaments just inside the edge give the heart some depth
    float inner = pow(clamp(1.0 - sqrt(max(1.0 - pow(x / h, 2.0), 0.0)), 0.0, 1.0), 4.0);
    float fn = nR(vec3(cos(ang) * 0.9, sin(ang) * 0.9, x * 1.5 - uT * 0.2));
    lit *= 1.0 - heart;
    lit += heart * vec3(0.05, 0.01, 0.1) * inner * (0.3 + fn) * 0.6;
    edgeMask = 1.0 - 0.96 * heart;
  }

  // the spiral of joining
  if (uJoin > 0.02 && uBlue.w > 0.0 && uRed.w > 0.0) {
    vec2 d = p - uSpiral.xy; float r = length(d) + 1e-4; float R0 = uSpiral.w;
    float a = atan(d.y, d.x);
    float k = uJoin;
    float s = a + (3.0 + 2.0 * k) * r / R0 - uSpiral.z;
    float cA = pow(max(cos(s), 0.0), 5.0), cB = pow(max(-cos(s), 0.0), 5.0);
    float streak = nG(vec3(s / TAU * 3.0, r / R0 * 0.55 - uT * (1.0 - 0.5 * calm), 0.2)) * 1.4 + nR(vec3(s / TAU * 6.0, r / R0, 1.3)) - 0.7;
    streak = clamp(streak + 0.35, 0.0, 1.4);
    float env = pow(k, 1.4) * smoothstep(3.6 * R0, 0.3 * R0, r) * smoothstep(0.1 * R0, 0.9 * R0, r);
    vec3 cb = vec3(0.12, 0.5, 1.9), cr = vec3(1.9, 0.32, 0.12);
    vec3 spi = cb * cA + cr * cB;
    spi = mix(spi, VIOLET * 2.5 * (cA + cB), smoothstep(0.65, 1.0, k) * 0.7);
    add += spi * env * streak * 1.7 * (1.0 - 0.4 * calm);
    lit *= 1.0 - 0.3 * env * (cA + cB);
  }

  vec3 col = lit;

  // the hole: black, with a torn edge that crawls and burns
  float voidness = 0.0;
  if (uHoleOn > 0.5) {
    vec2 hv = texture(uHole, vec2(p.x / uView.x, 1.0 - p.y / uView.y)).rg;
    float tHeal = hv.x, inside = hv.y;
    float crawl = uT * (1.0 - 0.7 * calm);
    float nz = nR(vec3(p * 3.0, crawl * 0.1)) - 0.5;
    nz += 0.6 * (nR(vec3(p * 9.0, crawl * 0.3 + 2.0)) - 0.5);
    nz += 0.12 * (nR(vec3(p * 27.0, crawl * 0.7 + 4.0)) - 0.5);
    float tear = clamp(0.014 * fwidth(tHeal) / pxl, 0.02, 0.22);
    float f = tHeal + nz * 2.0 * tear - uHoleT;
    float fw = max(fwidth(f), 1e-5);
    // On the outermost pixels the time of coming back jumps from none to seconds, and that steep slope would leave a thin ring
    // around a hole that has closed. No healing front is steeper than 0.15 s a pixel.
    float dist = f / (f < 0.0 ? min(fw, 0.15) : fw);
    voidness = smoothstep(-0.7, 0.7, dist) * step(0.0001, tHeal);
    float line = exp(-pow(dist / 2.2, 2.0));
    float span = clamp(0.03 * fwidth(tHeal) / pxl, 0.012, 0.22);
    line *= step(abs(f), span * 2.5);
    float scorch = exp(-max(f, 0.0) / span) * smoothstep(-1.0, 1.0, dist);
    float glowOut = exp(-max(-f, 0.0) / (span * 1.5)) * smoothstep(1.0, -1.0, dist);
    float ember = step(0.99, h21(floor(p * 200.0) + floor(uT * 9.0))) * scorch;
    // a second, thin lip just inside the edge, brighter where a crawling noise says so
    float lipN = nR(vec3(p * 7.0, crawl * 0.45));
    float lip2 = exp(-pow((inside / pxl - 4.0) / 1.2, 2.0)) * smoothstep(0.3, 0.8, lipN) * voidness;
    // the burnt edge of the cut itself, bright and torn, until the picture reaches it
    float burn = exp(-pow(inside / (2.2 * pxl), 2.0)) * voidness * (0.55 + 0.9 * lipN) * step(0.0001, tHeal);
    float on = step(0.0001, tHeal);
    // the picture that comes back arrives with a colour fringe
    vec2 gd = normalize(vec2(dFdx(f), -dFdy(f)) + 1e-9);
    float fr = exp(-pow(dist / 6.0, 2.0)) * step(dist, 0.0) * on;
    vec3 shifted = vec3(pic(fm + gd * 0.008).r, pic(fm).g, pic(fm - gd * 0.008).b) * uDim;
    col = mix(col, shifted, fr * 0.8);
    add *= mix(1.0 - voidness, 1.0, smoothstep(2.2, 1.3, rP / Rp));
    add += on * (burn * vec3(1.9, 1.45, 2.8) * 1.6 + lip2 * vec3(1.3, 1.0, 2.0) * 1.1 + line * vec3(1.9, 1.45, 2.8) * 0.8 + glowOut * VIOLET * 0.22 + scorch * vec3(0.5, 0.15, 0.9) * 0.12 + ember * vec3(1.6, 0.9, 2.4) * 0.6);
    // what is left is not flat black: the room's far side, blurred, dark, and drifting
    vec3 far = vec3(0.0);
    if (voidness > 0.001) {
      vec2 q = p * 0.9 + vec2(0.05, 0.03) + 0.04 * vec2(sin(uT * 0.23), cos(uT * 0.19));
      float bl = 0.06;
      vec3 f4 = (pic(q + vec2(bl, 0.0)) + pic(q - vec2(bl, 0.0)) + pic(q + vec2(0.0, bl)) + pic(q - vec2(0.0, bl)) + pic(q)) * 0.2;
      far = mix(vec3(luma(f4)), f4, 0.4) * vec3(0.75, 0.62, 1.1) * 0.16;
      far *= mix(0.2, 1.0, smoothstep(2.0, 18.0, dist));
    }
    col = mix(col, far, voidness);
    edgeMask = min(edgeMask, 1.0 - 0.96 * voidness);
  }

  // the orbs, on top of whatever is left of the room
  if (uBlue.w > 0.0 && xB < 1.0) {
    vec2 l = (p - uBlue.xy) / uBlue.z;
    vec4 v = blueBall(l, uBlue.w, toRed, 0.36 * jn);
    col = col * (1.0 - v.a) + v.rgb;
  }
  if (uRed.w > 0.0 && xR < 1.0) {
    vec2 l = (p - uRed.xy) / uRed.z;
    vec4 v = redBall(l, uRed.w, toBlue, 0.36 * jn);
    col = col * (1.0 - v.a) + v.rgb;
  }
  // heat around each
  if (uBlue.w > 0.0) add += vec3(0.04, 0.3, 1.1) * uBlue.w * exp(-max(xB - 0.9, 0.0) * 1.7) * smoothstep(0.7, 1.0, xB) * 0.9;
  if (uRed.w > 0.0) add += vec3(1.5, 0.22, 0.07) * uRed.w * exp(-max(xR - 0.9, 0.0) * 2.5) * smoothstep(0.7, 1.0, xR) * 1.0;

  // the meeting itself
  if (uImpactAge >= 0.0 && uImpactAge < 0.8) {
    float r = length(p - uImpact);
    float R0 = uSpiral.w > 0.0 ? uSpiral.w : 0.1;
    float c = exp(-pow(r / (0.55 * max(R0, 0.08)), 2.0));
    add += c * vec3(1.6, 1.2, 2.6) * 7.0 * exp(-uImpactAge * 7.0);
  }

  // where Purple would go
  if (uAim.w > 0.0) {
    vec2 d = p - uAim.xy; float r = length(d);
    float a = atan(d.y, d.x);
    float dash = smoothstep(0.35, 0.5, abs(fract(a / TAU * 30.0 + uT * 0.12) - 0.5) * 2.0);
    float ring = exp(-pow((r - uAim.z) / (1.2 * pxl + 0.0015), 2.0));
    add += ring * (0.3 + 0.7 * dash) * mix(vec3(0.6, 0.45, 1.0), vec3(1.6, 1.4, 1.9), step(0.7, uAim.w)) * uAim.w * 1.2;
  }

  col += add;
  col += uFlash * edgeMask * vec3(1.2, 0.95, 1.7) * (0.04 + 0.96 * exp(-length(p - uFlashAt) / 0.45));
  o = vec4(col, edgeMask);
}`.replace("picHoleUv(p)", "vec2(p.x / uView.x, 1.0 - p.y / uView.y)");

export const BLOOM_DOWN = HEAD + `
uniform sampler2D uSrc;
uniform vec2 uTexel;     // of the source
uniform float uFirst;
out vec4 o;
vec3 prefilter(vec3 c) {
  float br = max(c.r, max(c.g, c.b));
  float knee = 0.8, thr = 1.3;
  float soft = clamp(br - thr + knee, 0.0, 2.0 * knee);
  soft = soft * soft / (4.0 * knee + 1e-4);
  return c * (max(soft, br - thr) / max(br, 1e-4));
}
vec3 tap(vec2 uv) { vec3 c = texture(uSrc, uv).rgb; return uFirst > 0.5 ? prefilter(min(c, vec3(40.0))) : c; }
void main() {
  vec2 t = uTexel;
  vec3 a = tap(vUv + t * vec2(-2.0, -2.0)), b = tap(vUv + t * vec2(0.0, -2.0)), c = tap(vUv + t * vec2(2.0, -2.0));
  vec3 d = tap(vUv + t * vec2(-1.0, -1.0)), e = tap(vUv + t * vec2(1.0, -1.0));
  vec3 f = tap(vUv + t * vec2(-2.0, 0.0)), g = tap(vUv), h = tap(vUv + t * vec2(2.0, 0.0));
  vec3 i = tap(vUv + t * vec2(-1.0, 1.0)), j = tap(vUv + t * vec2(1.0, 1.0));
  vec3 k = tap(vUv + t * vec2(-2.0, 2.0)), l = tap(vUv + t * vec2(0.0, 2.0)), m = tap(vUv + t * vec2(2.0, 2.0));
  vec3 r = (d + e + i + j) * 0.125 + (a + b + f + g) * 0.03125 + (b + c + g + h) * 0.03125 + (f + g + k + l) * 0.03125 + (g + h + l + m) * 0.03125;
  o = vec4(r, 1.0);
}`;

export const BLOOM_UP = HEAD + `
uniform sampler2D uSrc;
uniform vec2 uTexel;     // of the source
uniform float uWeight;
out vec4 o;
void main() {
  vec2 t = uTexel;
  vec3 s = texture(uSrc, vUv + t * vec2(-1.0, -1.0)).rgb + texture(uSrc, vUv + t * vec2(1.0, -1.0)).rgb
         + texture(uSrc, vUv + t * vec2(-1.0, 1.0)).rgb + texture(uSrc, vUv + t * vec2(1.0, 1.0)).rgb;
  s += 2.0 * (texture(uSrc, vUv + t * vec2(0.0, -1.0)).rgb + texture(uSrc, vUv + t * vec2(0.0, 1.0)).rgb
            + texture(uSrc, vUv + t * vec2(-1.0, 0.0)).rgb + texture(uSrc, vUv + t * vec2(1.0, 0.0)).rgb);
  s += 4.0 * texture(uSrc, vUv).rgb;
  o = vec4(s / 16.0 * uWeight, 1.0);
}`;

export const COMPOSITE = HEAD + PICTURE + `
uniform sampler2D uScene;
uniform sampler2D uBloom;
uniform float uBloomAmount;
uniform float uKey;          // 0 or 1
uniform vec2 uImpact;
uniform float uImpactAge;
uniform float uBoil;         // 0, 1, 2: which of the three drawings
uniform float uDark;         // the screen goes a little darker just before the meeting
uniform vec2 uHand;          // size of a hand in view units, sets how thick the lines are
out vec4 o;

// colour: a filmic curve that keeps hue, so hot blue stays blue and hot violet stays violet
vec3 agx(vec3 v) {
  const mat3 inset = mat3(0.842479062253094, 0.0423282422610123, 0.0423756549057051, 0.0784335999999992, 0.878468636469772, 0.0784336, 0.0792237451477643, 0.0791661274605434, 0.879142973793104);
  const mat3 outset = mat3(1.19687900512017, -0.0528968517574562, -0.0529716355144438, -0.0980208811401368, 1.15190312990417, -0.0980434501171241, -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
  v = inset * v;
  v = clamp(log2(max(v, 1e-10)), -12.47393, 4.026069);
  v = (v + 12.47393) / (4.026069 + 12.47393);
  vec3 x2 = v * v, x4 = x2 * x2;
  v = 15.5 * x4 * x2 - 40.14 * x4 * v + 31.96 * x4 - 6.868 * x2 * v + 0.4298 * x2 + 0.1191 * v - 0.00232;
  v = outset * v;
  return pow(max(v, 0.0), vec3(2.2));
}
vec3 tone(vec3 c) {
  float peak = max(c.r, max(c.g, c.b));
  vec3 mapped = agx(c * 0.8);
  // above the knee, push the colour back out along its own hue so a white-hot core keeps a tint
  vec3 tint = c / max(peak, 1e-4);
  float lum = luma(mapped);
  vec3 tinted = mix(vec3(lum), tint * lum / max(luma(tint), 1e-4), 0.55);
  float hot = smoothstep(1.2, 6.0, peak);
  return mix(mapped, tinted, hot * 0.6);
}
vec3 srgb(vec3 c) { c = clamp(c, 0.0, 1.0); return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)); }

// Key drawing: the live picture as a pencil drawing on dark paper, redrawn three ways in turn.
float grain(vec2 p, float seed) {
  vec2 q = rot(0.62) * p * 1000.0;
  float a = h21(floor(q * vec2(1.0, 0.3)) + seed * 17.0);
  float b = h21(floor(p * 640.0) + seed * 5.0);
  return mix(a, b, 0.5);
}
float tone2(vec2 p) { return sqrt(max(luma(pic(p)), 0.0)); }
// thickness of a line in pixels, a little more on big canvases
float inkPx() { return clamp(min(uRes.x, uRes.y) / 900.0, 1.0, 2.6); }
vec3 keyDrawing(vec2 p) {
  float v = uBoil;
  vec2 w = (vec2(nR(vec3(p * 6.0, v * 0.31)), nR(vec3(p * 6.0 + 5.0, v * 0.31 + 0.5))) - 0.5) * 0.007;
  vec2 q = p + w;
  float e1 = 1.3 * px() * inkPx(), e2 = 5.5 * px() * inkPx();
  float c = tone2(q);
  float n0 = tone2(q + vec2(0, -e1)), s0 = tone2(q + vec2(0, e1)), e0 = tone2(q + vec2(e1, 0)), w0 = tone2(q + vec2(-e1, 0));
  float ne = tone2(q + vec2(e1, -e1)), nw = tone2(q + vec2(-e1, -e1)), se = tone2(q + vec2(e1, e1)), sw = tone2(q + vec2(-e1, e1));
  float gx = (ne + 2.0 * e0 + se) - (nw + 2.0 * w0 + sw);
  float gy = (sw + 2.0 * s0 + se) - (nw + 2.0 * n0 + ne);
  float fine = length(vec2(gx, gy)) * 0.25;
  float tb = (c + tone2(q + vec2(e2, 0)) + tone2(q - vec2(e2, 0)) + tone2(q + vec2(0, e2)) + tone2(q - vec2(0, e2))) * 0.2;
  float gr = grain(p, v);

  // graphite: where the picture has an edge
  float graphite = smoothstep(0.055, 0.17, fine);
  float g1 = graphite * smoothstep(0.1, 0.55, gr * 0.7 + graphite * 0.6);
  // blue and red pencil trace the edges of shadow and of light
  float wpx = 1.1 * inkPx();
  float fb = abs(tb - 0.3) / max(fwidth(tb), 1e-4);
  float fr = abs(tb - 0.66) / max(fwidth(tb), 1e-4);
  float lb = (1.0 - smoothstep(wpx * 0.6, wpx * 1.6, fb)) * smoothstep(0.1, 0.55, gr);
  float lr = (1.0 - smoothstep(wpx * 0.6, wpx * 1.6, fr)) * smoothstep(0.1, 0.55, gr);

  vec3 col = vec3(0.010, 0.013, 0.026) + tb * tb * vec3(0.05, 0.06, 0.1);
  col += vec3(0.08, 0.3, 1.5) * lb * 0.9;
  col += vec3(1.5, 0.2, 0.1) * lr * 0.9;
  col += vec3(0.95, 0.96, 1.0) * g1 * 1.1;

  // speed lines toward the meeting, new ones with every drawing
  vec2 d = p - uImpact; float r = length(d);
  float a = atan(d.y, d.x);
  float sl = nG(vec3(a / TAU * 32.0, v * 0.37, 0.4));
  float lines = pow(clamp(sl * 2.6 - 1.75, 0.0, 1.0), 2.0) * smoothstep(0.25, 0.7, r) * (1.0 - smoothstep(1.0, 2.6, r));
  col += vec3(0.8, 0.82, 1.0) * lines * 0.5;
  // the burst where they met
  float R0 = max(uHand.x, 0.08);
  float burst = exp(-pow(r / (0.5 * R0), 2.0));
  float spokes = 0.6 + 0.4 * sin(a * 12.0 + v * 2.1);
  col += vec3(1.0, 0.95, 1.1) * burst * spokes * 2.4;
  return col;
}

void main() {
  vec4 sc = texture(uScene, vUv);
  vec3 col = sc.rgb;
  vec3 bloom = texture(uBloom, vUv).rgb * sc.a;
  col += bloom * uBloomAmount;
  vec2 p = viewOf(vUv);
  if (uKey > 0.5) {
    vec3 k = keyDrawing(p);
    col = k;
  }
  col *= 1.0 - uDark;
  vec2 c = vUv - 0.5;
  col *= 1.0 - 0.34 * smoothstep(0.25, 0.85, dot(c, c) * 2.0);
  vec3 outc = srgb(tone(col));
  // dither: triangular noise a little under one step of 8 bits
  float n1 = h21(gl_FragCoord.xy + fract(uT * 7.13) * 91.0), n2 = h21(gl_FragCoord.yx * 1.37 + fract(uT * 3.71) * 57.0);
  outc += (n1 + n2 - 1.0) / 255.0;
  o = vec4(outc, 1.0);
}`;
