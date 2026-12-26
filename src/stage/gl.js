// @ts-check
// Small helpers for raw WebGL 2: programs, textures, render targets.

export class StageError extends Error {
  /** @param {"no-webgl2" | "no-float-targets" | "shader"} code @param {string} message */
  constructor(code, message) { super(message); this.code = code; }
}

export const VERTEX = `#version 300 es
layout(location = 0) in vec2 aCorner;
out vec2 vUv;
void main() {
  vUv = aCorner;
  gl_Position = vec4(aCorner * 2.0 - 1.0, 0.0, 1.0);
}`;

/** @param {WebGL2RenderingContext} gl @param {string} fragment @param {string} name */
export function program(gl, fragment, name) {
  const make = (/** @type {number} */ type, /** @type {string} */ src) => {
    const s = /** @type {WebGLShader} */ (gl.createShader(type));
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new StageError("shader", `${name}: ${gl.getShaderInfoLog(s)}`);
    return s;
  };
  const p = /** @type {WebGLProgram} */ (gl.createProgram());
  const vs = make(gl.VERTEX_SHADER, VERTEX), fs = make(gl.FRAGMENT_SHADER, fragment);
  gl.attachShader(p, vs); gl.attachShader(p, fs); gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new StageError("shader", `${name}: ${gl.getProgramInfoLog(p)}`);
  gl.deleteShader(vs); gl.deleteShader(fs);
  /** @type {Map<string, WebGLUniformLocation | null>} */
  const cache = new Map();
  const at = (/** @type {string} */ n) => { if (!cache.has(n)) cache.set(n, gl.getUniformLocation(p, n)); return cache.get(n) ?? null; };
  return {
    use() { gl.useProgram(p); },
    /** @param {string} n @param {number} v */ f(n, v) { gl.uniform1f(at(n), v); },
    /** @param {string} n @param {number} v */ i(n, v) { gl.uniform1i(at(n), v); },
    /** @param {string} n @param {number} a @param {number} b */ v2(n, a, b) { gl.uniform2f(at(n), a, b); },
    /** @param {string} n @param {number} a @param {number} b @param {number} c */ v3(n, a, b, c) { gl.uniform3f(at(n), a, b, c); },
    /** @param {string} n @param {number} a @param {number} b @param {number} c @param {number} d */ v4(n, a, b, c, d) { gl.uniform4f(at(n), a, b, c, d); },
    /** @param {string} n @param {number[]} v */ v4a(n, v) { gl.uniform4fv(at(n), v); },
    /** @param {string} n @param {number} unit */ tex(n, unit) { gl.uniform1i(at(n), unit); },
    dispose() { gl.deleteProgram(p); },
  };
}

/**
 * A 2D texture with a framebuffer.
 * @param {WebGL2RenderingContext} gl @param {number} w @param {number} h
 * @param {number} internal @param {number} format @param {number} type
 */
export function target(gl, w, h, internal, format, type) {
  const tex = /** @type {WebGLTexture} */ (gl.createTexture());
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, format, type, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  const fbo = /** @type {WebGLFramebuffer} */ (gl.createFramebuffer());
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
  return { tex, fbo, w, h, ok, dispose() { gl.deleteTexture(tex); gl.deleteFramebuffer(fbo); } };
}
