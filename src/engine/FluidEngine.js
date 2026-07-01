import { VERT, FLUX_FRAG, MASS_FRAG, RENDER_FRAG, REDUCE_FIRST_FRAG, REDUCE_NEXT_FRAG } from './shaders.js';

function compile(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    throw new Error('Shader compile error: ' + gl.getShaderInfoLog(s));
  }
  return s;
}

function program(gl, vertSrc, fragSrc) {
  const p = gl.createProgram();
  gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, vertSrc));
  gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fragSrc));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    throw new Error('Program link error: ' + gl.getProgramInfoLog(p));
  }
  return p;
}

export class FluidEngine {
  /**
   * @param {HTMLCanvasElement} canvas
   * @param {{simW:number, simH:number, maze:{canvas:HTMLCanvasElement, flags:Uint8Array, outlet:number[]}, onStats?:Function}} opts
   */
  constructor(canvas, { simW, simH, maze, onStats }) {
    this.canvas = canvas;
    this.simW = simW;
    this.simH = simH;
    this.onStats = onStats || null;

    this.params = {
      paused: false,
      substeps: 48,
      pour: 0.35,
      sourceCap: 1.2, // inlet pressure head: (cap-1)*STIFF must exceed GRAV*(lift height)
    };

    const gl = canvas.getContext('webgl2', {
      antialias: false,
      depth: false,
      stencil: false,
      alpha: false,
      powerPreference: 'high-performance',
    });
    if (!gl) throw new Error('WebGL2 is not available in this browser.');
    if (!gl.getExtension('EXT_color_buffer_float')) {
      throw new Error('EXT_color_buffer_float is not supported — cannot run the GPU fluid sim.');
    }
    this.gl = gl;

    this.progFlux = program(gl, VERT, FLUX_FRAG);
    this.progMass = program(gl, VERT, MASS_FRAG);
    this.progRender = program(gl, VERT, RENDER_FRAG);
    this.progReduceFirst = program(gl, VERT, REDUCE_FIRST_FRAG);
    this.progReduceNext = program(gl, VERT, REDUCE_NEXT_FRAG);

    this.uni = {
      flux: this._uniforms(this.progFlux, ['uMass', 'uFlux', 'uSize']),
      mass: this._uniforms(this.progMass, ['uMass', 'uFlux', 'uFlags', 'uSize', 'uPour', 'uSourceCap', 'uBrush']),
      render: this._uniforms(this.progRender, ['uMass', 'uFlux', 'uWallTex', 'uSimSize', 'uTime']),
      rFirst: this._uniforms(this.progReduceFirst, ['uMass', 'uSize', 'uOutlet']),
      rNext: this._uniforms(this.progReduceNext, ['uPrev', 'uSize']),
    };

    // Initial mass field: 0 everywhere, -1 in walls (the mass texture doubles
    // as the wall map so the hot sim passes never need a second lookup).
    this.initialMass = new Float32Array(simW * simH);
    for (let i = 0; i < simW * simH; i++) {
      if (maze.flags[i] & 1) this.initialMass[i] = -1;
    }

    this.mass = [
      this._makeTex(simW, simH, gl.R32F, gl.RED, gl.FLOAT, this.initialMass),
      this._makeTex(simW, simH, gl.R32F, gl.RED, gl.FLOAT, this.initialMass),
    ];
    this.flux = [
      this._makeTex(simW, simH, gl.RG32F, gl.RG, gl.FLOAT, null),
      this._makeTex(simW, simH, gl.RG32F, gl.RG, gl.FLOAT, null),
    ];
    this.massFbo = this.mass.map((t) => this._makeFbo(t));
    this.fluxFbo = this.flux.map((t) => this._makeFbo(t));
    this.srcM = 0;
    this.srcF = 0;

    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    this.flagsTex = this._makeTex(simW, simH, gl.R8, gl.RED, gl.UNSIGNED_BYTE, maze.flags);

    this.wallTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.wallTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, maze.canvas);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    this.outlet = maze.outlet;

    // Reduction chain: /4 per level down to something tiny we can readPixels
    this.reduce = [];
    let w = Math.ceil(simW / 4), h = Math.ceil(simH / 4);
    while (true) {
      const tex = this._makeTex(w, h, gl.RGBA32F, gl.RGBA, gl.FLOAT, null);
      this.reduce.push({ tex, fbo: this._makeFbo(tex), w, h });
      if (w * h <= 64) break;
      w = Math.ceil(w / 4);
      h = Math.ceil(h / 4);
    }
    const last = this.reduce[this.reduce.length - 1];
    this.readBuf = new Float32Array(last.w * last.h * 4);

    this.brush = { x: 0, y: 0, r: 0, rate: 0 };
    this.frame = 0;
    this.simTime = 0;
    this.breached = false;
    this.particles = 0;
    this.fps = 0;
    this._lastT = performance.now();
    this._raf = 0;
    this._disposed = false;

    this._loop = this._loop.bind(this);
    this._raf = requestAnimationFrame(this._loop);
  }

  _uniforms(prog, names) {
    const gl = this.gl;
    const out = {};
    for (const n of names) out[n] = gl.getUniformLocation(prog, n);
    return out;
  }

  _makeTex(w, h, internal, format, type, data) {
    const gl = this.gl;
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, format, type, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  }

  _makeFbo(tex) {
    const gl = this.gl;
    const f = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, f);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    return f;
  }

  clearWater() {
    const gl = this.gl;
    for (const t of this.mass) {
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, this.simW, this.simH, gl.RED, gl.FLOAT, this.initialMass);
    }
    for (const f of this.fluxFbo) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, f);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.breached = false;
    this.simTime = 0;
    this.particles = 0;
  }

  setBrush(x, y, r, rate) {
    this.brush = { x, y, r, rate };
  }

  _step() {
    const gl = this.gl;
    gl.viewport(0, 0, this.simW, this.simH);

    for (let i = 0; i < this.params.substeps; i++) {
      // Pass F: update edge fluxes
      const dstF = 1 - this.srcF;
      gl.useProgram(this.progFlux);
      gl.uniform2i(this.uni.flux.uSize, this.simW, this.simH);
      gl.uniform1i(this.uni.flux.uMass, 0);
      gl.uniform1i(this.uni.flux.uFlux, 1);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.fluxFbo[dstF]);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.mass[this.srcM]);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.flux[this.srcF]);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      this.srcF = dstF;

      // Pass M: move mass along the new fluxes
      const dstM = 1 - this.srcM;
      gl.useProgram(this.progMass);
      const u = this.uni.mass;
      gl.uniform2i(u.uSize, this.simW, this.simH);
      gl.uniform1f(u.uPour, this.params.pour);
      gl.uniform1f(u.uSourceCap, this.params.sourceCap);
      gl.uniform4f(u.uBrush, this.brush.x, this.brush.y, this.brush.r, this.brush.rate);
      gl.uniform1i(u.uMass, 0);
      gl.uniform1i(u.uFlux, 1);
      gl.uniform1i(u.uFlags, 2);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.massFbo[dstM]);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.mass[this.srcM]);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.flux[this.srcF]);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.flagsTex);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      this.srcM = dstM;
    }
  }

  _render(timeSec) {
    const gl = this.gl;
    const canvas = this.canvas;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(2, Math.round(canvas.clientWidth * dpr));
    const h = Math.max(2, Math.round(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, w, h);
    gl.useProgram(this.progRender);
    const u = this.uni.render;
    gl.uniform2f(u.uSimSize, this.simW, this.simH);
    gl.uniform1f(u.uTime, timeSec);
    gl.uniform1i(u.uMass, 0);
    gl.uniform1i(u.uFlux, 1);
    gl.uniform1i(u.uWallTex, 2);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.mass[this.srcM]);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.flux[this.srcF]);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.wallTex);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  _readStats() {
    const gl = this.gl;
    let lvl = this.reduce[0];
    gl.bindFramebuffer(gl.FRAMEBUFFER, lvl.fbo);
    gl.viewport(0, 0, lvl.w, lvl.h);
    gl.useProgram(this.progReduceFirst);
    gl.uniform2i(this.uni.rFirst.uSize, this.simW, this.simH);
    gl.uniform4f(this.uni.rFirst.uOutlet, this.outlet[0], this.outlet[1], this.outlet[2], this.outlet[3]);
    gl.uniform1i(this.uni.rFirst.uMass, 0);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.mass[this.srcM]);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.useProgram(this.progReduceNext);
    gl.uniform1i(this.uni.rNext.uPrev, 0);
    for (let i = 1; i < this.reduce.length; i++) {
      const prev = this.reduce[i - 1];
      lvl = this.reduce[i];
      gl.bindFramebuffer(gl.FRAMEBUFFER, lvl.fbo);
      gl.viewport(0, 0, lvl.w, lvl.h);
      gl.uniform2i(this.uni.rNext.uSize, prev.w, prev.h);
      gl.bindTexture(gl.TEXTURE_2D, prev.tex);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    try {
      gl.readPixels(0, 0, lvl.w, lvl.h, gl.RGBA, gl.FLOAT, this.readBuf);
      let sum = 0, wet = 0;
      for (let i = 0; i < lvl.w * lvl.h; i++) {
        sum += this.readBuf[i * 4];
        wet += this.readBuf[i * 4 + 2];
      }
      this.particles = Math.round(sum);
      if (!this.breached && wet >= 4) this.breached = true;
    } catch {
      /* float readback unsupported: stats stay at 0, sim still runs */
    }
  }

  _loop(now) {
    if (this._disposed) return;
    const dt = Math.min(0.1, (now - this._lastT) / 1000);
    this._lastT = now;
    const inst = dt > 0 ? 1 / dt : 0;
    this.fps = this.fps ? this.fps * 0.92 + inst * 0.08 : inst;

    if (!this.params.paused) {
      this._step();
      if (!this.breached) this.simTime += dt;
    }
    this._render(now / 1000);

    this.frame++;
    if (this.frame % 12 === 0) {
      if (!this.params.paused) this._readStats();
      if (this.onStats) {
        this.onStats({
          fps: this.fps,
          particles: this.particles,
          breached: this.breached,
          simTime: this.simTime,
        });
      }
    }
    this._raf = requestAnimationFrame(this._loop);
  }

  dispose() {
    this._disposed = true;
    cancelAnimationFrame(this._raf);
    const lose = this.gl.getExtension('WEBGL_lose_context');
    if (lose) lose.loseContext();
  }
}
