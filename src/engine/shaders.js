// GLSL ES 3.00 shaders for the GPU fluid simulation.
//
// Model: "virtual pipes" with momentum. Every cell edge carries a persistent
// signed flux (mass per substep). Each substep:
//   pass F — fluxes accelerate under pressure differences + gravity, with
//            friction, and are limited so no cell can send out more mass than
//            it holds (both endpoint cells compute the same limiter, so every
//            edge agrees on the amount -> exact conservation, cannot blow up).
//   pass M — mass moves along the signed edge fluxes.
//
// Pressure is near-zero while a cell is partially full and rises steeply once
// compressed past capacity, so pooled regions transmit pressure and the fluid
// pushes through the path of least resistance, while falling droplets just
// fall. Momentum is what makes transport fast: flux builds up over substeps
// instead of diffusing.
//
// Mass texture doubles as the wall map: mass < 0 marks a wall cell.

export const VERT = `#version 300 es
out vec2 vUv;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  vUv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
`;

const SIM_COMMON = `
const float DT       = 0.006; // pressure -> flux acceleration (CFL: DT*STIFF <= ~0.6)
const float STIFF    = 100.0; // pressure per unit of compression (near-incompressible)
const float PSLOPE   = 0.04;  // tiny pressure while filling (surface leveling)
const float FRICTION = 0.985; // momentum kept per substep
const float GRAV     = 0.09;  // gravity acceleration on edge mass
const float FMAX     = 2.0;   // max mass through one edge per substep

float massAt(highp sampler2D tex, ivec2 p, ivec2 size) {
  if (p.x < 0 || p.y < 0 || p.x >= size.x || p.y >= size.y) return -1.0; // out of bounds = wall
  return texelFetch(tex, p, 0).r;
}

float pressure(float m) {
  return PSLOPE * min(m, 1.0) + STIFF * max(m - 1.0, 0.0);
}
`;

export const FLUX_FRAG = `#version 300 es
precision highp float;
precision highp int;

uniform highp sampler2D uMass; // R32F mass (<0 = wall)
uniform highp sampler2D uFlux; // RG32F: r = flux to +x neighbor, g = flux to +y neighbor
uniform ivec2 uSize;

out vec4 outColor;

${SIM_COMMON}

vec2 fluxAt(ivec2 p) {
  if (p.x < 0 || p.y < 0 || p.x >= uSize.x || p.y >= uSize.y) return vec2(0.0);
  return texelFetch(uFlux, p, 0).rg;
}

// Raw (pre-limiter) new flux on the edge from cell a to its +x neighbor.
float rawR(ivec2 a, float mA, float mB, float oldF) {
  if (mA < 0.0 || mB < 0.0) return 0.0;
  float f = oldF * FRICTION + DT * (pressure(mA) - pressure(mB));
  return clamp(f, -FMAX, FMAX);
}

// Raw new flux on the edge from cell a to its +y (upper) neighbor.
float rawU(ivec2 a, float mA, float mB, float oldF) {
  if (mA < 0.0 || mB < 0.0) return 0.0;
  float f = oldF * FRICTION
          + DT * (pressure(mA) - pressure(mB))
          - GRAV * (mA + mB) * 0.5; // gravity drags edge mass downward
  return clamp(f, -FMAX, FMAX);
}

// Limiter: fraction of a cell's tentative outflow it can actually afford.
float scaleOf(float m, float outSum) {
  if (m <= 0.0) return 0.0;
  return outSum > m ? m / outSum : 1.0;
}

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  ivec2 R = p + ivec2(1, 0), U = p + ivec2(0, 1);
  ivec2 L = p - ivec2(1, 0), D = p - ivec2(0, 1);

  float mC = massAt(uMass, p, uSize);
  if (mC < 0.0) { outColor = vec4(0.0); return; }
  float mR = massAt(uMass, R, uSize);
  float mU = massAt(uMass, U, uSize);
  float mL = massAt(uMass, L, uSize);
  float mD = massAt(uMass, D, uSize);
  float mRR = massAt(uMass, p + ivec2(2, 0), uSize);
  float mUU = massAt(uMass, p + ivec2(0, 2), uSize);
  float mRU = massAt(uMass, p + ivec2(1, 1), uSize);
  float mRD = massAt(uMass, p + ivec2(1, -1), uSize);
  float mLU = massAt(uMass, p + ivec2(-1, 1), uSize);

  vec2 fP = fluxAt(p), fL = fluxAt(L), fD = fluxAt(D);
  vec2 fR = fluxAt(R), fU = fluxAt(U);
  vec2 fRD = fluxAt(p + ivec2(1, -1)), fLU = fluxAt(p + ivec2(-1, 1));

  // This cell's four raw edge fluxes (signed, + = leaving toward +x/+y)
  float eR = rawR(p, mC, mR, fP.r);
  float eU = rawU(p, mC, mU, fP.g);
  float eL = rawR(L, mL, mC, fL.r); // + = entering from the left
  float eD = rawU(D, mD, mC, fD.g); // + = entering from below

  float outC = max(eR, 0.0) + max(-eL, 0.0) + max(eU, 0.0) + max(-eD, 0.0);
  float sC = scaleOf(mC, outC);

  // Right neighbor's limiter (its edges: to RR, to RU, from us, from RD)
  float r_eR = rawR(R, mR, mRR, fR.r);
  float r_eU = rawU(R, mR, mRU, fR.g);
  float r_eD = rawU(p + ivec2(1, -1), mRD, mR, fRD.g);
  float outR = max(r_eR, 0.0) + max(-eR, 0.0) + max(r_eU, 0.0) + max(-r_eD, 0.0);
  float sR = scaleOf(mR, outR);

  // Upper neighbor's limiter (its edges: to RU, to UU, from LU, from us)
  float u_eR = rawR(U, mU, mRU, fU.r);
  float u_eU = rawU(U, mU, mUU, fU.g);
  float u_eL = rawR(p + ivec2(-1, 1), mLU, mU, fLU.r);
  float outU = max(u_eR, 0.0) + max(-u_eL, 0.0) + max(u_eU, 0.0) + max(-eU, 0.0);
  float sU = scaleOf(mU, outU);

  // Final edge fluxes, scaled by whichever cell is the donor
  float finR = eR * (eR > 0.0 ? sC : sR);
  float finU = eU * (eU > 0.0 ? sC : sU);
  outColor = vec4(finR, finU, 0.0, 0.0);
}
`;

export const MASS_FRAG = `#version 300 es
precision highp float;
precision highp int;

uniform highp sampler2D uMass;
uniform highp sampler2D uFlux; // freshly limited fluxes
uniform lowp sampler2D uFlags; // R8: bit1 wall, bit2 source, bit4 drain
uniform ivec2 uSize;
uniform float uPour;
uniform float uSourceCap;
uniform vec4 uBrush; // x, y (texels), radius, rate

out vec4 outColor;

${SIM_COMMON}

vec2 fluxAt(ivec2 p) {
  if (p.x < 0 || p.y < 0 || p.x >= uSize.x || p.y >= uSize.y) return vec2(0.0);
  return texelFetch(uFlux, p, 0).rg;
}

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  float m = texelFetch(uMass, p, 0).r;
  if (m < 0.0) { outColor = vec4(-1.0, 0.0, 0.0, 0.0); return; }

  vec2 fP = fluxAt(p);
  float inL = fluxAt(p - ivec2(1, 0)).r;
  float inD = fluxAt(p - ivec2(0, 1)).g;

  // Each edge flux is added to one endpoint and subtracted from the other.
  m += inL + inD - fP.r - fP.g;

  int flags = int(texelFetch(uFlags, p, 0).r * 255.0 + 0.5);
  if ((flags & 2) != 0) m = min(m + uPour, uSourceCap); // source
  if ((flags & 4) != 0) m *= 0.35;                      // drain

  if (uBrush.z > 0.0) {
    vec2 d = vec2(p) - uBrush.xy;
    if (dot(d, d) < uBrush.z * uBrush.z) m = min(m + uBrush.w, 1.15);
  }

  m = clamp(m, 0.0, 40.0);
  if (m < 1e-5) m = 0.0;
  outColor = vec4(m, 0.0, 0.0, 0.0);
}
`;

export const RENDER_FRAG = `#version 300 es
precision highp float;

uniform highp sampler2D uMass;  // R32F, NEAREST (<0 = wall)
uniform highp sampler2D uFlux;  // RG32F, for motion-based foam
uniform sampler2D uWallTex;     // RGBA8 rasterized walls (white on transparent)
uniform vec2 uSimSize;
uniform float uTime;

in vec2 vUv;
out vec4 outColor;

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float vnoise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float massAt(ivec2 p) {
  p = clamp(p, ivec2(0), ivec2(uSimSize) - 1);
  return max(texelFetch(uMass, p, 0).r, 0.0);
}

// Manual bilinear (R32F isn't filterable everywhere)
float massBilinear(vec2 sp) {
  vec2 st = sp - 0.5;
  ivec2 i = ivec2(floor(st));
  vec2 f = fract(st);
  float m00 = massAt(i);
  float m10 = massAt(i + ivec2(1, 0));
  float m01 = massAt(i + ivec2(0, 1));
  float m11 = massAt(i + ivec2(1, 1));
  return mix(mix(m00, m10, f.x), mix(m01, m11, f.x), f.y);
}

void main() {
  vec2 sp = vUv * uSimSize;
  float m = massBilinear(sp);

  // Background: near-black with a faint cold vignette
  float vig = 1.0 - 0.55 * length(vUv - 0.5);
  vec3 col = vec3(0.014, 0.017, 0.026) * vig;
  col += (hash21(gl_FragCoord.xy) - 0.5) * 0.008; // grain so the black isn't dead

  // ---- Water ----
  float cover = smoothstep(0.004, 0.55, m);   // how present the fluid is
  float body  = smoothstep(0.38, 1.05, m);    // solid interior
  float clump = 0.62 * vnoise(sp * 0.9 + vec2(uTime * 0.35, -uTime * 1.1))
              + 0.38 * hash21(floor(sp * 2.0) * 0.731 + floor(uTime * 9.0) * 0.37);
  float dots = step(clump, cover * 1.25 - 0.06);
  float alpha = max(body, dots * smoothstep(0.002, 0.015, m));

  float speed = length(texelFetch(uFlux, clamp(ivec2(sp), ivec2(0), ivec2(uSimSize) - 1), 0).rg);

  vec3 deep = vec3(0.10, 0.24, 0.66);
  vec3 mid  = vec3(0.36, 0.55, 0.97);
  vec3 foam = vec3(0.93, 0.96, 1.00);

  vec3 wcol = mix(mid, deep, clamp(body * 1.3 - 0.15, 0.0, 1.0));
  // Sparse leading edge reads as white spray
  wcol = mix(wcol, foam, (1.0 - body) * smoothstep(0.0, 0.3, cover) * 0.85);
  // Fast-moving water churns white
  wcol = mix(wcol, foam, smoothstep(0.9, 2.2, speed) * 0.32);
  // Genuinely compressed / deep water glows pale
  wcol = mix(wcol, foam, smoothstep(1.6, 5.0, m) * 0.8);
  // Internal texture in the bulk
  wcol *= 0.82 + 0.30 * vnoise(sp * 0.55 + vec2(0.0, uTime * 0.5));

  col = mix(col, wcol, alpha);

  // ---- Walls (embossed light bars) ----
  vec2 texel = 1.0 / uSimSize;
  float wa = texture(uWallTex, vUv).a;
  if (wa > 0.003) {
    vec2 off = texel * 1.4;
    float hi = clamp((wa - texture(uWallTex, vUv + vec2(-off.x,  off.y)).a) * 1.6, 0.0, 1.0);
    float lo = clamp((wa - texture(uWallTex, vUv + vec2( off.x, -off.y)).a) * 1.6, 0.0, 1.0);
    vec3 wallCol = vec3(0.60, 0.61, 0.65);
    wallCol = mix(wallCol, vec3(0.97, 0.97, 1.0), hi * 0.85);
    wallCol *= 1.0 - lo * 0.35;
    col = mix(col, wallCol, wa);
  }

  outColor = vec4(col, 1.0);
}
`;

// First reduction pass: 4x4 blocks of the mass texture ->
//   r = sum of mass, g = max mass, b = count of wet cells inside the outlet rect
export const REDUCE_FIRST_FRAG = `#version 300 es
precision highp float;
uniform highp sampler2D uMass;
uniform ivec2 uSize;
uniform vec4 uOutlet; // x0, y0, x1, y1 in texels
out vec4 outColor;
void main() {
  ivec2 o = ivec2(gl_FragCoord.xy) * 4;
  float sum = 0.0, mx = 0.0, wet = 0.0;
  for (int j = 0; j < 4; j++) {
    for (int i = 0; i < 4; i++) {
      ivec2 p = o + ivec2(i, j);
      if (p.x >= uSize.x || p.y >= uSize.y) continue;
      float m = max(texelFetch(uMass, p, 0).r, 0.0);
      sum += m;
      mx = max(mx, m);
      if (m > 0.001 &&
          float(p.x) >= uOutlet.x && float(p.x) <= uOutlet.z &&
          float(p.y) >= uOutlet.y && float(p.y) <= uOutlet.w) wet += 1.0;
    }
  }
  outColor = vec4(sum, mx, wet, 1.0);
}
`;

export const REDUCE_NEXT_FRAG = `#version 300 es
precision highp float;
uniform highp sampler2D uPrev;
uniform ivec2 uSize;
out vec4 outColor;
void main() {
  ivec2 o = ivec2(gl_FragCoord.xy) * 4;
  vec3 acc = vec3(0.0);
  for (int j = 0; j < 4; j++) {
    for (int i = 0; i < 4; i++) {
      ivec2 p = o + ivec2(i, j);
      if (p.x >= uSize.x || p.y >= uSize.y) continue;
      vec4 t = texelFetch(uPrev, p, 0);
      acc.x += t.r;
      acc.y = max(acc.y, t.g);
      acc.z += t.b;
    }
  }
  outColor = vec4(acc, 1.0);
}
`;
