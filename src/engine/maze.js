// Maze generation + rasterization.
// Produces:
//  - a 2D canvas with the walls drawn (round-capped light bars, like the reference)
//  - a flags Uint8Array in GL orientation (row 0 = bottom): bit1 wall, bit2 source, bit4 drain
//  - the outlet rect (in GL texel coords) used for breach detection

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Perfect maze via iterative DFS, then braid a fraction of dead-ends into loops.
function generateGrid(cols, rows, braid, rnd) {
  // walls.v[r * (cols+1) + c] : wall to the LEFT of cell (c,r)
  // walls.h[r * cols + c]     : wall ABOVE cell (c,r)   (r ranges 0..rows)
  const v = new Uint8Array(rows * (cols + 1)).fill(1);
  const h = new Uint8Array((rows + 1) * cols).fill(1);
  const visited = new Uint8Array(cols * rows);
  const stack = [[Math.floor(rnd() * cols), Math.floor(rnd() * rows)]];
  visited[stack[0][1] * cols + stack[0][0]] = 1;

  while (stack.length) {
    const [c, r] = stack[stack.length - 1];
    const nbrs = [];
    if (c > 0 && !visited[r * cols + c - 1]) nbrs.push([c - 1, r, 'L']);
    if (c < cols - 1 && !visited[r * cols + c + 1]) nbrs.push([c + 1, r, 'R']);
    if (r > 0 && !visited[(r - 1) * cols + c]) nbrs.push([c, r - 1, 'U']);
    if (r < rows - 1 && !visited[(r + 1) * cols + c]) nbrs.push([c, r + 1, 'D']);
    if (!nbrs.length) {
      stack.pop();
      continue;
    }
    const [nc, nr, dir] = nbrs[Math.floor(rnd() * nbrs.length)];
    if (dir === 'L') v[r * (cols + 1) + c] = 0;
    else if (dir === 'R') v[r * (cols + 1) + c + 1] = 0;
    else if (dir === 'U') h[r * cols + c] = 0;
    else h[(r + 1) * cols + c] = 0;
    visited[nr * cols + nc] = 1;
    stack.push([nc, nr]);
  }

  // Braid: knock one wall off some dead-ends so a few alternate routes exist —
  // "least resistance" is more interesting with competing paths.
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const wl = v[r * (cols + 1) + c];
      const wr = v[r * (cols + 1) + c + 1];
      const wu = h[r * cols + c];
      const wd = h[(r + 1) * cols + c];
      if (wl + wr + wu + wd === 3 && rnd() < braid) {
        const options = [];
        if (wl && c > 0) options.push(() => (v[r * (cols + 1) + c] = 0));
        if (wr && c < cols - 1) options.push(() => (v[r * (cols + 1) + c + 1] = 0));
        if (wu && r > 0) options.push(() => (h[r * cols + c] = 0));
        if (wd && r < rows - 1) options.push(() => (h[(r + 1) * cols + c] = 0));
        if (options.length) options[Math.floor(rnd() * options.length)]();
      }
    }
  }
  return { v, h };
}

export function buildMaze({ simW, simH, cols = 28, rows = 15, seed = 1, braid = 0.1 }) {
  const rnd = mulberry32(seed);
  const { v, h } = generateGrid(cols, rows, braid, rnd);

  const inset = Math.max(8, Math.round(simH * 0.012));
  const cw = (simW - inset * 2) / cols;
  const ch = (simH - inset * 2) / rows;
  const wallPx = Math.max(3, Math.round(Math.min(cw, ch) * 0.11));

  const entranceCol = Math.floor(cols * 0.34);
  const exitCol = cols - 2;
  const gapPad = wallPx * 1.2;
  const entX0 = inset + entranceCol * cw + gapPad;
  const entX1 = inset + (entranceCol + 1.6) * cw - gapPad;
  const exX0 = inset + exitCol * cw + gapPad;
  const exX1 = inset + (exitCol + 1) * cw - gapPad;

  const canvas = document.createElement('canvas');
  canvas.width = simW;
  canvas.height = simH;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.clearRect(0, 0, simW, simH);
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = wallPx;
  ctx.lineCap = 'round';

  const line = (x0, y0, x1, y1) => {
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.stroke();
  };

  const L = inset, T = inset, R = simW - inset, B = simH - inset;
  // Border with entrance gap on top and exit gap on bottom
  line(L, T, entX0, T);
  line(entX1, T, R, T);
  line(L, B, exX0, B);
  line(exX1, B, R, B);
  line(L, T, L, B);
  line(R, T, R, B);

  // Interior walls
  for (let r = 0; r < rows; r++) {
    for (let c = 1; c < cols; c++) {
      if (v[r * (cols + 1) + c]) {
        const x = L + c * cw;
        line(x, T + r * ch, x, T + (r + 1) * ch);
      }
    }
  }
  for (let r = 1; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      if (h[r * cols + c]) {
        const y = T + r * ch;
        line(L + c * cw, y, L + (c + 1) * cw, y);
      }
    }
  }

  // Flags from rasterized alpha (canvas orientation first, flip at the end)
  const img = ctx.getImageData(0, 0, simW, simH).data;
  const flagsTop = new Uint8Array(simW * simH);
  for (let i = 0, p = 3; i < simW * simH; i++, p += 4) {
    if (img[p] > 100) flagsTop[i] = 1;
  }

  const halfW = Math.ceil(wallPx / 2);
  const setRect = (x0, y0, x1, y1, bit, force) => {
    x0 = Math.max(0, Math.floor(x0));
    y0 = Math.max(0, Math.floor(y0));
    x1 = Math.min(simW, Math.ceil(x1));
    y1 = Math.min(simH, Math.ceil(y1));
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        const i = y * simW + x;
        if (force) flagsTop[i] = bit;
        else if (!(flagsTop[i] & 1)) flagsTop[i] |= bit;
      }
    }
  };

  // Seal the margins outside the border so fluid can't creep around it,
  // leaving the entrance vestibule (source) and exit chute (drain) open.
  setRect(0, 0, simW, T - halfW, 1, true); // top band
  setRect(0, B + halfW, simW, simH, 1, true); // bottom band
  setRect(0, 0, L - halfW, simH, 1, true); // left band
  setRect(R + halfW, 0, simW, simH, 1, true); // right band

  // Entrance vestibule: pours from off-screen top through the gap
  setRect(entX0 + 1, 0, entX1 - 1, T - halfW, 2, true);
  // A little extra source depth just inside the maze keeps the pour steady
  setRect(entX0 + 1, T - halfW, entX1 - 1, T + halfW + 2, 2, false);
  // Exit chute: fluid falling through the bottom gap disappears
  setRect(exX0 + 1, B + halfW, exX1 - 1, simH, 4, true);

  // Flip vertically into GL orientation (row 0 = bottom)
  const flags = new Uint8Array(simW * simH);
  for (let y = 0; y < simH; y++) {
    flags.set(flagsTop.subarray(y * simW, (y + 1) * simW), (simH - 1 - y) * simW);
  }

  // Outlet rect in GL texel coords: just above the bottom border gap.
  // Water arriving here means the maze has been solved.
  const outlet = [
    Math.floor(exX0),
    Math.floor(simH - 1 - (B + halfW)), // GL y of the chute top
    Math.ceil(exX1),
    Math.floor(simH - 1 - (B - halfW * 2 - 4)),
  ];

  return { canvas, flags, outlet, wallPx };
}
