import React, { useEffect, useMemo, useRef, useState } from 'react';
import { FluidEngine } from './engine/FluidEngine.js';
import { buildMaze } from './engine/maze.js';

const GRID_PRESETS = [
  { label: '0.9M CELLS', w: 1280, h: 704 },
  { label: '2.0M CELLS', w: 1920, h: 1056 },
  { label: '3.6M CELLS', w: 2560, h: 1408 },
  { label: '5.6M CELLS', w: 3200, h: 1760 },
];

function fmt(n) {
  return n.toLocaleString('en-US');
}

export default function App() {
  const canvasRef = useRef(null);
  const engineRef = useRef(null);
  const [seed, setSeed] = useState(() => (Math.random() * 1e9) >>> 0);
  const [preset, setPreset] = useState(1);
  const [paused, setPaused] = useState(false);
  const [pour, setPour] = useState(0.35);
  const [substeps, setSubsteps] = useState(48);
  const [error, setError] = useState(null);
  const [stats, setStats] = useState({ fps: 0, particles: 0, breached: false, simTime: 0 });

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const { w, h } = GRID_PRESETS[preset];
    let engine;
    try {
      const maze = buildMaze({ simW: w, simH: h, seed });
      engine = new FluidEngine(canvas, {
        simW: w,
        simH: h,
        maze,
        onStats: (s) => setStats({ ...s }),
      });
    } catch (e) {
      setError(String(e.message || e));
      return;
    }
    engineRef.current = engine;
    window.__engine = engine;
    setError(null);
    return () => {
      engineRef.current = null;
      engine.dispose();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [seed, preset]);

  useEffect(() => {
    const e = engineRef.current;
    if (e) {
      e.params.paused = paused;
      e.params.pour = pour;
      e.params.substeps = substeps;
    }
  }, [paused, pour, substeps, stats]); // stats dep re-applies params after engine rebuild

  // Pointer pours water
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    let down = false;
    const toSim = (ev) => {
      const e = engineRef.current;
      if (!e) return null;
      const r = canvas.getBoundingClientRect();
      const x = ((ev.clientX - r.left) / r.width) * e.simW;
      const y = (1 - (ev.clientY - r.top) / r.height) * e.simH;
      return { x, y };
    };
    const start = (ev) => {
      down = true;
      canvas.setPointerCapture(ev.pointerId);
      const p = toSim(ev);
      if (p) engineRef.current?.setBrush(p.x, p.y, engineRef.current.simH * 0.02, 0.5);
    };
    const move = (ev) => {
      if (!down) return;
      const p = toSim(ev);
      if (p) engineRef.current?.setBrush(p.x, p.y, engineRef.current.simH * 0.02, 0.5);
    };
    const end = () => {
      down = false;
      engineRef.current?.setBrush(0, 0, 0, 0);
    };
    canvas.addEventListener('pointerdown', start);
    canvas.addEventListener('pointermove', move);
    window.addEventListener('pointerup', end);
    return () => {
      canvas.removeEventListener('pointerdown', start);
      canvas.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', end);
    };
  }, []);

  useEffect(() => {
    const onKey = (ev) => {
      if (ev.code === 'Space' && ev.target === document.body) {
        ev.preventDefault();
        setPaused((p) => !p);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const status = error
    ? 'FAULT'
    : stats.breached
      ? 'BREACH'
      : paused
        ? 'STANDBY'
        : 'FLOODING';

  const seedHex = useMemo(() => seed.toString(16).padStart(8, '0').toUpperCase(), [seed]);

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" />
          <h1>
            HYDROSTAT<span className="dim">_01</span>
          </h1>
          <span className="tagline">pressure-driven maze breach simulator</span>
        </div>
        <div className="top-right">
          <span className="readout">
            SEED <b>{seedHex}</b>
          </span>
          <span className={`status status-${status.toLowerCase()}`}>
            <i />
            {status}
            {stats.breached && <em> · T+{stats.simTime.toFixed(1)}s</em>}
          </span>
        </div>
      </header>

      <main className="stage">
        <div className="frame">
          <span className="tick tl" />
          <span className="tick tr" />
          <span className="tick bl" />
          <span className="tick br" />
          {error ? (
            <div className="fault">
              <h2>SIMULATION FAULT</h2>
              <p>{error}</p>
              <p className="dim">A WebGL2 context with float render targets is required.</p>
            </div>
          ) : (
            <canvas ref={canvasRef} className="sim" />
          )}
          <div className="hint">drag on the maze to pour</div>
        </div>
      </main>

      <footer className="console">
        <div className="cluster">
          <button className="btn accent" onClick={() => setSeed((Math.random() * 1e9) >>> 0)}>
            NEW MAZE
          </button>
          <button className="btn" onClick={() => setPaused((p) => !p)}>
            {paused ? 'RESUME' : 'PAUSE'}
          </button>
          <button className="btn" onClick={() => engineRef.current?.clearWater()}>
            PURGE
          </button>
        </div>

        <div className="cluster sliders">
          <label className="ctl">
            <span>FLOW</span>
            <input
              type="range"
              min="0.02"
              max="0.8"
              step="0.01"
              value={pour}
              onChange={(e) => setPour(Number(e.target.value))}
            />
            <b>{pour.toFixed(2)}</b>
          </label>
          <label className="ctl">
            <span>SPEED</span>
            <input
              type="range"
              min="1"
              max="200"
              step="1"
              value={substeps}
              onChange={(e) => setSubsteps(Number(e.target.value))}
            />
            <b>{substeps}×</b>
          </label>
          <label className="ctl">
            <span>GRID</span>
            <select value={preset} onChange={(e) => setPreset(Number(e.target.value))}>
              {GRID_PRESETS.map((g, i) => (
                <option key={g.label} value={i}>
                  {g.label}
                </option>
              ))}
            </select>
          </label>
        </div>

        <div className="cluster stats">
          <div className="stat">
            <span>PARTICLES</span>
            <b className="odometer">{fmt(stats.particles)}</b>
          </div>
          <div className="stat">
            <span>FPS</span>
            <b>{Math.round(stats.fps)}</b>
          </div>
          <div className="stat">
            <span>ELAPSED</span>
            <b>{stats.simTime.toFixed(1)}s</b>
          </div>
        </div>
      </footer>
    </div>
  );
}
