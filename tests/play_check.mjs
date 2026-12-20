// Runs docs/play/engine.js on fixtures written by tests/test_demo.py and writes what it computed, so the test can
// compare the browser's game with the Python one.   node tests/play_check.mjs <fixtures.json> <drawn.bin> <out dir>
import { readFileSync, writeFileSync } from "node:fs";
import * as G from "../docs/play/engine.js";

const [fixFile, drawnFile, outDir] = process.argv.slice(2);
const fx = JSON.parse(readFileSync(fixFile, "utf8"));
const cfg = fx.game, sc = fx.scoring, scen = Float32Array.from(fx.scenery);
const H = cfg.height, V = cfg.view_w;
const clipStates = c => c.map(([ball_x, ball_y, ball_vx, ball_vy, candle_x, candle_h, cam_x]) =>
  ({ ball_x, ball_y, ball_vx, ball_vy, candle_x, candle_h, cam_x }));
const out = {};

// Dynamics from a starting state, frame by frame
out.physics = fx.worlds.map(w => Array.from({ length: cfg.clip_len }, (_, t) => {
  const s = G.objectsAt(w, t, cfg);
  return [s.ball_x, s.ball_y, s.ball_vx, s.ball_vy, s.candle_h];
}));

// Frames of whole clips: the camera view, and the whole world (cam 0, every column)
const clips = fx.clips.map(clipStates);
const frames = [], world = [];
for (const states of clips.slice(0, fx.render_clips)) for (const s of states) {
  frames.push(G.render(s, cfg, scen));
  world.push(G.render(s, cfg, scen, 0, cfg.world_w));
}
const join = arrs => { const o = new Float32Array(arrs.reduce((n, a) => n + a.length, 0)); let i = 0;
                       for (const a of arrs) { o.set(a, i); i += a.length; } return o; };
writeFileSync(`${outDir}/frames.bin`, Buffer.from(join(frames).buffer));
writeFileSync(`${outDir}/world.bin`, Buffer.from(join(world).buffer));

out.legal = fx.legal.map(([cam, a]) => G.legal(cam, a, cfg));
out.visibility = clips.map(states => states.map(s => { const v = G.visibility(s, cfg);
  return [v.ball_vis, v.ball_hid, v.candle_vis, v.candle_hid].map(Number); }));

// Every return of every clip, and whether it can be scored
out.returns = clips.map((states, c) => G.OBJECTS.flatMap(obj => {
  const found = [];
  for (let t = 1; t < states.length; t++) {
    const r = G.returnAt(states, t, obj, cfg, sc);
    if (r) found.push([obj, t, r.gap, Number(G.informative(r, states[t], cfg, scen, sc).ok)]);
  }
  return found;
}));

// Outcomes of drawings at scored returns
const drawn = new Uint8Array(readFileSync(drawnFile));
out.outcomes = fx.drawn.map(({ clip, t, obj, offset }) => {
  const states = clips[clip], r = G.returnAt(states, t, obj, cfg, sc);
  if (!r) return "no return";
  const info = G.informative(r, states[t], cfg, scen, sc);
  if (!info.ok) return "not scored";
  const p = Float32Array.from(drawn.subarray(offset, offset + H * V), v => v / 255);
  return G.classify(p, info.tru, info.frz, H, V, sc);
});

// Reading objects out of drawings: a clean frame, a faint one, and one with a second, fainter copy
out.read = fx.read.map(([clip, t, scale, second]) => {
  const f = G.render(clips[clip][t], cfg, scen), n = H * V;
  const red = f.slice(0, n).map(v => v * scale), green = f.slice(n, 2 * n).map(v => v * scale);
  if (second) for (let y = 0; y < H; y++) for (let x = 0; x < V; x++) {       // a dim copy 12 columns to the right
    const xs = x - 12;
    if (xs >= 0) { red[y * V + x] += 0.3 * f[y * V + xs]; green[y * V + x] += 0.3 * f[n + y * V + xs]; }
  }
  const b = G.readBall(red, H, V, cfg), c = G.readCandle(green, H, V, cfg);
  return [b ? [b.x, b.y] : null, c ? [c.x, c.h] : null];
});

// Why each return is, or is not, scored
out.why = clips.map(states => G.OBJECTS.flatMap(obj => {
  const found = [];
  for (let t = 1; t < states.length; t++) {
    const r = G.returnAt(states, t, obj, cfg, sc);
    if (r) found.push(G.informative(r, states[t], cfg, scen, sc).why);
  }
  return found;
}));

// Drawings that are not one candle
const paintRect = (x0, x1, y0, y1, v = 1) => { const g = new Float32Array(H * V);
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) g[y * V + x] = v; return g; };
const plus = (a, b) => a.map((v, i) => Math.min(v + b[i], 1));
const odd = { "one candle": paintRect(10, 13, H - 9, H), "block 10 wide": paintRect(10, 20, H - 9, H),
              "band along the floor": paintRect(0, V, H - 2, H), "two candles": plus(paintRect(10, 13, H - 9, H), paintRect(22, 25, H - 6, H)),
              "candle and a faint second": plus(paintRect(10, 13, H - 9, H), paintRect(22, 25, H - 6, H, 0.3)) };
out.read_odd = Object.fromEntries(Object.entries(odd).map(([k, g]) => { const c = G.readCandle(g, H, V, cfg); return [k, c ? [c.x, c.h] : null]; }));

// A candle cut by the edge of the view
out.read_cut = fx.read_cut.map(([clip, t]) => {
  const f = G.render(clips[clip][t], cfg, scen), n = H * V, c = G.readCandle(f.slice(n, 2 * n), H, V, cfg);
  return c ? [c.x, c.h] : null;
});

// The look-away script, run from a start, in the browser's own game
out.lookaway = fx.lookaway.map(([w, gap, prefer]) => {
  const plan = G.lookAwayPlan(w.cam0, w.candle_x, gap, cfg, prefer), states = [];
  let cam = w.cam0, refused = 0;
  for (let t = 0; t <= plan.length + 1; t++) {
    states.push({ ...G.objectsAt(w, t, cfg), cam_x: cam });
    if (t < plan.length) {
      const a = G.legal(cam, plan[t], cfg);
      refused += a !== plan[t];
      cam += a * cfg.cam_step;
    }
  }
  const back = [];
  for (let t = 1; t < states.length; t++) { const r = G.returnAt(states, t, "candle", cfg, sc); if (r) back.push(r.gap); }
  return { steps: plan.length, refused, back, visible_at_end: G.visibility(states[states.length - 1], cfg).candle_vis };
});

writeFileSync(`${outDir}/out.json`, JSON.stringify(out));
