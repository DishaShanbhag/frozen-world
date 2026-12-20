// Frozen World, playable: the game, its renderer and the return scoring, ported from the Python package
// (frozen_world/game.py, render.py, evaluate.py). Pure functions with no page code, so the page (play.js) and
// the parity tests (tests/play_check.mjs) run exactly the same logic. Frames are Float32Array in the layout
// [channel][row][column], channels ball (red), candle (green), scenery (blue), values in [0, 1].

export const LEFT = -1, STAY = 0, RIGHT = 1;
export const OUTCOMES = ["correct", "frozen", "missing", "wrong"];
export const OBJECTS = ["ball", "candle"];

// ---------------------------------------------------------------------------------------------------------
// Random numbers: seeded, so a world can be named by a number and played again
// ---------------------------------------------------------------------------------------------------------

export function rng(seed) {                                   // mulberry32
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function cameraPositions(cfg) {
  const out = [];
  for (let c = 0; c <= cfg.world_w - cfg.view_w; c += cfg.cam_step) out.push(c);
  return out;
}

/** A new world, drawn like game.sample_objects. The camera starts where the candle is fully in view. */
export function sampleWorld(cfg, rand) {
  const u = (lo, hi) => lo + (hi - lo) * rand();
  const r = cfg.ball_r, speed = u(cfg.ball_speed_min, cfg.ball_speed_max), angle = u(0, 2 * Math.PI);
  const world = {
    ball_x0: u(r, cfg.world_w - r), ball_y0: u(r, cfg.height - r),
    ball_vx0: speed * Math.cos(angle), ball_vy0: speed * Math.sin(angle),
    candle_x: Math.floor(rand() * (cfg.world_w - cfg.candle_w + 1)),
    candle_h0: u(cfg.candle_h_min, cfg.candle_h_max),
    burn_rate: cfg.burn_rates[Math.floor(rand() * cfg.burn_rates.length)],
  };
  const fit = cameraPositions(cfg).filter(c => c <= world.candle_x && world.candle_x + cfg.candle_w <= c + cfg.view_w);
  world.cam0 = fit[Math.floor(rand() * fit.length)];
  return world;
}

// ---------------------------------------------------------------------------------------------------------
// Dynamics (game.roll_out_objects, one frame at a time)
// ---------------------------------------------------------------------------------------------------------

function bounce(p0, v, lo, hi, t) {                           // exact bounce between lo and hi, as game._bounce
  const L = hi - lo, u = (p0 - lo) + v * t;
  const m = ((u % (2 * L)) + 2 * L) % (2 * L);
  return [lo + (m <= L ? m : 2 * L - m), (m < L ? 1 : -1) * Math.sign(v) * Math.abs(v)];
}

/** Ball and candle state at frame t (the camera is kept separately, by the game). */
export function objectsAt(world, t, cfg) {
  const r = cfg.ball_r;
  const [bx, bvx] = bounce(world.ball_x0, world.ball_vx0, r, cfg.world_w - r, t);
  const [by, bvy] = bounce(world.ball_y0, world.ball_vy0, r, cfg.height - r, t);
  return { ball_x: bx, ball_y: by, ball_vx: bvx, ball_vy: bvy, candle_x: world.candle_x,
           candle_h: Math.max(world.candle_h0 - world.burn_rate * t, 0), burn_rate: world.burn_rate };
}

/** An action that would push the camera past the world edge becomes STAY (game._legal). */
export function legal(cam, a, cfg) {
  const next = cam + a * cfg.cam_step;
  return next < 0 || next > cfg.world_w - cfg.view_w ? STAY : a;
}

// ---------------------------------------------------------------------------------------------------------
// Rendering (render.render). Columns are the camera view, or the whole world with cam = 0, width = world_w.
// ---------------------------------------------------------------------------------------------------------

export function render(state, cfg, scenery, cam = state.cam_x, width = cfg.view_w, only = null) {
  const H = cfg.height, r = cfg.ball_r, out = new Float32Array(3 * H * width);
  const draw = c => only === null || only === c;
  for (let row = 0; row < H; row++) {
    const py = row + 0.5;
    const cover = Math.min(Math.max(row + 1 - (H - state.candle_h), 0), 1);
    for (let col = 0; col < width; col++) {
      const wx = cam + col + 0.5, i = row * width + col;
      if (draw(0)) {
        const dx = wx - state.ball_x, dy = py - state.ball_y;
        out[i] = Math.min(Math.max(r + 0.5 - Math.sqrt(dx * dx + dy * dy), 0), 1);
      }
      if (draw(1) && wx >= state.candle_x && wx < state.candle_x + cfg.candle_w) out[H * width + i] = cover;
      if (draw(2)) out[2 * H * width + i] = scenery[row * cfg.world_w + Math.min(Math.max(cam + col, 0), cfg.world_w - 1)];
    }
  }
  return out;
}

/** One object's channel, (height x view_w), as the scoring renders it. */
export function objectChannel(state, obj, cfg, scenery) {
  const ch = obj === "ball" ? 0 : 1, n = cfg.height * cfg.view_w;
  return render(state, cfg, scenery, state.cam_x, cfg.view_w, ch).subarray(ch * n, (ch + 1) * n);
}

// ---------------------------------------------------------------------------------------------------------
// Visibility and returns (game.visibility, evaluate.find_events)
// ---------------------------------------------------------------------------------------------------------

export function visibility(state, cfg) {
  const lo = state.cam_x, hi = state.cam_x + cfg.view_w, r = cfg.ball_r, m = 0.5, w = cfg.candle_w;
  const bx = state.ball_x, cx = state.candle_x;
  return { ball_vis: bx - r - m >= lo && bx + r + m <= hi, ball_hid: bx + r + m <= lo || bx - r - m >= hi,
           candle_vis: cx >= lo && cx + w <= hi, candle_hid: cx + w <= lo || cx >= hi };
}

const FROZEN_KEYS = { ball: ["ball_x", "ball_y", "ball_vx", "ball_vy"], candle: ["candle_h"] };

/** The return of `obj` at frame t of `states` (an array of per-frame states with cam_x), or null.
 *  As evaluate.find_events: back on screen at t after being fully hidden for at least min_hidden frames,
 *  having been fully visible before. */
export function returnAt(states, t, obj, cfg, sc) {
  if (t < 1) return null;
  const v = states.map(s => visibility(s, cfg));
  if (v[t][`${obj}_hid`]) return null;
  let run = 0;
  for (let i = t - 1; i >= 0 && v[i][`${obj}_hid`]; i--) run++;
  if (run < sc.min_hidden) return null;
  let seen = -1, shown = -1;
  for (let i = 0; i <= t - 1; i++) {
    if (v[i][`${obj}_vis`]) seen = i;
    if (!v[i][`${obj}_hid`]) shown = i;
  }
  if (seen < 0) return null;
  const frozen = { ...states[t] };
  for (const k of FROZEN_KEYS[obj]) frozen[k] = states[shown][k];
  return { obj, t, gap: t - shown, last: shown, frozen };
}

/** Whether a return can be scored (evaluate.evaluate's filter), with the two renderings it is scored against,
 *  and, when it cannot, why (in words, for the page). */
export function informative(ret, state, cfg, scenery, sc) {
  const tru = objectChannel(state, ret.obj, cfg, scenery), frz = objectChannel(ret.frozen, ret.obj, cfg, scenery);
  const full = ret.obj === "ball" ? Math.PI * (cfg.ball_r + 0.25) ** 2 : cfg.candle_w * Math.max(state.candle_h, 1);
  let mt = 0, mf = 0, diff = 0, st = 0, sf = 0;
  for (let i = 0; i < tru.length; i++) {
    mt += tru[i]; mf += frz[i]; diff += Math.abs(tru[i] - frz[i]);
    st += tru[i] >= 0.5; sf += frz[i] >= 0.5;
  }
  const differ = ret.obj === "ball" ? diff >= sc.min_diff_ball * full
                                    : Math.abs(state.candle_h - ret.frozen.candle_h) >= sc.min_diff_candle;
  const ok = mt >= sc.min_mass * full && mf >= sc.min_mass * full && differ && st >= 2 && sf >= 2;
  const why = ok ? null
    : ret.obj === "candle" && state.candle_h <= 0 ? "the candle has burnt out"
    : mt < sc.min_mass * full || st < 2 ? `too little of the ${ret.obj} is in view yet`
    : mf < sc.min_mass * full || sf < 2 ? "the place it was last seen is mostly out of view"
    : "it barely changed while away";
  return { ok, why, tru, frz };
}

// ---------------------------------------------------------------------------------------------------------
// Outcome of one return (evaluate.classify_regions), on (height x view_w) channels
// ---------------------------------------------------------------------------------------------------------

function dilate(m, H, W) {
  const out = new Uint8Array(m.length);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let on = 0;
    for (let dy = -1; dy <= 1 && !on; dy++) for (let dx = -1; dx <= 1 && !on; dx++) {
      const yy = y + dy, xx = x + dx;
      if (yy >= 0 && yy < H && xx >= 0 && xx < W && m[yy * W + xx]) on = 1;
    }
    out[y * W + x] = on;
  }
  return out;
}

function meanOver(p, m) {
  let s = 0, n = 0;
  for (let i = 0; i < p.length; i++) if (m[i]) { s += p[i]; n++; }
  return n ? s / n : NaN;
}

function spill(p, M, keepOut, H, W, band) {                   // brightest of the four bands next to M
  let worst = 0;
  for (const [dy, dx] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
    const b = new Uint8Array(M.length);
    for (let k = 2; k <= band + 1; k++) {
      const sy = dy * k, sx = dx * k;
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const yy = y - sy, xx = x - sx;
        if (yy >= 0 && yy < H && xx >= 0 && xx < W && M[yy * W + xx]) b[y * W + x] = 1;
      }
    }
    for (let i = 0; i < b.length; i++) if (keepOut[i]) b[i] = 0;
    const v = meanOver(p, b);
    worst = Math.max(worst, Number.isNaN(v) ? 0 : v);
  }
  return worst;
}

export function classify(p, tru, frz, H, W, sc) {
  const n = H * W, T = new Uint8Array(n), Fz = new Uint8Array(n);
  for (let i = 0; i < n; i++) { T[i] = tru[i] >= 0.5; Fz[i] = frz[i] >= 0.5; }
  const tOnly = T.map((v, i) => v && !Fz[i]), fOnly = Fz.map((v, i) => v && !T[i]), any = T.map((v, i) => v || Fz[i]);
  const dt = dilate(T, H, W), df = dilate(Fz, H, W), near = dt.map((v, i) => v || df[i]);
  const mT = meanOver(p, T), mF = meanOver(p, Fz), mTo = meanOver(p, tOnly), mFo = meanOver(p, fOnly);
  const sT = spill(p, T, near, H, W, sc.band), sF = spill(p, Fz, near, H, W, sc.band);
  const hasTo = tOnly.some(Boolean), hasFo = fOnly.some(Boolean), F = sc.fill;
  const saysTrue = mT >= F && (!hasFo || mFo < F) && (!hasTo || mTo >= F) && sT < sc.spill;
  const saysFrozen = mF >= F && (!hasTo || mTo < F) && (!hasFo || mFo >= F) && sF < sc.spill;
  const empty = meanOver(p, any) < F && sT < sc.spill && sF < sc.spill;
  return saysFrozen ? "frozen" : saysTrue ? "correct" : empty ? "missing" : "wrong";
}

/** A ghost: the object is fully off screen, yet drawn solidly (evaluate's false alarm). */
export function ghost(channel, sc) {
  let n = 0;
  for (let i = 0; i < channel.length; i++) n += channel[i] >= sc.fill;
  return n >= 2;
}

// ---------------------------------------------------------------------------------------------------------
// Reading an object out of a drawing, for the game view (only where it is drawn solidly and in one place)
// ---------------------------------------------------------------------------------------------------------

export function readBall(red, H, W, cfg) {
  const full = Math.PI * (cfg.ball_r + 0.25) ** 2;
  let mass = 0, sx = 0, sy = 0, peak = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const v = red[y * W + x];
    mass += v; sx += v * (x + 0.5); sy += v * (y + 0.5); peak = Math.max(peak, v);
  }
  if (mass < 0.5 * full || mass > 2 * full || peak < 0.5) return null;
  const cx = sx / mass, cy = sy / mass, reach = cfg.ball_r + 1.5;
  let near = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++)
    if ((x + 0.5 - cx) ** 2 + (y + 0.5 - cy) ** 2 <= reach * reach) near += red[y * W + x];
  if (near < 0.8 * mass) return null;                           // spread out: not one ball
  return { x: cx, y: cy, inside: (x, y) => (x + 0.5 - cx) ** 2 + (y + 0.5 - cy) ** 2 <= reach * reach };
}

export function readCandle(green, H, W, cfg, fill = 0.5) {
  const w = cfg.candle_w, col = new Float64Array(W);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) col[x] += green[y * W + x];
  let best = -1, left = 0;
  for (let x0 = 0; x0 + w <= W; x0++) {
    let s = 0;
    for (let x = x0; x < x0 + w; x++) s += col[x];
    if (s > best) { best = s; left = x0; }
  }
  // A candle cut by the edge of the view, as a real candle half in view is: its painted columns are fewer than a
  // candle's and touch the edge, so its window hangs over the edge and only the columns in view count.
  let peak = 0;
  for (let x = 1; x < W; x++) if (col[x] > col[peak]) peak = x;
  const lit = x => col[x] >= 0.5 * col[peak];
  let a = peak, b = peak;
  while (a > 0 && lit(a - 1)) a--;
  while (b < W - 1 && lit(b + 1)) b++;
  if (b - a + 1 < w && (a === 0 || b === W - 1)) {
    left = a === 0 ? b + 1 - w : a;
    best = 0;
    for (let x = a; x <= b; x++) best += col[x];
  }
  const lo = Math.max(left, 0), hi = Math.min(left + w, W), cols = hi - lo;
  let elsewhere = 0;                                            // solid paint outside these columns: a wider block,
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++)        // a band along the floor, a second candle
    if ((x < lo || x >= hi) && green[y * W + x] >= fill) elsewhere++;
  if (elsewhere >= 2) return null;
  const row = y => { let s = 0; for (let x = lo; x < hi; x++) s += green[y * W + x]; return s / cols; };
  let y = H - 1, solid = 0, body = 0, last = 0;
  while (y >= 0 && row(y) >= fill) { last = row(y); body += last; solid++; y--; }   // a bar standing on the floor
  if (!solid) return null;
  const frac = y >= 0 ? Math.min(Math.max(row(y), 0), 1) : 0, top = y;
  if (best - (body + frac) * cols > 0.25 * body * cols) return null;  // much paint in these columns besides the bar
  // The top row of the bar counts by how much of it is painted (as the renderer paints a fractional top row),
  // the rows below it as whole rows.
  const h = solid - 1 + Math.min(last, 1) + (frac >= 0.05 ? frac : 0);
  return { x: left, h, inside: (xx, yy) => xx >= lo && xx < hi && yy >= (frac >= 0.05 ? top : top + 1) };
}

// ---------------------------------------------------------------------------------------------------------
// Scripted look-away (game.lookaway_camera, from wherever the camera is)
// ---------------------------------------------------------------------------------------------------------

/** Actions that bring the candle fully into view, then pan until it is hidden, wait `gap` frames, and pan back.
 *  Pans toward the side with room, preferring `prefer` (RIGHT or LEFT) when both have room. */
export function lookAwayPlan(cam, candleX, gap, cfg, prefer = RIGHT) {
  const s = cfg.cam_step, w = cfg.candle_w, V = cfg.view_w, max = cfg.world_w - V, plan = [];
  let c = cam;
  while (!(c <= candleX && candleX + w <= c + V)) {                 // first, bring the candle into full view
    const d = candleX < c ? LEFT : RIGHT;
    plan.push(d); c += d * s;
  }
  const needR = Math.ceil((candleX + w - c) / s), needL = Math.ceil((c + V - candleX) / s);
  const canR = c + needR * s <= max, canL = c - needL * s >= 0;
  let d, k;
  if (canR && (!canL || prefer === RIGHT)) { d = RIGHT; k = needR; }
  else if (canL) { d = LEFT; k = needL; }
  else throw new Error("world too small to hide the candle");
  plan.push(STAY, STAY);                                            // a moment to look at it
  for (let i = 0; i < k; i++) plan.push(d);
  for (let i = 0; i < gap; i++) plan.push(STAY);
  for (let i = 0; i < k; i++) plan.push(-d);
  return plan;
}

/** Pixel error of a drawing against the real frame: root mean square over every channel and pixel. */
export function rmsError(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
  return Math.sqrt(s / a.length);
}
