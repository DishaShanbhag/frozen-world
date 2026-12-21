// Frozen World: the opening scene. Scrolling plays 48 frames of the real game (engine.js): the camera turns away
// from the candle, the candle burns on unseen, and the camera comes back. Then the four things a model can draw.
import * as G from "./engine.js";
import { GROUND, drawBall, drawCandle, paint } from "./paint.js";

// A world the game can make: every value is inside the ranges in world.json.
const WORLD = { ball_x0: 60, ball_y0: 8, ball_vx0: 0.42, ball_vy0: 0.5, candle_x: 52, candle_h0: 23, burn_rate: 0.25 };
const CAM = 38, AWAY = 14;                              // where the camera starts and ends, and where it looks away to
// How far down the scene -> which frame, and where the camera is (one full turn takes 6 frames, as in the game).
const KEYS = [[0, 0, CAM], [0.14, 6, CAM], [0.34, 12, AWAY], [0.66, 42, AWAY], [0.84, 48, CAM], [1, 48, CAM]];
const STEP_AT = [0, 0.2, 0.7, 1];                       // where each caption starts
const STILLS = [[4, CAM], [30, AWAY], [48, CAM]];       // for readers who asked for less motion: one still per caption
const BACK = 48;                                        // the frame at which the candle is back in view

const scene = document.querySelector(".scene");
if (scene) setup().catch(e => { console.error(e); scene.classList.remove("live"); });   // without it, the captions still read

async function setup() {
  const spec = await (await fetch(document.getElementById("play").dataset.world, { cache: "no-cache" })).json();
  const cfg = spec.game, scenery = Float32Array.from(spec.scenery), H = cfg.height, W = cfg.world_w;
  const canvas = scene.querySelector("canvas"), steps = [...scene.querySelectorAll(".steps li")];
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  const at = (t, cam) => ({ ...G.objectsAt(WORLD, t, cfg), cam_x: cam });
  const hidden = s => G.visibility(s, cfg).candle_hid;
  let lastSeen = 0;                                      // the last moment any of the candle was in view
  for (let p = 0; p < STEP_AT[2]; p += 0.001) { const s = moment(p); if (hidden(at(...s))) break; lastSeen = s[0]; }
  const seenH = at(lastSeen, CAM).candle_h;
  let back = null, scale = 0, drawn = "";

  function moment(p) {                                   // [frame, camera] at a point of the scroll, eased between keys
    const i = Math.max(KEYS.findIndex(k => p <= k[0]), 1), [p0, t0, c0] = KEYS[i - 1], [p1, t1, c1] = KEYS[i];
    const u = Math.min(Math.max((p - p0) / (p1 - p0), 0), 1), ease = u * u * (3 - 2 * u);
    return [t0 + (t1 - t0) * u, c0 + (c1 - c0) * ease];
  }

  function resize() {
    scale = Math.max(4, Math.min(Math.ceil(canvas.clientWidth * devicePixelRatio / W), 28));
    canvas.width = W * scale; canvas.height = (H + GROUND) * scale;
    back = document.createElement("canvas"); back.width = canvas.width; back.height = canvas.height;
    paint(back.getContext("2d"), G.render(at(0, 0), cfg, scenery, 0, W, 2), W, H, scale, "game", cfg);   // sky and scenery only
    drawn = "";
    update();
  }

  function draw(t, cam) {
    const ctx = canvas.getContext("2d"), s = scale, st = at(t, cam), css = canvas.width / canvas.clientWidth;
    const left = cam * s, right = (cam + cfg.view_w) * s, h = canvas.height;
    ctx.drawImage(back, 0, 0);
    drawCandle(ctx, st.candle_x * s, (H - st.candle_h) * s, cfg.candle_w * s, H * s, s);
    drawBall(ctx, st.ball_x * s, st.ball_y * s, (cfg.ball_r + 0.25) * s);
    ctx.fillStyle = "rgba(0,0,0,.68)";                   // what the camera, and so the model, cannot see
    ctx.fillRect(0, 0, left, h); ctx.fillRect(right, 0, canvas.width - right, h);
    ctx.strokeStyle = "#f5f5f7"; ctx.lineWidth = 2 * css;
    ctx.strokeRect(left + css, css, right - left - 2 * css, h - 2 * css);
    ctx.font = `${13 * css}px system-ui, -apple-system, "Segoe UI", sans-serif`; ctx.fillStyle = "#f5f5f7"; ctx.textBaseline = "top";
    ctx.fillText("Camera", left + 11 * css, 10 * css);
    if (t <= lastSeen) return;
    const y = (H - seenH) * s, x0 = (st.candle_x - 1.5) * s, x1 = (st.candle_x + cfg.candle_w + 1.5) * s;
    ctx.save();                                          // how tall it was when it left the view
    ctx.strokeStyle = ctx.fillStyle = "#8dbbff"; ctx.setLineDash([5 * css, 4 * css]);
    ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x1, y); ctx.stroke();
    ctx.textBaseline = "middle"; ctx.fillText("Last seen", x1 + 7 * css, y);
    ctx.restore();
  }

  function update() {
    const r = scene.getBoundingClientRect(), room = r.height - innerHeight;
    const p = room > 0 ? Math.min(Math.max(-r.top / room, 0), 1) : 1;
    const step = p < STEP_AT[1] ? 0 : p < STEP_AT[2] ? 1 : 2;
    steps.forEach((li, i) => {
      li.classList.toggle("on", i === step);
      li.style.setProperty("--done", Math.min(Math.max((p - STEP_AT[i]) / (STEP_AT[i + 1] - STEP_AT[i]), 0), 1).toFixed(3));
    });
    const [t, cam] = calm.matches ? STILLS[step] : moment(p), key = `${t.toFixed(2)} ${cam.toFixed(2)}`;
    if (key !== drawn) { drawn = key; draw(t, cam); }
  }

  let queued = false;
  const queue = () => { if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; update(); }); } };
  addEventListener("scroll", queue, { passive: true });
  calm.addEventListener("change", queue);
  new ResizeObserver(resize).observe(canvas);
  resize();
  answers();

  /** The camera's view at the return, once for each thing a model can draw there. */
  function answers() {
    const s = 12, real = at(BACK, CAM), n = H * cfg.view_w, x = real.candle_x - CAM;
    const base = G.render(real, cfg, scenery, CAM, cfg.view_w, 2);
    const candle = h => ({ candle: { x, h, hide: () => true } });
    const smear = Float32Array.from(base);               // both heights at once, blurred
    for (let row = 0; row < H; row++) for (let col = x - 2; col < x + cfg.candle_w + 2; col++) {
      const up = H - row, edge = Math.min(col - (x - 2), x + cfg.candle_w + 1 - col) / 2;
      smear[n + row * cfg.view_w + col] = Math.min(edge, 1) * (up <= real.candle_h ? 0.75 : up <= seenH ? 0.38 : 0);
    }
    const cases = { correct: [base, candle(real.candle_h)], frozen: [base, candle(seenH)], missing: [base, {}], wrong: [smear, {}] };
    for (const c of document.querySelectorAll("canvas[data-case]")) {
      const [frame, shapes] = cases[c.dataset.case];
      c.width = cfg.view_w * s; c.height = (H + GROUND) * s;
      paint(c.getContext("2d"), frame, cfg.view_w, H, s, "game", cfg, shapes);
    }
  }
}
