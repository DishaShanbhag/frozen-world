// Frozen World: how the game is painted, shared by the live game (play.js) and the opening scene (scene.js).
// Frames come from engine.js; this file only turns them into pictures.

const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const off = document.createElement("canvas");
export const GROUND = 2;                                 // the ground strip, in game pixels

export function glow(ctx, x, y, r, rgb, a) {
  const g = ctx.createRadialGradient(x, y, 0, x, y, r);
  g.addColorStop(0, `rgba(${rgb},${a})`);
  g.addColorStop(1, `rgba(${rgb},0)`);
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  ctx.fillStyle = g;
  ctx.fillRect(x - r, y - r, 2 * r, 2 * r);
  ctx.restore();
}

export function drawBall(ctx, x, y, r) {
  glow(ctx, x, y, 2.3 * r, "255,70,60", 0.22);
  const g = ctx.createRadialGradient(x - 0.38 * r, y - 0.42 * r, 0.08 * r, x, y, r);
  g.addColorStop(0, "#ffa194");
  g.addColorStop(0.38, "#e2342c");
  g.addColorStop(1, "#6e120d");
  ctx.fillStyle = g;
  ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.fill();
  ctx.fillStyle = "rgba(255,255,255,0.55)";
  ctx.beginPath(); ctx.ellipse(x - 0.38 * r, y - 0.46 * r, 0.25 * r, 0.16 * r, -0.5, 0, 2 * Math.PI); ctx.fill();
}

export function drawCandle(ctx, x, top, w, bottom, s) {
  const cx = x + w / 2, r = Math.min(0.35 * s, w / 2);
  glow(ctx, cx, top, 5.5 * s, "255,120,40", 0.2);
  const g = ctx.createLinearGradient(x, 0, x + w, 0);
  g.addColorStop(0, "#f8eed2"); g.addColorStop(0.55, "#eedeb8"); g.addColorStop(1, "#b9a47c");
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.moveTo(x, bottom); ctx.lineTo(x, top + r); ctx.quadraticCurveTo(x, top, x + r, top);
  ctx.lineTo(x + w - r, top); ctx.quadraticCurveTo(x + w, top, x + w, top + r); ctx.lineTo(x + w, bottom);
  ctx.closePath(); ctx.fill();
  ctx.fillStyle = "#3b2a1a";
  ctx.fillRect(cx - 0.06 * s, top - 0.35 * s, 0.12 * s, 0.38 * s);           // the wick
  const fy = top - 1.15 * s, fh = 1.1 * s, fw = 0.5 * s;
  glow(ctx, cx, fy, 2.4 * s, "255,150,50", 0.55);
  ctx.beginPath();                                                            // a teardrop flame
  ctx.moveTo(cx, fy - fh);
  ctx.bezierCurveTo(cx + 1.2 * fw, fy - 0.2 * fh, cx + fw, fy + 0.55 * fh, cx, fy + 0.6 * fh);
  ctx.bezierCurveTo(cx - fw, fy + 0.55 * fh, cx - 1.2 * fw, fy - 0.2 * fh, cx, fy - fh);
  const f = ctx.createRadialGradient(cx, fy + 0.3 * fh, 0, cx, fy, 1.1 * fh);
  f.addColorStop(0, "#fff7dc"); f.addColorStop(0.45, "#ffd27a"); f.addColorStop(1, "rgba(255,140,40,0.85)");
  ctx.fillStyle = f;
  ctx.fill();
}

/** Paint a frame (W x H game pixels) at s screen pixels each. shapes: clean ball and candle to draw on top, with
 *  `hide(x, y)` telling which of the frame's own ball and candle pixels they replace. */
export function paint(ctx, frame, W, H, s, view, cfg, shapes = {}) {
  const n = W * H, w = W * s, h = H * s, gh = GROUND * s;
  ctx.save();
  ctx.clearRect(0, 0, w, h + gh);
  if (view === "raw") {
    const img = new ImageData(W, H);
    for (let i = 0; i < n; i++) {
      img.data[4 * i] = 18 + 237 * clamp(frame[i], 0, 1);
      img.data[4 * i + 1] = 18 + 237 * clamp(frame[n + i], 0, 1);
      img.data[4 * i + 2] = 18 + 237 * clamp(frame[2 * n + i], 0, 1);
      img.data[4 * i + 3] = 255;
    }
    off.width = W; off.height = H;
    off.getContext("2d").putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, 0, 0, w, h);
    ctx.fillStyle = "#101010";
    ctx.fillRect(0, h, w, gh);
    ctx.restore();
    return;
  }
  let g = ctx.createLinearGradient(0, 0, 0, h);                              // dusk sky
  g.addColorStop(0, "#080a1c"); g.addColorStop(1, "#28245a");
  ctx.fillStyle = g; ctx.fillRect(0, 0, w, h);
  g = ctx.createLinearGradient(0, 0.55 * h, 0, h);
  g.addColorStop(0, "rgba(255,140,90,0)"); g.addColorStop(1, "rgba(255,140,90,0.10)");
  ctx.fillStyle = g; ctx.fillRect(0, 0.55 * h, w, 0.45 * h);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {                  // scenery: buildings, by brightness
    const v = frame[2 * n + y * W + x];
    if (v < 0.03) continue;
    const tone = clamp((v - 0.25) / 0.6, 0, 1), band = 1 - 0.09 * (y % 2);
    ctx.fillStyle = `rgba(${(34 + 78 * tone) * band | 0},${(42 + 90 * tone) * band | 0},${(78 + 108 * tone) * band | 0},${Math.min(v / 0.28, 1)})`;
    ctx.fillRect(x * s, y * s, s, s);
    const above = y ? frame[2 * n + (y - 1) * W + x] : 0;
    if (v - above > 0.05) {
      ctx.fillStyle = `rgba(170,190,235,${0.5 * Math.min(v - above, 1)})`;
      ctx.fillRect(x * s, y * s, s, Math.max(2, 0.18 * s));
    }
  }
  const pixels = (ch, rgb, hide) => {                                         // the frame's own paint
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const v = frame[ch * n + y * W + x];
      if (v < 0.03 || (hide && hide(x, y))) continue;
      ctx.fillStyle = `rgba(${rgb},${Math.min(v, 1)})`;
      ctx.fillRect(x * s, y * s, s, s);
    }
  };
  pixels(1, "238,222,184", shapes.candle && shapes.candle.hide);
  if (view === "game" && shapes.candle && shapes.candle.h > 0.3)
    drawCandle(ctx, shapes.candle.x * s, (H - shapes.candle.h) * s, cfg.candle_w * s, h, s);
  pixels(0, "226,52,44", shapes.ball && shapes.ball.hide);
  if (view === "game" && shapes.ball) drawBall(ctx, shapes.ball.x * s, shapes.ball.y * s, (cfg.ball_r + 0.25) * s);
  g = ctx.createLinearGradient(0, h, 0, h + gh);                              // ground, with a faint reflection
  g.addColorStop(0, "#1a1a30"); g.addColorStop(1, "#0a0a16");
  ctx.fillStyle = g; ctx.fillRect(0, h, w, gh);
  ctx.save();
  ctx.globalAlpha = 0.22;
  ctx.translate(0, 2 * h); ctx.scale(1, -1);
  ctx.drawImage(ctx.canvas, 0, h - gh, w, gh, 0, h - gh, w, gh);
  ctx.restore();
  ctx.fillStyle = "rgba(255,255,255,0.08)"; ctx.fillRect(0, h, w, 1);
  g = ctx.createRadialGradient(w / 2, (h + gh) / 2, 0.35 * Math.max(w, h), w / 2, (h + gh) / 2, 0.75 * Math.max(w, h));
  g.addColorStop(0, "rgba(0,0,0,0)"); g.addColorStop(1, "rgba(0,0,0,0.35)");
  ctx.fillStyle = g; ctx.fillRect(0, 0, w, h + gh);
  ctx.restore();
}

/** Clean shapes from the true state (the real game), in coordinates relative to the left edge `cam`. */
export function trueShapes(state, cam, width, cfg) {
  const bx = state.ball_x - cam, cx = state.candle_x - cam, r = cfg.ball_r + 0.5;
  return { ball: bx + r > 0 && bx - r < width ? { x: bx, y: state.ball_y, hide: () => true } : null,
           candle: state.candle_h > 0 && cx + cfg.candle_w > 0 && cx < width
             ? { x: cx, h: state.candle_h, hide: () => true } : null };
}
