"""Score a predictor at the moment hidden objects come back into view.

An *event* is the first frame t where an object is back on screen (even partly)
after being fully hidden for at least MIN_HIDDEN frames, having been seen before.
Every frame the predictor gets for frame t (frames <= t-1) contains no trace of
the object, so drawing it correctly at t needs memory.

At each event the predicted object channel is compared with two renderings of
frame t: the object where it really is now (true), and as it was last seen
(frozen). Pixels are split into regions: only-true, only-frozen, both, and a
band around them. A region counts as drawn if its mean brightness is at least
FILL, so faint smudges do not count as an object.

    correct  the true object is drawn, the only-frozen part is not
    frozen   the frozen object is drawn, the only-true part is not
    missing  neither is drawn and the surroundings are empty
    wrong    anything else: paint spills around the object, both are drawn,
             a blur between them, a bar along the edge

Each of correct and frozen also needs clean surroundings: the bands above,
below, left and right of its own object (BAND px wide, starting 1 px out, the
other object's spot left out) must each stay darker than SPILL.

Only informative events are scored: both renderings show at least a quarter of
the object, and they differ clearly (ball: by half a ball; candle: by 2 px of height).

Scoring only at returns would never penalise a model that draws objects
everywhere. So every result also has a false-alarm rate: the share of frames
where an object is fully off screen but the prediction contains a solid copy of
it (at least 2 pixels at or above FILL). Blind guessing scores high here.

Three reference predictors check the scoring and bound the results:
    oracle        true frames                     -> all correct
    frozen_world  objects stop while unseen       -> all frozen
    copy_last     repeat the previous real frame  -> all missing
"""

import numpy as np
import torch
import torch.nn.functional as F

from . import game
from .render import render

MIN_HIDDEN = 4           # >= the model's input window, so the window holds no trace of the object
MIN_MASS = 0.25          # each rendering must show at least this share of the whole object
MIN_DIFF_BALL = 0.5      # ball renderings must differ by at least half a ball's mass
MIN_DIFF_CANDLE = 2.0    # candle heights must differ by at least this many pixels
FILL = 0.5               # mean brightness for a region to count as drawn
SPILL = 0.25             # mean brightness in the surrounding band that counts as spilling
BAND = 3                 # width in px of the surrounding band (starts 1 px from the objects)
SCORING_VERSION = 3      # bump when scoring changes, so saved runs get rescored
OUTCOMES = ("correct", "frozen", "missing", "wrong")
OBJECTS = {"ball": (0, ("ball_x", "ball_y", "ball_vx", "ball_vy")), "candle": (1, ("candle_h",))}
GAP_BINS = [4, 8, 16, 24, 32, 64]


# ----------------------------------------------------------------------------
# Events
# ----------------------------------------------------------------------------

def find_events(states, cfg, obj):
    """Clip index, frame index, frames since last seen, and the last-seen state, for every event."""
    v = game.visibility(states, cfg)
    hid = v[f"{obj}_hid"]
    vis = v[f"{obj}_vis"]
    n, T = hid.shape
    t = np.arange(T)
    # length of the hidden run ending at each frame
    run = np.zeros((n, T), dtype=np.int64)
    for i in range(T):
        run[:, i] = np.where(hid[:, i], (run[:, i - 1] if i else 0) + 1, 0)
    seen = np.maximum.accumulate(np.where(vis, t, -1), axis=1)            # last fully visible
    shown = np.maximum.accumulate(np.where(~hid, t, -1), axis=1)           # last frame any part shown
    ev = np.zeros((n, T), dtype=bool)
    ev[:, 1:] = (~hid[:, 1:]) & (run[:, :-1] >= MIN_HIDDEN) & (seen[:, :-1] >= 0)
    ci, ti = np.nonzero(ev)
    last = shown[ci, ti - 1]
    out = {"clip": ci, "t": ti, "gap": ti - last}
    for k in OBJECTS[obj][1]:
        out[f"frozen_{k}"] = states[k][ci, last]
    return out


def _event_frames(states, ev, obj, which):
    """Render only frame t of each event, with the object true or as last seen."""
    ci, ti = ev["clip"], ev["t"]
    s = {k: (v[ci, ti][:, None] if v.ndim == 2 else v[ci]) for k, v in states.items()}
    if which == "frozen":
        for k in OBJECTS[obj][1]:
            s[k] = ev[f"frozen_{k}"][:, None]
    return s


# ----------------------------------------------------------------------------
# Predictors: each maps a batch of states (torch, on device) to frames 1..T-1
# ----------------------------------------------------------------------------

def frozen_world_states(states, cfg):
    """Each object keeps its last shown state while hidden (numpy, whole clips)."""
    v = game.visibility(states, cfg)
    T = states["cam_x"].shape[1]
    t = np.arange(T)
    out = {k: np.array(val, copy=True) for k, val in states.items()}
    for obj, (_, keys) in OBJECTS.items():
        shown = np.maximum.accumulate(np.where(~v[f"{obj}_hid"], t, -1), axis=1)
        prev = np.full_like(shown, -1)
        prev[:, 1:] = shown[:, :-1]
        for k in keys:
            out[k] = np.take_along_axis(states[k], np.maximum(prev, 0), 1)
        if obj == "ball":
            out["ball_x"] = np.where(prev < 0, -100.0, out["ball_x"]).astype(np.float32)
        else:
            out["candle_h"] = np.where(prev < 0, 0.0, out["candle_h"]).astype(np.float32)
    return out


def reference(name, cfg):
    def predict(sb, device):
        if name == "oracle":
            return render(sb, cfg, device)[:, 1:]
        if name == "copy_last":
            return render(sb, cfg, device)[:, :-1]
        if name == "frozen_world":
            np_sb = {k: v.cpu().numpy() for k, v in sb.items()}
            return render(frozen_world_states(np_sb, cfg), cfg, device)[:, 1:]
        raise ValueError(name)
    return predict


def teacher_forced(model, cfg, amp_dtype=None):
    """Frame t+1 from the real frames up to t."""
    @torch.no_grad()
    def predict(sb, device):
        model.eval()
        frames = render(sb, cfg, device)
        with torch.autocast(device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
            logits, _ = model(frames, sb["action"])
        return torch.sigmoid(logits.float())
    return predict


def rollout(model, cfg, context=16):
    """Real frames for the first `context` frames, then the model's own output (free-running).

    This is how the model runs as a game, and errors can build up over time.
    """
    @torch.no_grad()
    def predict(sb, device):
        model.eval()
        real = render(sb, cfg, device)
        B, T = real.shape[:2]
        hist = [torch.zeros_like(real[:, 0])] * (model.k - 1) + [real[:, 0]]
        h = model.init_state(B, device)
        out = []
        for t in range(T - 1):
            logits, _, h = model.step(torch.stack(hist[-model.k:], 1), sb["action"][:, t], h)
            p = torch.sigmoid(logits)
            out.append(p)
            hist.append(real[:, t + 1] if t + 1 < context else p)
        return torch.stack(out, 1)
    return predict


# ----------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------

def _dilate(mask, r):
    return F.max_pool2d(mask.float()[:, None], 2 * r + 1, 1, r)[:, 0] > 0


def _mean(p, m):
    """Mean of p over mask m per image; NaN where the mask is empty."""
    n = m.sum((1, 2)).float()
    return torch.where(n > 0, (p * m).sum((1, 2)) / n.clamp_min(1), torch.full_like(n, float("nan")))


def _shift(m, dy, dx):
    """Shift a (N, H, W) bool mask without wrapping."""
    H, W = m.shape[1:]
    out = torch.zeros_like(m)
    out[:, max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)] = \
        m[:, max(-dy, 0):H + min(-dy, 0), max(-dx, 0):W + min(-dx, 0)]
    return out


def _spill(p, M, keep_out):
    """Largest mean brightness among the four bands (above, below, left, right) next to mask M.

    Each band is up to BAND px wide, starts 1 px from M and leaves out `keep_out`.
    One-sided paint (a bar rising above the candle, a strip beside the ball) shows up
    in at least one band even when the others are empty.
    """
    worst = torch.zeros(len(p))
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        band = torch.zeros_like(M)
        for k in range(2, BAND + 2):
            band |= _shift(M, dy * k, dx * k)
        band &= ~keep_out
        worst = torch.maximum(worst, torch.nan_to_num(_mean(p, band), nan=0.0))
    return worst


def classify_regions(p, tru, frz):
    """Outcome per event from predicted, true and last-seen object channels (N, H, W)."""
    T, Fz = tru >= 0.5, frz >= 0.5
    t_only, f_only = T & ~Fz, Fz & ~T
    near = _dilate(T, 1) | _dilate(Fz, 1)
    m_t, m_f = _mean(p, T), _mean(p, Fz)
    m_to, m_fo = _mean(p, t_only), _mean(p, f_only)
    s_t, s_f = _spill(p, T, near), _spill(p, Fz, near)
    has_to, has_fo = t_only.any((1, 2)), f_only.any((1, 2))
    says_true = (m_t >= FILL) & (~has_fo | (m_fo < FILL)) & (~has_to | (m_to >= FILL)) & (s_t < SPILL)
    says_frozen = (m_f >= FILL) & (~has_to | (m_to < FILL)) & (~has_fo | (m_fo >= FILL)) & (s_f < SPILL)
    empty = (_mean(p, T | Fz) < FILL) & (s_t < SPILL) & (s_f < SPILL)
    out = np.full(len(p), "wrong", dtype=object)
    out[empty.numpy()] = "missing"
    out[says_true.numpy()] = "correct"
    out[says_frozen.numpy()] = "frozen"
    return out, {"fill_true": m_t.numpy(), "fill_frozen": m_f.numpy(),
                 "spill_true": s_t.numpy(), "spill_frozen": s_f.numpy()}


@torch.no_grad()
def evaluate(predict, states, cfg, device="cpu", batch=32, min_t=1):
    """Run a predictor over a dataset and score every informative event.

    min_t: ignore events before this frame (use the rollout context so that
    free-running scores only cover frames the model generated itself).
    Returns per-event results and the mean squared pixel error per channel.
    """
    device = torch.device(device)
    n = len(states["cam_x"])
    events = {obj: find_events(states, cfg, obj) for obj in OBJECTS}
    events = {o: {k: v[e["t"] >= min_t] for k, v in e.items()} for o, e in events.items()}
    picked = {obj: [] for obj in OBJECTS}
    sq = torch.zeros(3, dtype=torch.float64)
    vis = game.visibility(states, cfg)
    off = {obj: vis[f"{obj}_hid"][:, 1:].copy() for obj in OBJECTS}     # object fully off screen at t
    for obj in OBJECTS:
        off[obj][:, :max(min_t, 1) - 1] = False
    fa = {obj: [0, 0] for obj in OBJECTS}
    for i in range(0, n, batch):
        sb = {k: torch.as_tensor(v[i:i + batch]).to(device) for k, v in states.items()}
        pred = predict(sb, device).float()
        real = render(sb, cfg, device)[:, 1:]
        sq += ((pred - real) ** 2).mean((0, 1, 3, 4)).cpu().double() * len(pred)   # Apple GPUs have no float64
        for obj, (ch, _) in OBJECTS.items():
            solid = ((pred[:, :, ch] >= FILL).sum((-1, -2)) >= 2).cpu().numpy()
            o = off[obj][i:i + batch]
            fa[obj][0] += int((solid & o).sum()); fa[obj][1] += int(o.sum())
            e = events[obj]
            m = (e["clip"] >= i) & (e["clip"] < i + batch)
            picked[obj].append(pred[torch.as_tensor(e["clip"][m] - i), torch.as_tensor(e["t"][m] - 1), ch].cpu())
    pixel = {c: float(v) for c, v in zip(("ball", "candle", "scenery"), sq / n)}

    results = {}
    for obj, (ch, _) in OBJECTS.items():
        e = events[obj]
        p = torch.cat(picked[obj]) if picked[obj] else torch.zeros(0, cfg.height, cfg.view_w)
        tru = render(_event_frames(states, e, obj, "true"), cfg)[:, 0, ch]
        frz = render(_event_frames(states, e, obj, "frozen"), cfg)[:, 0, ch]
        full = tru.new_tensor(np.pi * (cfg.ball_r + 0.25) ** 2 if obj == "ball" else
                              cfg.candle_w * np.maximum(states["candle_h"][e["clip"], e["t"]], 1.0))
        mt, mf = tru.sum((1, 2)), frz.sum((1, 2))
        if obj == "ball":
            differ = (tru - frz).abs().sum((1, 2)) >= MIN_DIFF_BALL * full
        else:
            differ = torch.as_tensor(np.abs(states["candle_h"][e["clip"], e["t"]] - e["frozen_candle_h"]) >= MIN_DIFF_CANDLE)
        solid = ((tru >= 0.5).sum((1, 2)) >= 2) & ((frz >= 0.5).sum((1, 2)) >= 2)   # something to check
        ok = (mt >= MIN_MASS * full) & (mf >= MIN_MASS * full) & differ & solid
        out, fills = classify_regions(p, tru, frz)
        ok = ok.numpy()
        results[obj] = {"false_alarm": fa[obj][0] / max(fa[obj][1], 1), "off_frames": fa[obj][1],
                        "outcome": out[ok], "gap": e["gap"][ok], "clip": e["clip"][ok], "t": e["t"][ok],
                        **{k: v[ok] for k, v in fills.items()}}
    return results, pixel


def summarize(results, gap_bins=GAP_BINS):
    """Share of each outcome per object, overall and by frames since last seen."""
    out = {}
    for obj, r in results.items():
        n = len(r["outcome"])
        row = {"events": n, **{o: float((r["outcome"] == o).mean()) if n else float("nan") for o in OUTCOMES},
               "false_alarm": float(r.get("false_alarm", float("nan")))}
        row["by_gap"] = {}
        for lo, hi in zip(gap_bins[:-1], gap_bins[1:]):
            m = (r["gap"] >= lo) & (r["gap"] < hi)
            if m.any():
                row["by_gap"][f"{lo}-{hi - 1}"] = {"events": int(m.sum()),
                                                   **{o: float((r["outcome"][m] == o).mean()) for o in OUTCOMES}}
        out[obj] = row
    return out
