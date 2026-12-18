"""Score a predictor at the moment hidden objects come back into view.

An *event* is the first frame t where an object is back on screen (even partly)
after being fully hidden for at least MIN_HIDDEN frames, having been seen before.
Every frame the predictor gets for frame t (frames <= t-1) contains no trace of
the object, so drawing it correctly at t needs memory.

At each event the predicted object channel is compared with two renderings of
frame t: the object where it really is now, and the object as it was last seen.
The comparison is a shape match (correlation over the frame), so a model that
paints the whole frame grey matches neither:

    correct  matches the true state best (correlation >= MIN_CORR)
    frozen   matches the last-seen state best (correlation >= MIN_CORR)
    missing  matches neither, and almost nothing is drawn
    wrong    matches neither, but something is drawn (blurry, misplaced or haze)

Only informative events are scored: both renderings show at least a quarter of
the object, and they differ clearly (ball: by half a ball; candle: by 2 px of height).

Three reference predictors check the scoring and bound the results:
    oracle        true frames                     -> all correct
    frozen_world  objects stop while unseen       -> all frozen
    copy_last     repeat the previous real frame  -> all missing
"""

import numpy as np
import torch

from . import game
from .render import render

MIN_HIDDEN = 4           # >= the model's input window, so the window holds no trace of the object
MIN_MASS = 0.25          # each rendering must show at least this share of the whole object
MIN_DIFF_BALL = 0.5      # ball renderings must differ by at least half a ball's mass
MIN_DIFF_CANDLE = 2.0    # candle heights must differ by at least this many pixels
MIN_CORR = 0.5           # shape match needed to call an outcome correct or frozen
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

def _corr(a, b):
    """Pearson correlation per image, (N, H, W) x (N, H, W) -> (N,). 0 if either is flat."""
    a = a.flatten(1).double(); b = b.flatten(1).double()
    a = a - a.mean(1, keepdim=True); b = b - b.mean(1, keepdim=True)
    den = a.norm(dim=1) * b.norm(dim=1)
    return torch.where(den > 1e-6, (a * b).sum(1) / den.clamp_min(1e-12), torch.zeros_like(den)).float()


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
    for i in range(0, n, batch):
        sb = {k: torch.as_tensor(v[i:i + batch]).to(device) for k, v in states.items()}
        pred = predict(sb, device).float()
        real = render(sb, cfg, device)[:, 1:]
        sq += ((pred - real) ** 2).mean((0, 1, 3, 4)).double().cpu() * len(pred)
        for obj, (ch, _) in OBJECTS.items():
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
        ok = (mt >= MIN_MASS * full) & (mf >= MIN_MASS * full) & differ
        corr_t, corr_f = _corr(p, tru), _corr(p, frz)
        best = torch.where(corr_t >= corr_f, 0, 1)
        matched = torch.maximum(corr_t, corr_f) >= MIN_CORR
        drawn = p.sum((1, 2)) >= MIN_MASS * full
        out = np.array(["correct", "frozen"], dtype=object)[best.numpy()]
        out[~matched.numpy() & drawn.numpy()] = "wrong"
        out[~matched.numpy() & ~drawn.numpy()] = "missing"
        ok = ok.numpy()
        results[obj] = {"outcome": out[ok], "gap": e["gap"][ok], "clip": e["clip"][ok], "t": e["t"][ok],
                        "corr_true": corr_t.numpy()[ok], "corr_frozen": corr_f.numpy()[ok]}
    return results, pixel


def summarize(results, gap_bins=GAP_BINS):
    """Share of each outcome per object, overall and by frames since last seen."""
    out = {}
    for obj, r in results.items():
        n = len(r["outcome"])
        row = {"events": n, **{o: float((r["outcome"] == o).mean()) if n else float("nan") for o in OUTCOMES}}
        row["by_gap"] = {}
        for lo, hi in zip(gap_bins[:-1], gap_bins[1:]):
            m = (r["gap"] >= lo) & (r["gap"] < hi)
            if m.any():
                row["by_gap"][f"{lo}-{hi - 1}"] = {"events": int(m.sum()),
                                                   **{o: float((r["outcome"][m] == o).mean()) for o in OUTCOMES}}
        out[obj] = row
    return out
