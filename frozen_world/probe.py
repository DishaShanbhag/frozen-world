"""Does the hidden-state head know where a hidden object is, even when the frame does not show it?

The world model has a head that predicts the true ball and candle state for the next frame,
visible or not (trained when aux > 0, see models.py). This module reads that head while the
model runs teacher forced on test clips and asks:

  * how far off is it, in pixels, for ball x, ball y and candle height, on frames where the
    object is visible, fully hidden, and at return events (evaluate.find_events)?
  * is it better than a "frozen" guess that keeps the last-seen state
    (evaluate.frozen_world_states)?
  * at each scored return, how does the head's error line up with what the model drew
    (correct / frozen / missing / wrong, from evaluate.evaluate)? A return where the head is
    within NEAR_PX of the truth but the drawn object is frozen or missing is a case where the
    model "knows but doesn't draw".

Nothing here trains or changes scoring: it runs the saved model once and reuses the repo's scoring.

    from frozen_world.probe import head_while_hidden
    out = head_while_hidden("runs/mem1_aux1_train_ret50_s1", "data/test.npz", "cpu")
"""

from pathlib import Path

import numpy as np
import torch

from . import dataset as D, evaluate as E, game
from .models import state_targets
from .render import render

NEAR_PX = 2.0                                   # "the head knows": within this many pixels
BUCKETS = ("visible", "hidden", "return")
# column of the (B, T-1, 6) state prediction, and the config field that un-normalises it
COLUMNS = {"ball_x": (0, "world_w"), "ball_y": (1, "height"), "candle_h": (4, "candle_h_max")}
OBJ_KEYS = {"ball": ("ball_x", "ball_y"), "candle": ("candle_h",)}


def subset(states, n):
    """The first n clips of a states dict (every array is indexed by clip first)."""
    return states if n is None else {k: v[:n] for k, v in states.items()}


def unnormalise(state, cfg):
    """(..., 6) normalised state predictions -> dict of pixel arrays for ball_x, ball_y, candle_h."""
    state = np.asarray(state)
    return {k: state[..., col] * getattr(cfg, field) for k, (col, field) in COLUMNS.items()}


@torch.no_grad()
def scored_pass(model, states, cfg, device="cpu", batch=32):
    """One teacher-forced pass in full precision: the repo's scoring, plus what the scoring does not keep.

    Returns (results, pixel, head, false_alarms):
      results, pixel   exactly what evaluate.evaluate returns for E.teacher_forced(model, cfg)
      head             (n, T-1, 6) state-head output; index t-1 is frame t
      false_alarms     per object, (clip, t) of frames where the object is fully off screen but the
                       prediction holds a solid copy of it (the frames behind the false-alarm rate)
    """
    device = torch.device(device)
    model = model.to(device).eval()
    vis = game.visibility(states, cfg)
    heads, fa = [], {o: [] for o in E.OBJECTS}
    start = [0]

    def predict(sb, dev):
        frames = render(sb, cfg, dev)
        logits, state = model(frames, sb["action"])
        p = torch.sigmoid(logits.float())
        heads.append(state.float().cpu().numpy())
        i0 = start[0]
        for obj, (ch, _) in E.OBJECTS.items():
            solid = ((p[:, :, ch] >= E.FILL).sum((-1, -2)) >= 2).cpu().numpy()
            off = vis[f"{obj}_hid"][i0:i0 + len(p), 1:]
            c, t = np.nonzero(solid & off)
            fa[obj].append(np.stack([c + i0, t + 1], 1))
        start[0] += len(p)
        return p

    results, pixel = E.evaluate(predict, states, cfg, device, batch=batch)
    false_alarms = {o: np.concatenate(v) if v else np.zeros((0, 2), int) for o, v in fa.items()}
    return results, pixel, np.concatenate(heads), false_alarms


def _last_shown(states, cfg):
    """Per object, the last frame before t where any part was on screen (-1 if never)."""
    v = game.visibility(states, cfg)
    T = states["cam_x"].shape[1]
    t = np.arange(T)
    out = {}
    for obj in OBJ_KEYS:
        shown = np.maximum.accumulate(np.where(~v[f"{obj}_hid"], t, -1), axis=1)
        prev = np.full_like(shown, -1)
        prev[:, 1:] = shown[:, :-1]
        out[obj] = prev
    return out


def bucket_masks(states, cfg):
    """Per object, (n, T) masks for visible / fully hidden / return-event frames.

    Frames before the object was ever shown are left out (nothing to remember yet), as is frame 0
    (no prediction). Return events are left out of "visible", so the buckets do not overlap.
    """
    v = game.visibility(states, cfg)
    prev = _last_shown(states, cfg)
    n, T = states["cam_x"].shape
    out = {}
    for obj in OBJ_KEYS:
        ev = E.find_events(states, cfg, obj)
        ret = np.zeros((n, T), bool)
        ret[ev["clip"], ev["t"]] = True
        seen = prev[obj] >= 0
        seen[:, 0] = False
        out[obj] = {"visible": v[f"{obj}_vis"] & seen & ~ret,
                    "hidden": v[f"{obj}_hid"] & seen,
                    "return": ret & seen}
    return out


def pixel_errors(pred_px, states, cfg):
    """Absolute error in pixels per key for frames 1..T-1: dict of (n, T-1) arrays."""
    return {k: np.abs(pred_px[k] - states[k][:, 1:]) for k in COLUMNS}


def frozen_px(states, cfg):
    """The frozen-world guess for frames 1..T-1 in pixels: each object keeps its last shown state."""
    fz = E.frozen_world_states(states, cfg)
    return {k: fz[k][:, 1:].astype(np.float64) for k in COLUMNS}


def _stats(err):
    err = err[np.isfinite(err)]
    if not len(err):
        return {"n": 0, "mean": float("nan"), "median": float("nan"), "within_2px": float("nan")}
    return {"n": int(len(err)), "mean": float(err.mean()), "median": float(np.median(err)),
            "within_2px": float((err <= NEAR_PX).mean())}


def bucket_table(head_err, frozen_err, masks):
    """Error stats per object, key and bucket, for the head and the frozen guess."""
    out = {}
    for obj, keys in OBJ_KEYS.items():
        out[obj] = {}
        for b in BUCKETS:
            m = masks[obj][b][:, 1:]
            out[obj][b] = {k: {"head": _stats(head_err[k][m]), "frozen": _stats(frozen_err[k][m])} for k in keys}
    return out


def event_head_error(head_px, states, obj, clip, t):
    """Head error in pixels at given events: ball = distance in (x, y), candle = |height error|."""
    if obj == "ball":
        dx = head_px["ball_x"][clip, t - 1] - states["ball_x"][clip, t]
        dy = head_px["ball_y"][clip, t - 1] - states["ball_y"][clip, t]
        return np.hypot(dx, dy)
    return np.abs(head_px["candle_h"][clip, t - 1] - states["candle_h"][clip, t])


def crosstab(results, head_px, states):
    """Per object and drawn outcome at scored returns: count, head error, share within NEAR_PX.

    knows_not_draws: returns where the head is within NEAR_PX but the frame shows the object
    frozen or missing.
    """
    out = {}
    for obj in OBJ_KEYS:
        r = results[obj]
        err = event_head_error(head_px, states, obj, r["clip"], r["t"])
        near = err <= NEAR_PX
        rows = {}
        for o in E.OUTCOMES:
            m = r["outcome"] == o
            rows[o] = {"events": int(m.sum()),
                       "head_err_mean": float(err[m].mean()) if m.any() else float("nan"),
                       "head_within_2px": int((near & m).sum())}
        knows = near & np.isin(r["outcome"], ("frozen", "missing"))
        out[obj] = {"by_outcome": rows, "events": int(len(err)),
                    "knows_not_draws": int(knows.sum()),
                    "knows_not_draws_frozen": int((near & (r["outcome"] == "frozen")).sum()),
                    "knows_not_draws_missing": int((near & (r["outcome"] == "missing")).sum()),
                    "head_within_2px": int(near.sum())}
    return out


def head_while_hidden(run_dir, data_file, device="cpu", n_clips=None, batch=32, return_arrays=False):
    """Head error by visibility bucket against the frozen guess, and against what the model drew.

    run_dir: a finished run (config.json + model.pt). data_file: an .npz from scripts/make_data.py.
    Returns a JSON-ready dict; with return_arrays, also the raw head output and per-event results.
    """
    from .report import load_model
    model, c = load_model(run_dir, device)
    states, cfg, _ = D.load(data_file)
    states = subset(states, n_clips)
    results, pixel, head, false_alarms = scored_pass(model, states, cfg, device, batch)

    # same targets the hidden-state loss trains on, un-normalised: check our columns match them
    tgt = state_targets({k: torch.as_tensor(v[:2]) for k, v in states.items()}, cfg).numpy()
    for k, px in unnormalise(tgt, cfg).items():
        assert np.allclose(px, states[k][:2, 1:], atol=1e-3), k

    head_px = unnormalise(head, cfg)
    masks = bucket_masks(states, cfg)
    out = {"run": Path(run_dir).name, "data": Path(data_file).name, "clips": int(len(states["cam_x"])),
           "aux": c.get("aux"), "memory": c.get("memory"), "near_px": NEAR_PX,
           "buckets": bucket_table(pixel_errors(head_px, states, cfg), pixel_errors(frozen_px(states, cfg), states, cfg),
                                   masks),
           "drawn": crosstab(results, head_px, states),
           "summary": E.summarize(results), "pixel_mse": pixel,
           "false_alarm_frames": {o: int(len(v)) for o, v in false_alarms.items()}}
    if return_arrays:
        out["_arrays"] = {"head": head, "results": results, "states": states, "false_alarms": false_alarms}
    return out
