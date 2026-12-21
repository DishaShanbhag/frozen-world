"""Freeze score: where a returning object is drawn, on a line from its true state to its last-seen state.

The outcome labels of evaluate.py (correct, frozen, missing, wrong) depend on a brightness
cut-off, and a drawing partway between the true and the last-seen state can land on either
side of it. This module measures that position directly, for the ball and the candle alike.

At each scored return the object is rendered at in-between states

    s(a) = s_true + a * (s_last - s_true),    a in ALPHAS (from -0.5 to 1.5)

(ball: position; candle: height), with the camera of that frame. The freeze score a
says where on that line the drawing sits:

    a = 0      drawn where the object really is
    a = 1      drawn as it was last seen (the world froze)
    0 < a < 1  moved or changed, but not enough (time ran slow while unseen)
    a < 0      moved or changed too much

The drawing is fitted as a non-negative mix of all the in-between renderings (each also in a
slightly blurred version, since models draw soft edges). The freeze score a is the mix's mean
position on the line, and its spread is the mix's standard deviation: a sharp drawing of one
state has a spread near 0, a ghost of both the true and the last-seen object has a = 0.5 and
a spread near 0.5. Spread above SMEAR counts as smeared.

Two more numbers per return say whether a is meaningful:

    strength   the total weight of the mix, i.e. how brightly it is drawn (true frames give 1;
               up to about 1.25 for 1-2 px candle stubs at the edge of the view). Below
               MIN_STRENGTH the object is not drawn and a is NaN.
    fit        share of the drawing's energy near the object that s(a) explains (R squared,
               1 is perfect). Below MIN_FIT the drawing is not the object anywhere on the
               line (a blur, a bar, a ball drawn off the path) and a is NaN.

Brightness and paint far away from the object do not change a: only the overlap with
r(a) and the energy of r(a) depend on a. No brightness cut-off is involved.
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import dataset as D, evaluate as E
from .render import render

ALPHAS = np.round(np.arange(-0.5, 1.5001, 0.05), 2)
KEYS = {"ball": ("ball_x", "ball_y"), "candle": ("candle_h",)}
MIN_STRENGTH = 0.25        # fitted brightness below this counts as not drawn
MIN_FIT = 0.5              # R squared near the object below this counts as not the object
SMEAR = 0.35               # spread above this: drawn across many states at once (a ghost of both, a smear)
NEAR = 3                   # px around the in-between renderings where the fit is measured
MIN_SHOWN = 0.25           # an in-between rendering must show this share of the true one's energy to be used
ITERS = 300                # updates of the non-negative fit
FORMAT = 1                 # of the saved per-run files; bump when what is saved changes


def _between(states, ev, obj, cfg, alphas):
    """Object channel rendered at every in-between state: (A, N, H, W)."""
    ch = E.OBJECTS[obj][0]
    base = E._event_frames(states, ev, obj, "true")
    out = []
    for a in alphas:
        s = dict(base)
        for k in KEYS[obj]:
            true = np.asarray(base[k], dtype=np.float32)
            last = np.asarray(ev[f"frozen_{k}"], dtype=np.float32)[:, None]
            s[k] = true + np.float32(a) * (last - true)
            if k == "candle_h":
                s[k] = np.clip(s[k], 0, cfg.height)
        out.append(render(s, cfg)[:, 0, ch])
    return torch.stack(out)


@torch.no_grad()
def freeze_scores(p, states, ev, obj, cfg, alphas=ALPHAS, iters=ITERS):
    """Freeze score, spread, strength and fit for drawings p (N, H, W) at the returns ev (arrays of length N).

    ev needs clip, t and frozen_* keys, as from evaluate.find_events (any subset of it).
    Returns a dict of numpy arrays: alpha and spread (NaN when not drawn or not the object),
    alpha_raw (whatever the fit), strength, fit.
    """
    p = p.float().clamp_min(0)
    n = len(p)
    if not n:
        return {k: np.zeros(0) for k in ("alpha", "spread", "alpha_raw", "strength", "fit")}
    R = _between(states, ev, obj, cfg, alphas).transpose(0, 1)                 # (N, A, H, W)
    soft = F.avg_pool2d(R.flatten(0, 1)[:, None], 3, 1, 1)[:, 0].view_as(R)    # the same states drawn softly
    R = torch.cat([R, soft], 1).flatten(2)                                     # (N, 2A, HW)
    alphas = np.concatenate([alphas, alphas])
    rr = (R * R).sum(-1)
    shown = (rr >= MIN_SHOWN * rr[:, alphas == 0][:, :1]).float()              # renderings that are on screen
    R = R * shown[..., None]
    G = R @ R.transpose(1, 2)                                                  # (N, A, A)
    b = (R @ p.flatten(1)[..., None])[..., 0]                                  # (N, A)
    w = shown / shown.sum(1, keepdim=True)
    for _ in range(iters):                                                     # non-negative least squares
        w = w * b / ((G @ w[..., None])[..., 0] + 1e-9)
    a = torch.as_tensor(alphas, dtype=torch.float32)
    strength = w.sum(1)
    wn = w / strength.clamp_min(1e-9)[:, None]
    alpha_raw = (wn * a).sum(1)
    spread = ((wn * (a - alpha_raw[:, None]) ** 2).sum(1)).sqrt()
    # fit, measured near the object: around every in-between rendering from a=0 to a=1
    R4 = R.view(n, len(alphas), *p.shape[1:])
    near = E._dilate((R4[:, (alphas >= 0) & (alphas <= 1)] > 0.05).any(1), NEAR)
    recon = (w[..., None] * R).sum(1).view_as(p)
    fit = 1 - ((p - recon) ** 2 * near).sum((1, 2)) / ((p ** 2) * near).sum((1, 2)).clamp_min(1e-6)
    ok = (strength >= MIN_STRENGTH) & (fit >= MIN_FIT)
    nan = torch.full_like(alpha_raw, float("nan"))
    return {"alpha": torch.where(ok, alpha_raw, nan).numpy(), "spread": torch.where(ok, spread, nan).numpy(),
            "alpha_raw": alpha_raw.numpy(), "strength": strength.numpy(), "fit": fit.numpy()}


def summary(fs, bins=(-np.inf, -0.25, 0.25, 0.75, 1.25, np.inf)):
    """Shares of returns: not drawn, not the object, smeared, and drawn sharply in each band of the freeze score.

    The shares add up to 1. Medians of the freeze score and spread are over every drawn return that is the object.
    """
    a, sp, s, f = fs["alpha"], fs["spread"], fs["strength"], fs["fit"]
    n = len(a)
    if not n:
        return {"returns": 0}
    not_drawn = s < MIN_STRENGTH
    other = ~not_drawn & (f < MIN_FIT)
    scored = ~np.isnan(a)
    smear = scored & (sp >= SMEAR)
    sharp = scored & ~smear
    names = ("too far", "true", "in between", "last seen", "beyond last seen")
    out = {"returns": n, "not drawn": float(not_drawn.mean()), "not the object": float(other.mean()),
           "smeared": float(smear.mean())}
    for name, lo, hi in zip(names, bins[:-1], bins[1:]):
        out[name] = float((sharp & (a >= lo) & (a < hi)).mean())
    out["median a"] = float(np.median(a[scored])) if scored.any() else float("nan")
    out["median spread"] = float(np.median(sp[scored])) if scored.any() else float("nan")
    return out


# ----------------------------------------------------------------------------
# Scoring saved runs
# ----------------------------------------------------------------------------

SETS = ("test", "lookaway")
FIELDS = ("alpha", "spread", "alpha_raw", "strength", "fit")


def seen_for(states, cfg, obj, clip, t):
    """For returns (clip, t): how many frames in a row the object was on screen (any part) before it left."""
    from . import game
    hid = game.visibility(states, cfg)[f"{obj}_hid"]
    out = np.zeros(len(clip), dtype=np.int64)
    for i, (c, tt) in enumerate(zip(clip, t)):
        h = hid[c, :tt]
        last = np.nonzero(~h)[0][-1]                       # last frame any part shown
        start = last
        while start > 0 and not h[start - 1]:
            start -= 1
        out[i] = last - start + 1
    return out


@torch.no_grad()
def score_run(run_dir, data, todo, device="cpu"):
    """Per-return freeze scores of one saved run, for each (set, mode) in todo.

    data maps a set name to (states, cfg). Returns {"<set>/<mode>/<obj>": {field: array}}, where
    the fields are FIELDS plus the v3 outcome, clip, t, gap, seen_for and (candle) burn_rate or
    (ball) speed at the last frame it was shown.
    """
    from .lookaway import Keep, predictor
    from .report import load_model
    device = torch.device(device)
    model, c = load_model(run_dir, device)
    out = {}
    for name, mode in todo:
        states, cfg = data[name]
        pred, score_on, batch = predictor(model, cfg, mode, c["rollout_context"], device)
        min_t = c["rollout_context"] if mode == "rollout" else 1
        keep = {o: None for o in E.OBJECTS}
        wrapped = pred
        for o in E.OBJECTS:
            keep[o] = Keep(wrapped, states, cfg, o, min_t)
            wrapped = keep[o]
        res, _ = E.evaluate(wrapped, states, cfg, score_on, batch=batch, min_t=min_t)
        for o, k in keep.items():
            r = res[o]
            idx = np.array([k.at[(int(a), int(b))] for a, b in zip(r["clip"], r["t"])], dtype=np.int64)
            ev = {kk: v[idx] for kk, v in k.ev.items()}
            p = torch.cat(k.frames)[torch.as_tensor(idx)] if len(idx) else torch.zeros(0, cfg.height, cfg.view_w)
            fs = freeze_scores(p, states, ev, o, cfg)
            rec = {**fs, "outcome": r["outcome"].astype(str), "clip": r["clip"], "t": r["t"], "gap": r["gap"],
                   "seen_for": seen_for(states, cfg, o, r["clip"], r["t"]) if len(idx) else np.zeros(0, int)}
            if o == "candle":
                rec["burn_rate"] = states["burn_rate"][r["clip"]]
            else:
                last = r["t"] - r["gap"]
                rec["speed"] = np.hypot(states["ball_vx"][r["clip"], last], states["ball_vy"][r["clip"], last])
            out[f"{name}/{mode}/{o}"] = rec
    return out, c


def collect(run_dirs, data_dir, out_dir, modes=("teacher_forced",), device=None, log=print):
    """Score every saved run in run_dirs (folders holding model.pt and config.json) into out_dir/<run>.npz.

    A run already scored for every set and mode is skipped, so the same call picks up new runs.
    """
    from .lookaway import best_device
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = {}
    for d in map(Path, run_dirs):
        if not ((d / "model.pt").exists() and (d / "config.json").exists()):
            continue
        f = out_dir / f"{d.name}_{d.parent.name}.npz"
        have = set()
        if f.exists():
            with np.load(f, allow_pickle=False) as z:
                if int(z["format"]) == FORMAT:
                    have = {"/".join(k.split("/")[:2]) for k in z.files if "/" in k}
        todo = [(s, m) for s in SETS for m in modes if f"{s}/{m}" not in have]
        if not todo:
            continue
        for s in {s for s, _ in todo} - set(data):
            states, cfg, _ = D.load(Path(data_dir) / f"{s}.npz")
            data[s] = (states, cfg)
        log(f"{d.parent.name}/{d.name}: {', '.join(f'{s}/{m}' for s, m in todo)}")
        old = dict(np.load(f, allow_pickle=False)) if have else {}
        scores, c = score_run(d, data, todo, device or best_device())
        flat = {f"{key}/{field}": v for key, rec in scores.items() for field, v in rec.items()}
        np.savez_compressed(f, **{**old, **flat, "format": FORMAT, "config": json.dumps(c)})
    return out_dir


def load(out_dir):
    """Every scored run: list of (config dict, {"<set>/<mode>/<obj>": {field: array}})."""
    runs = []
    for f in sorted(Path(out_dir).glob("*.npz")):
        with np.load(f, allow_pickle=False) as z:
            recs = {}
            for k in z.files:
                if k.count("/") == 3:
                    s, m, o, field = k.split("/")
                    recs.setdefault(f"{s}/{m}/{o}", {})[field] = z[k]
            runs.append((json.loads(str(z["config"])), recs))
    return runs


def table(runs, key, by=("memory", "aux", "train_file", "steps", "reach")):
    """One row per setting for key ("<set>/<mode>/<obj>"): summary shares (%) pooled over returns, with the seeds counted."""
    groups = {}
    for c, recs in runs:
        if key in recs:
            groups.setdefault(tuple(c.get(k, False) for k in by), []).append((c["seed"], recs[key]))
    rows = []
    for g, items in sorted(groups.items(), key=lambda kv: str(kv[0])):
        pooled = {f: np.concatenate([r[f] for _, r in items]) for f in ("alpha", "spread", "strength", "fit")}
        s = summary(pooled)
        rows.append({**dict(zip(by, g)), "seeds": len({sd for sd, _ in items}),
                     **{k: (round(100 * v, 1) if k not in ("returns", "median a", "median spread") else
                            (v if k == "returns" else round(v, 2))) for k, v in s.items()}})
    return rows
