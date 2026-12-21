"""Does a model that fails to draw a returning object still know where it is?

The scoring in evaluate.py looks only at pixels, so "missing" can mean two different things:
the memory lost the object, or the memory holds it and the decoder does not draw it. Two
tests tell them apart, both on the same returns the scoring uses.

    probe     Read the object's true state out of the core state with ridge regression, at the
              step that draws the return. Fitted on returns in the training clips, measured on
              the test set. The frames the model is given hold no trace of the object, so
              a probe that beats the memory-off model's is reading memory. Three versions:
              the whole 8 x 8 core state; only the EDGE columns on the side where the object
              comes in; and only the other columns. The decoder is convolutional, so it
              can draw the object only from core cells near that edge, while the hidden-state
              head reads the whole grid. Knowledge held only in the other columns is
              out of the decoder's reach.
    redraw    Freeze the encoder and the memory and retrain only the decoder, on pixels alone.
              Nothing new can be remembered, so any return drawn afterwards was already in
              memory. A memory-off model treated the same way is the control. With reach=True
              the decoder also gets a path to the whole core state (models.py), so comparing
              the two shows whether the knowledge was there but out of the decoder's reach.
"""

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import dataset as D, evaluate as E
from .models import build
from .render import render
from .report import load_model

TARGETS = {"ball": ("ball_x", "ball_y"), "candle": ("candle_h",)}
EDGE = 3                                      # core columns (4 px each) at the side the object enters
CLOSE = 2.0                                   # px: a probe this close counts as knowing the state
LAMBDAS = tuple(10.0 ** k for k in range(8))  # ridge strengths tried on held-out training returns


def scored_returns(states, cfg):
    """(states of the clips with a return, {object: event arrays}) for the returns the scoring counts."""
    clips = np.unique(np.concatenate([E.find_events(states, cfg, o)["clip"] for o in E.OBJECTS]))
    states = {k: v[clips] for k, v in states.items()}
    res, _ = E.evaluate(E.reference("oracle", cfg), states, cfg)
    out = {}
    for o in E.OBJECTS:
        ev = E.find_events(states, cfg, o)
        at = {(c, t): i for i, (c, t) in enumerate(zip(ev["clip"], ev["t"]))}
        idx = np.array([at[k] for k in zip(res[o]["clip"], res[o]["t"])], dtype=np.int64)
        out[o] = {k: v[idx] for k, v in ev.items()}
    return states, out


def truth(states, ev, obj):
    """True and last-seen state at each return, (N, D) in px."""
    now = np.stack([states[k][ev["clip"], ev["t"]] for k in TARGETS[obj]], 1)
    last = np.stack([ev[f"frozen_{k}"] for k in TARGETS[obj]], 1)
    return now.astype(np.float64), last.astype(np.float64)


@torch.no_grad()
def read(model, states, events, cfg, device, batch=16):
    """Per object: the core state behind each return's frame (N, ch*8*8) and the drawn channel (N, H, W)."""
    core, drawn = {o: [] for o in events}, {o: [] for o in events}
    for i in range(0, len(states["cam_x"]), batch):
        sb = {k: torch.as_tensor(v[i:i + batch]).to(device) for k, v in states.items()}
        h, s1, s2 = model.features(render(sb, cfg, device), sb["action"])
        steps = h.shape[0] // len(sb["cam_x"])
        for o, ev in events.items():
            m = (ev["clip"] >= i) & (ev["clip"] < i + batch)
            if m.any():
                at = torch.as_tensor((ev["clip"][m] - i) * steps + ev["t"][m] - 1, device=device)
                core[o].append(h[at].flatten(1).cpu())
                drawn[o].append(torch.sigmoid(model._decode(h[at], s1[at], s2[at])[0][:, E.OBJECTS[o][0]]).cpu())
    return {o: torch.cat(v) for o, v in core.items()}, {o: torch.cat(v) for o, v in drawn.items()}


def ridge(x, y, x_test, seed=0):
    """Ridge regression in double precision; its strength is picked on a held-out fifth of the fitting data."""
    x, x_test, y = x.double(), x_test.double(), torch.as_tensor(y).double()
    mu, sd = x.mean(0), x.std(0) + 1e-3
    x, x_test = (x - mu) / sd, (x_test - mu) / sd
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))
    a, b = order[:int(0.8 * len(x))], order[int(0.8 * len(x)):]

    def fit(rows, lam, q):
        mean = y[rows].mean(0)
        k = x[rows] @ x[rows].T + lam * torch.eye(len(rows), dtype=x.dtype)
        return q @ (x[rows].T @ torch.linalg.solve(k, y[rows] - mean)) + mean
    best = min(LAMBDAS, key=lambda lam: float(((fit(a, lam, x[b]) - y[b]) ** 2).mean()))
    return fit(order, best, x_test).numpy()


def enters_left(states, ev, obj, cfg):
    """Whether each returning object is in the left half of the view when it comes back."""
    x = states["ball_x"][ev["clip"], ev["t"]] if obj == "ball" else states["candle_x"][ev["clip"]] + cfg.candle_w / 2
    return torch.as_tensor(x - states["cam_x"][ev["clip"], ev["t"]] < cfg.view_w / 2)


def columns(core, left, edge, ch, grid=(8, 8)):
    """Core columns on the entering side (edge=True) or the rest, flattened, with separate inputs per side."""
    g = core.view(len(core), ch, *grid)
    lo, hi = (g[..., :EDGE], g[..., -EDGE:]) if edge else (g[..., EDGE:], g[..., :-EDGE])
    lo, hi = lo.flatten(1), hi.flatten(1)
    side = left[:, None].to(core.dtype)
    return torch.cat([lo * side, hi * (1 - side), side], 1)


def _errors(pred, now):
    e = np.sqrt(((pred - now) ** 2).sum(1))
    return {"median_px": float(np.median(e)), "close": float((e < CLOSE).mean())}


def probe(model, fit_on, test_on, cfg, device):
    """What the memory knows and what gets drawn, at the same test returns. fit_on, test_on: scored_returns()."""
    (fs, fe), (ts, te) = fit_on, test_on
    core_fit, _ = read(model, fs, fe, cfg, device)
    core, drawn = read(model, ts, te, cfg, device)
    out = {}
    for o, (ch, _) in E.OBJECTS.items():
        now, last = truth(ts, te[o], o)
        seen = truth(fs, fe[o], o)[0]
        tru = render(E._event_frames(ts, te[o], o, "true"), cfg)[:, 0, ch]
        frz = render(E._event_frames(ts, te[o], o, "frozen"), cfg)[:, 0, ch]
        outcome, fill = E.classify_regions(drawn[o], tru, frz)
        sides = enters_left(fs, fe[o], o, cfg), enters_left(ts, te[o], o, cfg)
        part = {name: _errors(ridge(columns(core_fit[o], sides[0], edge, model.ch, model.lat_hw), seen,
                                    columns(core[o], sides[1], edge, model.ch, model.lat_hw)), now)
                for name, edge in (("probe_edge", True), ("probe_rest", False))}
        out[o] = {"returns": len(now), "probe": _errors(ridge(core_fit[o], seen, core[o]), now), **part,
                  "last_seen": _errors(last, now), "constant": _errors(np.median(seen, 0)[None], now),
                  "brightness": float(np.median(fill["fill_true"])),
                  **{k: float((outcome == k).mean()) for k in E.OUTCOMES}}
    return out


def redraw(run_dir, data_dir, out_dir, reach=False, train_file="train_ret50", steps=1500, batch=16, lr=1e-3, seed=0,
           device=None, log=print):
    """Retrain only the decoder of a saved run on next-frame pixels, then score it like any other run."""
    from .lookaway import best_device
    from .train import RunConfig, score
    run_dir, out = Path(run_dir), Path(out_dir) / (Path(run_dir).name + ("_reach" if reach else ""))
    if (out / "results.json").exists():
        return json.loads((out / "results.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(device or best_device())
    info = {"train_file": train_file, "steps": steps, "batch": batch, "lr": lr, "seed": seed}
    f = out / "config.json"
    _, cfg, _ = D.load(Path(data_dir) / "test.npz")
    done = json.loads(f.read_text()) if f.exists() else {}
    if done.get("redraw") == info:                                # trained already, but scoring was interrupted
        model, c = load_model(out, device)
        history = done.get("history", [])
    else:
        model, c, history = _retrain_decoder(run_dir, data_dir, device, log, reach, **info)
        torch.save(model.state_dict(), out / "model.pt")
        f.write_text(json.dumps({"run": c, "game": cfg.to_dict(), "redraw": info, "history": history}, indent=2))
    log(f"{out.name} redraw: scoring")
    results = {"run": c, "name": f"{out.name}_redraw", "redraw": info, "history": history,
               "device": str(device), "scoring_version": E.SCORING_VERSION,
               "scores": score(model, cfg, RunConfig(**c), data_dir, device, None)}
    (out / "results.json").write_text(json.dumps(results, indent=2))
    return results


def _retrain_decoder(run_dir, data_dir, device, log, reach, train_file, steps, batch, lr, seed):
    model, c = load_model(run_dir, device)
    c = {**c, "reach": reach or c.get("reach", False)}
    states, cfg, _ = D.load(Path(data_dir) / f"{train_file}.npz")
    if model.reach != c["reach"]:
        torch.manual_seed(seed)
        wider = build(c, cfg).to(device).eval()
        missing, extra = wider.load_state_dict(model.state_dict(), strict=False)
        assert not extra and all(k.startswith("read_all.") for k in missing)
        model = wider
    before = {k: v.clone() for k, v in model.state_dict().items()}
    parts = ("d2", "d1", "out") + (("read_all",) if model.reach else ())
    decoder = [p for k in parts for p in getattr(model, k).parameters()]
    model.requires_grad_(False)
    for p in decoder:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(decoder, lr=lr, weight_decay=c["weight_decay"])
    gen = torch.Generator().manual_seed(seed)
    total, history = 0.0, []
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * 0.5 * (1 + math.cos(math.pi * step / steps))
        idx = torch.randint(len(states["cam_x"]), (batch,), generator=gen).numpy()
        sb = {k: torch.as_tensor(v[idx]).to(device) for k, v in states.items()}
        with torch.no_grad():
            frames = render(sb, cfg, device)
            h, s1, s2 = model.features(frames, sb["action"])
        loss = F.binary_cross_entropy_with_logits(model._decode(h, s1, s2)[0], frames[:, 1:].flatten(0, 1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(decoder, c["grad_clip"])
        opt.step()
        total += loss.item()
        if (step + 1) % 250 == 0 or step + 1 == steps:
            n = (step % 250) + 1
            history.append({"step": step + 1, "train_pixel": total / n})
            log(f"{run_dir.name}{'_reach' if reach else ''} redraw step {step + 1}/{steps}  pixel {total / n:.5f}")
            total = 0.0
    moved = {k.split(".")[0] for k, v in model.state_dict().items() if not torch.equal(v, before[k])}
    assert moved <= set(parts), f"redraw changed more than the decoder: {moved}"
    return model, c, history
