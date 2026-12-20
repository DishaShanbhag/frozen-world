"""Playable demo: the models exported for the browser, and the settings the page needs.

The page (docs/play/) plays the game in JavaScript (docs/play/engine.js, a port of game.py, render.py and the
scoring in evaluate.py) and runs each model one frame at a time in the visitor's browser with ONNX Runtime Web.
This module writes what the page loads:

    models/<run>.onnx   one step of a model: the last 4 frames, the camera move and the memory in; the next frame
                        (after the sigmoid, so in [0, 1]) and the memory out. The same step as WorldModel.step.
                        A map memory also takes and returns "at", the camera's column on the map.
    world.json          the game settings, the scenery, the scoring settings, the run-in length, and the models

Needs the onnx package to export, and onnxruntime to check the exported files against PyTorch.
"""

import json
import re
import warnings
from pathlib import Path

import numpy as np
import torch

from . import evaluate as E, lookaway as LA
from .config import GameConfig
from .render import scenery
from .replay import ALWAYS_REAL, FIXES, MEMORY
from .report import load_model

MAP = ("Map memory", "mem1_aux0_train_ret50_map")
MODELS = [*FIXES, MEMORY[0], MAP]               # (label, run name without "_s{seed}"), as on the results page
ABOUT = {"Baseline": "Trained only on clips where nothing hidden ever comes back.",
         "Return data": "Half of its training clips show a hidden object coming back.",
         "Tracking loss": "Also trained to say where the ball and candle are, even when hidden.",
         "Data + loss": "Return data and the tracking loss together.",
         "Memory off": "Trained on return data, but sees only the last 4 frames.",
         "Map memory": "Return data, with a memory laid out like a map of the whole world, so what leaves the "
                       "view keeps its place."}
COLOURS = {**{label: colour for label, (colour, _) in LA.SERIES.items()}, "Map memory": "#6a4ce2"}
RUNTIME = "1.31.1"                              # onnxruntime-web, loaded from the CDN by the page
CDN = f"https://cdn.jsdelivr.net/npm/onnxruntime-web@{RUNTIME}/dist/"
FORMAT = 1


class Step(torch.nn.Module):
    """WorldModel.step with flat inputs: window (1, 3k, H, W) oldest frame first, action one-hot (1, 3), memory h.
    Returns the next frame after the sigmoid, and the new memory."""

    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, window, action, h):
        m = self.m
        a = action[:, :, None, None].expand(-1, -1, window.shape[2], window.shape[3])
        s1 = m.e1(torch.cat([window, a], 1))
        s2 = m.e2(s1)
        h = m.core(m.e3(s2), h if m.memory else h * 0.0)     # memory off: h stays an input, so every file has one interface
        logits, _ = m._decode(h, s1, s2)
        return torch.sigmoid(logits), h


class MapStep(torch.nn.Module):
    """Step for a map memory: also "at", the camera's column on the map, in (1,) as a float and out the same way."""

    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, window, action, h, at):
        m = self.m
        a = action[:, :, None, None].expand(-1, -1, window.shape[2], window.shape[3])
        s1 = m.e1(torch.cat([window, a], 1))
        s2 = m.e2(s1)
        move = (action[:, 2] - action[:, 0]).round()                     # one-hot (left, stay, right) -> -1, 0, 1
        view, (h, at) = m._map_step(m.e3(s2), move, (h, at.round().long()))
        logits, _ = m._decode(view, s1, s2)
        return torch.sigmoid(logits), h, at.float()


def is_map(c):
    return c.get("core", "gru") == "map"


def start(model, c):
    """The page's starting memory for a model: h, and for a map memory the starting column (else None)."""
    h = model.init_state(1, "cpu")
    return (h[0], h[1].float()) if is_map(c) else (h, None)


def export_model(run_dir, path, cfg=GameConfig()):
    """Write one model's step to path (ONNX). Returns the run's config."""
    model, c = load_model(run_dir, "cpu")
    window = torch.zeros(1, 3 * c["k"], cfg.height, cfg.view_w)
    action = torch.tensor([[0.0, 1.0, 0.0]])
    h, at = start(model, c)
    if is_map(c):
        step, args = MapStep(model).eval(), (window, action, h, at)
        kw = dict(input_names=["window", "action", "h", "at"], output_names=["frame", "h_out", "at_out"])
    else:
        step, args = Step(model).eval(), (window, action, h)
        kw = dict(input_names=["window", "action", "h"], output_names=["frame", "h_out"])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            torch.onnx.export(step, args, str(path), dynamo=False, opset_version=17, **kw)
        except TypeError:                                   # PyTorch before 2.5 has no dynamo argument
            torch.onnx.export(step, args, str(path), opset_version=17, **kw)
    return c


@torch.no_grad()
def check_export(run_dir, path, states, cfg=GameConfig(), context=16):
    """Compare the exported step, looped as the page loops it, with PyTorch (evaluate.rollout) on the clips in states.

    Returns {"step": largest pixel gap when both are given the real frame every step, which must be tiny;
             "free": share of frames, on its own frames from the context on, with any pixel off by more than 0.1}.
    On its own frames a gap in the sixth decimal can grow, so a few frames differ visibly even between PyTorch on
    two kinds of hardware; "free" is reported, not judged. Needs onnxruntime.
    """
    import onnxruntime as ort
    from .render import render
    model, c = load_model(run_dir, "cpu")
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    sb = {k: torch.as_tensor(v) for k, v in states.items()}
    real = render(sb, cfg).numpy()
    out = {}
    for name, ctx in (("step", ALWAYS_REAL), ("free", context)):
        want = E.rollout(model, cfg, ctx)(sb, torch.device("cpu")).numpy()
        got = np.zeros_like(want)
        h0, at0 = start(model, c)
        for i in range(len(real)):
            hist = [np.zeros_like(real[i, 0])] * (c["k"] - 1) + [real[i, 0]]
            h, at = h0.numpy(), None if at0 is None else at0.numpy()
            for t in range(real.shape[1] - 1):
                a = np.zeros((1, 3), np.float32)
                a[0, int(states["action"][i, t]) + 1] = 1
                feed = {"window": np.concatenate(hist[-c["k"]:])[None], "action": a, "h": h}
                if at is None:
                    frame, h = sess.run(None, feed)
                else:
                    frame, h, at = sess.run(None, {**feed, "at": at})
                got[i, t] = frame[0]
                hist.append(real[i, t + 1] if t + 1 < ctx else frame[0])
        gap = np.abs(got - want)
        out[name] = float(gap.max()) if name == "step" else float((gap[:, context:].max((2, 3, 4)) > 0.1).mean())
    return out


def _key(label):
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")      # "Data + loss" -> "data_loss"


def _scores(run_dir):
    """Free-running candle scores from the run's results.json, for the page's model notes; {} without one."""
    f = Path(run_dir) / "results.json"
    if not f.exists():
        return {}
    r = json.loads(f.read_text())
    if r.get("scoring_version") != E.SCORING_VERSION:
        return {}
    out = {name: r["scores"][f"{name}/rollout"]["candle"]["correct"] for name in ("test", "lookaway")}
    return {name: round(100 * v, 1) for name, v in out.items() if v == v}       # no NaN: it is not valid JSON


def world_spec(cfg=GameConfig(), models=(), seed=None, context=16, k=4, ch=64):
    return {
        "format": FORMAT, "seed": seed,
        "game": {**cfg.to_dict(), "cam_max": cfg.cam_max},
        "scenery": [float(f"{v:.7g}") for v in scenery(cfg).ravel()],          # (height, world_w), row by row
        "scoring": {"version": E.SCORING_VERSION, "min_hidden": E.MIN_HIDDEN, "min_mass": E.MIN_MASS,
                    "min_diff_ball": E.MIN_DIFF_BALL, "min_diff_candle": E.MIN_DIFF_CANDLE, "fill": E.FILL,
                    "spill": E.SPILL, "band": E.BAND},
        "model": {"k": k, "context": context, "memory_shape": [ch, cfg.height // 4, cfg.view_w // 4]},
        "runtime": {"version": RUNTIME, "url": CDN},
        "models": list(models),
    }


def export(runs, seed, out, cfg=GameConfig(), check_states=None, log=print):
    """Export the models of one seed and write world.json to out. Returns the spec written.

    runs: a folder, or several, holding the runs (the map memory is in runs_memory/). Every model of MODELS but
    the map memory is required; the map memory is left out, with a note, when no folder has it for this seed.
    check_states: clips to check every exported model on (with onnxruntime); None skips the check.
    """
    folders = [Path(r) for r in ([runs] if isinstance(runs, (str, Path)) else runs)]
    out = Path(out)
    (out / "world.json").unlink(missing_ok=True)            # the page shows the demo only once this export is whole
    keep = {f"{stem}_s{seed}.onnx" for _, stem in MODELS}
    for old in (out / "models").glob("*.onnx"):             # another seed's models are not left behind
        if old.name not in keep:
            old.unlink()
    models = []
    for label, stem in MODELS:
        run = f"{stem}_s{seed}"
        d = next((f / run for f in folders if (f / run / "model.pt").exists()), None)
        if d is None:
            if (label, stem) == MAP:
                log(f"{run}: not found, so the page has no map memory")
                continue
            raise SystemExit(f"missing {folders[0] / run / 'model.pt'}")
        rel = f"models/{run}.onnx"
        c = export_model(d, out / rel, cfg)
        model, _ = load_model(d, "cpu")
        h, at = start(model, c)
        entry = {"key": _key(label), "label": label, "run": run, "file": rel, "memory": bool(c["memory"]),
                 "colour": COLOURS[label], "about": ABOUT[label], "bytes": (out / rel).stat().st_size,
                 "free_running_candle_correct": _scores(d), "memory_shape": list(h.shape[1:])}
        if at is not None:
            entry["at"] = float(at[0])
        if check_states is not None:
            entry["check"] = check_export(d, out / rel, check_states, cfg, c["rollout_context"])
        models.append(entry)
        note = ""
        if "check" in entry:
            note = (f"; against PyTorch: largest gap {entry['check']['step']:.1e} on real frames, "
                    f"{100 * entry['check']['free']:.1f}% of frames visibly different on its own frames")
        log(f"{run}: {entry['bytes'] / 1e6:.2f} MB{note}")
    spec = world_spec(cfg, models, seed, c["rollout_context"], c["k"], c["ch"])
    (out / "world.json").write_text(json.dumps({**spec, "models": [{k: v for k, v in m.items() if k != "check"}
                                                                    for m in models]}, indent=1))
    return spec
