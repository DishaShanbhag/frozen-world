"""Error build-up: every model scored on real frames (teacher forced) and on its own frames (free-running).

Free-running is how the model runs as a game: it gets the first 16 real frames (the run's rollout_context),
then only what it drew itself, so a mistake stays in the picture and the next frame is built on it. Teacher
forced, it gets the real frame before every frame it draws, so a mistake never carries over.

Both modes run the same step-by-step loop (evaluate.rollout) in full precision and differ only in what the
loop is fed from frame 16 on: the real frame, or the model's own drawing of it. So frames 1 to 16 are drawn
identically in the two modes (this is checked), frame 17 is the first that can differ, and every difference
comes from the model's own frames. Each run is scored in both modes on the test and look-away sets, and two
things are kept:

    frame by frame   the mean squared pixel error of each channel (ball, candle, scenery); and for the ball
                     and the candle, ghosts: frames where the object is fully off screen but drawn solidly
                     anyway (the false alarms of evaluate.py)
    returns          every scored return of the ball and the candle, with its outcome in both modes, counted
                     by the frame it happens at

Pixel error is reported as a root mean square, in units of full brightness. It uses no brightness cut-off:
the scenery has bars from 0.32 to 0.79 bright, so counting pixels on the wrong side of 0.5 would hinge on
that cut.

Scores are compared from frame 16 on, as results.json scores free-running, so both modes cover the same
returns: teacher forced from frame 1 also has returns that free-running never scores. A return at frame 16
itself is still drawn from real frames, so it has the same outcome in both modes. Returns before frame 16
are kept only as a check.
"""

import json
import re
import warnings
from pathlib import Path

import numpy as np
import torch

from . import dataset as D, evaluate as E, game
from . import lookaway as LA
from .render import render
from .replay import ALWAYS_REAL, FIXES, MEMORY, RENAMED
from .report import load_model

GRID = [(label, f"mem{int(memory)}{stem[4:]}", memory)            # (fix, run name without "_s{seed}", memory)
        for memory in (True, False) for label, stem in FIXES]     # the 8 runs of the main grid
MODES = ("teacher_forced", "rollout")                             # the names results.json uses
SETS = ("test", "lookaway")
CHANNELS = ("ball", "candle", "scenery")                          # the order of the frame channels
SAME = 1e-6                                                       # largest error gap that counts as identical
FORMAT = 1                                                        # of the saved file; older files are scored again


def frame_bins(context, frames=64):
    """Edges of the groups of returns, by the frame they happen at: the frames before the context, then the
    8 frames from the context on (the first of them is still drawn from real frames), the next 8, the next
    16, and the rest. Edges past the end of the clip are dropped."""
    return sorted({min(e, frames) for e in (1, context, context + 8, context + 16, context + 32, frames)})


class Frames:
    """Wraps a predictor and adds up, frame by frame, how far its drawings are from the real frames."""

    def __init__(self, predict, cfg):
        self.predict, self.cfg = predict, cfg
        self.clips, self.sq, self.ghosts, self.off = 0, 0.0, {}, {}

    def __call__(self, sb, device):
        pred = self.predict(sb, device)
        p = pred.float()
        real = render(sb, self.cfg, device)[:, 1:]
        self.sq = self.sq + ((p - real) ** 2).mean((3, 4)).sum(0).double().cpu().numpy()               # (frames, 3)
        hid = game.visibility({k: v.cpu().numpy() for k, v in sb.items()}, self.cfg)
        for obj, (ch, _) in E.OBJECTS.items():
            solid = ((p[:, :, ch] >= E.FILL).sum((-1, -2)) >= 2).cpu().numpy()                      # as evaluate.py
            off = hid[f"{obj}_hid"][:, 1:]
            self.ghosts[obj] = self.ghosts.get(obj, 0) + (solid & off).sum(0)
            self.off[obj] = self.off.get(obj, 0) + off.sum(0)
        self.clips += len(p)
        return pred


def _round(a):
    return [float(f"{x:.4g}") for x in np.asarray(a, dtype=float)]


def _pairs(a, b, bins):
    """Returns grouped by frame: in each group, how many had each outcome teacher forced (rows) and free-running
    (columns)."""
    cells = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (a["t"] >= lo) & (a["t"] < hi)
        if m.any():
            cells.append({"frames": f"{lo}-{hi - 1}", "from": int(lo), "to": int(hi - 1), "events": int(m.sum()),
                          "pairs": [[int((m & (a["outcome"] == o) & (b["outcome"] == q)).sum()) for q in E.OUTCOMES]
                                    for o in E.OUTCOMES]})
    return cells


@torch.no_grad()
def score_set(predicts, states, cfg, device="cpu", batch=250, context=16):
    """Score two predictors {"teacher_forced": ..., "rollout": ...} on one set: per-frame errors and paired returns."""
    res, rec = {}, {}
    for mode in MODES:
        rec[mode] = Frames(predicts[mode], cfg)
        res[mode], _ = E.evaluate(rec[mode], states, cfg, device, batch=batch, min_t=1)
    a, b = res["teacher_forced"], res["rollout"]
    for obj in E.OBJECTS:                                       # which returns are scored depends only on the game
        assert np.array_equal(a[obj]["clip"], b[obj]["clip"]) and np.array_equal(a[obj]["t"], b[obj]["t"])
    T = rec["rollout"].sq.shape[0] + 1
    bins = frame_bins(context, T)
    before = slice(0, context)                                  # frames 1 .. context: drawn from real frames in both modes
    sq = {m: rec[m].sq / rec[m].clips for m in MODES}
    gap = np.abs(sq["teacher_forced"][before] - sq["rollout"][before]).max() if context > 0 else 0.0
    differ = sum(int((a[o]["outcome"][a[o]["t"] <= context] != b[o]["outcome"][b[o]["t"] <= context]).sum())
                 for o in E.OBJECTS)
    return {
        "clips": rec["rollout"].clips, "context": context,
        "frames": {m: {"mse": {c: _round(sq[m][:, i]) for i, c in enumerate(CHANNELS)},
                       "ghosts": {o: [int(x) for x in rec[m].ghosts[o]] for o in E.OBJECTS}} for m in MODES},
        "off": {o: [int(x) for x in rec["rollout"].off[o]] for o in E.OBJECTS},
        "returns": {o: _pairs(a[o], b[o], bins) for o in E.OBJECTS},
        "check": {"error_gap_before": float(gap), "returns_differ_before": differ},
    }


def predictors(model, cfg, context, device):
    """Both modes on the same step-by-step loop: teacher forced is a rollout that never switches to its own frames.

    Returns ({mode: predict}, device to score on, batch size), as lookaway.predictor does.
    """
    out = {}
    for mode in MODES:
        out[mode], score_on, batch = LA.predictor(model, cfg, "rollout", context if mode == "rollout" else ALWAYS_REAL,
                                                  device)
    return out, score_on, batch


def score_run(run_dir, data, todo, device="cpu"):
    """Score one run on each set in todo. data maps a set name to (states, cfg)."""
    device = torch.device(device)
    model, c = load_model(run_dir, device)
    out = {}
    for name in todo:
        states, cfg = data[name]
        predicts, score_on, batch = predictors(model, cfg, c["rollout_context"], device)
        out[name] = score_set(predicts, states, cfg, score_on, batch, c["rollout_context"])
    return out


def _where(device):
    """Where a run was scored. On CUDA, PyTorch runs convolutions in TF32 on GPUs that have it (A100 and newer)
    unless told otherwise."""
    if device.type != "cuda":
        return f"{device.type}, float32"
    try:
        with warnings.catch_warnings():                         # reading the flag must not warn, or fail where
            warnings.simplefilter("ignore")                     # warnings are errors
            allowed = getattr(torch.backends.cudnn, "allow_tf32", False)
        tf32 = allowed and torch.cuda.get_device_capability(device)[0] >= 8
        return f"cuda ({torch.cuda.get_device_name(device)}), float32{', TF32 convolutions' if tf32 else ''}"
    except Exception:                                           # a note for the record must never stop the scoring
        return "cuda, float32"


def _dump(saved):
    """JSON with one key per line but each list of numbers on one line, so the file stays small and diffs stay readable."""
    one_line = lambda m: "[" + ", ".join(x.strip() for x in m.group(0)[1:-1].split(",") if x.strip()) + "]"
    return re.sub(r"\[[-0-9.eE+,\s]*\]", one_line, json.dumps(saved, indent=1))


def _write(out_file, saved):
    """Write next to the file, then swap it in: a pass stopped mid-write leaves the last complete file."""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    part = out_file.with_name(out_file.name + ".part")
    part.write_text(_dump(saved))
    part.replace(out_file)


def collect(runs, data_dir, out_file, seeds=(0, 1, 2), device=None, log=print):
    """Score every grid run of every seed found under runs; out_file is reused, so finished runs are skipped.

    Only model.pt and config.json are needed. Returns the contents of out_file.
    """
    out_file = Path(out_file)
    saved = json.loads(out_file.read_text()) if out_file.exists() else {}
    if (saved.get("scoring_version"), saved.get("format")) != (E.SCORING_VERSION, FORMAT):
        saved = {"scoring_version": E.SCORING_VERSION, "format": FORMAT, "channels": list(CHANNELS),
                 "outcomes": list(E.OUTCOMES), "pairs": "rows: outcome teacher forced; columns: free-running",
                 "runs": {}}
    for rec in saved["runs"].values():                     # results saved under the earlier model names
        rec["fix"] = RENAMED.get(rec["fix"], rec["fix"])
    data = {}
    for seed in seeds:
        for label, stem, memory in GRID:
            d = Path(runs) / f"{stem}_s{seed}"
            if not ((d / "model.pt").exists() and (d / "config.json").exists()):
                continue
            rec = saved["runs"].setdefault(d.name, {"fix": label, "memory": memory, "seed": seed, "sets": {}})
            todo = [s for s in SETS if s not in rec["sets"]]
            if not todo:
                continue
            for s in set(todo) - set(data):
                states, cfg, _ = D.load(Path(data_dir) / f"{s}.npz")
                data[s] = (states, cfg)
            dev = torch.device(device or LA.best_device())
            where = _where(dev)
            log(f"{d.name}: scoring {', '.join(todo)}, teacher forced and free-running, on {where}")
            rec["sets"].update(score_run(d, data, todo, dev))
            rec["scored_on"] = where
            _write(out_file, saved)                                # after every run, so a stopped pass resumes
    return saved


# ----------------------------------------------------------------------------
# Reading the saved scores
# ----------------------------------------------------------------------------

def _shares(counts):
    n = counts.sum()
    return {o: float(v / n) if n else float("nan") for o, v in zip(E.OUTCOMES, counts)}


def returns(score, obj="candle", start=None):
    """Returns from frame `start` on (default: the context, the first frame a free-running model is never shown,
    so both modes cover the same returns): their number, the outcome shares in each mode, and "kept", the share
    of returns drawn correctly teacher forced that stay correct free-running. start=1 counts every return;
    start must be where a group of returns begins (frame_bins)."""
    start = score["context"] if start is None else start
    assert start in frame_bins(score["context"]), f"returns are grouped by frame_bins; {start} is not where a group starts"
    cells = [c for c in score["returns"][obj] if c["from"] >= start]
    pairs = np.sum([c["pairs"] for c in cells], axis=0) if cells else np.zeros((len(E.OUTCOMES),) * 2, dtype=int)
    i = E.OUTCOMES.index("correct")
    tf = pairs.sum(1)
    return {"events": int(pairs.sum()), "teacher_forced": _shares(tf), "rollout": _shares(pairs.sum(0)),
            "kept": float(pairs[i, i] / tf[i]) if tf[i] else float("nan")}


def by_frame(score, obj="candle"):
    """{frames: returns()} for each group of returns from the context on, by the frame they happen at."""
    return {c["frames"]: returns({**score, "returns": {obj: [c]}}, obj, c["from"])
            for c in score["returns"][obj] if c["from"] >= score["context"]}


def curve(score, mode, what="rms", key=None):
    """One value per frame (1 .. 63; index i is frame i + 1). "rms": the root mean squared pixel error over the
    three channels, in units of full brightness. "mse": the mean squared error of channel `key`. "ghosts": the
    share of frames with object `key` fully off screen that draw it anyway (NaN where it is never off screen)."""
    f = score["frames"][mode]
    if what == "ghosts":
        off = np.asarray(score["off"][key], dtype=float)
        return np.where(off > 0, np.asarray(f["ghosts"][key]) / np.maximum(off, 1), np.nan)
    if what == "rms":
        return np.sqrt(np.mean([f["mse"][c] for c in CHANNELS], axis=0))
    return np.asarray(f[what][key], dtype=float)


def false_alarm(score, mode, obj, start=1):
    """Ghosts over all frames from `start` on, as evaluate.py counts false alarms."""
    ghosts, off = np.asarray(score["frames"][mode]["ghosts"][obj]), np.asarray(score["off"][obj])
    first = max(start - 1, 0)                                   # index i is frame i + 1
    return float(ghosts[first:].sum() / max(off[first:].sum(), 1))


def pixel_error(score, mode, start=None):
    """Root mean squared pixel error over the three channels and the frames from `start` (default: the context) on."""
    start = score["context"] if start is None else start
    return float(np.sqrt(np.mean([score["frames"][mode]["mse"][c][max(start - 1, 0):] for c in CHANNELS])))


def _ordered(saved):
    order = {(label, memory): i for i, (label, _, memory) in enumerate(GRID)}
    return sorted(saved["runs"].items(), key=lambda kv: (order[(kv[1]["fix"], kv[1]["memory"])], kv[1]["seed"]))


def table(saved, name="test", obj="candle"):
    """Rows for print_rows: one per run, teacher forced -> free-running on the same returns, from the context on.
    Ghosts and pixel error (root mean squared, % of full brightness) are over the same frames."""
    pct = lambda x: "-" if np.isnan(x) else f"{100 * x:.0f}%"
    pair = lambda a, b: f"{pct(a)} -> {pct(b)}"
    rows = []
    for run, rec in _ordered(saved):
        s = rec["sets"].get(name)
        if not s:
            continue
        r = returns(s, obj)
        rows.append({"model": rec["fix"], "memory": "on" if rec["memory"] else "off", "seed": rec["seed"],
                     f"{obj} returns": r["events"],
                     "correct": pair(r["teacher_forced"]["correct"], r["rollout"]["correct"]),
                     "kept": pct(r["kept"]),
                     "frozen": pair(r["teacher_forced"]["frozen"], r["rollout"]["frozen"]),
                     "missing": pair(r["teacher_forced"]["missing"], r["rollout"]["missing"]),
                     "wrong": pair(r["teacher_forced"]["wrong"], r["rollout"]["wrong"]),
                     f"{obj} ghosts": pair(*(false_alarm(s, m, obj, s["context"]) for m in MODES)),
                     "pixel error": " -> ".join(f"{100 * pixel_error(s, m):.1f}%" for m in MODES)})
    return rows


def mixed(saved):
    """The sets whose runs were not all scored on the same clips and returns, as happens when the data is rebuilt
    between passes. Their scores cannot be averaged or drawn together; should be empty."""
    out = []
    for name in SETS:
        seen = {json.dumps([s["clips"], s["context"], [[(c["frames"], c["events"]) for c in s["returns"][o]]
                                                       for o in E.OBJECTS]])
                for rec in saved["runs"].values() for s in [rec["sets"].get(name)] if s}
        if len(seen) > 1:
            out.append(name)
    return out


def same_before(saved):
    """(run, set) for every score whose two modes are not identical up to the context; should be empty."""
    return [(run, name) for run, rec in saved["runs"].items() for name, s in rec["sets"].items()
            if s["check"]["error_gap_before"] > SAME or s["check"]["returns_differ_before"]]


def check_against_results(saved, runs, tol=0.01):
    """Compare with each run's results.json (same scoring version only), which training scored on its own GPU.

    Free-running from the context on is compared with results.json's rollout scores, and teacher forced from
    frame 1 with its teacher-forced scores: the returns, the outcome shares and the false alarms.
    Returns (compared, worst share gap, worst error gap, off). The worst error gap is the largest relative gap in
    any channel's mean squared error (over all frames, as results.json has it); it is reported, not judged. off
    lists (run, what, here, there) for every score whose returns differ or whose outcome shares or false-alarm
    rate are off by more than tol, with the share that differs most. A few returns at the brightness threshold
    can flip with the GPU, the precision and the pass (training scored teacher forcing in one whole-clip pass,
    in bfloat16 where the GPU has it), so a gap of a return or two is normal, and it is over 1 point where few
    returns are scored (109 ball returns on the look-away set).
    """
    compared, worst, worst_mse, off = 0, 0.0, 0.0, []
    for run, rec in saved["runs"].items():
        f = Path(runs) / run / "results.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        if r.get("scoring_version") != E.SCORING_VERSION:
            continue
        for name, s in rec["sets"].items():
            for mode, start in (("teacher_forced", 1), ("rollout", s["context"])):
                there = r["scores"][f"{name}/{mode}"]
                compared += 1
                for c, v in there["pixel_mse"].items():
                    here = float(np.mean(s["frames"][mode]["mse"][c]))
                    worst_mse = max(worst_mse, abs(here / v - 1) if v else abs(here))
                for obj in E.OBJECTS:
                    mine, theirs = returns(s, obj, start), there[obj]
                    shares = {o: (mine[mode][o], theirs[o]) for o in E.OUTCOMES} if mine["events"] else {}
                    shares["ghosts"] = (false_alarm(s, mode, obj, start), theirs["false_alarm"])
                    what, (a, b) = max(shares.items(), key=lambda kv: abs(kv[1][0] - kv[1][1]))
                    worst = max(worst, abs(a - b))
                    if mine["events"] != theirs["events"] or abs(a - b) > tol:
                        n = "" if what == "ghosts" else f", {round(abs(a - b) * mine['events'])} of {mine['events']} returns"
                        off.append((run, f"{name}/{mode} {obj}",
                                    f"{mine['events']} returns, {what} {100 * a:.1f}%",
                                    f"{theirs['events']} returns, {what} {100 * b:.1f}%{n}"))
    return compared, worst, worst_mse, off


# ----------------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------------

STYLE = {"rollout": dict(lw=2, ls="-"), "teacher_forced": dict(lw=1.2, ls=(0, (4, 3)))}
KEY = "#a3a3a3"                          # legend samples of the two line styles: lighter than memory off's grey
WORDS = {"rollout": "free-running: own frames", "teacher_forced": "teacher forced: real frames"}


def _series(run, rec):
    """The look-away figure's name for a run, which picks its colour and marker; None for runs the figure leaves out."""
    if rec["memory"]:
        return rec["fix"]
    return MEMORY[0][0] if run.rsplit("_s", 1)[0] == MEMORY[0][1] else None


def _groups(saved, name):
    """{series: [one score per seed]} for one set, in the order of lookaway.SERIES."""
    out = {}
    for run, rec in _ordered(saved):
        n = _series(run, rec)
        if n and name in rec["sets"]:
            out.setdefault(n, []).append(rec["sets"][name])
    return {n: out[n] for n in LA.SERIES if n in out}


def _context_line(ax, context):
    ax.axvline(context, color=LA.INK2, lw=0.8, ls=(0, (1, 2)), zorder=1)
    ax.text(context + 1, 1.0, "on its own\nfrom here", transform=ax.get_xaxis_transform(), fontsize=6.3,
            color=LA.INK2, va="top", linespacing=1.2)


def _by_frame_panel(ax, groups, value, title, subtitle):
    """A value per frame, a line per model and mode (mean of seeds)."""
    from matplotlib.ticker import PercentFormatter
    for n, scores in groups.items():
        color, _ = LA.SERIES[n]
        for mode in ("teacher_forced", "rollout"):
            v = np.array([value(s, mode) for s in scores], dtype=float)
            has = ~np.isnan(v)                                  # ghosts have no value where the object is never off screen
            y = 100 * np.where(has.any(0), np.where(has, v, 0).sum(0) / np.maximum(has.sum(0), 1), np.nan)
            ax.plot(np.arange(1, len(y) + 1), y, color=color, solid_capstyle="round", zorder=3, **STYLE[mode])
    context = next(iter(groups.values()))[0]["context"]
    _context_line(ax, context)
    ax.set_xlim(0, 64)
    ax.set_xticks([1, 16, 32, 48, 63])
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_xlabel("frame")
    ax.set_title(title, loc="left", fontweight="bold", pad=LA.TITLE_PAD)
    ax.text(0, 1.035, subtitle, transform=ax.transAxes, fontsize=7, color=LA.INK2)


def _returns_panel(ax, sets, obj="candle"):
    """Returns drawn correctly by the frame they happen at, one group of points per set: a line per model and
    mode (mean of seeds), and a dot per seed on the free-running lines."""
    x0, ticks = 0, []
    for word, groups in sets:
        if not groups:
            continue
        labels = list(by_frame(next(iter(groups.values()))[0], obj))
        x = x0 + np.arange(len(labels))
        for n, scores in groups.items():
            color, marker = LA.SERIES[n]
            for mode in ("teacher_forced", "rollout"):
                per_seed = np.array([[100 * by_frame(s, obj)[f][mode]["correct"] for f in labels] for s in scores])
                ax.plot(x, per_seed.mean(0), color=color, marker=marker, ms=6.5 if mode == "rollout" else 5,
                        mec="white", mew=1.2, zorder=3, **STYLE[mode])
                if len(scores) > 1 and mode == "rollout":                  # each seed, on the solid lines
                    for y in per_seed:
                        ax.scatter(x, y, s=9, color=color, alpha=0.55, linewidths=0, zorder=4)
        ticks += [(p, f.replace("-", "–")) for p, f in zip(x, labels)]
        ax.annotate(word, (x0 + (len(labels) - 1) / 2, 0), xycoords=("data", "axes fraction"), xytext=(0, -15),
                    textcoords="offset points", ha="center", va="top", fontsize=6.8, color=LA.INK2)
        x0 += len(labels) + 0.8
    ax.set_xticks([p for p, _ in ticks], [t for _, t in ticks], fontsize=6.3)
    ax.set_xlim(-0.4, x0 - 1.4)
    LA._percent_axis(ax)
    ax.set_xlabel(f"frame the {obj} comes back", labelpad=15)
    ax.set_title(f"{obj.capitalize()} returns correct", loc="left", fontweight="bold", pad=LA.TITLE_PAD)
    ax.text(0, 1.035, "the same returns both ways", transform=ax.transAxes, fontsize=7, color=LA.INK2)


def _seed_note(saved, sets=SETS):
    """Which seeds the figure shows: only runs that are drawn and scored on one of the sets count."""
    names = [str(x) for x in sorted({rec["seed"] for run, rec in saved["runs"].items()
                                     if _series(run, rec) and any(n in rec["sets"] for n in sets)})]
    return f"seed {names[0]}" if len(names) == 1 else f"mean of seeds {', '.join(names[:-1])} and {names[-1]}"


def figure(saved, out, name="test"):
    """How errors build up once a model runs on its own frames: pixel error and ghost balls frame by frame on
    one set, and candle returns drawn correctly by the frame they happen at on both sets, teacher forced and
    free-running.

    Writes out (PNG) and the same name as PDF. Returns the path, or None when no run the figure shows is scored.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    if mixed(saved):
        raise ValueError(f"runs were scored on different data ({', '.join(mixed(saved))}); delete the saved file "
                         "and score again")
    groups = _groups(saved, name)
    if not groups:
        return None
    with plt.rc_context(LA.RC):
        fig, ax = plt.subplots(1, 3, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1, 1, 1.45]})
        where = "test set" if name == "test" else "look-away set"
        _by_frame_panel(ax[0], groups, lambda s, m: curve(s, m, "rms"),
                        "Pixel error", f"{where}, RMS, % of full brightness")
        _by_frame_panel(ax[1], groups, lambda s, m: curve(s, m, "ghosts", "ball"),
                        "Ghost balls", f"{where}, ball off screen but drawn")
        both = [("test set", _groups(saved, "test")), ("look-away set", _groups(saved, "lookaway"))]
        _returns_panel(ax[2], both)
        keys = [Line2D([], [], color=LA.SERIES[n][0], marker=LA.SERIES[n][1], ms=5.5, mec="white", mew=1, lw=2, label=n)
                for n in groups]
        keys += [Line2D([], [], color=KEY, label=WORDS[m], **STYLE[m]) for m in ("rollout", "teacher_forced")]
        fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.005, 1.0), ncols=len(keys), frameon=False,
                   handlelength=1.5, columnspacing=0.7, handletextpad=0.4)
        multi = any(len(scores) > 1 for _, g in both for scores in g.values())
        fig.text(0.995, 0.006, _seed_note(saved) + (", with a dot per seed on the solid lines" if multi else ""),
                 ha="right", va="bottom", fontsize=6.3, color=LA.INK2)
        fig.subplots_adjust(left=0.065, right=0.995, top=0.78, bottom=0.2, wspace=0.27)
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=220)
        fig.savefig(out.with_suffix(".pdf"), metadata={"CreationDate": None})      # no timestamp: same bytes on every run
        plt.close(fig)
    return out
