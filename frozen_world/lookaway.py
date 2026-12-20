"""How long does the memory last? Candle returns scored by how long the candle was out of view.

Each run is scored once on the scripted look-away set and once on the test set, with the
same scoring as training. Every scored candle return is then counted by its outcome, by the
frames since the candle was last seen, and by the candle's burn rate.

Burn rate matters because a return is only scored when the candle visibly changed while
hidden (by 2 px or more) and has not burned out. So the scored candles are not the same at
every length: after 4 frames away only fast-burning candles have changed enough, and after
24 many fast-burning ones have burned out. Slow-burning candles (0.25 px per frame) are
scored at nearly every length from 8 frames away, so they are the like-for-like group and
the default for the curves. Fast-burning candles are kept as a second group.

    look-away set   camera watches the candle, turns away for 4, 8, ... 24 frames, turns back;
                    the candle is back exactly (frames away + 2) frames after it was last seen
    test set        random camera; returns grouped into the bins of evaluate.GAP_BINS

Two more numbers are kept for every group of returns, because the split between correct and
frozen depends on the scoring's brightness cut-off (evaluate.FILL) when a candle is drawn at a
height between the true one and the last-seen one:

    drawn height    how tall the model draws the candle, from 0 (the true height) to 1 (as tall
                    as when last seen), wherever it paints anything; no cut-off involved
    other cut-offs  the outcome counts if a region counted as drawn at 0.4 or at 0.6
"""

import json
from pathlib import Path

import numpy as np
import torch

from . import dataset as D, evaluate as E
from .render import render
from .replay import FIXES, MEMORY, RENAMED
from .report import load_model
from .train import _amp_dtype

MODELS = [*FIXES, MEMORY[0]]            # (label, run name without its "_s{seed}" suffix)
SLOW, FAST = 0.25, 0.5                  # candle burn rates, px per frame
SETS = ("lookaway", "test")
MODES = ("teacher_forced", "rollout")
CUTOFFS = (0.4, 0.6)                    # other brightness cut-offs the outcomes are also counted at
TRACE = 0.05                            # mean brightness inside the true candle that counts as painting something
FORMAT = 2                              # of the saved file; older files are scored again


class Keep:
    """Wraps a predictor and keeps what it draws for one object at every return of that object.

    evaluate() calls the predictor batch by batch, in order, so the clip offset is counted here.
    """

    def __init__(self, predict, states, cfg, obj="candle", min_t=1):
        self.predict, self.states, self.cfg, self.obj, self.ch = predict, states, cfg, obj, E.OBJECTS[obj][0]
        ev = E.find_events(states, cfg, obj)
        self.ev = {k: v[ev["t"] >= min_t] for k, v in ev.items()}
        self.at = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(self.ev["clip"], self.ev["t"]))}
        self.frames, self.done = [], 0

    def __call__(self, sb, device):
        pred = self.predict(sb, device)
        m = (self.ev["clip"] >= self.done) & (self.ev["clip"] < self.done + len(pred))
        clip, t = torch.as_tensor(self.ev["clip"][m] - self.done), torch.as_tensor(self.ev["t"][m] - 1)
        self.frames.append(pred[clip, t, self.ch].float().cpu())
        self.done += len(pred)
        return pred

    def drawings(self, r):
        """(drawn, true, last seen) object channel, each (N, H, W), at the scored returns r from evaluate."""
        i = np.array([self.at[(int(c), int(t))] for c, t in zip(r["clip"], r["t"])], dtype=np.int64)
        if not len(i):
            return None
        ev = {k: v[i] for k, v in self.ev.items()}
        tru = render(E._event_frames(self.states, ev, self.obj, "true"), self.cfg)[:, 0, self.ch]
        frz = render(E._event_frames(self.states, ev, self.obj, "frozen"), self.cfg)[:, 0, self.ch]
        return torch.cat(self.frames)[torch.as_tensor(i)], tru, frz


def drawn_height(p, tru, frz):
    """Per return: the mean brightness painted inside the true candle, and how tall the candle is drawn.

    Height runs from 0 (the drawing stops at the true height) to 1 (as tall as when last seen), measured
    against the two renderings themselves, so true frames give 0 and a frozen world gives 1. It uses no
    brightness cut-off. NaN where less than TRACE is painted.
    """
    T, Fz = tru >= 0.5, frz >= 0.5
    top = Fz & ~T                                           # the part only the last-seen candle has
    mean = lambda x, m: (x * m).sum((1, 2)) / m.sum((1, 2)).clamp_min(1)
    ratio = lambda x: mean(x, top) / mean(x, T).clamp_min(1e-6)
    body, a, a0, a1 = mean(p, T), ratio(p), ratio(tru), ratio(frz)
    height = ((a - a0) / (a1 - a0).clamp_min(1e-6)).clamp(0, 1)
    height[body < TRACE] = float("nan")
    return body.numpy(), height.numpy()


def outcomes_at(p, tru, frz, fill):
    """Each return's outcome if a region counted as drawn at brightness `fill` (the scoring uses evaluate.FILL)."""
    saved_fill = E.FILL
    E.FILL = fill
    try:
        return E.classify_regions(p, tru, frz)[0]
    finally:
        E.FILL = saved_fill


def tally(res, states, bins=None, obj="candle", drawings=None):
    """Outcome counts of the scored returns, by frames since last seen and by burn rate.

    bins=None groups by the exact number of frames (the look-away set has six); otherwise
    by the edges given, e.g. evaluate.GAP_BINS. Returns one dict per non-empty group.
    With drawings (from Keep.drawings) each group also gets: traces (returns where something is
    painted), height_sum (drawn height summed over the traces), brightness_sum (over all returns)
    and at[cut-off] (the outcome counts at each of CUTOFFS).
    """
    r = res[obj]
    gap, burn = np.asarray(r["gap"]), np.asarray(states["burn_rate"])[r["clip"]]
    if drawings is not None:
        body, height = drawn_height(*drawings)
        other = {f"{f:g}": outcomes_at(*drawings, f) for f in CUTOFFS}
    if bins is None:
        groups = [(str(int(g)), int(g), int(g), gap == g) for g in np.unique(gap)]
    else:
        groups = [(f"{lo}-{hi - 1}", lo, hi - 1, (gap >= lo) & (gap < hi)) for lo, hi in zip(bins[:-1], bins[1:])]
    cells = []
    for label, lo, hi, m in groups:
        for b in np.unique(burn):
            mm = m & (burn == b)
            if not mm.any():
                continue
            cells.append({"since_seen": label, "from": lo, "to": hi, "burn": float(b), "events": int(mm.sum()),
                          **{o: int((r["outcome"][mm] == o).sum()) for o in E.OUTCOMES}})
            if drawings is not None:
                seen = ~np.isnan(height[mm])
                cells[-1].update(traces=int(seen.sum()), height_sum=float(height[mm][seen].sum()),
                                 brightness_sum=float(body[mm].sum()),
                                 at={f: {o: int((out[mm] == o).sum()) for o in E.OUTCOMES} for f, out in other.items()})
    return cells


def best_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def predictor(model, cfg, mode, context, device):
    """(predict, device to score on, batch size) for a model that sits on `device`.

    On CUDA this is exactly what training's scoring uses. Elsewhere teacher forcing is computed
    step by step (a rollout that never switches to its own frames): the same predictions up to
    rounding, several times faster and lighter than the whole-clip pass without a big GPU. On
    Apple's GPU the model runs there but scoring stays on the CPU, because scoring needs float64.
    """
    if mode == "rollout":
        inner, batch = E.rollout(model, cfg, context), 250
    elif device.type == "cuda":
        inner, batch = E.teacher_forced(model, cfg, _amp_dtype(device)), 32
    else:
        inner, batch = E.rollout(model, cfg, context=10 ** 9), 250
    if device.type != "mps":
        return inner, device, batch
    return (lambda sb, _: inner({k: v.to(device) for k, v in sb.items()}, device).cpu()), torch.device("cpu"), batch


@torch.no_grad()
def score_run(run_dir, data, todo, device="cpu"):
    """Score one run on each (set, mode) in todo. data maps a set name to (states, cfg)."""
    device = torch.device(device)
    model, c = load_model(run_dir, device)
    out = {}
    for name, mode in todo:
        states, cfg = data[name]
        pred, score_on, batch = predictor(model, cfg, mode, c["rollout_context"], device)
        min_t = c["rollout_context"] if mode == "rollout" else 1     # as in training: only frames the model generated
        keep = Keep(pred, states, cfg, "candle", min_t)
        res, _ = E.evaluate(keep, states, cfg, score_on, batch=batch, min_t=min_t)
        cells = tally(res, states, None if name == "lookaway" else E.GAP_BINS, drawings=keep.drawings(res["candle"]))
        out[f"{name}/{mode}"] = {"false_alarm": float(res["candle"]["false_alarm"]), "cells": cells}
    return out


def collect(runs, data_dir, out_file, seeds=(0, 1, 2), modes=("teacher_forced",), device=None, log=print):
    """Score every model of every seed found under runs; out_file is reused, so finished runs are skipped.

    Only model.pt and config.json are needed, so runs whose results.json has an older scoring
    version are scored here with the current one. Returns the contents of out_file.
    """
    out_file = Path(out_file)
    saved = json.loads(out_file.read_text()) if out_file.exists() else {}
    if (saved.get("scoring_version"), saved.get("format")) != (E.SCORING_VERSION, FORMAT):
        saved = {"scoring_version": E.SCORING_VERSION, "format": FORMAT, "runs": {}}
    for rec in saved["runs"].values():                     # results saved under the earlier model names
        rec["label"] = RENAMED.get(rec["label"], rec["label"])
    data = {}
    for seed in seeds:
        for label, stem in MODELS:
            d = Path(runs) / f"{stem}_s{seed}"
            if not ((d / "model.pt").exists() and (d / "config.json").exists()):
                continue
            rec = saved["runs"].setdefault(d.name, {"label": label, "seed": seed, "scores": {}})
            todo = [(s, m) for s in SETS for m in modes if f"{s}/{m}" not in rec["scores"]]
            if not todo:
                continue
            for s in {s for s, _ in todo} - set(data):
                states, cfg, _ = D.load(Path(data_dir) / f"{s}.npz")
                data[s] = (states, cfg)
            log(f"{d.name}: scoring {', '.join(f'{s}/{m}' for s, m in todo)}")
            dev = torch.device(device or best_device())
            rec["scores"].update(score_run(d, data, todo, dev))
            rec["scored_on"] = f"{dev.type}, {'bfloat16' if _amp_dtype(dev) else 'float32'}"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(json.dumps(saved, indent=1))        # after every run, so a stopped pass resumes
    return saved


# ----------------------------------------------------------------------------
# Reading the saved counts
# ----------------------------------------------------------------------------

def _pool(cells):
    """One group from several cells: shares of each outcome, plus the drawn-height numbers when present."""
    n = sum(c["events"] for c in cells)
    g = {"events": n, **{o: sum(c[o] for c in cells) / n for o in E.OUTCOMES}}
    if all("traces" in c for c in cells):
        traces = sum(c["traces"] for c in cells)
        g.update(traces=traces, brightness=sum(c["brightness_sum"] for c in cells) / n,
                 height=sum(c["height_sum"] for c in cells) / traces if traces else float("nan"),
                 at={f: {o: sum(c["at"][f][o] for c in cells) / n for o in E.OUTCOMES} for f in cells[0]["at"]})
    return g


def shares(score, burn=None, pooled=False):
    """{since_seen: {"events": n, outcome: share, ...}} for one saved score, over the chosen burn rates.

    pooled=True gives one group for all lengths together instead.
    """
    keep = [c for c in score["cells"] if burn is None or c["burn"] in np.atleast_1d(burn)]
    if pooled:
        return _pool(keep) if keep else None
    return {x: _pool([c for c in keep if c["since_seen"] == x]) for x in dict.fromkeys(c["since_seen"] for c in keep)}


def by_model(saved, key, burn=None):
    """{label: {seed: shares}} for one "set/mode" key, in the order of MODELS, whatever order the runs were scored in."""
    out = {label: {} for label, _ in MODELS}
    for rec in saved["runs"].values():
        if key in rec["scores"]:
            out[rec["label"]][rec["seed"]] = shares(rec["scores"][key], burn)
    return {label: dict(sorted(per_seed.items())) for label, per_seed in out.items() if per_seed}     # seeds in order


def table(saved, key, burn=None, outcome="correct"):
    """Rows for print_rows: one per model and seed, % of returns with that outcome at each length.

    outcome="height" gives the drawn height (0 true, 1 as last seen) and the traces it is averaged over.
    """
    def cell(v):
        if outcome == "height":
            return f"{v['height']:.2f} of {v['traces']}" if v["traces"] else "nothing drawn"
        return f"{100 * v[outcome]:.0f}% of {v['events']}"
    rows = []
    for label, per_seed in by_model(saved, key, burn).items():
        for seed, sh in sorted(per_seed.items()):
            rows.append({"model": label, "seed": seed, **{x: cell(v) for x, v in sh.items()}})
    return rows


def cutoff_table(saved, key, burn=None):
    """Rows for print_rows: per model and seed, correct / frozen / missing (%) at each brightness cut-off, all lengths."""
    rows = []
    order = [label for label, _ in MODELS]
    for rec in sorted(saved["runs"].values(), key=lambda r: (order.index(r["label"]), r["seed"])):
        g = shares(rec["scores"][key], burn, pooled=True) if key in rec["scores"] else None
        if not g or "at" not in g:
            continue
        at = {**g["at"], f"{E.FILL:g}": g}
        rows.append({"model": rec["label"], "seed": rec["seed"], "returns": g["events"],
                     **{f"at {f}": " / ".join(f"{100 * at[f][o]:.0f}" for o in ("correct", "frozen", "missing"))
                        for f in sorted(at, key=float)}})
    return rows


def check_against_results(saved, runs, tol=0.01):
    """Compare each run's returns and outcome shares with its results.json (same scoring version only).

    Returns (compared, worst, off): how many scores were compared, the largest gap in any outcome
    share, and (name, key, here, in results.json) for every score whose returns differ or whose
    correct share is off by more than tol. A few returns at the brightness threshold can flip
    between GPUs and precisions, so small gaps are normal when the two were scored on different ones.
    """
    compared, worst, off = 0, 0.0, []
    for name, rec in saved["runs"].items():
        f = Path(runs) / name / "results.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        if r.get("scoring_version") != E.SCORING_VERSION:
            continue
        for key, score in rec["scores"].items():
            n = sum(c["events"] for c in score["cells"])
            here = {o: sum(c[o] for c in score["cells"]) / max(n, 1) for o in E.OUTCOMES}
            there = r["scores"][key]["candle"]
            compared += 1
            worst = max(worst, *(abs(here[o] - there[o]) for o in E.OUTCOMES))
            if n != there["events"] or abs(here["correct"] - there["correct"]) > tol:
                off.append((name, key, f"{100 * here['correct']:.1f}% of {n}",
                            f"{100 * there['correct']:.1f}% of {there['events']}"))
    return compared, worst, off


# ----------------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------------

# Colour and marker follow the model, in every panel. Memory off is the baseline, so it is grey.
SERIES = {"Baseline": ("#257de0", "o"), "Return data": ("#f47230", "s"), "Tracking loss": ("#00b894", "^"),
          "Data + loss": ("#f2a600", "D"), "Memory off": ("#666666", "X")}
INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TITLE_PAD = 15                           # room under each panel title for its subtitle or legend
RC = {"font.size": 7.5, "axes.titlesize": 8.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
      "legend.fontsize": 7, "axes.edgecolor": BASE, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
      "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
      "xtick.major.size": 0, "ytick.major.size": 0, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
      "grid.linewidth": 0.6, "axes.axisbelow": True, "pdf.fonttype": 42}


def _order(groups):
    """Every frames-since-seen label present, shortest first."""
    return sorted({x for g in groups for per_seed in g.values() for sh in per_seed.values() for x in sh},
                  key=lambda s: int(s.split("-")[0]))


def _mean(per_seed, x, outcome="correct"):
    v = [sh[x][outcome] for sh in per_seed.values() if x in sh]
    return 100 * float(np.mean(v)) if v else float("nan")


def _events(group, labels):
    """Scored returns at each label (they do not depend on the model)."""
    sh = next(iter(next(iter(group.values())).values())) if group else {}
    return [sh[x]["events"] for x in labels if x in sh]


def _percent_axis(ax, ylabel=None):
    ax.set_ylim(-3, 103)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    if ylabel:
        ax.set_ylabel(ylabel)


def _curves(ax, saved, key, title, subtitle, numeric):
    """% of returns drawn correctly against frames since last seen: a line per model (mean of seeds), a dot per seed."""
    slow, fast = by_model(saved, key, SLOW), by_model(saved, key, FAST)
    labels = _order((slow, fast))
    pos = {x: (int(x) if numeric else i) for i, x in enumerate(labels)}
    def height(n):                                             # mean of the model's slow-burning line; -1 if it has none
        v = [_mean(slow[n], x) for x in labels if any(x in sh for sh in slow[n].values())]
        return float(np.mean(v)) if v else -1.0
    for rank, name in enumerate(sorted((n for n in SERIES if n in slow), key=height)):       # lowest first, so the
        color, marker = SERIES[name]                                                         # higher lines stay visible
        for group, solid in ((fast, False), (slow, True)):
            if name not in group:
                continue
            xs = [x for x in labels if any(x in sh for sh in group[name].values())]
            ax.plot([pos[x] for x in xs], [_mean(group[name], x) for x in xs], color=color,
                    zorder=3 + rank if solid else 2,
                    lw=2 if solid else 1.2, ls="-" if solid else (0, (4, 3)), solid_capstyle="round",
                    marker=marker if solid else None, ms=6.5, mec="white", mew=1.2)
            if solid and len(group[name]) > 1:                  # each seed, so the spread is visible
                for sh in group[name].values():
                    ax.scatter([pos[x] for x in xs if x in sh], [100 * sh[x]["correct"] for x in xs if x in sh],
                               s=9, color=color, alpha=0.55, linewidths=0, zorder=9)
    ax.set_xticks([pos[x] for x in labels], labels)
    if numeric:
        ax.set_xlim(min(pos.values()) - 1.5, max(pos.values()) + 1.5)
    else:
        ax.set_xlim(-0.4, len(labels) - 0.6)
    _percent_axis(ax)
    ax.set_title(title, loc="left", fontweight="bold", pad=TITLE_PAD)
    ax.text(0, 1.035, subtitle, transform=ax.transAxes, fontsize=7, color=INK2)
    ax.set_xlabel("frames since last seen")
    n_slow, n_fast = _events(slow, labels), _events(fast, labels)
    note = []
    if n_slow:
        note.append(f"slow {min(n_slow)}–{max(n_slow)}")
    if n_fast:
        note.append(f"fast {n_fast[0]} down to {n_fast[-1]}")
    ax.text(0, -0.33, "returns scored per point:\n" + " · ".join(note), transform=ax.transAxes, fontsize=6.3,
            color=INK2, va="top", linespacing=1.35)


def _mix(ax, saved, key, name):
    """What one model drew at each length: stacked outcome shares, slow-burning then fast-burning candles."""
    from .report import COLORS
    x0, ticks = 0, []
    for burn, word in ((SLOW, "slow-burning"), (FAST, "fast-burning")):
        per_seed = by_model(saved, key, burn).get(name, {})
        labels = _order(({name: per_seed},))
        for i, x in enumerate(labels):
            bottom = 0
            for o in E.OUTCOMES:
                v = _mean(per_seed, x, o)
                ax.bar(x0 + i, v, 0.72, bottom=bottom, color=COLORS[o], edgecolor="white", linewidth=0.8,
                       label=o if x0 == 0 and i == 0 else None)
                bottom += v
        ticks += [(x0 + i, x) for i, x in enumerate(labels)]
        if labels:
            ax.text(x0 + (len(labels) - 1) / 2, -0.115, word, ha="center", va="top", fontsize=6.8, color=INK2,
                    transform=ax.get_xaxis_transform())
        x0 += len(labels) + 0.8
    ax.set_xticks([p for p, _ in ticks], [t for _, t in ticks])
    ax.grid(False)
    _percent_axis(ax)
    ax.set_title(f"{name}: what it drew", loc="left", fontweight="bold", pad=TITLE_PAD)
    ax.set_xlabel("frames since last seen", labelpad=11)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 0.985), ncols=4, frameon=False, handlelength=0.9,
              handleheight=0.9, columnspacing=0.9, handletextpad=0.4, borderpad=0, borderaxespad=0)


def figure(saved, out, mode="teacher_forced"):
    """The look-away figure: curves on the scripted set and on the test set, and the outcome mix of the best model.

    Writes out (PNG) and the same name as PDF. Returns the path, or None when nothing is scored yet.
    """
    import matplotlib.pyplot as plt
    look, test = f"lookaway/{mode}", f"test/{mode}"
    slow = by_model(saved, look, SLOW)
    if not slow:
        return None
    best = max(slow, key=lambda name: np.mean([_mean(slow[name], x) for x in _order(({name: slow[name]},))] or [-1.0]))
    with plt.rc_context(RC):
        fig, ax = plt.subplots(1, 3, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1, 0.9, 1.25]})
        _curves(ax[0], saved, look, "Look-away set", "scripted camera, away 4 to 24 frames", numeric=True)
        ax[0].set_ylabel("candle returns drawn correctly")
        _curves(ax[1], saved, test, "Test set", "random camera", numeric=False)
        ax[1].tick_params(labelleft=False)
        _mix(ax[2], saved, look, best)
        ax[2].set_ylabel("share of candle returns")
        keys = _keys(slow)
        fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.005, 1.0), ncols=len(keys), frameon=False,
                   handlelength=1.9, columnspacing=1.0, handletextpad=0.5)
        fig.text(0.995, 0.012, _seed_note(saved, look, mode), ha="right", va="bottom", fontsize=6.3, color=INK2)
        fig.subplots_adjust(left=0.085, right=0.995, top=0.78, bottom=0.285, wspace=0.16)
        box = ax[2].get_position()                              # room for the right panel's own axis label
        ax[2].set_position([box.x0 + 0.055, box.y0, box.width - 0.055, box.height])
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=220)
        fig.savefig(out.with_suffix(".pdf"), metadata={"CreationDate": None})      # no timestamp: same bytes on every run
        plt.close(fig)
    return out


MIN_TRACES = 15                          # a point of the drawn-height lines needs this many traces in every seed


def _keys(models, styles=True):
    """Legend entries: one per model, then the two line styles."""
    from matplotlib.lines import Line2D
    keys = [Line2D([], [], color=c, marker=m, ms=5.5, mec="white", mew=1, lw=2, label=n)
            for n, (c, m) in SERIES.items() if n in models]
    if styles:
        keys += [Line2D([], [], color=INK2, lw=2, label="slow-burning candles"),
                 Line2D([], [], color=INK2, lw=1.2, ls=(0, (4, 3)), label="fast-burning")]
    return keys


def _seed_note(saved, key, mode):
    names = [str(x) for x in sorted({r["seed"] for r in saved["runs"].values() if key in r["scores"]})]
    which = (f"seed {names[0]}" if len(names) == 1 else
             f"mean of seeds {', '.join(names[:-1])} and {names[-1]}, with a dot per seed")
    return f"{'teacher forced' if mode == 'teacher_forced' else 'free-running'} · {which}"


def _heights(ax, saved, key):
    """How tall each model draws the candle where it paints anything, by frames since last seen."""
    slow, fast = by_model(saved, key, SLOW), by_model(saved, key, FAST)
    labels, drawn = _order((slow, fast)), set()
    for name, (color, marker) in SERIES.items():
        for group, solid in ((fast, False), (slow, True)):
            seeds = list(group.get(name, {}).values())
            xs = [x for x in labels if seeds and all(x in sh and sh[x].get("traces", 0) >= MIN_TRACES for sh in seeds)]
            if not xs:
                continue
            drawn.add(name)
            ax.plot([int(x) for x in xs], [np.mean([sh[x]["height"] for sh in seeds]) for x in xs], color=color,
                    lw=2 if solid else 1.2, ls="-" if solid else (0, (4, 3)), solid_capstyle="round",
                    marker=marker, ms=6.5 if solid else 4.5, mec="white", mew=1.2, zorder=3)
            if len(seeds) > 1:
                for sh in seeds:
                    ax.scatter([int(x) for x in xs], [sh[x]["height"] for x in xs], s=9, color=color, alpha=0.55,
                               linewidths=0, zorder=4)
    ax.set_xticks([int(x) for x in labels], labels)
    ax.set_xlim(int(labels[0]) - 1.5, int(labels[-1]) + 1.5)
    ax.set_ylim(-0.06, 1.06)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["true height", "", "halfway", "", "as last seen"])
    ax.set_title("How tall the candle is drawn", loc="left", fontweight="bold", pad=TITLE_PAD)
    ax.text(0, 1.035, "look-away set, wherever a model paints anything", transform=ax.transAxes, fontsize=7, color=INK2)
    ax.set_xlabel("frames since last seen")
    return drawn


def _cutoffs(ax, saved, key, name):
    """One model's outcomes at each brightness cut-off, all lengths together: slow- then fast-burning candles."""
    from .report import COLORS
    x0, ticks = 0, []
    for burn, word in ((SLOW, "slow-burning"), (FAST, "fast-burning")):
        groups = [shares(r["scores"][key], burn, pooled=True) for r in saved["runs"].values()
                  if r["label"] == name and key in r["scores"]]
        groups = [g for g in groups if g and "at" in g]
        if not groups:
            continue
        cuts = sorted({*groups[0]["at"], f"{E.FILL:g}"}, key=float)
        for i, f in enumerate(cuts):
            bottom = 0
            for o in E.OUTCOMES:
                v = 100 * float(np.mean([g[o] if f == f"{E.FILL:g}" else g["at"][f][o] for g in groups]))
                ax.bar(x0 + i, v, 0.72, bottom=bottom, color=COLORS[o], edgecolor="white", linewidth=0.8,
                       label=o if x0 == 0 and i == 0 else None)
                bottom += v
        ticks += [(x0 + i, f) for i, f in enumerate(cuts)]
        ax.text(x0 + (len(cuts) - 1) / 2, -0.115, word, ha="center", va="top", fontsize=6.8, color=INK2,
                transform=ax.get_xaxis_transform())
        x0 += len(cuts) + 0.8
    ax.set_xticks([p for p, _ in ticks], [t for _, t in ticks])
    ax.grid(False)
    _percent_axis(ax, "share of candle returns")
    ax.set_title(f"{name}: outcomes by cut-off", loc="left", fontweight="bold", pad=TITLE_PAD)
    ax.set_xlabel(f"brightness cut-off (the scoring uses {E.FILL:g})", labelpad=11)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 0.985), ncols=4, frameon=False, handlelength=0.9,
              handleheight=0.9, columnspacing=0.9, handletextpad=0.4, borderpad=0, borderaxespad=0)


def robustness_figure(saved, out, mode="teacher_forced"):
    """Do the outcomes hinge on the brightness cut-off? Drawn height by time out of view, and the best
    model's outcomes at each cut-off. Writes out (PNG) and the same name as PDF; None if nothing to draw."""
    import matplotlib.pyplot as plt
    key = f"lookaway/{mode}"
    slow = by_model(saved, key, SLOW)
    if not slow or not all("traces" in v for per_seed in slow.values() for sh in per_seed.values() for v in sh.values()):
        return None
    best = max(slow, key=lambda name: np.mean([_mean(slow[name], x) for x in _order(({name: slow[name]},))] or [-1.0]))
    with plt.rc_context(RC):
        fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1.15, 1]})
        drawn = _heights(ax[0], saved, key)
        _cutoffs(ax[1], saved, key, best)
        fig.legend(handles=_keys(drawn), loc="upper left", bbox_to_anchor=(0.005, 1.0), ncols=len(drawn) + 2,
                   frameon=False, handlelength=1.9, columnspacing=1.0, handletextpad=0.5)
        fig.text(0.995, 0.012, _seed_note(saved, key, mode), ha="right", va="bottom", fontsize=6.3, color=INK2)
        fig.subplots_adjust(left=0.115, right=0.99, top=0.78, bottom=0.25, wspace=0.27)
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=220)
        fig.savefig(out.with_suffix(".pdf"), metadata={"CreationDate": None})
        plt.close(fig)
    return out
