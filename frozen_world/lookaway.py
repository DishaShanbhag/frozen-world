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
"""

import json
from pathlib import Path

import numpy as np
import torch

from . import dataset as D, evaluate as E
from .replay import FIXES, MEMORY
from .report import load_model
from .train import _amp_dtype

MODELS = [*FIXES, MEMORY[0]]            # (label, run name without its "_s{seed}" suffix)
SLOW, FAST = 0.25, 0.5                  # candle burn rates, px per frame
SETS = ("lookaway", "test")
MODES = ("teacher_forced", "rollout")


def tally(res, states, bins=None, obj="candle"):
    """Outcome counts of the scored returns, by frames since last seen and by burn rate.

    bins=None groups by the exact number of frames (the look-away set has six); otherwise
    by the edges given, e.g. evaluate.GAP_BINS. Returns one dict per non-empty group.
    """
    r = res[obj]
    gap, burn = np.asarray(r["gap"]), np.asarray(states["burn_rate"])[r["clip"]]
    if bins is None:
        groups = [(str(int(g)), int(g), int(g), gap == g) for g in np.unique(gap)]
    else:
        groups = [(f"{lo}-{hi - 1}", lo, hi - 1, (gap >= lo) & (gap < hi)) for lo, hi in zip(bins[:-1], bins[1:])]
    cells = []
    for label, lo, hi, m in groups:
        for b in np.unique(burn):
            mm = m & (burn == b)
            if mm.any():
                cells.append({"since_seen": label, "from": lo, "to": hi, "burn": float(b), "events": int(mm.sum()),
                              **{o: int((r["outcome"][mm] == o).sum()) for o in E.OUTCOMES}})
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
        res, _ = E.evaluate(pred, states, cfg, score_on, batch=batch, min_t=min_t)
        out[f"{name}/{mode}"] = {"false_alarm": float(res["candle"]["false_alarm"]),
                                 "cells": tally(res, states, None if name == "lookaway" else E.GAP_BINS)}
    return out


def collect(runs, data_dir, out_file, seeds=(0, 1, 2), modes=("teacher_forced",), device=None, log=print):
    """Score every model of every seed found under runs; out_file is reused, so finished runs are skipped.

    Only model.pt and config.json are needed, so runs whose results.json has an older scoring
    version are scored here with the current one. Returns the contents of out_file.
    """
    out_file = Path(out_file)
    saved = json.loads(out_file.read_text()) if out_file.exists() else {}
    if saved.get("scoring_version") != E.SCORING_VERSION:
        saved = {"scoring_version": E.SCORING_VERSION, "runs": {}}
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

def shares(score, burn=None):
    """{since_seen: {"events": n, outcome: share, ...}} for one saved score, over the chosen burn rates."""
    out = {}
    for c in score["cells"]:
        if burn is None or c["burn"] in np.atleast_1d(burn):
            g = out.setdefault(c["since_seen"], {"events": 0, **{o: 0 for o in E.OUTCOMES}})
            for k in ("events", *E.OUTCOMES):
                g[k] += c[k]
    return {x: {"events": g["events"], **{o: g[o] / g["events"] for o in E.OUTCOMES}} for x, g in out.items()}


def by_model(saved, key, burn=None):
    """{label: {seed: shares}} for one "set/mode" key, in the order of MODELS."""
    out = {label: {} for label, _ in MODELS}
    for rec in saved["runs"].values():
        if key in rec["scores"]:
            out[rec["label"]][rec["seed"]] = shares(rec["scores"][key], burn)
    return {label: per_seed for label, per_seed in out.items() if per_seed}


def table(saved, key, burn=None, outcome="correct"):
    """Rows for print_rows: one per model and seed, % of returns with that outcome at each length."""
    rows = []
    for label, per_seed in by_model(saved, key, burn).items():
        for seed, sh in sorted(per_seed.items()):
            rows.append({"model": label, "seed": seed,
                         **{x: f"{100 * v[outcome]:.0f}% of {v['events']}" for x, v in sh.items()}})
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
SERIES = {"No fix": ("#257de0", "o"), "Data fix": ("#f47230", "s"), "Loss fix": ("#00b894", "^"),
          "Both fixes": ("#f2a600", "D"), "Memory off": ("#666666", "X")}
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
    ax.set_title(f"What the {name.lower()} model drew", loc="left", fontweight="bold", pad=TITLE_PAD)
    ax.set_xlabel("frames since last seen", labelpad=11)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 0.985), ncols=4, frameon=False, handlelength=0.9,
              handleheight=0.9, columnspacing=0.9, handletextpad=0.4, borderpad=0, borderaxespad=0)


def figure(saved, out, mode="teacher_forced"):
    """The look-away figure: curves on the scripted set and on the test set, and the outcome mix of the best model.

    Writes out (PNG) and the same name as PDF. Returns the path, or None when nothing is scored yet.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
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
        seeds = sorted({r["seed"] for r in saved["runs"].values() if look in r["scores"]})
        keys = [Line2D([], [], color=c, marker=m, ms=5.5, mec="white", mew=1, lw=2, label=n)
                for n, (c, m) in SERIES.items() if n in slow]
        keys += [Line2D([], [], color=INK2, lw=2, label="slow-burning candles"),
                 Line2D([], [], color=INK2, lw=1.2, ls=(0, (4, 3)), label="fast-burning")]
        fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.005, 1.0), ncols=len(keys), frameon=False,
                   handlelength=1.9, columnspacing=1.0, handletextpad=0.5)
        names = [str(x) for x in seeds]
        which = (f"seed {names[0]}" if len(names) == 1 else
                 f"mean of seeds {', '.join(names[:-1])} and {names[-1]}, with a dot per seed")
        fig.text(0.995, 0.012, f"teacher forced · {which}" if mode == "teacher_forced" else f"free-running · {which}",
                 ha="right", va="bottom", fontsize=6.3, color=INK2)
        fig.subplots_adjust(left=0.085, right=0.995, top=0.78, bottom=0.285, wspace=0.16)
        box = ax[2].get_position()                              # room for the right panel's own axis label
        ax[2].set_position([box.x0 + 0.055, box.y0, box.width - 0.055, box.height])
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=220)
        fig.savefig(out.with_suffix(".pdf"), metadata={"CreationDate": None})      # no timestamp: same bytes on every run
        plt.close(fig)
    return out
