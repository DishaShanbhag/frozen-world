"""Collect finished runs into tables and figures."""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch

from . import dataset as D
from .config import GameConfig
from .evaluate import OUTCOMES, teacher_forced, rollout
from .models import build
from .render import render

COLORS = {"correct": "#2e7d32", "frozen": "#1565c0", "missing": "#9e9e9e", "wrong": "#c62828"}


def load_runs(runs_dir):
    runs = []
    for f in sorted(Path(runs_dir).glob("*/results.json")):
        runs.append(json.loads(f.read_text()))
    return runs


def table(runs, split="test/teacher_forced", obj="candle"):
    """One row per run: settings and outcome shares (as %)."""
    rows = []
    for r in runs:
        s = r["scores"][split][obj]
        rows.append({"run": r["name"], "memory": r["run"]["memory"], "aux": r["run"]["aux"],
                     "train_file": r["run"]["train_file"], "seed": r["run"]["seed"],
                     "events": s["events"], **{o: round(100 * s[o], 1) for o in OUTCOMES},
                     "false_alarm": round(100 * s.get("false_alarm", float("nan")), 1)})
    return rows


def grouped(runs, split, obj, keys=("memory", "aux", "train_file")):
    """Mean and std of each outcome over seeds, per setting."""
    groups = {}
    for r in runs:
        key = tuple(r["run"][k] for k in keys)
        groups.setdefault(key, []).append(r["scores"][split][obj])
    out = []
    for key, ss in sorted(groups.items(), key=lambda kv: str(kv[0])):
        row = dict(zip(keys, key))
        row["seeds"] = len(ss)
        for o in (*OUTCOMES, "false_alarm"):
            v = np.array([s.get(o, np.nan) for s in ss]) * 100
            row[o] = round(float(v.mean()), 1)
            row[o + "_std"] = round(float(v.std(ddof=1)), 1) if len(v) > 1 else float("nan")
        out.append(row)
    return out


def print_rows(rows, cols=None):
    if not rows:
        print("(no runs yet)")
        return
    cols = cols or list(rows[0])
    w = {c: max(len(str(c)), *(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    print("  ".join(str(c).ljust(w[c]) for c in cols))
    for r in rows:
        print("  ".join(str(r.get(c, "")).ljust(w[c]) for c in cols))


def outcome_bars(runs, labels, split, obj, ax, title=""):
    """Stacked bars of outcome shares, one bar per run (or per group if runs are lists)."""
    for i, rs in enumerate(runs):
        rs = rs if isinstance(rs, list) else [rs]
        bottom = 0
        for o in OUTCOMES:
            v = 100 * np.mean([r["scores"][split][obj][o] for r in rs])
            ax.bar(i, v, bottom=bottom, color=COLORS[o], label=o if i == 0 else None)
            bottom += v
    ax.set_xticks(range(len(runs)), labels, rotation=30, ha="right")
    ax.set_ylabel("% of returns"); ax.set_ylim(0, 100); ax.set_title(title)


def by_gap(runs, labels, split, obj, ax, outcome="correct"):
    for rs, lab in zip(runs, labels):
        rs = rs if isinstance(rs, list) else [rs]
        bins = list(rs[0]["scores"][split][obj]["by_gap"])
        vals = [100 * np.mean([r["scores"][split][obj]["by_gap"].get(b, {}).get(outcome, np.nan) for r in rs])
                for b in bins]
        ax.plot(range(len(bins)), vals, marker="o", label=lab)
        ax.set_xticks(range(len(bins)), bins)
    ax.set_xlabel("frames since last seen"); ax.set_ylabel(f"% {outcome}"); ax.set_ylim(0, 100)
    ax.legend(fontsize=8)


def curves(runs, ax, key="val_pixel"):
    for r in runs:
        h = r["history"]
        ax.plot([x["step"] for x in h], [x[key] for x in h], label=r["name"])
    ax.set_xlabel("step"); ax.set_ylabel(key); ax.legend(fontsize=6)


def load_model(run_dir, device="cpu"):
    saved = json.loads((Path(run_dir) / "config.json").read_text())
    c, cfg = saved["run"], GameConfig.from_dict(saved["game"]) if "game" in saved else GameConfig()
    m = build(c, cfg)
    m.load_state_dict(torch.load(Path(run_dir) / "model.pt", map_location=device))
    return m.to(device).eval(), c


def rollout_gif(run_dirs, data_file, out, clips=(0, 1, 2), device="cpu", scale=4):
    """Side by side: real game, then each run's free-running prediction. Needs imageio."""
    import imageio.v2 as imageio
    states, cfg, _ = D.load(data_file)
    sb = {k: torch.as_tensor(v[list(clips)]).to(device) for k, v in states.items()}
    real = render(sb, cfg, device)
    cols = [real[:, 1:]]
    for rd in run_dirs:
        m, c = load_model(rd, device)
        cols.append(rollout(m, cfg, c["rollout_context"])(sb, device))
    frames = []
    for t in range(real.shape[1] - 1):
        rows = []
        for b in range(len(clips)):
            tiles = [np.pad((col[b, t].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8),
                            ((1, 1), (1, 1), (0, 0)), constant_values=80) for col in cols]
            rows.append(np.concatenate(tiles, 1))
        img = np.concatenate(rows, 0)
        frames.append(np.kron(img, np.ones((scale, scale, 1), dtype=np.uint8)))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out, frames, duration=120, loop=0)          # milliseconds per frame
    return out


# ----------------------------------------------------------------------------
# Loss analysis: event gallery and loss sweep
# ----------------------------------------------------------------------------

def _match_events(ev, clip, t):
    """Rows of find_events output `ev` for the given (clip, t) pairs, as a sub-dict in that order."""
    key = {(int(c), int(s)): i for i, (c, s) in enumerate(zip(ev["clip"], ev["t"]))}
    idx = np.array([key[(int(c), int(s))] for c, s in zip(clip, t)], dtype=int)
    return {k: v[idx] for k, v in ev.items()}


def gallery(run_dir, data_file, obj, out, n_per_outcome=6, seed=0, device="cpu", n_clips=None, scored=None):
    """Sampled return events per outcome, and false alarms, as tiles. Saves a PNG and returns its path.

    Each event gets 4 tiles: the input frame t-1 (RGB), the predicted object channel at t, and the
    object channel of frame t rendered true and as last seen (evaluate._event_frames). Labelled with
    outcome, frames since last seen (gap), clip and frame. The last row shows false alarms: frames
    where the object is fully off screen but the prediction has a solid copy of it.
    scored: optional (results, false_alarms) from probe.scored_pass on the same clips, to skip a pass.
    """
    from . import evaluate as E
    from .probe import scored_pass, subset
    model, _ = load_model(run_dir, device)
    states, cfg, _ = D.load(data_file)
    states = subset(states, n_clips)
    ch = E.OBJECTS[obj][0]
    if scored is None:
        results, _, _, false_alarms = scored_pass(model, states, cfg, device)
    else:
        results, false_alarms = scored
    r = results[obj]
    rng = np.random.default_rng(seed)
    picks = {}
    for o in E.OUTCOMES:
        idx = np.nonzero(r["outcome"] == o)[0]
        picks[o] = np.sort(rng.choice(idx, min(n_per_outcome, len(idx)), replace=False)) if len(idx) else idx
    fa = false_alarms[obj]
    fa = fa[np.sort(rng.choice(len(fa), min(n_per_outcome, len(fa)), replace=False))] if len(fa) else fa

    # render everything the tiles need, for the picked clips only
    ev_all = E.find_events(states, cfg, obj)
    clips = sorted({int(c) for o in E.OUTCOMES for c in r["clip"][picks[o]]} | {int(c) for c in fa[:, 0]})
    pos = {c: i for i, c in enumerate(clips)}
    if clips:
        sb = {k: torch.as_tensor(v[clips]).to(device) for k, v in states.items()}
        real = render(sb, cfg, device).cpu()
        with torch.no_grad():
            pred = torch.sigmoid(model(real.to(device), sb["action"])[0].float()).cpu()

    cols = 4 * n_per_outcome
    rows = len(E.OUTCOMES) + 1
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 0.85, rows * 1.15), squeeze=False)
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)

    def tile(ax, img, title=None, color="black"):
        img = img.clamp(0, 1).numpy()
        ax.imshow(img.transpose(1, 2, 0) if img.ndim == 3 else img, cmap="gray", vmin=0, vmax=1,
                  interpolation="nearest")
        if title:
            ax.set_title(title, fontsize=5.5, color=color, loc="left")

    head_labels = ("input t-1", "pred t", "true t", "last seen")
    for row, o in enumerate(E.OUTCOMES):
        sel = picks[o]
        axes[row, 0].set_ylabel(f"{o}\n({int((r['outcome'] == o).sum())})", fontsize=8, color=COLORS[o])
        if not len(sel):
            axes[row, 0].text(0.05, 0.5, "no events", fontsize=7, transform=axes[row, 0].transAxes)
            continue
        ev = _match_events(ev_all, r["clip"][sel], r["t"][sel])
        tru = render(E._event_frames(states, ev, obj, "true"), cfg)[:, 0, ch]
        frz = render(E._event_frames(states, ev, obj, "frozen"), cfg)[:, 0, ch]
        for j, (c, t, g) in enumerate(zip(ev["clip"], ev["t"], ev["gap"])):
            b = pos[int(c)]
            a = axes[row, 4 * j: 4 * j + 4]
            tile(a[0], real[b, t - 1], f"{o} gap {g}\nclip {c} t {t}", COLORS[o])
            tile(a[1], pred[b, t - 1, ch], head_labels[1] if j == 0 else None)
            tile(a[2], tru[j], head_labels[2] if j == 0 else None)
            tile(a[3], frz[j], head_labels[3] if j == 0 else None)
    row = len(E.OUTCOMES)
    axes[row, 0].set_ylabel(f"false alarm\n({len(false_alarms[obj])} frames)", fontsize=8, color="#6a1b9a")
    if not len(fa):
        axes[row, 0].text(0.05, 0.5, "no false alarms", fontsize=7, transform=axes[row, 0].transAxes)
    for j, (c, t) in enumerate(fa):
        b = pos[int(c)]
        a = axes[row, 4 * j: 4 * j + 4]
        tile(a[0], real[b, t - 1], f"false alarm\nclip {c} t {t}", "#6a1b9a")
        tile(a[1], pred[b, t - 1, ch], "pred t" if j == 0 else None)
        tile(a[2], real[b, t, ch], "true t (off)" if j == 0 else None)
        tile(a[3], real[b, t], "true t RGB" if j == 0 else None)
    fig.suptitle(f"{Path(run_dir).name} · {obj} · {Path(data_file).name} · teacher forced", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


SWEEP_AUX = (0.0, 0.1, 1.0, 10.0)
SWEEP_METRICS = (("correct", "% correct"), ("frozen", "% frozen"), ("false_alarm", "% false alarm"),
                 ("pixel_mse", "pixel MSE"), ("val_hidden", "final val hidden loss"))


def loss_sweep_rows(runs, split="test/teacher_forced", aux_values=SWEEP_AUX):
    """Memory on, 50% return clips: per aux weight and object, mean and std over seeds of each metric.

    Shares are in %. val_hidden is the last validation hidden-state loss in the run's history
    (one value per run, the same for both objects). Only plain runs count: runs whose decoder reaches
    the whole memory (reach) or that use another kind of memory (core other than "gru") are left out.
    """
    plain = [r for r in runs if not r["run"].get("reach") and r["run"].get("core", "gru") == "gru"]
    rows = []
    for aux in aux_values:
        rs = [r for r in plain if r["run"]["memory"] and r["run"]["train_file"] == "train_ret50"
              and np.isclose(r["run"]["aux"], aux)]
        for obj in ("ball", "candle"):
            row = {"aux": aux, "object": obj, "seeds": sorted(r["run"]["seed"] for r in rs)}
            for m, _ in SWEEP_METRICS:
                if m == "val_hidden":
                    v = [r["history"][-1]["val_hidden"] for r in rs]
                elif m == "pixel_mse":
                    v = [r["scores"][split]["pixel_mse"][obj] for r in rs]
                else:
                    v = [100 * r["scores"][split][obj][m] for r in rs]
                v = np.array(v, dtype=float)
                row[m] = float(v.mean()) if len(v) else float("nan")
                row[m + "_std"] = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
            rows.append(row)
    return rows


def loss_sweep_figure(runs, out, split="test/teacher_forced"):
    """One panel per metric against the hidden-state loss weight, ball and candle, mean ± std over seeds.

    runs: list of results.json dicts (load_runs) or a runs folder. Saves a PNG and returns the rows.
    """
    if isinstance(runs, (str, Path)):
        runs = load_runs(runs)
    rows = loss_sweep_rows(runs, split)
    fig, axes = plt.subplots(1, len(SWEEP_METRICS), figsize=(3.1 * len(SWEEP_METRICS), 3))
    x = np.arange(len(SWEEP_AUX))
    for ax, (m, label) in zip(axes, SWEEP_METRICS):
        for obj, ls, color in (("candle", "-", "#2e7d32"), ("ball", "--", "#c62828")):
            if m == "val_hidden" and obj == "ball":
                continue                       # one value per run, drawn once
            rr = [r for r in rows if r["object"] == obj]
            mean = np.array([r[m] for r in rr]); std = np.nan_to_num(np.array([r[m + "_std"] for r in rr]))
            ok = np.isfinite(mean)
            ax.errorbar(x[ok], mean[ok], yerr=std[ok], fmt=ls, marker="o", capsize=3, color=color,
                        label="both" if m == "val_hidden" else obj)
            for xi, r in zip(x[ok], np.array(rr)[ok]):
                ax.annotate(f"n={len(r['seeds'])}", (xi, mean[list(x).index(xi)]), fontsize=6,
                            textcoords="offset points", xytext=(3, 3), color=color)
        ax.set_xticks(x, [f"{a:g}" for a in SWEEP_AUX])
        ax.set_xlabel("hidden-state loss weight (aux)"); ax.set_title(label, fontsize=9)
        if m in ("correct", "frozen"):
            ax.set_ylim(-2, 100)
        if m == "val_hidden":
            ax.set_yscale("log")
        ax.legend(fontsize=7)
    fig.suptitle(f"Loss sweep: memory on, 50% return clips, {split} (mean ± std over seeds)", fontsize=10)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return rows
