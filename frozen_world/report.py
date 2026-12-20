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
