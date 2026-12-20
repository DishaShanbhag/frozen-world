"""Can a better memory fix it: the numbers of notebook 06 in one file and one figure.

    python scripts/map_memory.py --results <unpacked map_memory_results.zip> --out results

Reads every results.json in the zip (runs/, runs_memory/, runs_big/). Needs no models and no GPU. Writes:

    <out>/map_memory.json              per run: settings and outcome shares on every set, both ways
    <out>/figures/map_memory.png       the figure (and the same as .pdf)

Each panel compares the memories on the seeds they all have (bars: mean, dots: each seed); run it again once
more seeds are in.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frozen_world.evaluate import OUTCOMES                 # noqa: E402
from frozen_world.lookaway import RC, INK, INK2, TITLE_PAD  # noqa: E402

SPLITS = ("test/teacher_forced", "lookaway/teacher_forced", "test/rollout", "lookaway/rollout")
OBJECTS = ("candle", "ball")
CORES = (("gru", "original memory", "#f47230"), ("map", "map memory", "#6a4ce2"),
         ("attention", "transformer", "#ee7fac"))
GROUPS = (("test/teacher_forced", "test set"), ("lookaway/teacher_forced", "look-away set"),
          ("test/rollout", "free-running"))
PANELS = (("small", "train_ret50", "a  Small world, 50% return clips"),
          ("small", "train_ret00", "b  Small world, no return clips"),
          ("big", "train_ret50", "c  Big world, 50% return clips"))


def collect(src):
    """Every memory-on and memory-off run in the unpacked zip: {"<folder>/<run>": {...}}."""
    runs = {}
    for f in sorted(Path(src).glob("runs*/*/results.json")):
        r = json.loads(f.read_text())
        run, folder = r["run"], f.parent.parent.name
        row = {"folder": folder, "name": f.parent.name, "world": "big" if folder == "runs_big" else "small",
               "seed": run["seed"], "memory": run.get("memory", True), "aux": run.get("aux", 0.0),
               "train_file": run["train_file"], "core": run.get("core", "gru"), "reach": run.get("reach", False),
               "params": r.get("params"),
               "val_pixel": next((h["val_pixel"] for h in reversed(r.get("history", [])) if "val_pixel" in h), None),
               "scores": {}}
        for split in SPLITS:
            for obj in OBJECTS:
                s = r["scores"].get(split, {}).get(obj)
                if s:
                    row["scores"][f"{split}/{obj}"] = {"events": s["events"], "false_alarm": s["false_alarm"],
                                                       **{o: s[o] for o in OUTCOMES}}
        runs[f"{folder}/{f.parent.name}"] = row
    return {"runs": runs}


def pick(saved, world, train_file, core, memory=True):
    """Runs of one setting: memory as given, no hidden-state loss, no reach."""
    return [r for r in saved["runs"].values() if r["world"] == world and r["train_file"] == train_file
            and r["core"] == core and r["memory"] == memory and r["aux"] == 0 and not r["reach"]]


def _panel(ax, saved, world, train_file, title):
    cores = [c for c in CORES if pick(saved, world, train_file, c[0])]
    seeds = set.intersection(*({r["seed"] for r in pick(saved, world, train_file, c[0])} for c in cores))
    width = 0.8 / max(len(cores), 1)
    for j, (core, label, color) in enumerate(cores):
        runs = [r for r in pick(saved, world, train_file, core) if r["seed"] in seeds]
        for g, (split, _) in enumerate(GROUPS):
            vals = [100 * r["scores"][f"{split}/candle"]["correct"] for r in runs if f"{split}/candle" in r["scores"]]
            if not vals:
                continue
            x = g + (j - (len(cores) - 1) / 2) * width
            ax.bar(x, np.mean(vals), width * 0.88, color=color, label=label if g == 0 else None, zorder=2)
            if len(vals) > 1:
                ax.scatter([x] * len(vals), vals, s=7, color=INK, alpha=0.55, linewidths=0, zorder=3)
            ax.text(x, max(vals) + 2, f"{np.mean(vals):.0f}", ha="center", va="bottom", fontsize=6.3, color=INK)
    ax.set_xticks(range(len(GROUPS)), [w for _, w in GROUPS])
    ax.set_xlim(-0.55, len(GROUPS) - 0.45)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_title(title, loc="left", fontweight="bold", pad=TITLE_PAD)
    return seeds


def figure(saved, out):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    with plt.rc_context(RC):
        fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.9), sharey=True)
        seeds = set()
        for a, (world, train_file, title) in zip(ax, PANELS):
            seeds |= _panel(a, saved, world, train_file, title)
        ax[0].set_ylabel("candle returns drawn correctly")
        keys = [Patch(color=c, label=l) for core, l, c in CORES if any(r["core"] == core for r in saved["runs"].values())]
        fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.005, 1.0), ncols=len(keys), frameon=False,
                   handlelength=0.9, handleheight=0.9, columnspacing=1.2, handletextpad=0.4)
        many = "mean of seeds " + ", ".join(map(str, sorted(seeds))) + ", dots: each seed" if len(seeds) > 1 else \
            f"seed {min(seeds)} only"
        fig.text(0.995, 0.015, f"Memory on, no hidden-state loss, the same seeds for every memory: {many}. "
                 f"Free-running: test set, from frame 16.",
                 ha="right", va="bottom", fontsize=6.0, color=INK2)
        fig.subplots_adjust(left=0.075, right=0.995, top=0.8, bottom=0.17, wspace=0.12)
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=220)
        fig.savefig(out.with_suffix(".pdf"), metadata={"CreationDate": None})
        plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="the unpacked map_memory_results.zip")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    saved = collect(a.results)
    if not saved["runs"]:
        raise SystemExit(f"no runs*/*/results.json under {a.results}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "map_memory.json").write_text(json.dumps(saved, indent=1, sort_keys=True) + "\n")
    print("wrote", out / "map_memory.json", f"({len(saved['runs'])} runs)")
    print("wrote", figure(saved, out / "figures" / "map_memory.png"))


if __name__ == "__main__":
    main()
