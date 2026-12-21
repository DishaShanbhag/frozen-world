"""Does the map memory freeze too: the numbers of notebook 07 in one file and one figure.

    python scripts/map_frozen_clips.py --runs <folder of runs> [more folders] --saved results/why_it_freezes.json
    python scripts/map_frozen_clips.py                      # only redraw the figure from the saved numbers

Four settings, all with memory on and no hidden-state loss: the original memory and the map memory, each trained on
50% return clips that move (train_ret50) or in which nothing moves (train_still50). --runs takes folders that hold
<run>/results.json, such as runs_map_still from map_frozen_clips_results.zip; --saved takes results files of this repo
that already hold some of the runs. Needs no models and no GPU. Writes:

    <out>/map_frozen_clips.json              per run: settings and outcome shares on every set
    <out>/figures/map_frozen_clips.png       the figure (and the same as .pdf)
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frozen_world.evaluate import OUTCOMES                 # noqa: E402
from frozen_world.lookaway import RC, INK2, TITLE_PAD      # noqa: E402
from frozen_world.report import COLORS                     # noqa: E402

SPLITS = ("test/teacher_forced", "lookaway/teacher_forced", "test/rollout", "lookaway/rollout")
OBJECTS = ("candle", "ball")
SETTINGS = (("gru", "train_ret50"), ("gru", "train_still50"), ("map", "train_ret50"), ("map", "train_still50"))
MEMORY = {"gru": "original memory", "map": "map memory"}
CLIPS = {"train_ret50": "moving", "train_still50": "still"}
PANELS = (("test/teacher_forced", "a  Test set"), ("lookaway/teacher_forced", "b  Look-away set"),
          ("test/rollout", "c  Test set, free-running"))
KEEP = ("name", "seed", "memory", "aux", "train_file", "core", "reach", "params", "val_pixel", "scores")


def from_folder(folder):
    """Every <run>/results.json in a folder, one flat row per run."""
    for f in sorted(Path(folder).glob("*/results.json")):
        r = json.loads(f.read_text())
        run = r["run"]
        yield {"name": f.parent.name, "seed": run["seed"], "memory": run.get("memory", True), "aux": run.get("aux", 0.0),
               "train_file": run["train_file"], "core": run.get("core", "gru"), "reach": run.get("reach", False),
               "params": r.get("params"),
               "val_pixel": next((h["val_pixel"] for h in reversed(r.get("history", [])) if "val_pixel" in h), None),
               "scores": {f"{s}/{o}": {k: r["scores"][s][o][k] for k in ("events", "false_alarm", *OUTCOMES)}
                          for s in SPLITS for o in OBJECTS if o in r["scores"].get(s, {})}}


def from_saved(file):
    """The runs of one of the repo's results files (small world, no retrained decoders), in the same form."""
    for r in json.loads(Path(file).read_text())["runs"].values():
        if not r.get("redraw") and r.get("world", "small") == "small":
            yield {k: r.get(k, "gru" if k == "core" else None) for k in KEEP}


def collect(folders, files):
    """{"<run>": {...}} for the four settings. The same run from two places must have the same numbers."""
    runs = {}
    for row in [r for f in files for r in from_saved(f)] + [r for f in folders for r in from_folder(f)]:
        if (row["core"], row["train_file"]) not in SETTINGS or not row["memory"] or row["aux"] or row["reach"]:
            continue
        old = runs.get(row["name"])
        for key in set(old["scores"]) & set(row["scores"]) if old else ():
            if old["scores"][key] != row["scores"][key]:
                raise SystemExit(f"{row['name']}: two different results for {key}")
        runs[row["name"]] = {**row, "scores": {**(old["scores"] if old else {}), **row["scores"]}}
    for split, _ in PANELS:                                # every bar must be a share of the same returns
        n = {r["scores"][f"{split}/candle"]["events"] for r in runs.values()}
        if len(n) != 1:
            raise SystemExit(f"{split}: runs were scored on different numbers of returns: {sorted(n)}")
    return {"runs": runs}


def of(saved, core, train_file):
    return sorted((r for r in saved["runs"].values() if (r["core"], r["train_file"]) == (core, train_file)),
                  key=lambda r: r["seed"])


def _panel(ax, saved, split, title):
    """Four groups, one stacked bar per seed; above each group, the mean of its most common outcome."""
    centre, ticks = 0.0, []
    for i, (core, train_file) in enumerate(SETTINGS):
        runs = of(saved, core, train_file)
        for j, r in enumerate(runs):
            x, bottom = centre + (j - (len(runs) - 1) / 2) * 0.27, 0
            for o in OUTCOMES:
                v = 100 * r["scores"][f"{split}/candle"][o]
                ax.bar(x, v, 0.24, bottom=bottom, color=COLORS[o], linewidth=0)
                bottom += v
        mean = {o: 100 * np.mean([r["scores"][f"{split}/candle"][o] for r in runs]) for o in OUTCOMES} if runs else {}
        if mean:
            top = max(mean, key=mean.get)
            ax.text(centre, 102, f"{mean[top]:.0f}%", ha="center", va="bottom", fontsize=7, fontweight="bold",
                    color=COLORS[top] if top != "missing" else INK2)
        ticks.append(centre)
        if i % 2:
            ax.text(centre - 0.5, -0.115, MEMORY[core], ha="center", va="top", fontsize=7, color=INK2,
                    transform=ax.get_xaxis_transform())
        centre += 1.0 if i % 2 == 0 else 1.25
    ax.set_xticks(ticks, [CLIPS[d] for _, d in SETTINGS])
    ax.grid(False)
    ax.set_xlim(-0.5, ticks[-1] + 0.5)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_title(title, loc="left", fontweight="bold", pad=TITLE_PAD)


def figure(saved, out):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    words = lambda s: str(s[0]) if len(s) == 1 else ", ".join(map(str, s[:-1])) + " and " + str(s[-1])
    seeds = {k: [r["seed"] for r in of(saved, *k)] for k in SETTINGS}
    most = max(seeds.values(), key=len)
    fewer = "".join(f"; {MEMORY[c]}, {CLIPS[d]}: {words(s) if s else 'none'}" for (c, d), s in seeds.items() if s != most)
    with plt.rc_context(RC):
        fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.9), sharey=True)
        for a, (split, title) in zip(ax, PANELS):
            _panel(a, saved, split, title)
        ax[0].set_ylabel("share of candle returns")
        fig.legend(handles=[Patch(color=COLORS[o], label=o) for o in OUTCOMES], loc="upper left",
                   bbox_to_anchor=(0.065, 1.0), ncols=4, frameon=False, handlelength=0.9, handleheight=0.9,
                   columnspacing=1.2, handletextpad=0.4)
        fig.text(0.995, 0.012, "Moving, still: whether anything moves in the return clips used for training; test clips always move. "
                 f"One bar per seed ({words(most)}{fewer}).\nNumbers: mean share of the most common outcome, in its colour. "
                 "a, b: teacher forced. c: from frame 16.",
                 ha="right", va="bottom", fontsize=6.0, color=INK2, linespacing=1.4)
        fig.subplots_adjust(left=0.075, right=0.995, top=0.8, bottom=0.24, wspace=0.08)
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=220)
        fig.savefig(out.with_suffix(".pdf"), metadata={"CreationDate": None})
        plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[], help="folders that hold <run>/results.json")
    ap.add_argument("--saved", nargs="*", default=[], help="results files of this repo with more of the runs")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    file = Path(a.out) / "map_frozen_clips.json"
    if a.runs or a.saved:
        saved = collect(a.runs, a.saved)
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(saved, indent=1, sort_keys=True) + "\n")
        print("wrote", file, f"({len(saved['runs'])} runs)")
    saved = json.loads(file.read_text())
    print("wrote", figure(saved, Path(a.out) / "figures" / "map_frozen_clips.png"))


if __name__ == "__main__":
    main()
