"""The weighted loss against the ordinary one: the numbers of notebook 08 in one file, one table and one figure.

    python scripts/weighted_loss.py --runs <folder of runs> [more folders] --out results
    python scripts/weighted_loss.py                         # only the table and figure again, from the saved numbers

--runs takes folders that hold <run>/results.json; runs of other settings in them are left out. Needs no models and
no GPU. Writes:

    <out>/weighted_loss.json              per run: settings and outcome shares on every set
    <out>/figures/weighted_loss.png       the figure (and the same as .pdf)
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frozen_world.evaluate import OUTCOMES                 # noqa: E402
from frozen_world.lookaway import RC, INK, INK2, TITLE_PAD  # noqa: E402
from frozen_world.report import COLORS, print_rows         # noqa: E402

SPLITS = ("test/teacher_forced", "lookaway/teacher_forced", "test/rollout", "lookaway/rollout")
OBJECTS = ("candle", "ball")
# setting -> what it is called. All: memory on, no hidden-state loss, 50% return clips
SETTINGS = {"original": "ordinary loss", "weighted": "weighted loss", "map": "map memory, ordinary loss",
            "map weighted": "map memory, weighted loss", "control": "weight in the wrong place",
            "longer": "ordinary loss, 3x longer", "weighted longer": "weighted loss, 3x longer",
            "map longer": "map memory, ordinary loss, 3x longer", "map weighted longer": "map memory, weighted loss, 3x longer"}
KINDS = {("gru", 1.0, False, 6000): "original", ("gru", 10.0, False, 6000): "weighted", ("map", 1.0, False, 6000): "map",
         ("map", 10.0, False, 6000): "map weighted", ("gru", 10.0, True, 6000): "control", ("gru", 1.0, False, 18000): "longer",
         ("gru", 10.0, False, 18000): "weighted longer", ("map", 1.0, False, 18000): "map longer",
         ("map", 10.0, False, 18000): "map weighted longer"}
FIGURE = (("original", "ordinary"), ("weighted", "weighted"), ("map", "ordinary"), ("map weighted", "weighted"))
LONGER = {"original": "longer", "weighted": "weighted longer", "map": "map longer", "map weighted": "map weighted longer"}
PANELS = (("test/teacher_forced/candle", "a  Candle, test set"), ("test/rollout/candle", "b  Candle, free-running"),
          ("test/teacher_forced/ball", "c  Ball, test set"))


def setting(run):
    """Which of SETTINGS a run belongs to, "weight <w>" for another weight with the original memory, or None."""
    if not run.get("memory", True) or run.get("aux") or run.get("reach") or run["train_file"] != "train_ret50":
        return None
    key = (run.get("core", "gru"), float(run.get("back", 1)), bool(run.get("mirror")), run["steps"])
    if key not in KINDS and key[0] == "gru" and not key[2] and key[3] == 6000:
        return f"weight {key[1]:g}"
    return KINDS.get(key)


def kinds(saved):
    """The settings in saved, in table order: other weights come right after the weighted loss, lowest first."""
    found = {r["setting"] for r in saved["runs"].values()}
    sweep = sorted((k for k in found if k.startswith("weight ")), key=lambda k: float(k.split()[1]))
    order = [k for k in SETTINGS if k in found]
    return order[:order.index("weighted") + 1] + sweep + order[order.index("weighted") + 1:] if "weighted" in order else sweep + order


def name(kind):
    return SETTINGS.get(kind) or f"weighted loss, {kind}"


def collect(folders):
    """{"<setting>/s<seed>": {...}}; every run must be scored on the same returns."""
    runs = {}
    for f in [f for d in folders for f in sorted(Path(d).glob("*/results.json"))]:
        r = json.loads(f.read_text())
        kind = setting(r["run"])
        if kind is None:
            continue
        key = f"{kind}/s{r['run']['seed']}"
        row = {"setting": kind, "seed": r["run"]["seed"], "steps": r["run"]["steps"], "params": r["params"],
               "scoring_version": r["scoring_version"],
               "val_pixel": next((h["val_pixel"] for h in reversed(r.get("history", [])) if "val_pixel" in h), None),
               "scores": {f"{s}/{o}": {k: r["scores"][s][o][k] for k in ("events", "false_alarm", *OUTCOMES)}
                          for s in SPLITS for o in OBJECTS}}
        if key in runs and runs[key]["scores"] != row["scores"]:
            raise SystemExit(f"{key}: two different results, the second in {f.parent}")
        runs[key] = row
    for split in SPLITS:
        n = {r["scores"][f"{split}/candle"]["events"] for r in runs.values()}
        if len(n) > 1:
            raise SystemExit(f"{split}: runs were scored on different numbers of returns: {sorted(n)}")
    return {"weight": 10, "runs": runs}


def of(saved, kind):
    return sorted((r for r in saved["runs"].values() if r["setting"] == kind), key=lambda r: r["seed"])


def table(saved):
    """Share of returns drawn correctly (%): every seed, then the mean and spread where there are several."""
    def cell(runs, key, what="correct"):
        v = {r["seed"]: 100 * r["scores"][key][what] for r in runs}
        text = " / ".join(f"{v[s]:.1f}" if s in v else "–" for s in (0, 1, 2))
        return text + (f"  ({np.mean(list(v.values())):.1f} ± {np.std(list(v.values()), ddof=1):.1f})" if len(v) == 3 else "")
    return [{"model": name(k), "candle, test": cell(of(saved, k), "test/teacher_forced/candle"),
             "candle, look-away": cell(of(saved, k), "lookaway/teacher_forced/candle"),
             "candle, free-running": cell(of(saved, k), "test/rollout/candle"), "ball, test": cell(of(saved, k), "test/teacher_forced/ball"),
             "ball, free-running": cell(of(saved, k), "test/rollout/ball"),
             "false candles": cell(of(saved, k), "test/teacher_forced/candle", "false_alarm")} for k in kinds(saved)]


def _panel(ax, saved, key, title):
    """Original memory, then map memory: one stacked bar per seed, and above each group its mean share drawn correctly.

    A diamond marks the same model and loss after three times the training.
    """
    x, ticks = 0.0, []
    for i, (kind, word) in enumerate(FIGURE):
        runs = of(saved, kind)
        at = [x + 0.27 * j for j in range(max(len(runs), 1))]
        for a, r in zip(at, runs):
            bottom = 0
            for o in OUTCOMES:
                v = 100 * r["scores"][key][o]
                ax.bar(a, v, 0.24, bottom=bottom, color=COLORS[o], linewidth=0)
                bottom += v
        if runs:
            mean = 100 * np.mean([r["scores"][key]["correct"] for r in runs])
            ax.text(np.mean(at), 102, f"{mean:.0f}%", ha="center", va="bottom", fontsize=7, fontweight="bold", color=COLORS["correct"])
        longer = [100 * r["scores"][key]["correct"] for r in of(saved, LONGER[kind])]
        if longer:
            ax.plot(np.mean(at), np.mean(longer), "D", ms=4.5, color=INK, mec="white", mew=0.7, zorder=5)
            ax.plot(np.mean(at) - 0.21, 113.2, "D", ms=2.8, color=INK, clip_on=False)
            ax.text(np.mean(at) - 0.1, 110, f"{np.mean(longer):.0f}%", ha="left", va="bottom", fontsize=7, color=INK)
        ticks.append((np.mean(at), word))
        if i % 2:
            ax.text((ticks[-2][0] + ticks[-1][0]) / 2, -0.115, ("original memory", "map memory")[i // 2], ha="center", va="top",
                    fontsize=7, color=INK2, transform=ax.get_xaxis_transform())
        x = at[-1] + (0.85 if i % 2 else 0.55)
    ax.set_xticks([t for t, _ in ticks], [w for _, w in ticks], fontsize=6.5)
    ax.grid(False)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_title(title, loc="left", fontweight="bold", pad=TITLE_PAD + 9)


def figure(saved, out):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    seeds = {k: [r["seed"] for r in of(saved, k)] for k, _ in FIGURE}
    most = max(seeds.values(), key=len)
    fewer = "".join(f"; {SETTINGS[k]}: {', '.join(map(str, s)) or 'none'}" for k, s in seeds.items() if s != most)
    long = sorted({r["seed"] for k in LONGER.values() for r in of(saved, k)})
    diamonds = f" Diamonds: 3x longer training, seed {', '.join(map(str, long))}." if long else ""
    with plt.rc_context(RC):
        fig, ax = plt.subplots(1, 3, figsize=(7.4, 3.1), sharey=True)
        for a, (key, title) in zip(ax, PANELS):
            _panel(a, saved, key, title)
        ax[0].set_ylabel("share of returns")
        fig.legend(handles=[Patch(color=COLORS[o], label=o) for o in OUTCOMES], loc="upper left", bbox_to_anchor=(0.065, 1.0),
                   ncols=4, frameon=False, handlelength=0.9, handleheight=0.9, columnspacing=1.2, handletextpad=0.4)
        fig.text(0.995, 0.012, f"Ordinary, weighted: the loss. One bar per seed ({', '.join(map(str, most))}{fewer}).{diamonds}\n"
                 "Numbers: mean share drawn correctly. a, c: teacher forced. b: test set, from frame 16.",
                 ha="right", va="bottom", fontsize=6.0, color=INK2, linespacing=1.4)
        fig.subplots_adjust(left=0.075, right=0.995, top=0.77, bottom=0.225, wspace=0.08)
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=220)
        fig.savefig(out.with_suffix(".pdf"), metadata={"CreationDate": None})
        plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[], help="folders that hold <run>/results.json")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    file = Path(a.out) / "weighted_loss.json"
    if a.runs:
        saved = collect(a.runs)
        if not saved["runs"]:
            raise SystemExit(f"no run of these settings under {a.runs}")
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(saved, indent=1, sort_keys=True) + "\n")
        print("wrote", file, f"({len(saved['runs'])} runs)")
    saved = json.loads(file.read_text())
    print("wrote", figure(saved, Path(a.out) / "figures" / "weighted_loss.png"))
    print("\nReturns drawn correctly, and candles drawn where there are none (%), seeds 0 / 1 / 2")
    print_rows(table(saved))


if __name__ == "__main__":
    main()
