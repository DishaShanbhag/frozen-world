"""Why it freezes, and does it know: the numbers of notebook 05 in one file and one figure.

    python scripts/why_it_freezes.py --results <unpacked frozen_world_results.zip> --out results

Reads what notebook 05 packs into frozen_world_results.zip: every run's results.json, knowledge.json
(what a linear probe reads from the memory at each return) and freeze/*.npz (where each returning object
is drawn, with no brightness cut-off). Needs no models and no GPU. Writes:

    <out>/why_it_freezes.json              per run: outcome shares, probe errors, drawn brightness;
                                           per setting: where the object is drawn
    <out>/figures/why_it_freezes.png       the figure (and the same as .pdf)

Run it again on a newer zip (for example with seed 1) and both are rebuilt.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frozen_world import freeze as Z                       # noqa: E402
from frozen_world.evaluate import OUTCOMES                 # noqa: E402
from frozen_world.lookaway import RC, INK2, TITLE_PAD      # noqa: E402
from frozen_world.report import COLORS                     # noqa: E402

SPLITS = ("test/teacher_forced", "lookaway/teacher_forced", "test/rollout")
OBJECTS = ("candle", "ball")
# The three training sets of panel a: memory on, no hidden-state loss, 6,000 steps.
DATA_RUNS = (("none", "runs", "mem1_aux0_train_ret00"),
             ("moving", "runs", "mem1_aux0_train_ret50"),
             ("still", "runs_still", "mem1_aux0_train_still50"))
LOSS_COLORS = {False: "#f47230", True: "#00b894"}         # hidden-state loss off / on, as in the look-away figure
MEMORY_OFF = "#666666"


def collect(src):
    """Every run in the unpacked zip: {"<folder>/<run>": {...}}."""
    src = Path(src)
    know = json.loads((src / "knowledge.json").read_text())
    runs = {}
    for f in sorted(src.glob("runs*/*/results.json")):
        r = json.loads(f.read_text())
        folder, name = f.parent.parent.name, f.parent.name
        key = f"{folder}/{name}"
        k = know.get(name if folder in ("runs", "runs_redraw") else key)
        if folder == "runs_redraw":                       # knowledge.json names redraws <run>_redraw / <run>_reach_redraw
            base = name[:-len("_reach")] if name.endswith("_reach") else name
            k = know.get(f"{base}_reach_redraw" if name.endswith("_reach") else f"{base}_redraw")
        run = r["run"]
        row = {"folder": folder, "name": name, "seed": run["seed"], "memory": run.get("memory", True),
               "aux": run.get("aux", 0.0), "train_file": run["train_file"], "reach": run.get("reach", False),
               "redraw": folder == "runs_redraw", "params": r.get("params"),
               "val_pixel": next((h["val_pixel"] for h in reversed(r.get("history", [])) if "val_pixel" in h), None),
               "scores": {}}
        if row["redraw"]:                                  # only the decoder was retrained, for 1,500 steps
            row["reach"] = name.endswith("_reach")
        for split in SPLITS:
            for obj in OBJECTS:
                s = r["scores"].get(split, {}).get(obj)
                if s:
                    row["scores"][f"{split}/{obj}"] = {"events": s["events"], "false_alarm": s["false_alarm"],
                                                       **{o: s[o] for o in OUTCOMES}}
        if k:
            row["knowledge"] = {obj: {"probe_px": k[obj]["probe"]["median_px"],
                                      "probe_edge_px": k[obj]["probe_edge"]["median_px"],
                                      "probe_rest_px": k[obj]["probe_rest"]["median_px"],
                                      "brightness": k[obj]["brightness"]} for obj in OBJECTS}
        runs[key] = row
    refs = {obj: {"last_seen_px": v[obj]["last_seen"]["median_px"], "constant_px": v[obj]["constant"]["median_px"],
                  "returns": v[obj]["returns"]} for v in list(know.values())[:1] for obj in OBJECTS}
    where = {}
    if (src / "freeze").is_dir():
        fz = Z.load(src / "freeze")
        for key in ("test/teacher_forced/candle", "lookaway/teacher_forced/candle", "test/teacher_forced/ball"):
            where[key] = Z.table(fz, key)
    return {"runs": runs, "probe_references": refs, "where_drawn": where}


def _mean(saved, folder, prefix, split, outcome):
    vals = [r["scores"][split][outcome] for k, r in saved["runs"].items()
            if r["folder"] == folder and r["name"].startswith(prefix + "_s") and split in r["scores"]]
    return 100 * float(np.mean(vals)) if vals else np.nan, len(vals)


def _panel_data(ax, saved):
    """a: the same model, three training sets; outcome shares of candle returns, test and look-away sets."""
    x0, ticks = 0, []
    for split, word in (("test/teacher_forced/candle", "test set"), ("lookaway/teacher_forced/candle", "look-away set")):
        for i, (label, folder, prefix) in enumerate(DATA_RUNS):
            bottom = 0
            for o in OUTCOMES:
                v, _ = _mean(saved, folder, prefix, split, o)
                ax.bar(x0 + i, v, 0.72, bottom=bottom, color=COLORS[o], edgecolor="white", linewidth=0.8,
                       label=o if x0 == 0 and i == 0 else None)
                if o in ("correct", "frozen") and v >= 12:
                    ax.text(x0 + i, bottom + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=6.5, color="white")
                bottom += v
            ticks.append((x0 + i, label))
        ax.text(x0 + 1, -0.09, word, ha="center", va="top", fontsize=7, color=INK2, transform=ax.get_xaxis_transform())
        x0 += len(DATA_RUNS) + 0.8
    ax.set_xticks([p for p, _ in ticks], [t for _, t in ticks], fontsize=6.2)
    ax.grid(False)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("share of candle returns")
    ax.set_title("a  The training clips decide", loc="left", fontweight="bold", pad=TITLE_PAD)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncols=4, frameon=False, handlelength=0.9,
              handleheight=0.9, columnspacing=0.9, handletextpad=0.4, borderpad=0, borderaxespad=0)


def _panel_know(ax, saved, obj, letter):
    """b, c: what the memory holds (probe error) against how often the object is drawn correctly."""
    refs = saved["probe_references"][obj]
    split = f"test/teacher_forced/{obj}"
    for r in saved["runs"].values():
        if r["redraw"] or r["folder"] == "runs_still" or "knowledge" not in r or split not in r["scores"]:
            continue
        x, y = r["knowledge"][obj]["probe_px"], 100 * r["scores"][split]["correct"]
        color = LOSS_COLORS[r["aux"] > 0] if r["memory"] else MEMORY_OFF
        ax.scatter(x, y, s=26 if r["memory"] else 18, color=color, marker="o" if r["memory"] else "X",
                   edgecolors="white", linewidths=0.8, zorder=3)
    for px, word in ((refs["constant_px"], "one constant guess"), (refs["last_seen_px"], "last-seen position")):
        ax.axvline(px, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
        ax.text(px, 98, f" {word}", rotation=90, ha="left", va="top", fontsize=6, color=INK2)
    ax.set_xlim(0, max(refs["last_seen_px"], refs["constant_px"]) * 1.08)
    ax.set_ylim(-3, 100)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("memory's error, ball position (px)" if obj == "ball" else "memory's error, candle height (px)")
    ax.set_title(f"{letter}  {obj.capitalize()}: known, not drawn", loc="left", fontweight="bold", pad=TITLE_PAD)


def figure(saved, out):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    seeds = sorted({r["seed"] for r in saved["runs"].values()})
    with plt.rc_context(RC):
        fig, ax = plt.subplots(1, 3, figsize=(7.4, 3.3), gridspec_kw={"width_ratios": [1.4, 1, 1]})
        _panel_data(ax[0], saved)
        _panel_know(ax[1], saved, "candle", "b")
        ax[1].set_ylabel("returns drawn correctly")
        _panel_know(ax[2], saved, "ball", "c")
        ax[2].tick_params(labelleft=False)
        keys = [Line2D([], [], ls="", marker="o", ms=5, mec="white", color=LOSS_COLORS[False],
                       label="memory on, no hidden-state loss"),
                Line2D([], [], ls="", marker="o", ms=5, mec="white", color=LOSS_COLORS[True],
                       label="memory on, hidden-state loss"),
                Line2D([], [], ls="", marker="X", ms=5, mec="white", color=MEMORY_OFF, label="memory off")]
        fig.legend(handles=keys, loc="upper right", bbox_to_anchor=(0.995, 0.995), ncols=3, frameon=False,
                   handletextpad=0.2, columnspacing=1.0)
        fig.text(0.995, 0.012, f"Teacher forced, test set unless marked. a: return clips in training none, moving, or still (nothing moves); mean of seeds {', '.join(map(str, seeds))}; "
                 f"\nb, c: one dot per trained run; the memory is read by ridge regression at each return.",
                 ha="right", va="bottom", fontsize=6.0, color=INK2, linespacing=1.4)
        fig.subplots_adjust(left=0.075, right=0.99, top=0.78, bottom=0.25, wspace=0.3)
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=220)
        fig.savefig(out.with_suffix(".pdf"), metadata={"CreationDate": None})
        plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="the unpacked frozen_world_results.zip")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    saved = collect(a.results)
    if not saved["runs"]:
        raise SystemExit(f"no runs*/*/results.json under {a.results}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "why_it_freezes.json").write_text(json.dumps(saved, indent=1, sort_keys=True) + "\n")
    print("wrote", out / "why_it_freezes.json", f"({len(saved['runs'])} runs)")
    print("wrote", figure(saved, out / "figures" / "why_it_freezes.png"))


if __name__ == "__main__":
    main()
