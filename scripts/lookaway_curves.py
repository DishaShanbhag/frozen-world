"""Look-away curves: how often a hidden candle is drawn correctly, by how long it was out of view.

    python scripts/lookaway_curves.py --runs runs --data data --out results

Scores every model of every seed found under --runs (only model.pt and config.json are
needed) on the look-away set and the test set, and writes:

    <out>/lookaway_curves.json               outcome counts per run, by frames since last seen and burn rate,
                                             with the drawn height and the counts at two other brightness cut-offs
    <out>/figures/lookaway_curves.png        the figure (and the same as .pdf)
    <out>/figures/lookaway_robustness.png    drawn height, and outcomes by brightness cut-off (and .pdf)

Runs already in the JSON are skipped, so after a new seed arrives the same command only
scores the new runs and redraws the figure. Add --modes teacher_forced rollout to also
score the models running on their own frames; --figure-mode picks which one is drawn.
Needs no GPU for the figure alone; scoring takes minutes on a GPU (CUDA or Apple's).
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frozen_world import lookaway as LA                  # noqa: E402
from frozen_world.report import print_rows               # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs", help="folder with every seed's runs")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--modes", nargs="+", choices=LA.MODES, default=["teacher_forced"])
    ap.add_argument("--figure-mode", choices=LA.MODES, default="teacher_forced")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: the fastest available)")
    a = ap.parse_args()
    out = Path(a.out)

    saved = LA.collect(a.runs, a.data, out / "lookaway_curves.json", a.seeds, a.modes, a.device)
    if not saved["runs"]:
        raise SystemExit(f"no runs with model.pt and config.json under {a.runs}")
    compared, worst, off = LA.check_against_results(saved, a.runs)
    if not compared:
        print("check against results.json: no run has a results.json with the current scoring yet")
    else:
        verdict = f"; DIFFERENT RETURNS OR OVER 1 POINT: {off}" if off else ", same returns in all"
        print(f"check against results.json: {compared} scores compared, largest gap in any outcome share "
              f"{100 * worst:.1f} points{verdict}")

    for burn, word in ((LA.SLOW, "slow-burning"), (LA.FAST, "fast-burning")):
        for key in (f"lookaway/{a.figure_mode}", f"test/{a.figure_mode}"):
            print(f"\n{key} · {word} candles · correct, by frames since last seen")
            print_rows(LA.table(saved, key, burn))
    print("\ncandle false alarms (share of frames with the candle off screen but drawn):")
    print_rows([{"run": name, **{k: f"{100 * s['false_alarm']:.2f}%" for k, s in sorted(rec["scores"].items())}}
                for name, rec in sorted(saved["runs"].items())])

    look = f"lookaway/{a.figure_mode}"
    for burn, word in ((LA.SLOW, "slow-burning"), (LA.FAST, "fast-burning")):
        print(f"\n{look} · {word} candles · drawn height (0 true, 1 as last seen), by frames since last seen")
        print_rows(LA.table(saved, look, burn, "height"))
    for key in (look, f"test/{a.figure_mode}"):
        for burn, word in ((LA.SLOW, "slow-burning"), (LA.FAST, "fast-burning")):
            print(f"\n{key} · {word} candles · correct / frozen / missing (%) by brightness cut-off, all lengths")
            print_rows(LA.cutoff_table(saved, key, burn))

    figs = [LA.figure(saved, out / "figures" / "lookaway_curves.png", a.figure_mode),
            LA.robustness_figure(saved, out / "figures" / "lookaway_robustness.png", a.figure_mode)]
    print(f"\nwrote {out / 'lookaway_curves.json'}" + "".join(f", {f} (+ .pdf)" for f in figs if f))


if __name__ == "__main__":
    main()
