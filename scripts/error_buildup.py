"""Error build-up: every grid run scored on real frames (teacher forced) and on its own frames (free-running).

    python scripts/error_buildup.py --runs runs --data data --out results

Scores every run of the main grid (8 per seed) found under --runs (only model.pt and config.json are
needed) on the test and look-away sets, both ways, and writes:

    <out>/error_buildup.json           per run and set: errors frame by frame in both modes, and every
                                       scored return's outcome in both modes, by the frame it happens at
    <out>/figures/error_buildup.png    the figure (and the same as .pdf)

The two modes are compared from frame 16 on, the first frame a free-running model is never shown, so both
cover the same returns. Runs already in the JSON are skipped, so after a new seed arrives the same command
only scores the new runs and redraws the figure. Scoring takes minutes per run on a GPU (CUDA or Apple's)
and far longer without one; redrawing the figure from the JSON needs none.
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frozen_world import buildup as B                     # noqa: E402
from frozen_world.report import print_rows                # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs", help="folder with every seed's runs")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: the fastest available)")
    a = ap.parse_args()
    out = Path(a.out)

    saved = B.collect(a.runs, a.data, out / "error_buildup.json", a.seeds, a.device)
    if not saved["runs"]:
        raise SystemExit(f"no grid runs with model.pt and config.json under {a.runs}")
    mixed = B.mixed(saved)
    if mixed:
        raise SystemExit(f"the runs in {out / 'error_buildup.json'} were not all scored on the same clips and returns "
                         f"({', '.join(mixed)}): the data changed between passes. Delete that file and run again.")
    # the frame free-running is scored from: each run's rollout_context, 16 in every run of the grid
    ctx = "/".join(str(c) for c in sorted({s["context"] for r in saved["runs"].values() for s in r["sets"].values()}))
    differ = B.same_before(saved)
    print(f"check: frames 1-{ctx} drawn the same in both modes: "
          + (f"NO, in {differ}" if differ else f"yes, in all {sum(len(r['sets']) for r in saved['runs'].values())} scores"))
    compared, worst, worst_mse, off = B.check_against_results(saved, a.runs)
    if not compared:
        print("check against results.json: no run has a results.json with the current scoring yet")
    else:
        print(f"check against results.json (free-running from frame {ctx}, teacher forced from frame 1): {compared} "
              f"scores compared, largest gap in any outcome share or false-alarm rate {100 * worst:.1f} points, "
              f"in any channel's mean squared error {100 * worst_mse:.0f}%" + ("" if off else ", same returns in all"))
        if off:
            print("  over 1 point or different returns (a return or two can flip with the GPU, the precision and "
                  "the pass used; different returns cannot):")
            for run, what, here, there in off:
                print(f"    {run} {what}: here {here}; results.json {there}")

    for name, word in (("test", "test set"), ("lookaway", "look-away set")):
        for obj in ("candle", "ball"):
            print(f"\n{word} · {obj} returns from frame {ctx} · teacher forced -> free-running")
            print_rows(B.table(saved, name, obj))

    fig = B.figure(saved, out / "figures" / "error_buildup.png")
    print(f"\nwrote {out / 'error_buildup.json'}" + (f", {fig} (+ .pdf)" if fig else ""))
    if not fig:
        print("no figure: none of the scored runs is one it shows (memory on, or memory off trained on return data)")
    if differ:
        raise SystemExit("CHECK FAILED: the two modes differ before the model runs on its own frames (first line "
                         "above), so the scores above are not a clean comparison")


if __name__ == "__main__":
    main()
