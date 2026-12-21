"""Brightness cut-off check: every grid run, ball and candle, at cut-offs 0.4, 0.5 and 0.6.

    python scripts/cutoff_check.py --runs runs --data data --out results

Scores every run of the main grid (8 per seed) found under --runs (only model.pt and config.json are
needed) teacher forced on the test set, classifies each return of the ball and the candle at every cut-off,
counts false alarms at every cut-off, and writes:

    <out>/cutoffs.json      per run and object: returns, outcome counts and false alarms at each cut-off,
                            the candle also by burn rate

At 0.5 the counts are the normal scoring's. Runs already in the JSON are skipped, so after a new seed arrives
the same command only scores the new runs. About a minute per run on a GPU (CUDA or Apple's).
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frozen_world import cutoff as C, lookaway as LA     # noqa: E402
from frozen_world.report import print_rows              # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs", help="folder with every seed's runs")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: the fastest available)")
    a = ap.parse_args()
    out = Path(a.out) / "cutoffs.json"

    saved = C.collect(a.runs, a.data, out, a.seeds, a.device)
    if not saved["runs"]:
        raise SystemExit(f"no grid runs with model.pt and config.json under {a.runs}")
    compared, worst, off = C.check_against_results(saved, a.runs)
    if not compared:
        print("check against results.json: no run has a results.json with the current scoring yet")
    else:
        verdict = f"; DIFFERENT RETURNS OR OVER 1 POINT: {off}" if off else ", same returns in all"
        print(f"check against results.json at cut-off 0.5: {compared} scores compared, largest gap in any "
              f"outcome share or false-alarm rate {100 * worst:.1f} points{verdict}")

    for obj, burn, word in (("ball", None, "ball"), ("candle", None, "candle"),
                            ("candle", LA.SLOW, "slow-burning candles"), ("candle", LA.FAST, "fast-burning candles")):
        print(f"\n{saved['set']} · {word} · correct / frozen / missing / wrong (%) by brightness cut-off")
        print_rows(C.table(saved, obj, burn))
    print("\nfalse alarms (% of frames with the object off screen but drawn solidly), by cut-off")
    print_rows(C.false_alarm_table(saved))

    ext = C.extremes(saved)
    print("\nhighest share of any run, by cut-off (return data = memory on, no hidden-state loss, 50% return clips)")
    for obj in ("candle", "ball"):
        for who, word in (("best", "return data"), ("others", "every other run")):
            cells = [f"{f}: correct {100 * ext[(obj, f, who, 'correct')]:.1f}, frozen {100 * ext[(obj, f, who, 'frozen')]:.1f}"
                     for f in (f"{x:g}" for x in C.CUTOFFS) if (obj, f, who, "correct") in ext]
            print(f"  {obj:6s} {word:16s} " + " | ".join(cells))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
