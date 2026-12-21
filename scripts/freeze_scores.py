"""Freeze scores of saved models: where each returning ball and candle is drawn, from true (0) to last seen (1).

    python scripts/freeze_scores.py --runs runs runs_long --data data --out results/freeze

Scores every run folder (model.pt and config.json) directly inside each --runs folder, on the
test set and the look-away set, and writes one <run>_<folder>.npz per run with every scored
return: freeze score, spread, strength, fit, the outcome under the main scoring, frames since
last seen, frames on screen before it left, and the candle's burn rate or the ball's speed.
Runs already scored are skipped. See frozen_world/freeze.py for how the score is computed.
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frozen_world import freeze as Z          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs"], help="folders holding run folders")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/freeze")
    ap.add_argument("--modes", nargs="+", choices=("teacher_forced", "rollout"), default=["teacher_forced"])
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: the fastest available)")
    a = ap.parse_args()
    dirs = sorted(d for r in a.runs if Path(r).is_dir() for d in Path(r).iterdir() if d.is_dir())
    Z.collect(dirs, a.data, a.out, a.modes, a.device)


if __name__ == "__main__":
    main()
