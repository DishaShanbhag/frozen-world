"""Generate every dataset used in the project.

    python scripts/make_data.py --out data            # full size
    python scripts/make_data.py --out data --small    # quick check

Writes:
    train_ret{00,05,25,50}.npz   training sets that differ only in return share
    val.npz (2,000), test.npz (6,000)   50% return clips, model selection / final numbers
    lookaway.npz                 scripted memory test, gaps 4..24 frames, 500 clips per gap
    summary.json                 checks for every file (return share, movement, visibility)

Training sets share one seed, so a lower return share swaps return clips for
no-return clips and leaves everything else in the same distribution.
"""

import argparse
import json
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frozen_world.config import GameConfig          # noqa: E402
from frozen_world import dataset as D               # noqa: E402

TRAIN_FRACS = (0.0, 0.05, 0.25, 0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--train", type=int, default=20_000)
    ap.add_argument("--val", type=int, default=2_000)
    ap.add_argument("--test", type=int, default=6_000)
    ap.add_argument("--lookaway-per-gap", type=int, default=500)
    ap.add_argument("--small", action="store_true", help="tiny sizes for a quick check")
    args = ap.parse_args()
    if args.small:
        args.train, args.val, args.test, args.lookaway_per_gap = 2000, 300, 300, 50

    cfg = GameConfig()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    q = D.movement_target(cfg)
    report = {}

    jobs = [(f"train_ret{int(round(f * 100)):02d}", args.train, f, D.SEEDS["train"]) for f in TRAIN_FRACS]
    jobs += [("val", args.val, 0.5, D.SEEDS["val"]), ("test", args.test, 0.5, D.SEEDS["test"])]
    for name, n, frac, seed in jobs:
        t = time.time()
        states = D.build_split(n, frac, seed, cfg, q=q)
        info = D.save(out / f"{name}.npz", states, cfg,
                      {"split": name, "return_frac": frac, "seed": seed})
        report[name] = info["summary"]
        print(f"{name:14s} {n:6d} clips  return share {info['summary']['return_share']:.3f}"
              f"  moves {info['summary']['moves_mean']:.1f}  ({time.time() - t:.0f}s)")

    states = D.build_lookaway(args.lookaway_per_gap, D.SEEDS["lookaway"], cfg)
    info = D.save(out / "lookaway.npz", states, cfg,
                  {"split": "lookaway", "gaps": list(D.LOOKAWAY_GAPS), "seed": D.SEEDS["lookaway"]})
    report["lookaway"] = info["summary"]
    print(f"{'lookaway':14s} {len(states['cam_x']):6d} clips  gaps {list(D.LOOKAWAY_GAPS)}")

    (out / "summary.json").write_text(json.dumps({"version": D.DATA_VERSION, "config": cfg.to_dict(), "files": report}, indent=2))
    print(f"wrote {out.resolve()}")


if __name__ == "__main__":
    main()
