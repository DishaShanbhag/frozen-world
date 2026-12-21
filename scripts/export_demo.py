"""Export one seed's models for the playable demo on the results page.

    pip install onnx onnxruntime
    python scripts/export_demo.py --runs runs runs_memory --seed 0 --out docs/play

The map memory comes from runs_memory/ (notebook 06); a seed without one is exported without it.

Writes <out>/models/<run>.onnx (about 2 MB each) and <out>/world.json, then checks each exported model against
PyTorch on test clips, looped exactly as the page loops it. Given the real frame every step, its frames must match
evaluate.rollout's; on its own frames, the share of frames that differ visibly is reported (tiny rounding gaps can
grow there, as they do between PyTorch on two kinds of hardware). Rebuild the page afterwards with scripts/site.py
so it shows the Play section.
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frozen_world import dataset as D, demo                 # noqa: E402

TOLERANCE = 1e-4                                             # largest pixel gap allowed, given the real frame every step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs", "runs_memory"],
                    help="folders with the seed's runs (model.pt and config.json)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/play")
    ap.add_argument("--data", default="data", help="folder with test.npz, for the check")
    ap.add_argument("--check-clips", type=int, default=8, help="test clips to check each model on (0 skips)")
    a = ap.parse_args()

    states = None
    if a.check_clips:
        test, _, _ = D.load(Path(a.data) / "test.npz")
        states = {k: v[:a.check_clips] for k, v in test.items()}
    spec = demo.export(a.runs, a.seed, a.out, check_states=states)
    if states is not None:
        bad = [m["run"] for m in spec["models"] if m["check"]["step"] > TOLERANCE]
        if bad:
            (Path(a.out) / "world.json").unlink()            # without it the page leaves the demo out
            raise SystemExit(f"CHECK FAILED: exported models differ from PyTorch by more than {TOLERANCE}: {bad}. "
                             "Removed world.json, so the page will not show them.")
    print(f"wrote {Path(a.out) / 'world.json'} and {len(spec['models'])} models "
          f"({sum(m['bytes'] for m in spec['models']) / 1e6:.1f} MB)")
    if states is not None:
        print(f"check: every exported model matches PyTorch within {TOLERANCE} on {a.check_clips} clips, given the "
              "real frame every step")


if __name__ == "__main__":
    main()
