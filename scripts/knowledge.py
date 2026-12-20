"""Know or draw? Probe what each saved run's memory holds at a return, and retrain decoders on frozen memories.

    python scripts/knowledge.py --runs runs --data data --out results
    python scripts/knowledge.py --runs runs runs_reach --data data --out results --redraw mem1_aux1_train_ret50_s0 mem0_aux0_train_ret50_s0

Writes <out>/knowledge.json. Runs already in it are skipped. Each --redraw run (from the first --runs folder)
gets two new decoders, the original kind and one that can read the whole memory, saved in <runs>_redraw/ and probed and scored like the originals. See frozen_world/knowledge.py.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frozen_world import dataset as D, knowledge as K             # noqa: E402
from frozen_world.lookaway import best_device                     # noqa: E402
from frozen_world.report import load_model, print_rows            # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--redraw", nargs="*", default=[], help="runs whose decoder to retrain on their frozen memory")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--fit-clips", type=int, default=10_000, help="training clips whose returns the probe is fitted on")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    roots = [Path(r) for r in a.runs]
    redrawn = roots[0].with_name(roots[0].name + "_redraw")
    device = a.device or best_device()
    f = Path(a.out) / "knowledge.json"
    saved = json.loads(f.read_text()) if f.exists() else {}

    for name in a.redraw:
        for reach in (False, True):
            K.redraw(roots[0] / name, a.data, redrawn, reach=reach, steps=a.steps, device=device,
                     log=lambda m: print(m, flush=True))

    todo = [(pre + d.parent.name + tag, d.parent) for root, pre, tag in (*((r, "" if r == roots[0] else r.name + "/", "") for r in roots), (redrawn, "", "_redraw"))
            for d in sorted(root.glob("*/model.pt")) if pre + d.parent.name + tag not in saved]
    if todo:
        train, cfg, _ = D.load(Path(a.data) / "train_ret50.npz")
        test, _, _ = D.load(Path(a.data) / "test.npz")
        fit_on = K.scored_returns({k: v[:a.fit_clips] for k, v in train.items()}, cfg)
        test_on = K.scored_returns(test, cfg)
        for name, d in todo:
            saved[name] = K.probe(load_model(d, device)[0], fit_on, test_on, cfg, device)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(saved, indent=2))
            print(f"probed {name}: " + " | ".join(
                f"{o} whole {r['probe']['median_px']:.2f} edge {r['probe_edge']['median_px']:.2f} "
                f"rest {r['probe_rest']['median_px']:.2f} px, drawn {100 * r['correct']:.1f}%"
                for o, r in saved[name].items()), flush=True)

    for obj in ("candle", "ball"):
        ref = next(iter(saved.values()))[obj]
        print(f"\n{obj}: {ref['returns']} test returns. Median error of the last-seen state {ref['last_seen']['median_px']:.1f} px, "
              f"of one constant guess {ref['constant']['median_px']:.1f} px")
        print_rows([{"run": n, **{f"{w} px": f"{r[obj][k]['median_px']:.2f}" for w, k in
                                  (("memory", "probe"), ("edge", "probe_edge"), ("rest", "probe_rest"))},
                     f"edge within {K.CLOSE:g} px %": f"{100 * r[obj]['probe_edge']['close']:.0f}",
                     "drawn brightness": f"{r[obj]['brightness']:.2f}",
                     "drawn correct %": f"{100 * r[obj]['correct']:.1f}"} for n, r in sorted(saved.items())])


if __name__ == "__main__":
    main()
