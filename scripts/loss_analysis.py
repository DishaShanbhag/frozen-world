"""Loss analysis over a runs folder: hidden-state head probe, event galleries and the loss sweep.

    python scripts/loss_analysis.py --runs runs --data data
    python scripts/loss_analysis.py --runs runs --data data --n-clips 1000                # quicker

Use cpu or cuda: evaluate.evaluate accumulates in float64, which Apple's mps does not support.
On one laptop CPU a run takes about 7 minutes on the full test set.

Writes:
    results/figures/loss_sweep.png                         loss sweep (memory on, 50% returns), mean ± std over seeds
    results/figures/gallery_<run>_<obj>.png                sampled returns per outcome, plus false alarms
    results/loss_analysis.md                               tables: loss sweep, head error by bucket, head vs drawn
    results/loss_analysis.json                             every number in the tables

No training and no change to scoring: models are run teacher forced with the repo's scoring.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                     # noqa: E402

from frozen_world import report as R, probe as P       # noqa: E402

SWEEP_NOTE = ("Memory on, 50% return clips, test set, teacher forced. Mean ± std over seeds (std needs 2+ seeds). "
              "val hidden is the last validation hidden-state loss in the run's history.")


def fmt(v, std=float("nan"), nd=1):
    if v is None or not np.isfinite(v):
        return "–"
    return f"{v:.{nd}f}" + (f" ± {std:.{nd}f}" if np.isfinite(std) else "")


def sweep_md(rows):
    out = ["| aux | object | seeds | correct % | frozen % | false alarm % | pixel MSE (x1e4) | val hidden |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['aux']:g} | {r['object']} | {','.join(map(str, r['seeds'])) or '–'} | "
                   f"{fmt(r['correct'], r['correct_std'])} | {fmt(r['frozen'], r['frozen_std'])} | "
                   f"{fmt(r['false_alarm'], r['false_alarm_std'], 2)} | "
                   f"{fmt(1e4 * r['pixel_mse'], 1e4 * r['pixel_mse_std'], 2)} | "
                   f"{fmt(r['val_hidden'], r['val_hidden_std'], 4)} |")
    return "\n".join(out)


def probe_md(probes):
    out = ["Mean absolute error of the hidden-state head in pixels (head / frozen guess). "
           "*visible*: object fully on screen; *hidden*: fully off screen; *return*: first frame back after "
           f"4+ hidden frames (evaluate.find_events). Frames before the object was first shown are left out. "
           "With aux 0 the head is never trained, so its numbers are only a reference.", "",
           "| run | aux | ball x vis | ball x hidden | ball x return | ball y hidden | ball y return | "
           "candle h vis | candle h hidden | candle h return |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for p in probes:
        b = p["buckets"]
        cell = lambda o, k, bk: f"{b[o][bk][k]['head']['mean']:.2f} / {b[o][bk][k]['frozen']['mean']:.2f}"
        out.append(f"| {p['run']} | {p['aux']:g} | {cell('ball', 'ball_x', 'visible')} | "
                   f"{cell('ball', 'ball_x', 'hidden')} | {cell('ball', 'ball_x', 'return')} | "
                   f"{cell('ball', 'ball_y', 'hidden')} | {cell('ball', 'ball_y', 'return')} | "
                   f"{cell('candle', 'candle_h', 'visible')} | {cell('candle', 'candle_h', 'hidden')} | "
                   f"{cell('candle', 'candle_h', 'return')} |")
    out += ["", f"Head against what was drawn, at scored returns. *head ok*: head within {P.NEAR_PX:g} px "
            "(ball: distance in x, y; candle: height). *knows, doesn't draw*: head ok but the drawn object is "
            "frozen or missing.", "",
            "| run | aux | object | returns | correct (head ok) | frozen (head ok) | missing (head ok) | "
            "wrong (head ok) | knows, doesn't draw |",
            "|---|---|---|---|---|---|---|---|---|"]
    for p in probes:
        for obj in ("ball", "candle"):
            d = p["drawn"][obj]
            c = lambda o: f"{d['by_outcome'][o]['events']} ({d['by_outcome'][o]['head_within_2px']})"
            share = d["knows_not_draws"] / d["events"] if d["events"] else float("nan")
            out.append(f"| {p['run']} | {p['aux']:g} | {obj} | {d['events']} | {c('correct')} | {c('frozen')} | "
                       f"{c('missing')} | {c('wrong')} | {d['knows_not_draws']} ({fmt(100 * share)}%) |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs", help="folder with one sub-folder per run")
    ap.add_argument("--data", default="data")
    ap.add_argument("--split", default="test", help="data file to probe: test or lookaway")
    ap.add_argument("--out", default="results")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-clips", type=int, default=None, help="probe only the first N clips (quicker)")
    ap.add_argument("--probe", default="sweep", choices=("sweep", "all"),
                    help="sweep: memory-on 50%%-return runs only; all: every run with a model.pt")
    ap.add_argument("--gallery-n", type=int, default=6)
    ap.add_argument("--no-gallery", action="store_true")
    a = ap.parse_args()

    runs_dir, out = Path(a.runs), Path(a.out)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    data_file = Path(a.data) / f"{a.split}.npz"
    runs = R.load_runs(runs_dir)
    print(f"{len(runs)} finished runs in {runs_dir}")

    rows = R.loss_sweep_figure(runs, fig_dir / "loss_sweep.png")
    print("wrote", fig_dir / "loss_sweep.png")

    pick = [r for r in runs if (runs_dir / r["name"] / "model.pt").exists()
            and (a.probe == "all" or (r["run"]["memory"] and r["run"]["train_file"] == "train_ret50"))]
    pick.sort(key=lambda r: (not r["run"]["memory"], r["run"]["train_file"], r["run"]["aux"], r["run"]["seed"]))
    probes, galleries = [], []
    for r in pick:
        t = time.time()
        p = P.head_while_hidden(runs_dir / r["name"], data_file, a.device, n_clips=a.n_clips, return_arrays=True)
        arrays = p.pop("_arrays")
        probes.append(p)
        print(f"probe {r['name']}: {time.time() - t:.0f}s")
        if not a.no_gallery:
            for obj in ("candle", "ball"):
                f = fig_dir / f"gallery_{r['name']}_{obj}.png"
                R.gallery(runs_dir / r["name"], data_file, obj, f, a.gallery_n, device=a.device, n_clips=a.n_clips,
                          scored=(arrays["results"], arrays["false_alarms"]))
                galleries.append(f.name)
                print("wrote", f)

    clips = probes[0]["clips"] if probes else 0
    md = [f"# Loss analysis: {runs_dir}", "",
          f"Made by `scripts/loss_analysis.py`. Probe on `{data_file.name}`, {clips} clips, teacher forced.", "",
          "## Loss sweep", "", SWEEP_NOTE, "", sweep_md(rows), "", "![loss sweep](figures/loss_sweep.png)", "",
          "## Hidden-state head while the object is hidden", "", probe_md(probes) if probes else "(no models found)",
          "", "## Galleries", ""] + [f"- [{g}](figures/{g})" for g in galleries]
    (out / "loss_analysis.md").write_text("\n".join(md) + "\n")
    (out / "loss_analysis.json").write_text(json.dumps({"sweep": rows, "probes": probes}, indent=1, default=float))
    print("wrote", out / "loss_analysis.md", "and", out / "loss_analysis.json")


if __name__ == "__main__":
    main()
