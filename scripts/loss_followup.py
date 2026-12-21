"""Follow-up checks for the loss sweep (memory on, 50% return clips, aux 0 / 0.1 / 1 / 10).

    python scripts/loss_followup.py --runs runs --data data --out results/seed1_loss
    python scripts/loss_followup.py --runs runs --data data --out results/seed1_loss --device cuda

For every plain loss-sweep run (memory on, train_ret50, no reach, gru memory) with a model.pt in --runs:

1. Validation hidden-state loss per state dimension (ball x, y, vx, vy, candle height, candle x), on val.npz
   in full precision, overall and split by the object's visibility in the target frame: visible, partly
   visible, fully hidden after it was seen, fully hidden and never seen yet. The first 256 clips reproduce
   the val_hidden of the run's history, as a check. This shows where the plateau of val_hidden comes from.
2. A table for ball and candle from each results.json: correct, frozen, missing, wrong, false alarm and pixel
   MSE, teacher forced and free-running (rollout), test set.
3. Head against freezing at the scored test returns (the events evaluate.evaluate scores, which depend only
   on the clips): share of returns where the hidden-state head is within 2 px of the truth, against the
   last-seen state; mean and median error in px; how often the head is closer. Ball: distance in (x, y);
   candle: height.

Writes <out>/followup.json and <out>/followup.md. No training and no change to scoring.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                                     # noqa: E402
import torch                                                           # noqa: E402

from frozen_world import dataset as D, evaluate as E, game, report as R   # noqa: E402
from frozen_world.models import state_targets                          # noqa: E402
from frozen_world.render import render                                 # noqa: E402

DIMS = ["ball_x", "ball_y", "ball_vx", "ball_vy", "candle_h", "candle_x"]
OBJ = {d: ("ball" if d.startswith("ball") else "candle") for d in DIMS}
NEAR_PX = 2.0
SWEEP_AUX = (0.0, 0.1, 1.0, 10.0)


@torch.no_grad()
def heads(model, states, cfg, device, clips=None, chunk=32):
    """Hidden-state head output (n, T-1, 6) in full precision; index t-1 is frame t."""
    idx = np.arange(len(states["cam_x"])) if clips is None else clips
    out = []
    for i in range(0, len(idx), chunk):
        sb = {k: torch.as_tensor(v[idx[i:i + chunk]]).to(device) for k, v in states.items()}
        out.append(model(render(sb, cfg, device), sb["action"])[1].float().cpu().numpy())
    return np.concatenate(out)


def visibility_buckets(states, cfg):
    """Per object, (n, T-1) masks for the target frames 1..T-1."""
    vis = game.visibility(states, cfg)
    t = np.arange(states["cam_x"].shape[1])
    out = {}
    for o in ("ball", "candle"):
        shown = np.maximum.accumulate(np.where(~vis[f"{o}_hid"], t, -1), axis=1)[:, 1:]
        v, h = vis[f"{o}_vis"][:, 1:], vis[f"{o}_hid"][:, 1:]
        out[o] = {"visible": v, "partial": ~v & ~h, "hidden_seen": h & (shown >= 0),
                  "hidden_never_seen": h & (shown < 0)}
    return out


def val_by_dimension(model, val, cfg, device, history_val_hidden):
    tgt = state_targets({k: torch.as_tensor(v) for k, v in val.items()}, cfg).numpy()
    se = (heads(model, val, cfg, device) - tgt) ** 2
    buckets = visibility_buckets(val, cfg)
    dims = {}
    for j, d in enumerate(DIMS):
        dims[d] = {"all": float(se[..., j].mean()), "share_of_total": float(se[..., j].mean() / se.mean() / len(DIMS)),
                   **{k: float(se[..., j][m].mean()) if m.any() else None for k, m in buckets[OBJ[d]].items()}}
    return {"history_val_hidden": history_val_hidden, "first256_total": float(se[:256].mean()),
            "all_total": float(se.mean()), "dims": dims,
            "bucket_frac": {o: {k: float(m.mean()) for k, m in b.items()} for o, b in buckets.items()}}


def head_vs_frozen(model, test, cfg, device, scored, events):
    out = {}
    for o in ("ball", "candle"):
        r = scored[o]
        clips, inv = np.unique(r["clip"], return_inverse=True)
        hp = heads(model, test, cfg, device, clips)[inv, r["t"] - 1]
        key = {(a, b): i for i, (a, b) in enumerate(zip(events[o]["clip"], events[o]["t"]))}
        k = np.array([key[(a, b)] for a, b in zip(r["clip"], r["t"])], dtype=int)
        if o == "ball":
            tx, ty = test["ball_x"][r["clip"], r["t"]], test["ball_y"][r["clip"], r["t"]]
            head = np.hypot(hp[:, 0] * cfg.world_w - tx, hp[:, 1] * cfg.height - ty)
            frz = np.hypot(events[o]["frozen_ball_x"][k] - tx, events[o]["frozen_ball_y"][k] - ty)
        else:
            th = test["candle_h"][r["clip"], r["t"]]
            head = np.abs(hp[:, 4] * cfg.candle_h_max - th)
            frz = np.abs(events[o]["frozen_candle_h"][k] - th)
        hn, fn = head <= NEAR_PX, frz <= NEAR_PX
        out[o] = {"events": int(len(head)), "head_within_2px": float(hn.mean()), "frozen_within_2px": float(fn.mean()),
                  "head_mean_px": float(head.mean()), "frozen_mean_px": float(frz.mean()),
                  "head_median_px": float(np.median(head)), "frozen_median_px": float(np.median(frz)),
                  "head_closer": float((head < frz).mean()), "both": int((hn & fn).sum()),
                  "head_only": int((hn & ~fn).sum()), "frozen_only": int((~hn & fn).sum())}
    return out


def outcome_table(res):
    rows = []
    for o in ("ball", "candle"):
        for mode in ("teacher_forced", "rollout"):
            s = res["scores"][f"test/{mode}"]
            rows.append({"object": o, "mode": mode, "events": s[o]["events"],
                         **{k: 100 * s[o][k] for k in (*E.OUTCOMES, "false_alarm")}, "pixel_mse": s["pixel_mse"][o]})
    return rows


def markdown(out):
    md = ["# Loss sweep follow-up", "", "## Validation hidden-state MSE per dimension (normalised units)", "",
          "| run | dim | all | share | visible | partial | hidden, seen | hidden, never seen |", "|---|---|---|---|---|---|---|---|"]
    f = lambda v: "–" if v is None else f"{v:.4f}"
    for n, r in out["runs"].items():
        for d, y in r["val"]["dims"].items():
            md.append(f"| {n} | {d} | {y['all']:.4f} | {100 * y['share_of_total']:.0f}% | {f(y['visible'])} | "
                      f"{f(y['partial'])} | {f(y['hidden_seen'])} | {f(y['hidden_never_seen'])} |")
    md += ["", "## Test set outcomes (%), pixel MSE x1e4", "",
           "| run | object | mode | events | correct | frozen | missing | wrong | false alarm | pixel MSE |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in out["runs"].items():
        for x in r["outcomes"]:
            md.append(f"| {n} | {x['object']} | {x['mode']} | {x['events']} | {x['correct']:.1f} | {x['frozen']:.1f} | "
                      f"{x['missing']:.1f} | {x['wrong']:.1f} | {x['false_alarm']:.2f} | {1e4 * x['pixel_mse']:.2f} |")
    md += ["", f"## Head against freezing at scored test returns (within {NEAR_PX:g} px)", "",
           "| run | object | returns | head within 2 px | frozen within 2 px | mean px head / frozen | head closer |",
           "|---|---|---|---|---|---|---|"]
    for n, r in out["runs"].items():
        for o, y in r["head_vs_frozen"].items():
            md.append(f"| {n} | {o} | {y['events']} | {100 * y['head_within_2px']:.1f}% | {100 * y['frozen_within_2px']:.1f}% | "
                      f"{y['head_mean_px']:.2f} / {y['frozen_mean_px']:.2f} | {100 * y['head_closer']:.0f}% |")
    md += ["", "Scored returns need the true and last-seen renderings to differ clearly, so freezing is rarely within "
           "2 px there by construction; compare the mean errors."]
    return "\n".join(md) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs", help="folder with one sub-folder per run")
    ap.add_argument("--data", default="data", help="folder with val.npz and test.npz")
    ap.add_argument("--out", default="results/loss_followup")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    runs_dir, device = Path(a.runs), torch.device(a.device)
    picked = [r for r in R.load_runs(runs_dir)
              if r["run"]["memory"] and r["run"]["train_file"] == "train_ret50" and not r["run"].get("reach")
              and r["run"].get("core", "gru") == "gru" and any(np.isclose(r["run"]["aux"], x) for x in SWEEP_AUX)
              and (runs_dir / r["name"] / "model.pt").exists()]
    picked.sort(key=lambda r: (r["run"]["aux"], r["run"]["seed"]))
    print("runs:", [r["name"] for r in picked], flush=True)

    val, cfg, _ = D.load(Path(a.data) / "val.npz")
    test, _, _ = D.load(Path(a.data) / "test.npz")
    scored, _ = E.evaluate(E.reference("oracle", cfg), test, cfg)       # which returns are scored depends only on the clips
    events = {o: E.find_events(test, cfg, o) for o in ("ball", "candle")}
    out = {"near_px": NEAR_PX, "runs": {}}
    for r in picked:
        model, _ = R.load_model(runs_dir / r["name"], device)
        out["runs"][r["name"]] = {
            "aux": r["run"]["aux"], "seed": r["run"]["seed"],
            "val": val_by_dimension(model, val, cfg, device, r["history"][-1]["val_hidden"]),
            "outcomes": outcome_table(r),
            "head_vs_frozen": head_vs_frozen(model, test, cfg, device, scored, events)}
        print("done", r["name"], flush=True)
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "followup.json").write_text(json.dumps(out, indent=1))
    (o / "followup.md").write_text(markdown(out))
    print("wrote", o / "followup.json", "and", o / "followup.md")


if __name__ == "__main__":
    main()
