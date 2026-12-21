"""Train one world model and score it. Safe to stop and rerun: it resumes from its
last checkpoint and skips runs that are already finished.

    python -m frozen_world.train --data data --out runs --memory 1 --aux 0 --train-file train_ret50 --seed 0
"""

import argparse
import json
import math
import time
from dataclasses import dataclass, asdict, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import dataset as D, evaluate as E
from .models import build, state_targets, count_params
from .render import render


@dataclass
class RunConfig:
    # what the experiments change
    memory: bool = True                  # memory experiment: carry the core state or reset it
    aux: float = 0.0                     # loss experiment: weight of the hidden-state loss
    train_file: str = "train_ret50"      # data experiment: which return share to train on
    seed: int = 0
    reach: bool = False                  # decoder can read the whole core state, not only nearby cells
    core: str = "gru"                    # kind of memory: gru, map or attention (models.py)
    # fixed for every run
    steps: int = 6000
    batch: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup: int = 200
    grad_clip: float = 1.0
    k: int = 4                           # frames in the input window
    ch: int = 64
    eval_every: int = 500
    ckpt_every: int = 500
    rollout_context: int = 16
    # weighted loss: how much a pixel counts when it comes back into view (coming_back); 1 = the ordinary loss
    back: float = 1.0
    mirror: bool = False                 # control: the same weight at the opposite edge, which the input already shows

    @property
    def name(self):
        aux = f"{self.aux:g}".replace(".", "p")
        back = "" if self.back == 1 else f"_back{self.back:g}{'mirror' if self.mirror else ''}"
        return (f"mem{int(self.memory)}_aux{aux}_{self.train_file}{'_reach' if self.reach else ''}"
                f"{'' if self.core == 'gru' else '_' + self.core}{back}_s{self.seed}")


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _amp_dtype(device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return None   # T4 and CPU: full precision, avoids fp16 loss scaling


def _lr(step, rc):
    if step < rc.warmup:
        return rc.lr * (step + 1) / rc.warmup
    p = (step - rc.warmup) / max(1, rc.steps - rc.warmup)
    return rc.lr * 0.5 * (1 + math.cos(math.pi * p))


def coming_back(action, view_w, cam_step, k):
    """(B, T-1, view_w): columns of frames 1 .. T-1 that come back into view.

    Shown by an earlier frame of the clip, but by none of the k frames the model is given, so only its memory can
    fill them in. Worked out from the camera actions alone: no object positions, nothing about what is there.
    """
    B, T = action.shape
    cam = F.pad(torch.cumsum(action[:, :-1].long(), 1), (1, 0)) * cam_step                      # relative to frame 0
    col = cam[:, 1:, None] + torch.arange(view_w, device=action.device)                         # world column, (B, T-1, view_w)
    shows = (col[:, :, None] >= cam[:, None, :, None]) & (col[:, :, None] < cam[:, None, :, None] + view_w)
    s, t = torch.arange(T, device=action.device)[None], torch.arange(T - 1, device=action.device)[:, None]
    given = (s <= t) & (s > t - k)                                                              # frame t + 1 is drawn from these
    return (shows & (s <= t)[None, :, :, None]).any(2) & ~(shows & given[None, :, :, None]).any(2)


def losses(model, sb, cfg, rc):
    frames = render(sb, cfg, sb["cam_x"].device)
    logits, state = model(frames, sb["action"])
    target = frames[:, 1:]
    if rc.back == 1:
        pix = F.binary_cross_entropy_with_logits(logits.float(), target)
    else:
        m = coming_back(sb["action"], cfg.view_w, cfg.cam_step, rc.k)
        w = 1 + (rc.back - 1) * (m.flip(-1) if rc.mirror else m).float()
        w = w[:, :, None, None].expand(target.shape)
        pix = (F.binary_cross_entropy_with_logits(logits.float(), target, reduction="none") * w).sum() / w.sum()
    hid = F.mse_loss(state.float(), state_targets(sb, cfg))
    return pix, hid


@torch.no_grad()
def val_loss(model, val, cfg, rc, device, amp, n=256, chunk=32):
    """Losses on the first n validation clips, in chunks to bound memory. Always the ordinary pixel loss, so runs compare."""
    model.eval()
    rc = replace(rc, back=1.0)
    n = min(n, len(val["cam_x"]))
    tot = [0.0, 0.0]
    for i in range(0, n, chunk):
        sb = {k: v[i:i + chunk] for k, v in val.items()}
        with torch.autocast(device.type, dtype=amp or torch.float32, enabled=amp is not None):
            pix, hid = losses(model, sb, cfg, rc)
        tot[0] += float(pix) * len(sb["cam_x"]); tot[1] += float(hid) * len(sb["cam_x"])
    model.train()
    return tot[0] / n, tot[1] / n


def score(model, cfg, rc, data_dir, device, amp):
    """Teacher-forced and free-running scores on the test and look-away sets."""
    out = {}
    for split in ("test", "lookaway"):
        states, _, _ = D.load(Path(data_dir) / f"{split}.npz")
        for mode, pred, min_t in (("teacher_forced", E.teacher_forced(model, cfg, amp), 1),
                                  ("rollout", E.rollout(model, cfg, rc.rollout_context), rc.rollout_context)):
            res, pixel = E.evaluate(pred, states, cfg, device, min_t=min_t)
            out[f"{split}/{mode}"] = {"pixel_mse": pixel, **E.summarize(res)}
    return out


def run(rc: RunConfig, data_dir, out_dir, log=print):
    if rc.aux and rc.core == "map":
        raise ValueError("the hidden-state head reads the part of the map in view, so it cannot be asked about hidden objects")
    out = Path(out_dir) / rc.name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "results.json").exists():
        log(f"{rc.name}: already finished, skipping")
        return json.loads((out / "results.json").read_text())

    device = _device()
    amp = _amp_dtype(device)
    torch.manual_seed(rc.seed)
    np.random.seed(rc.seed)

    train_states, cfg, _ = D.load(Path(data_dir) / f"{rc.train_file}.npz")
    val_states, _, _ = D.load(Path(data_dir) / "val.npz")
    to_dev = lambda s: {k: torch.as_tensor(v).to(device) for k, v in s.items()}
    train, val = to_dev(train_states), to_dev(val_states)
    n = len(train_states["cam_x"])

    model = build(asdict(rc), cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=rc.lr, weight_decay=rc.weight_decay)
    gen = torch.Generator(device="cpu").manual_seed(rc.seed)
    step, history = 0, []

    ckpt = out / "checkpoint.pt"
    if ckpt.exists():
        c = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"])
        gen.set_state(c["gen"].cpu())   # the sampler runs on CPU; map_location may have moved it
        step, history = c["step"], c["history"]
        log(f"{rc.name}: resuming at step {step}")
    else:
        (out / "config.json").write_text(json.dumps({"run": asdict(rc), "game": cfg.to_dict(),
                                                     "params": count_params(model)}, indent=2))
        log(f"{rc.name}: {count_params(model):,} parameters on {device}"
            f"{' (' + str(amp).split('.')[-1] + ')' if amp else ''}")

    model.train()
    t0, seen = time.time(), 0
    while step < rc.steps:
        for g in opt.param_groups:
            g["lr"] = _lr(step, rc)
        idx = torch.randint(n, (rc.batch,), generator=gen).to(device)
        sb = {k: v[idx] for k, v in train.items()}
        with torch.autocast(device.type, dtype=amp or torch.float32, enabled=amp is not None):
            pix, hid = losses(model, sb, cfg, rc)
        loss = pix + rc.aux * hid
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), rc.grad_clip)
        opt.step()
        step += 1
        seen += 1

        msg = None
        if step % rc.eval_every == 0 or step == rc.steps:
            vp, vh = val_loss(model, val, cfg, rc, device, amp)
            rate = seen / (time.time() - t0)
            history.append({"step": step, "train_pixel": pix.item(), "train_hidden": hid.item(),
                            "val_pixel": vp, "val_hidden": vh, "steps_per_s": rate})
            eta = (rc.steps - step) / rate / 60
            msg = (f"{rc.name} step {step:5d}  pixel {pix.item():.4f}  hidden {hid.item():.4f}  "
                   f"val pixel {vp:.4f}  val hidden {vh:.4f}  {rate:.1f} it/s  ~{eta:.0f} min left")
        if step % rc.ckpt_every == 0 or step == rc.steps:   # save before logging, so a stop never loses it
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(),
                        "step": step, "history": history}, ckpt)
        if msg:
            log(msg)

    torch.save(model.state_dict(), out / "model.pt")
    log(f"{rc.name}: scoring")
    results = {"run": asdict(rc), "name": rc.name, "params": count_params(model),
               "device": str(device), "history": history, "scoring_version": E.SCORING_VERSION,
               "scores": score(model, cfg, rc, data_dir, device, amp)}
    (out / "results.json").write_text(json.dumps(results, indent=2))
    ckpt.unlink(missing_ok=True)
    return results


def rescore(run_dir, data_dir, log=print):
    """Re-score a finished run with the current scoring, without retraining."""
    run_dir = Path(run_dir)
    f = run_dir / "results.json"
    res = json.loads(f.read_text())
    if res.get("scoring_version") == E.SCORING_VERSION:
        return res
    device = _device()
    amp = _amp_dtype(device)
    rc = RunConfig(**res["run"])
    _, cfg, _ = D.load(Path(data_dir) / "val.npz")
    model = build(asdict(rc), cfg).to(device)
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device))
    log(f"{res['name']}: rescoring (scoring version {res.get('scoring_version', 1)} -> {E.SCORING_VERSION})")
    res["scores"] = score(model, cfg, rc, data_dir, device, amp)
    res["scoring_version"] = E.SCORING_VERSION
    f.write_text(json.dumps(res, indent=2))
    return res


def rescore_all(runs_dir, data_dir, log=print):
    """Re-score every finished run under runs_dir (pilot runs included) whose scores are out of date."""
    for f in sorted(Path(runs_dir).glob("**/results.json")):
        if (f.parent / "model.pt").exists():
            rescore(f.parent, data_dir, log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs")
    for f, v in asdict(RunConfig()).items():
        ap.add_argument(f"--{f.replace('_', '-')}", type=type(v) if not isinstance(v, bool) else int, default=v)
    a = vars(ap.parse_args())
    data, out = a.pop("data"), a.pop("out")
    a["memory"], a["reach"], a["mirror"] = bool(a["memory"]), bool(a["reach"]), bool(a["mirror"])
    run(RunConfig(**a), data, out)


if __name__ == "__main__":
    main()
