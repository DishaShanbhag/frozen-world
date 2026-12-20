"""Build, save and load clip datasets.

The data experiment changes one thing: the share of training clips in which a
hidden object comes back into view ("return" clips). In raw random clips, return
clips have much more camera movement than the others, so comparing them directly
would mix two effects. Every dataset here is therefore built with the same
distribution of camera movement, whatever its return share.

Return clips also show the objects on screen for more frames, which would give
the model more practice drawing them. So clips are matched on two things at
once: the number of camera moves and the number of frames objects are visible.
"""

import json
from pathlib import Path

import numpy as np

from .config import GameConfig
from . import game

STATE_KEYS = ("cam_x", "action", "ball_x", "ball_y", "ball_vx", "ball_vy",
              "candle_x", "candle_h", "burn_rate")

# Fixed seeds so every split and every return share is reproducible and the
# splits never share clips.
SEEDS = {"reference": 1000, "train": 2000, "val": 3000, "test": 4000, "lookaway": 5000}
MOVE_BIN = 4             # camera-movement histogram bin, in number of moves
VIS_BIN = 8              # object-visibility histogram bin, in object-frames
REFERENCE_SIZE = 100_000
LOOKAWAY_GAPS = (4, 8, 12, 16, 20, 24)
DATA_VERSION = 2          # bump when the datasets change, so notebooks rebuild them


def _concat(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def _take(states, idx):
    return {k: v[idx] for k, v in states.items()}


def _bin(a, cfg: GameConfig):
    """Joint bin of (camera moves, frames with the ball or candle fully visible)."""
    vis = a["ball_vis"].sum(1) + a["candle_vis"].sum(1)
    n_vis = 2 * cfg.clip_len // VIS_BIN + 1
    return (a["moves"] // MOVE_BIN).astype(np.int64) * n_vis + vis // VIS_BIN


def movement_target(cfg: GameConfig):
    """Shared histogram over joint bins: per bin, the overlap of return and no-return clips."""
    rng = np.random.default_rng(SEEDS["reference"])
    s = game.simulate(REFERENCE_SIZE, rng, cfg)
    a = game.annotate(s, cfg)
    bins = _bin(a, cfg)
    nb = int(bins.max()) + 1
    ret = np.bincount(bins[a["has_return"]], minlength=nb)
    non = np.bincount(bins[~a["has_return"]], minlength=nb)
    q = np.minimum(ret, non).astype(np.float64)
    return q / q.sum()


def _quotas(n, frac, q):
    """Split n clips over movement bins (largest remainder), then by label."""
    raw = n * q
    per_bin = np.floor(raw).astype(int)
    per_bin[np.argsort(raw - per_bin)[::-1][: n - per_bin.sum()]] += 1
    ret = np.round(per_bin * frac).astype(int)
    return ret, per_bin - ret


def build_split(n, return_frac, seed, cfg: GameConfig, q=None, chunk=20_000, max_rounds=200,
                still_returns=False):
    """n random clips with the given return share and the shared (moves, visibility) histogram.

    still_returns: in the return clips nothing moves, so every hidden object that comes back looks
    exactly as it was last seen. In the no-return clips objects move as always. A few bins can then
    never fill (with almost no camera moves, nothing that stands still comes back): after 20 rounds what
    is left of a return quota moves to the next bin of camera moves. About 3 clips in 10,000.
    """
    q = movement_target(cfg) if q is None else q
    need_ret, need_non = _quotas(n, return_frac, q)
    rng = np.random.default_rng(seed)
    picked = []
    for i in range(max_rounds):
        if need_ret.sum() + need_non.sum() == 0:
            break
        if still_returns and i and i % 20 == 0:
            n_vis = 2 * cfg.clip_len // VIS_BIN + 1
            left = need_ret.copy()
            need_ret[:] = 0
            need_ret[n_vis:] = left[:-n_vis]
            need_ret[-n_vis:] += left[-n_vis:]
        s = game.simulate(chunk, rng, cfg)
        pools = {False: s, True: game.stand_still(s, rng, cfg) if still_returns else s}
        for label, need in ((True, need_ret), (False, need_non)):
            s = pools[label]
            a = game.annotate(s, cfg)
            bins = _bin(a, cfg)                # bins past len(q) never match a quota
            for b in np.nonzero(need)[0]:
                idx = np.nonzero((a["has_return"] == label) & (bins == b))[0][: need[b]]
                if len(idx):
                    picked.append(_take(s, idx))
                    need[b] -= len(idx)
    else:
        raise RuntimeError("could not fill all movement bins; raise max_rounds")
    states = _concat(picked)
    order = np.random.default_rng(seed + 1).permutation(n)    # mix labels and bins
    return _take(states, order)


def build_lookaway(n_per_gap, seed, cfg: GameConfig, gaps=LOOKAWAY_GAPS):
    """Scripted memory-test clips: watch the candle, look away for `gap` frames, look back."""
    rng = np.random.default_rng(seed)
    parts = []
    for g in gaps:
        s = game.simulate(n_per_gap, rng, cfg, camera="lookaway", gap=g)
        s["script_gap"] = np.full(n_per_gap, g, dtype=np.int16)
        parts.append(s)
    return _concat(parts)


def summary(states, cfg: GameConfig) -> dict:
    """Numbers to check a dataset is what it claims to be."""
    a = game.annotate(states, cfg)
    hr = a["has_return"]
    out = {"clips": int(len(hr)), "return_share": float(hr.mean()),
           "ball_return_share": float(a["ball_reappear"].any(1).mean()),
           "candle_return_share": float(a["candle_reappear"].any(1).mean()),
           "moves_mean": float(a["moves"].mean())}
    for name, m in (("return", hr), ("no_return", ~hr)):
        if m.any():
            out[f"moves_mean_{name}"] = float(a["moves"][m].mean())
            out[f"ball_visible_share_{name}"] = float(a["ball_vis"][m].mean())
            out[f"candle_visible_share_{name}"] = float(a["candle_vis"][m].mean())
    return out


def save(path, states, cfg: GameConfig, meta=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    info = {"config": cfg.to_dict(), "summary": summary(states, cfg), **(meta or {})}
    np.savez_compressed(path, **states, meta=np.array(json.dumps(info)))
    return info


def load(path):
    with np.load(path) as z:
        states = {k: z[k] for k in z.files if k != "meta"}
        info = json.loads(str(z["meta"]))
    return states, GameConfig.from_dict(info["config"]), info


try:
    import torch

    class ClipDataset(torch.utils.data.Dataset):
        """Clip states plus scoring labels as tensors. Render a batch with
        ``frozen_world.render.render(batch, cfg, device)`` inside the training loop."""

        def __init__(self, path):
            self.states, self.cfg, self.info = load(path)
            labels = game.annotate(self.states, self.cfg)
            keep = [k for k in labels if k not in ("has_return", "moves")]
            self.data = {**self.states, **{k: labels[k] for k in keep}}
            self.data["has_return"] = labels["has_return"]
            self.n = len(self.states["cam_x"])

        def __len__(self):
            return self.n

        def __getitem__(self, i):
            return {k: torch.as_tensor(v[i]) for k, v in self.data.items()}
except ImportError:  # numpy-only use (e.g. generating data) does not need torch
    pass
