"""Save a GIF of a few clips, with the whole world shown above the camera view.

    python scripts/preview.py --data data/lookaway.npz --out results/figures/lookaway.gif
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import imageio.v2 as imageio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frozen_world import dataset as D, game                  # noqa: E402
from frozen_world.render import render                        # noqa: E402

SCALE = 4


def world_strip(states, cfg, i):
    """Render the full world for clip i by placing the camera at every position."""
    T = cfg.clip_len
    tiles = []
    for c in range(0, cfg.world_w, cfg.view_w):
        s = {k: v[i:i + 1] for k, v in states.items()}
        s["cam_x"] = np.full((1, T), c, dtype=np.int16)
        tiles.append(render(s, cfg)[0].numpy())
    return np.concatenate(tiles, axis=-1)                      # (T, 3, H, world_w)


def to_rgb(x):
    img = (np.clip(x.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
    return np.kron(img, np.ones((SCALE, SCALE, 1), dtype=np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clips", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    states, cfg, _ = D.load(args.data)
    a = game.annotate(states, cfg)
    view = render({k: v[args.clips] for k, v in states.items()}, cfg).numpy()
    worlds = [world_strip(states, cfg, i) for i in args.clips]
    frames = []
    for t in range(cfg.clip_len):
        rows = []
        for j, i in enumerate(args.clips):
            world = to_rgb(worlds[j][t])
            cam = int(states["cam_x"][i, t]) * SCALE
            world[:, cam:cam + 1] = world[:, cam + cfg.view_w * SCALE - 1:cam + cfg.view_w * SCALE] = 255
            v = to_rgb(view[j, t])
            if a["candle_reappear"][i, t] or a["ball_reappear"][i, t]:
                v[:SCALE] = [255, 255, 0]                       # yellow bar: an object just came back
            pad = np.zeros((v.shape[0], world.shape[1] - v.shape[1], 3), dtype=np.uint8)
            rows += [world, np.concatenate([v, pad], 1), np.full((SCALE * 2, world.shape[1], 3), 60, np.uint8)]
        frames.append(np.concatenate(rows, 0))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(args.out, frames, duration=100, loop=0)     # milliseconds per frame
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
