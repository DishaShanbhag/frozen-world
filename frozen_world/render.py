"""Turn clip states into RGB frames, and read states back out of frames.

Channels: red = ball, green = candle, blue = fixed scenery (lets a model tell
where the camera is). Edges are soft, so sub-pixel motion changes the pixels.

Rendering is done in torch on whole batches, so it can run on the GPU inside
the training loop instead of storing frames on disk.
"""

import numpy as np
import torch

from .config import GameConfig


def scenery(cfg: GameConfig) -> np.ndarray:
    """Fixed background (height, world_w) in [0, 1]: vertical bars of random size.

    Every camera position sees a different slice, so the view tells the model
    where it is.
    """
    rng = np.random.default_rng(cfg.landmark_seed)
    img = np.zeros((cfg.height, cfg.world_w), dtype=np.float32)
    x = 0
    while x < cfg.world_w:
        x += int(rng.integers(3, 9))
        w = int(rng.integers(1, 4))
        h = int(rng.integers(3, cfg.height // 2 + 1))
        img[cfg.height - h:, x:x + w] = rng.uniform(0.3, 0.8)
        x += w
    return img


def _as_tensor(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=torch.float32)
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)


@torch.no_grad()
def render(states: dict, cfg: GameConfig, device="cpu") -> torch.Tensor:
    """Render frames. Accepts numpy or torch states with a leading batch dim.

    Returns a float tensor (B, T, 3, height, view_w) in [0, 1].
    """
    cam = _as_tensor(states["cam_x"], device)
    bx, by = _as_tensor(states["ball_x"], device), _as_tensor(states["ball_y"], device)
    cx, ch = _as_tensor(states["candle_x"], device), _as_tensor(states["candle_h"], device)
    B, T = cam.shape
    H, V, r = cfg.height, cfg.view_w, cfg.ball_r

    cols = torch.arange(V, device=device, dtype=torch.float32)
    rows = torch.arange(H, device=device, dtype=torch.float32)
    wx = cam[..., None] + cols + 0.5                       # (B, T, V) world x of pixel centres
    py = rows + 0.5                                          # (H,)

    # Ball: anti-aliased disc.
    dx = wx[:, :, None, :] - bx[..., None, None]
    dy = py[None, None, :, None] - by[..., None, None]
    ball = (r + 0.5 - torch.sqrt(dx * dx + dy * dy)).clamp(0, 1)

    # Candle: bar of width candle_w standing on the floor, fractional top row.
    in_x = ((wx >= cx[:, None, None]) & (wx < cx[:, None, None] + cfg.candle_w)).float()
    cover = ((rows + 1)[None, None, :] - (H - ch[..., None])).clamp(0, 1)   # (B, T, H)
    candle = cover[..., None] * in_x[:, :, None, :]

    # Scenery: slice of the fixed background.
    bg = torch.as_tensor(scenery(cfg), device=device)
    idx = (cam.long()[..., None] + torch.arange(V, device=device)).clamp(0, cfg.world_w - 1)
    sky = bg[:, idx].permute(1, 2, 0, 3)                     # (B, T, H, V)

    return torch.stack([ball, candle, sky], dim=2)


@torch.no_grad()
def readout(frames: torch.Tensor, cam_x, cfg: GameConfig, min_mass=0.5):
    """Estimate object states from frames (real or predicted).

    Returns a dict of tensors with shape (B, T):
      ball_found, ball_x, ball_y  centre of mass of the red channel, in world x
      candle_found, candle_x, candle_h  tallest green column and its left edge
    An object counts as found when its channel holds at least `min_mass` of
    the mass a fully visible object would have.
    """
    f = frames.float().clamp(0, 1)
    cam = _as_tensor(cam_x, f.device)
    H, V = f.shape[-2:]
    cols = torch.arange(V, device=f.device, dtype=torch.float32) + 0.5
    rows = torch.arange(H, device=f.device, dtype=torch.float32) + 0.5

    red = f[:, :, 0]
    mass = red.sum((-1, -2))
    full = float(np.pi * (cfg.ball_r + 0.25) ** 2)
    safe = mass.clamp_min(1e-6)
    ball_x = cam + (red.sum(-2) * cols).sum(-1) / safe
    ball_y = (red.sum(-1) * rows).sum(-1) / safe

    green = f[:, :, 1]
    col_h = green.sum(-2)                                    # (B, T, V) height per column
    width = cfg.candle_w
    # Sum over a sliding window of candle_w columns, pick the best window.
    win = torch.nn.functional.avg_pool1d(col_h.reshape(-1, 1, V), width, 1).reshape(*col_h.shape[:2], -1)
    best, left = win.max(-1)
    return {
        "ball_found": mass >= min_mass * full,
        "ball_x": ball_x, "ball_y": ball_y,
        "candle_found": best * width >= min_mass * width,     # at least half a pixel tall
        "candle_x": cam + left.float(), "candle_h": best,
    }
