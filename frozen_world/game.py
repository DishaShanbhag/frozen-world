"""2D game simulator: one bouncing ball, one burning candle, a camera that pans.

All functions work on a batch of clips at once and return plain numpy arrays,
so clips can be stored as small state files and rendered to pixels later.

Time convention: ``action[:, t]`` is applied between frame t and frame t+1.
The last action of every clip is unused and set to 0.
"""

import numpy as np

from .config import GameConfig

LEFT, STAY, RIGHT = -1, 0, 1


# ----------------------------------------------------------------------------
# Object dynamics
# ----------------------------------------------------------------------------

def _bounce(p0, v, lo, hi, t):
    """Exact position and velocity of a point bouncing between lo and hi."""
    length = hi - lo
    u = (p0 - lo)[:, None] + v[:, None] * t[None, :]
    m = np.mod(u, 2 * length)
    pos = lo + np.where(m <= length, m, 2 * length - m)
    vel = np.where(m < length, 1.0, -1.0) * np.sign(v)[:, None] * np.abs(v)[:, None]
    return pos.astype(np.float32), vel.astype(np.float32)


def sample_objects(n, rng, cfg: GameConfig):
    """Random starting state for the ball and the candle in n clips."""
    r = cfg.ball_r
    speed = rng.uniform(cfg.ball_speed_min, cfg.ball_speed_max, n)
    angle = rng.uniform(0, 2 * np.pi, n)
    return {
        "ball_x0": rng.uniform(r, cfg.world_w - r, n),
        "ball_y0": rng.uniform(r, cfg.height - r, n),
        "ball_vx0": speed * np.cos(angle),
        "ball_vy0": speed * np.sin(angle),
        "candle_x": rng.integers(0, cfg.world_w - cfg.candle_w + 1, n).astype(np.float32),
        "candle_h0": rng.uniform(cfg.candle_h_min, cfg.candle_h_max, n),
        "burn_rate": rng.choice(np.asarray(cfg.burn_rates, dtype=np.float64), n),
    }


def roll_out_objects(obj, cfg: GameConfig):
    """Ball and candle state for every frame. Independent of the camera."""
    t = np.arange(cfg.clip_len, dtype=np.float64)
    r = cfg.ball_r
    bx, bvx = _bounce(obj["ball_x0"], obj["ball_vx0"], r, cfg.world_w - r, t)
    by, bvy = _bounce(obj["ball_y0"], obj["ball_vy0"], r, cfg.height - r, t)
    h = np.maximum(obj["candle_h0"][:, None] - obj["burn_rate"][:, None] * t[None, :], 0.0)
    return {
        "ball_x": bx, "ball_y": by, "ball_vx": bvx, "ball_vy": bvy,
        "candle_x": obj["candle_x"].astype(np.float32),
        "candle_h": h.astype(np.float32),
        "burn_rate": obj["burn_rate"].astype(np.float32),
    }


# ----------------------------------------------------------------------------
# Camera
# ----------------------------------------------------------------------------

def _legal(cam, a, cfg):
    """Replace actions that would push the camera past the world edge with STAY."""
    nxt = cam + a * cfg.cam_step
    return np.where((nxt < 0) | (nxt > cfg.cam_max), STAY, a)


def random_camera(n, rng, cfg: GameConfig):
    """Piecewise-constant random camera: hold an action for a random number of frames."""
    T = cfg.clip_len
    positions = np.arange(0, cfg.cam_max + 1, cfg.cam_step)
    cam = np.zeros((n, T), dtype=np.int16)
    act = np.zeros((n, T), dtype=np.int8)
    cam[:, 0] = rng.choice(positions, n)
    probs = [cfg.p_left, cfg.p_stay, 1 - cfg.p_left - cfg.p_stay]
    cur = np.zeros(n, dtype=np.int8)
    left = np.zeros(n, dtype=np.int64)
    for t in range(T - 1):
        new = left == 0
        k = int(new.sum())
        if k:
            cur[new] = rng.choice([LEFT, STAY, RIGHT], k, p=probs)
            left[new] = rng.integers(cfg.seg_len_min, cfg.seg_len_max + 1, k)
        a = _legal(cam[:, t], cur, cfg)
        act[:, t] = a
        cam[:, t + 1] = cam[:, t] + a * cfg.cam_step
        left -= 1
    return cam, act


def lookaway_camera(candle_x, gap, rng, cfg: GameConfig, observe=12):
    """Scripted camera: watch the candle, pan until it is hidden, wait `gap` frames, pan back.

    Used for the memory test, where the time spent looking away is controlled.
    Returns cam, act and the number of frames the script took.
    """
    n, T, s = len(candle_x), cfg.clip_len, cfg.cam_step
    w, V = cfg.candle_w, cfg.view_w
    cam = np.zeros((n, T), dtype=np.int16)
    act = np.zeros((n, T), dtype=np.int8)
    used = np.zeros(n, dtype=np.int64)
    positions = np.arange(0, cfg.cam_max + 1, s)
    for i, cx in enumerate(candle_x):
        ok = positions[(positions <= cx) & (cx + w <= positions + V)]
        c0 = int(rng.choice(ok))
        # Pan toward whichever side has room to fully hide the candle.
        need_r = int(np.ceil((cx + w - c0) / s))       # steps right until cam >= cx + w
        need_l = int(np.ceil((c0 + V - cx) / s))       # steps left until cam + V <= cx
        can_r = c0 + need_r * s <= cfg.cam_max
        can_l = c0 - need_l * s >= 0
        if can_r and (not can_l or rng.random() < 0.5):
            d, k = RIGHT, need_r
        elif can_l:
            d, k = LEFT, need_l
        else:
            raise ValueError("world too small to hide the candle")
        plan = [STAY] * observe + [d] * k + [STAY] * gap + [-d] * k
        if len(plan) > T - 1:
            raise ValueError(f"gap={gap} does not fit in a clip of {T} frames")
        plan += [STAY] * (T - 1 - len(plan))
        cam[i, 0] = c0
        for t, a in enumerate(plan):
            act[i, t] = a
            cam[i, t + 1] = cam[i, t] + a * s
        used[i] = observe + 2 * k + gap
    return cam, act, used


# ----------------------------------------------------------------------------
# Visibility and reappearance labels
# ----------------------------------------------------------------------------

def visibility(states, cfg: GameConfig):
    """Fully visible and fully hidden masks, shape (n, T), for the ball and the candle."""
    cam = states["cam_x"].astype(np.float32)
    lo, hi = cam, cam + cfg.view_w
    r, m = cfg.ball_r, 0.5   # 0.5 px margin for the soft ball edge
    bx = states["ball_x"]
    cx = states["candle_x"][:, None]
    w = cfg.candle_w
    return {
        "ball_vis": (bx - r - m >= lo) & (bx + r + m <= hi),
        "ball_hid": (bx + r + m <= lo) | (bx - r - m >= hi),
        "candle_vis": (cx >= lo) & (cx + w <= hi),
        "candle_hid": (cx + w <= lo) | (cx >= hi),
    }


def _reappear(vis, hid, min_gap):
    n, T = vis.shape
    t = np.arange(T)
    last_vis = np.maximum.accumulate(np.where(vis, t, -1), axis=1)
    prev = np.full((n, T), -1)
    prev[:, 1:] = last_vis[:, :-1]                        # last visible frame before t
    hid_cum = np.cumsum(hid, axis=1)
    hid_at_prev = np.where(prev >= 0, np.take_along_axis(hid_cum, np.maximum(prev, 0), 1), 0)
    hid_before = np.zeros((n, T), dtype=np.int64)
    hid_before[:, 1:] = hid_cum[:, :-1]
    gap_hidden = hid_before - hid_at_prev                 # hidden frames since last seen
    reappear = vis & (prev >= 0) & (gap_hidden >= min_gap)
    gap_len = np.where(reappear, t[None, :] - prev, 0)
    return reappear, gap_len, prev


def annotate(states, cfg: GameConfig):
    """Per-frame labels used for scoring.

    For every frame where an object comes back into full view after being fully
    hidden for at least ``cfg.min_gap`` frames:
      * ``*_reappear``  is True,
      * ``*_gap``       is the number of frames since it was last fully visible,
      * ``*_frozen_*``  is its state at that last visible frame, i.e. what a model
                        that froze the world would draw.
    """
    v = visibility(states, cfg)
    out = dict(v)
    for obj, keys in (("ball", ("ball_x", "ball_y")), ("candle", ("candle_h",))):
        re, gap, prev = _reappear(v[f"{obj}_vis"], v[f"{obj}_hid"], cfg.min_gap)
        out[f"{obj}_reappear"] = re
        out[f"{obj}_gap"] = gap.astype(np.int16)
        for k in keys:
            frozen = np.take_along_axis(states[k], np.maximum(prev, 0), 1)
            out[f"{obj}_frozen_{k.split('_')[1]}"] = np.where(re, frozen, np.nan).astype(np.float32)
    out["has_return"] = out["ball_reappear"].any(1) | out["candle_reappear"].any(1)
    out["moves"] = (states["action"] != STAY).sum(1).astype(np.int16)
    return out


# ----------------------------------------------------------------------------
# Whole clips
# ----------------------------------------------------------------------------

def simulate(n, rng, cfg: GameConfig, camera="random", gap=None):
    """Simulate n clips. Returns a dict of arrays (the clip "states")."""
    obj = sample_objects(n, rng, cfg)
    states = roll_out_objects(obj, cfg)
    if camera == "random":
        cam, act = random_camera(n, rng, cfg)
    elif camera == "lookaway":
        cam, act, _ = lookaway_camera(states["candle_x"], gap, rng, cfg)
    else:
        raise ValueError(camera)
    states["cam_x"], states["action"] = cam, act
    return states


def stand_still(states, rng, cfg: GameConfig, first=16):
    """The same clips with nothing moving: ball and candle hold their state from one random frame of the clip.

    The camera is untouched. The frame is drawn from `first` on, which gives returning candles the same
    heights as in the usual clips (mean 5.3 px in both), where returns come late and candles have burned down.
    """
    n, T = states["cam_x"].shape
    at = rng.integers(first, T, n)[:, None]
    out = dict(states)
    for k in ("ball_x", "ball_y", "candle_h"):
        out[k] = np.repeat(np.take_along_axis(states[k], at, 1), T, 1)
    for k in ("ball_vx", "ball_vy", "burn_rate"):
        out[k] = np.zeros_like(states[k])
    return out
