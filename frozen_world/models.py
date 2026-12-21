"""Neural game engine: predicts the next frame from recent frames and the camera action.

One architecture, with memory switched on or off:

    memory=False  the core state is reset to zero every step, so the model only
                  knows what is in the last `k` frames.
    memory=True   the same core state is carried through the whole clip
                  (a convolutional GRU), so the model can remember hidden objects.

Both versions have exactly the same layers and parameter count, so memory is the
only thing that changes between them.

Three kinds of memory share the encoder and decoder (core="gru" is the one above):

    gru        a grid the size of the view that moves with the camera. What leaves the view has
               no place of its own in it.
    map        the same ConvGRU, layer for layer, on a grid as wide as the camera can travel. Frames
               are written where the camera is and read where it goes next, so every spot keeps
               its place and keeps being updated while nobody looks. The position comes from adding
               up the camera actions, which every model gets; no true position is used.
    attention  a small transformer: every step attends to all past frames.

The world-state head predicts the true ball and candle state for the next frame,
visible or not. It always exists; the loss experiment decides whether it is
trained (aux_weight > 0) or ignored (aux_weight = 0).

reach=True adds one path from the whole core state to every cell the decoder reads. The
decoder is convolutional, so without it a pixel can only use core cells a few pixels away,
while the world-state head reads the whole grid. The path starts at zero, so adding it to
a trained model changes nothing until it is trained.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N_ACTIONS = 3            # left, stay, right
CORES = ("gru", "map", "attention")
STATE_DIM = 6            # ball x, y, vx, vy, candle height, candle x (normalised)


def block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1), nn.GroupNorm(8, cout), nn.SiLU())


class ConvGRU(nn.Module):
    def __init__(self, cin, ch):
        super().__init__()
        self.gates = nn.Conv2d(cin + ch, 2 * ch, 3, padding=1)
        self.cand = nn.Conv2d(cin + ch, ch, 3, padding=1)

    def forward(self, x, h):
        z, r = torch.sigmoid(self.gates(torch.cat([x, h], 1))).chunk(2, 1)
        n = torch.tanh(self.cand(torch.cat([x, r * h], 1)))
        return (1 - z) * h + z * n


class FrameAttention(nn.Module):
    """Transformer over the cells of all frames so far. A frame sees itself and earlier frames, never later ones."""

    def __init__(self, ch, cells, dim=96, heads=4, layers=2):
        super().__init__()
        self.dim, self.heads = dim, heads
        self.inp, self.out = nn.Linear(ch, dim), nn.Linear(dim, ch)
        self.place = nn.Parameter(0.02 * torch.randn(cells, dim))
        self.layers = nn.ModuleList(nn.ModuleDict({
            "n1": nn.LayerNorm(dim), "q": nn.Linear(dim, dim), "kv": nn.Linear(dim, 2 * dim), "o": nn.Linear(dim, dim),
            "n2": nn.LayerNorm(dim), "ff": nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)),
        }) for _ in range(layers))

    def _time(self, t):
        """Sinusoidal code of the frame numbers t (T,), as (T, dim)."""
        f = torch.exp(torch.arange(0, self.dim, 2, device=t.device) * (-math.log(1000.0) / self.dim))
        a = t[:, None].float() * f
        return torch.cat([a.sin(), a.cos()], 1)

    def forward(self, z, past=None):
        """z (B, T, ch, H, W): new frames. past: what an earlier call returned. Returns (same shape as z, past)."""
        B, T, C, H, W = z.shape
        n, seen = H * W, past[0].shape[1] // (H * W) if past else 0
        t = torch.arange(seen, seen + T, device=z.device)
        x = self.inp(z.flatten(3).transpose(2, 3)) + self.place + self._time(t)[:, None]
        x = x.flatten(1, 2)                                                        # (B, T * cells, dim)
        mask = None
        if T > 1:
            every = torch.arange(seen + T, device=z.device).repeat_interleave(n)
            mask = t.repeat_interleave(n)[:, None] >= every[None]
        split = lambda y: y.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        kept = []
        for i, m in enumerate(self.layers):
            new = m["n1"](x)
            mem = torch.cat([past[i], new], 1) if past else new
            kept.append(mem)
            k, v = m["kv"](mem).chunk(2, -1)
            y = F.scaled_dot_product_attention(split(m["q"](new)), split(k), split(v), attn_mask=mask)
            x = x + m["o"](y.transpose(1, 2).flatten(2))
            x = x + m["ff"](m["n2"](x))
        return self.out(x).unflatten(1, (T, n)).transpose(2, 3).unflatten(3, (H, W)), kept


class WorldModel(nn.Module):
    def __init__(self, memory=True, k=4, ch=64, height=32, width=32, reach=False, core="gru", shift=1, span=16):
        """shift: core cells the camera moves per action. span: most cells it can be from where it started (map only)."""
        super().__init__()
        if core not in CORES:
            raise ValueError(f"core must be one of {CORES}")
        if core != "gru" and not memory:
            raise ValueError("memory off is defined for the gru core only")
        self.kind, self.shift, self.span = core, shift, span
        self.memory, self.k, self.ch, self.reach = memory, k, ch, reach
        self.lat_hw = (height // 4, width // 4)
        cin = 3 * k + N_ACTIONS
        self.e1 = block(cin, 32)                                          # 32 x 32
        self.e2 = nn.Sequential(block(32, 64, 2), block(64, 64))        # 16 x 16
        self.e3 = nn.Sequential(block(64, ch, 2), block(ch, ch))        # 8 x 8
        self.core = FrameAttention(ch, self.lat_hw[0] * self.lat_hw[1]) if core == "attention" else ConvGRU(ch, ch)
        self.d2 = nn.Sequential(block(ch + 64, 64), block(64, 64))
        self.d1 = block(64 + 32, 32)
        self.out = nn.Conv2d(32, 3, 1)
        self.state_head = nn.Sequential(
            nn.Conv2d(ch, 16, 1), nn.SiLU(), nn.Flatten(),
            nn.Linear(16 * self.lat_hw[0] * self.lat_hw[1], 128), nn.SiLU(),
            nn.Linear(128, STATE_DIM))
        if reach:                                    # built last, so every other layer starts the same without it
            cells = self.lat_hw[0] * self.lat_hw[1]
            self.read_all = nn.Sequential(
                nn.Conv2d(ch, 16, 1), nn.SiLU(), nn.Flatten(),
                nn.Linear(16 * cells, 128), nn.SiLU(), nn.Linear(128, 16 * cells), nn.SiLU(),
                nn.Unflatten(1, (16, *self.lat_hw)), nn.Conv2d(16, ch, 1))
            nn.init.zeros_(self.read_all[-1].weight)
            nn.init.zeros_(self.read_all[-1].bias)

    # -- pieces -------------------------------------------------------------

    def _inputs(self, window, action):
        """window (N, k, 3, H, W) frames, action (N,) in {-1, 0, 1}."""
        N, _, _, H, W = window.shape
        a = F.one_hot((action.long() + 1).clamp(0, 2), N_ACTIONS).float()
        a = a[:, :, None, None].expand(N, N_ACTIONS, H, W)
        return torch.cat([window.reshape(N, -1, H, W), a.to(window.dtype)], 1)

    def _decode(self, h, s1, s2):
        x = h + self.read_all(h) if self.reach else h
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = self.d2(torch.cat([x, s2], 1))
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = self.d1(torch.cat([x, s1], 1))
        return self.out(x), self.state_head(h)

    def init_state(self, n, device, dtype=torch.float32):
        if self.kind == "attention":
            return None                                                            # nothing seen yet
        if self.kind == "map":                                                    # the map, and the camera's column on it
            h, w = self.lat_hw
            return (torch.zeros(n, self.ch, h, w + 2 * self.span, device=device, dtype=dtype),
                    torch.full((n,), self.span, dtype=torch.long, device=device))
        return torch.zeros(n, self.ch, *self.lat_hw, device=device, dtype=dtype)

    def _map_step(self, z, action, state):
        """Write the encoded frame where the camera is, update the whole map, read it where the camera goes."""
        world, at = state
        cols = torch.arange(self.lat_hw[1], device=z.device)
        idx = lambda start: (start[:, None] + cols)[:, None, None].expand(z.shape)
        seen = torch.zeros(len(z), self.ch, *world.shape[2:], device=z.device, dtype=z.dtype).scatter(3, idx(at), z)
        world = self.core(seen, world)
        at = at + self.shift * action.long()
        return world.gather(3, idx(at)), (world, at)

    # -- whole clip, teacher forced -------------------------------------------

    def features(self, frames, actions):
        """Core states and encoder skips for every step, flattened over clips and steps.

        Encoder runs on all steps at once; only the recurrent cores loop over time.
        """
        B, T, C, H, W = frames.shape
        pad = frames.new_zeros(B, self.k - 1, C, H, W)
        seq = torch.cat([pad, frames[:, :-1]], 1)                       # frames 0 .. T-2
        idx = torch.arange(T - 1, device=frames.device)[:, None] + torch.arange(self.k, device=frames.device)
        windows = seq[:, idx]                                            # (B, T-1, k, 3, H, W)
        x = self._inputs(windows.flatten(0, 1), actions[:, :-1].flatten())
        s1 = self.e1(x)
        s2 = self.e2(s1)
        z = self.e3(s2).unflatten(0, (B, T - 1))
        if self.kind == "attention":
            return self.core(z)[0].flatten(0, 1), s1, s2
        h = self.init_state(B, frames.device, z.dtype)
        hs = []
        for t in range(T - 1):
            if self.kind == "map":
                view, h = self._map_step(z[:, t], actions[:, t], h)
                hs.append(view)
                continue
            h = self.core(z[:, t], h if self.memory else torch.zeros_like(h))
            hs.append(h)
        return torch.stack(hs, 1).flatten(0, 1), s1, s2

    def forward(self, frames, actions):
        """Predict frame t+1 from real frames up to t, for every t.

        frames (B, T, 3, H, W) in [0, 1], actions (B, T).
        Returns logits (B, T-1, 3, H, W) and state predictions (B, T-1, STATE_DIM).
        """
        B, T = frames.shape[:2]
        logits, state = self._decode(*self.features(frames, actions))
        return logits.unflatten(0, (B, T - 1)), state.unflatten(0, (B, T - 1))

    # -- one step, for free-running rollouts and the demo ---------------------

    def step(self, window, action, h):
        """window (B, k, 3, H, W) most recent frames, action (B,), core state h from init_state or the last step."""
        s1 = self.e1(self._inputs(window, action))
        s2 = self.e2(s1)
        z = self.e3(s2)
        if self.kind == "map":
            view, h = self._map_step(z, action, h)
        elif self.kind == "attention":
            view, h = self.core(z[:, None], h)
            view = view[:, 0]
        else:
            view = h = self.core(z, h if self.memory else torch.zeros_like(h))
        logits, state = self._decode(view, s1, s2)
        return logits, state, h


def build(run, cfg):
    """The model for a run's settings (a dict of RunConfig fields) in the world cfg."""
    return WorldModel(memory=run["memory"], k=run["k"], ch=run["ch"], height=cfg.height, width=cfg.view_w,
                      reach=run.get("reach", False), core=run.get("core", "gru"),
                      shift=cfg.cam_step // 4, span=cfg.cam_max // 4)


def state_targets(batch, cfg):
    """Normalised true ball and candle state for frames 1 .. T-1, shape (B, T-1, STATE_DIM)."""
    T = batch["ball_x"].shape[1]
    cx = batch["candle_x"][:, None].expand(-1, T)
    s = torch.stack([
        batch["ball_x"] / cfg.world_w, batch["ball_y"] / cfg.height,
        batch["ball_vx"] / cfg.ball_speed_max, batch["ball_vy"] / cfg.ball_speed_max,
        batch["candle_h"] / cfg.candle_h_max, cx / cfg.world_w], -1)
    return s[:, 1:].float()


def count_params(model):
    return sum(p.numel() for p in model.parameters())
