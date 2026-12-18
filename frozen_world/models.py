"""Neural game engine: predicts the next frame from recent frames and the camera action.

One architecture, with memory switched on or off:

    memory=False  the core state is reset to zero every step, so the model only
                  knows what is in the last `k` frames.
    memory=True   the same core state is carried through the whole clip
                  (a convolutional GRU), so the model can remember hidden objects.

Both versions have exactly the same layers and parameter count, so memory is the
only thing that changes between them.

The world-state head predicts the true ball and candle state for the next frame,
visible or not. It always exists; the loss experiment decides whether it is
trained (aux_weight > 0) or ignored (aux_weight = 0).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

N_ACTIONS = 3            # left, stay, right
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


class WorldModel(nn.Module):
    def __init__(self, memory=True, k=4, ch=64, height=32, width=32):
        super().__init__()
        self.memory, self.k, self.ch = memory, k, ch
        self.lat_hw = (height // 4, width // 4)
        cin = 3 * k + N_ACTIONS
        self.e1 = block(cin, 32)                                          # 32 x 32
        self.e2 = nn.Sequential(block(32, 64, 2), block(64, 64))        # 16 x 16
        self.e3 = nn.Sequential(block(64, ch, 2), block(ch, ch))        # 8 x 8
        self.core = ConvGRU(ch, ch)
        self.d2 = nn.Sequential(block(ch + 64, 64), block(64, 64))
        self.d1 = block(64 + 32, 32)
        self.out = nn.Conv2d(32, 3, 1)
        self.state_head = nn.Sequential(
            nn.Conv2d(ch, 16, 1), nn.SiLU(), nn.Flatten(),
            nn.Linear(16 * self.lat_hw[0] * self.lat_hw[1], 128), nn.SiLU(),
            nn.Linear(128, STATE_DIM))

    # -- pieces -------------------------------------------------------------

    def _inputs(self, window, action):
        """window (N, k, 3, H, W) frames, action (N,) in {-1, 0, 1}."""
        N, _, _, H, W = window.shape
        a = F.one_hot((action.long() + 1).clamp(0, 2), N_ACTIONS).float()
        a = a[:, :, None, None].expand(N, N_ACTIONS, H, W)
        return torch.cat([window.reshape(N, -1, H, W), a.to(window.dtype)], 1)

    def _decode(self, h, s1, s2):
        x = F.interpolate(h, scale_factor=2, mode="nearest")
        x = self.d2(torch.cat([x, s2], 1))
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = self.d1(torch.cat([x, s1], 1))
        return self.out(x), self.state_head(h)

    def init_state(self, n, device, dtype=torch.float32):
        return torch.zeros(n, self.ch, *self.lat_hw, device=device, dtype=dtype)

    # -- whole clip, teacher forced -------------------------------------------

    def forward(self, frames, actions):
        """Predict frame t+1 from real frames up to t, for every t.

        frames (B, T, 3, H, W) in [0, 1], actions (B, T).
        Returns logits (B, T-1, 3, H, W) and state predictions (B, T-1, STATE_DIM).
        Encoder and decoder run on all steps at once; only the core loops over time.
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
        h = self.init_state(B, frames.device, z.dtype)
        hs = []
        for t in range(T - 1):
            h = self.core(z[:, t], h if self.memory else torch.zeros_like(h))
            hs.append(h)
        hs = torch.stack(hs, 1).flatten(0, 1)
        logits, state = self._decode(hs, s1, s2)
        return logits.unflatten(0, (B, T - 1)), state.unflatten(0, (B, T - 1))

    # -- one step, for free-running rollouts and the demo ---------------------

    def step(self, window, action, h):
        """window (B, k, 3, H, W) most recent frames, action (B,), core state h."""
        s1 = self.e1(self._inputs(window, action))
        s2 = self.e2(s1)
        h = self.core(self.e3(s2), h if self.memory else torch.zeros_like(h))
        logits, state = self._decode(h, s1, s2)
        return logits, state, h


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
