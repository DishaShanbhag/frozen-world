"""Game settings shared by the simulator, the renderer and the datasets."""

from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class GameConfig:
    # World and camera, in pixels. The camera only moves left and right.
    world_w: int = 96
    height: int = 32
    view_w: int = 32
    cam_step: int = 4          # pixels moved per left/right action
    clip_len: int = 64         # frames per clip

    # Ball: constant speed, bounces off the world walls.
    ball_r: float = 2.0
    ball_speed_min: float = 0.5
    ball_speed_max: float = 1.5

    # Candle: a bar that shrinks at a constant rate and stays at 0 once burned out.
    candle_w: int = 3
    candle_h_min: float = 12.0
    candle_h_max: float = 24.0
    burn_rates: tuple = (0.25, 0.5)  # pixels per frame, one picked per clip

    # Fixed scenery so the model can tell where the camera is.
    landmark_seed: int = 0

    # Camera policy used to make random clips.
    seg_len_min: int = 1
    seg_len_max: int = 12
    p_left: float = 0.35
    p_stay: float = 0.30       # p_right = 1 - p_left - p_stay

    # An object counts as having returned if it was fully hidden for at
    # least this many frames between two fully visible frames.
    min_gap: int = 3

    @property
    def cam_max(self) -> int:
        return self.world_w - self.view_w

    def to_dict(self) -> dict:
        d = asdict(self)
        d["burn_rates"] = list(self.burn_rates)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "GameConfig":
        d = dict(d)
        d["burn_rates"] = tuple(d["burn_rates"])
        return cls(**d)


# The big world: twice the resolution, objects, speeds and camera step, and four screens wide instead of three.
WORLDS = {
    "small": GameConfig(),
    "big": GameConfig(world_w=256, height=64, view_w=64, cam_step=8, ball_r=4.0, ball_speed_min=1.0,
                      ball_speed_max=3.0, candle_w=6, candle_h_min=24.0, candle_h_max=48.0, burn_rates=(0.5, 1.0)),
}
