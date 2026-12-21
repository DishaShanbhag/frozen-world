"""Replay GIFs: the real game next to world models, frame by frame.

A replay stacks a few clips. For each clip it shows the whole world (what is
really happening, with the camera window outlined), then the real camera view
and what each model draws in its place:

    grey border     the model is still fed real frames (its context)
    orange border   the model runs on its own output
    yellow bar      an object comes back into view at a scored event; the GIF
                    pauses there and writes each model's outcome under it

Outcomes come from `frozen_world.evaluate`, so a replay never disagrees with the
tables. Every frame uses one fixed palette (6 levels per colour channel, no
dithering), so faint drawings stay faint and colours do not flicker between
frames. `save_still` draws the same comparison as a strip of key frames for the
report, which cannot play a GIF.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from . import evaluate as E
from .config import GameConfig
from .render import render
from .report import COLORS

FRAME_MS = 100            # 10 frames per second
HOLD_MS = 1500            # pause on every scored return, and on the last frame
LEVELS = 6                # palette levels per colour channel

WHITE, INK, DIM = (255, 255, 255), (33, 33, 33), (110, 110, 110)
# Page colours per theme. Game frames, borders, tags and markers are the same in both.
THEMES = {"light": dict(bg=WHITE, ink=INK, dim=DIM, real=INK, edge=None),
          "dark": dict(bg=(24, 24, 24), ink=(236, 236, 236), dim=(150, 150, 150), real=(224, 224, 224),
                       edge=(72, 72, 72))}
REAL_INPUT, OWN_INPUT, EVENT = (120, 144, 156), (239, 108, 0), (253, 216, 53)   # blue-grey, orange, yellow
OUTCOME_RGB = {o: tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for o, c in COLORS.items()}
OUTCOME_RGB["not scored"] = (189, 189, 189)
ALWAYS_REAL = 10 ** 9     # context for predictors that always get real frames (teacher forced)

# The runs the replays compare: (label, run name without its "_s{seed}" suffix).
FIXES = [("Baseline", "mem1_aux0_train_ret00"), ("Return data", "mem1_aux0_train_ret50"),
         ("Tracking loss", "mem1_aux1_train_ret00"), ("Data + loss", "mem1_aux1_train_ret50")]
RENAMED = {"No fix": "Baseline", "Data fix": "Return data", "Loss fix": "Tracking loss",   # names before Dec 20,
           "Both fixes": "Data + loss"}                                              # still in older saved results
MEMORY = [("Memory off", "mem0_aux0_train_ret50"), ("Memory on", "mem1_aux0_train_ret50")]


@dataclass
class Column:
    """One model column of a replay.

    predict maps a batch of states (torch, on device) to frames 1..T-1, shape
    (B, T-1, 3, H, W) in [0, 1], like the predictors in `frozen_world.evaluate`.
    Inputs for frames 0..context-1 are real; after that the model feeds on its
    own output. The prediction for frame f therefore uses only real frames when
    f <= context.
    """
    label: str
    predict: Callable
    context: int = ALWAYS_REAL
    note: str = ""


@dataclass
class Replay:
    columns: list
    states: dict              # numpy, the chosen clips only
    cfg: GameConfig
    clips: list               # indices of the clips in the source dataset
    captions: list
    real: np.ndarray          # (B, T, 3, H, W)
    world: np.ndarray         # (B, T, 3, H, world_w)
    preds: list               # per column, (B, T-1, 3, H, W)
    outcomes: list            # per column, {(obj, row, t): outcome}
    events: dict              # {(obj, row, t): frames since last seen}, every scored return


# ----------------------------------------------------------------------------
# Choosing clips and running the models
# ----------------------------------------------------------------------------

def scored_returns(states, cfg, obj, min_t=1, device="cpu"):
    """Clip, frame and frames-since-seen of every scored return of `obj`.

    Found with the true frames, so the choice of clips never depends on a model.
    """
    res, _ = E.evaluate(E.reference("oracle", cfg), states, cfg, device, batch=256, min_t=min_t)
    r = res[obj]
    return r["clip"], r["t"], r["gap"]


def first_clips(states, cfg, obj, n=1, min_t=1, by=None, device="cpu"):
    """Lowest-index clips with a scored return of `obj` at frame >= min_t.

    With `by` (one value per clip, e.g. states["script_gap"]), returns {value: first
    such clip} for every value that has one; otherwise a list of the first n clips.
    """
    clip, _, _ = scored_returns(states, cfg, obj, min_t, device)
    ok = np.unique(clip)
    if by is None:
        return [int(i) for i in ok[:n]]
    by = np.asarray(by)
    return {int(g): int(ok[by[ok] == g][0]) for g in np.unique(by) if (by[ok] == g).any()}


def world_frames(states, cfg, device="cpu"):
    """The whole world for each clip, (B, T, 3, H, world_w): every camera window side by side."""
    tiles = []
    for c in range(0, cfg.world_w, cfg.view_w):
        s = dict(states)
        s["cam_x"] = np.full_like(states["cam_x"], c)
        tiles.append(render(s, cfg, device))
    return torch.cat(tiles, -1)[..., :cfg.world_w]


@torch.no_grad()
def build(columns, states, cfg, clips, captions=None, device="cpu"):
    """Run every column on the chosen clips and score each return with the normal scoring."""
    clips = [int(i) for i in clips]
    if not clips:
        raise ValueError("no clips to replay")
    device = torch.device(device)
    sub = {k: v[np.asarray(clips)] for k, v in states.items()}
    T = sub["cam_x"].shape[1]
    sb = {k: torch.as_tensor(v).to(device) for k, v in sub.items()}
    real = render(sb, cfg, device).cpu().numpy()
    world = world_frames(sub, cfg).numpy()

    res, _ = E.evaluate(E.reference("oracle", cfg), sub, cfg, device, batch=len(clips))
    events = {(obj, int(c), int(t)): int(g) for obj, r in res.items()
              for c, t, g in zip(r["clip"], r["t"], r["gap"])}

    preds, outcomes = [], []
    for col in columns:
        pred = col.predict(sb, device).float().clamp(0, 1)
        min_t = col.context if col.context < T else 1      # as in training: free-running scores skip the context
        res, _ = E.evaluate(lambda _sb, _d, pred=pred: pred, sub, cfg, device, batch=len(clips), min_t=min_t)
        preds.append(pred.cpu().numpy())
        outcomes.append({(obj, int(c), int(t)): str(o) for obj, r in res.items()
                         for c, t, o in zip(r["clip"], r["t"], r["outcome"])})
    return Replay(columns, sub, cfg, list(clips), list(captions or [f"clip {i:,}" for i in clips]),
                  real, world, preds, outcomes, events)


# ----------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _font(size, bold=False):
    try:
        from matplotlib import font_manager as fm
        path = fm.findfont(fm.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal"))
        return ImageFont.truetype(path, size)
    except Exception:                                       # no matplotlib or no FreeType
        return ImageFont.load_default()


@lru_cache(maxsize=None)
def _palette():
    lv = np.linspace(0, 255, LEVELS).round().astype(int).tolist()
    cols = [(r, g, b) for r in lv for g in lv for b in lv]
    page = [c for t in THEMES.values() for c in t.values() if c is not None]
    for c in (*page, REAL_INPUT, OWN_INPUT, EVENT, *OUTCOME_RGB.values()):
        if c not in cols:
            cols.append(c)
    flat = [v for c in cols for v in c]
    pal = Image.new("P", (1, 1))
    pal.putpalette(flat + [0] * (768 - len(flat)))
    return pal


def _tile(x, scale):
    """(3, H, W) in [0, 1] -> (H*scale, W*scale, 3) uint8, nearest neighbour."""
    img = (np.clip(x.transpose(1, 2, 0), 0, 1) * 255 + 0.5).astype(np.uint8)
    return Image.fromarray(img.repeat(scale, 0).repeat(scale, 1))


def _pill(d, xy, text, rgb, font):
    """A rounded tag; dark text on the light colours (yellow, light grey), white on the rest."""
    x, y = xy
    w = d.textlength(text, font=font)
    d.rounded_rectangle([x, y, x + w + 12, y + 18], 4, fill=rgb)
    d.text((x + 6, y + 2), text, fill=INK if sum(rgb) > 500 else WHITE, font=font)


def _outcomes_so_far(rep, j, row, f):
    """Latest scored outcome per object up to frame f, for model column j."""
    out = {}
    for (obj, r, t) in sorted(rep.events, key=lambda e: e[2]):
        if r == row and t <= f:
            out[obj] = rep.outcomes[j].get((obj, r, t), "not scored")
    return out


LEGEND = ((REAL_INPUT, "model fed real frames"), (OWN_INPUT, "model on its own frames"),
          (EVENT, "object comes back (paused)"), (None, "camera window in the whole world"))


REAL_LABEL, REAL_NOTE = "Real game", "what the camera sees"


def _layout(rep, scale, per_line=1):
    """Pixel geometry. Each clip is a panel (world strip, then one tile per column); panels fill lines.

    A column is as wide as its tile or its widest text (label, note, tags), so text never overlaps.
    """
    cfg = rep.cfg
    tw, th = cfg.view_w * scale, cfg.height * scale
    b = max(2, scale // 2 + 1)                              # border width
    gap, m, pgap = 14, 16, 28
    n = 1 + len(rep.columns)
    d = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    texts = [d.textlength(REAL_LABEL, font=_font(14, True)), d.textlength(REAL_NOTE, font=_font(12))]
    texts += [d.textlength(c.label, font=_font(14, True)) for c in rep.columns]
    texts += [d.textlength(c.note, font=_font(12)) for c in rep.columns]
    texts += [12 + d.textlength(t, font=_font(12, True)) for t in ("candle: not scored", "candle back in view")]
    col_w = int(max(tw + 2 * b, *texts)) + 2
    panel_w = max(cfg.world_w * scale, n * col_w + (n - 1) * gap)
    legend_w = sum(26 + d.textlength(t, font=_font(13)) for _, t in LEGEND)
    per_line = max(1, min(per_line, len(rep.clips)))
    lines = -(-len(rep.clips) // per_line)
    width = int(2 * m + max(per_line * panel_w + (per_line - 1) * pgap, legend_w))
    wrap_w = panel_w if per_line > 1 else width - 2 * m     # one panel per line: use the whole width
    cap = 8 + 18 * max(len(_wrap(d, c, _font(14), wrap_w)) for c in rep.captions)
    row_h = cap + cfg.height * scale + 10 + 46 + th + 2 * b + 6 + 44 + 14
    return dict(tw=tw, th=th, b=b, gap=gap, m=m, n=n, col_w=col_w, row_h=row_h, head=66, panel_w=panel_w,
                pgap=pgap, cap=cap, wrap_w=wrap_w, per_line=per_line, width=width,
                height=66 + lines * row_h + m)


def _wrap(d, text, font, width):
    """Split text into lines no wider than `width` pixels."""
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if cur and d.textlength(trial, font=font) > width:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    return lines + [cur] if cur else lines


def _legend(d, x, y, th):
    for rgb, text in LEGEND:
        if rgb is None:                                    # black world with the white camera box inside
            d.rectangle([x, y + 1, x + 13, y + 15], fill=(0, 0, 0))
            d.rectangle([x + 3, y + 4, x + 10, y + 12], outline=WHITE, width=1)
        else:
            d.rectangle([x, y + 2, x + 12, y + 14], fill=rgb)
        d.text((x + 18, y), text, fill=th["ink"], font=_font(13))
        x += 26 + d.textlength(text, font=_font(13))


def frame_image(rep, f, title, scale=5, per_line=1, theme="light"):
    """The replay at frame f (1..T-1) as an RGB image, on a light or dark page."""
    L, cfg, th = _layout(rep, scale, per_line), rep.cfg, THEMES[theme]
    T = rep.real.shape[1]
    img = Image.new("RGB", (L["width"], L["height"]), th["bg"])
    d = ImageDraw.Draw(img)
    m = L["m"]
    d.text((m, 10), title, fill=th["ink"], font=_font(19, True))
    counter = f"frame {f} of {T - 1}"
    d.text((L["width"] - m - d.textlength(counter, font=_font(14)), 13), counter, fill=th["dim"], font=_font(14))
    _legend(d, m, 40, th)

    for r in range(len(rep.clips)):
        x0 = m + (r % L["per_line"]) * (L["panel_w"] + L["pgap"])
        y = L["head"] + (r // L["per_line"]) * L["row_h"]
        for k, line in enumerate(_wrap(d, rep.captions[r], _font(14), L["wrap_w"])):
            d.text((x0, y + 18 * k), line, fill=th["ink"], font=_font(14))
        y += L["cap"]
        img.paste(_tile(rep.world[r, f], scale), (x0, y))
        if th["edge"]:                                     # keep the black world visible on a dark page
            d.rectangle([x0 - 1, y - 1, x0 + cfg.world_w * scale, y + L["th"]], outline=th["edge"])
        cam = int(rep.states["cam_x"][r, f]) * scale
        d.rectangle([x0 + cam, y, x0 + cam + L["tw"] - 1, y + L["th"] - 1], outline=WHITE, width=max(1, scale // 2))
        back = sorted({obj for (obj, rr, t) in rep.events if rr == r and t == f}, reverse=True)   # candle first
        y += cfg.height * scale + 10 + 46
        for j in range(L["n"]):
            x = x0 + j * (L["col_w"] + L["gap"])
            if j == 0:
                label, note, frame, border = REAL_LABEL, REAL_NOTE, rep.real[r, f], th["real"]
            else:
                col = rep.columns[j - 1]
                label, note, frame = col.label, col.note, rep.preds[j - 1][r, f - 1]
                border = REAL_INPUT if f <= col.context else OWN_INPUT
            d.text((x, y - 46), label, fill=th["ink"], font=_font(14, True))
            d.text((x, y - 28), note, fill=th["dim"], font=_font(12))
            if back:
                d.rectangle([x, y - 9, x + L["tw"] + 2 * L["b"] - 1, y - 4], fill=EVENT)
            d.rectangle([x, y, x + L["tw"] + 2 * L["b"] - 1, y + L["th"] + 2 * L["b"] - 1], fill=border)
            img.paste(_tile(frame, scale), (x + L["b"], y + L["b"]))
            py = y + L["th"] + 2 * L["b"] + 6
            if j == 0:                                     # under the real game: which object is back now
                for obj in back:
                    _pill(d, (x, py), f"{obj} back in view", EVENT, _font(12, True))
                    py += 22
            else:
                for obj, o in _outcomes_so_far(rep, j - 1, r, f).items():
                    _pill(d, (x, py), f"{obj}: {o}", OUTCOME_RGB[o], _font(12, True))
                    py += 22
    return img


def save_gif(rep, out, title, scale=5, per_line=1, theme="light"):
    """Write the replay as a looping GIF; returns the path and the frame durations in ms."""
    T = rep.real.shape[1]
    event_frames = {t for (_, _, t) in rep.events}
    frames, durations = [], []
    for f in range(1, T):
        img = frame_image(rep, f, title, scale, per_line, theme)
        frames.append(img.quantize(palette=_palette(), dither=Image.Dither.NONE))
        durations.append(HOLD_MS if f in event_frames or f == T - 1 else FRAME_MS)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=False)
    return out, durations


def first_return(rep, row, obj="candle", min_t=1):
    """(frame, frames since last seen) of the first scored return of `obj` in `row` at frame >= min_t."""
    hits = sorted((t, g) for (o, r, t), g in rep.events.items() if o == obj and r == row and t >= min_t)
    if not hits:
        raise ValueError(f"no scored {obj} return in row {row} from frame {min_t}")
    return hits[0]


def key_frames(rep, row, obj="candle", min_t=1):
    """Key frames around the first scored return of `obj` in `row` (from frame min_t), with labels."""
    T = rep.real.shape[1]
    t, gap = first_return(rep, row, obj, min_t)
    last = t - gap                                          # last frame showing any part of it; 0 is dropped below
    picks = [(last, "last seen"), (last + 1, "out of view"), ((last + t) // 2, "out of view"),
             (t - 1, "just before"), (t, "back in view"), (min(t + 4, T - 1), "4 frames later")]
    seen, out = set(), []
    for f, lab in picks:
        if f not in seen and 1 <= f < T:
            seen.add(f)
            out.append((f, lab))
    return out, t


def _still_layout(rep, n_frames, scale=4):
    """Pixel geometry of a still: tile (k, j) for key frame k and column j (0 = real game) is at x(k), y(j)."""
    cfg = rep.cfg
    tw, th, b, gap, m = cfg.view_w * scale, cfg.height * scale, 2, 10, 16
    dd = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    left = 20 + max(max(dd.textlength(c.label, font=_font(14, True)), dd.textlength(c.note, font=_font(11)))
                    for c in [Column(REAL_LABEL, None), *rep.columns])
    row_h = th + 2 * b + 30
    return dict(tw=tw, th=th, b=b, m=m, row_h=row_h,
                x=lambda k: int(m + left + k * (tw + 2 * b + gap)), y=lambda j: 74 + j * row_h,
                width=int(m + left + n_frames * (tw + 2 * b + gap) + m),
                height=74 + (1 + len(rep.columns)) * row_h + 20)


def save_still(rep, out, title, row=0, obj="candle", min_t=1, scale=4, theme="light"):
    """A strip of key frames for one clip: one row per column, one column per key frame (PNG)."""
    th = THEMES[theme]
    picks, t_event = key_frames(rep, row, obj, min_t)
    S = _still_layout(rep, len(picks), scale)
    tw, tile_h, b, m = S["tw"], S["th"], S["b"], S["m"]
    img = Image.new("RGB", (S["width"], S["height"]), th["bg"])
    d = ImageDraw.Draw(img)
    d.text((m, 10), title, fill=th["ink"], font=_font(17, True))
    d.text((m, 32), rep.captions[row], fill=th["dim"], font=_font(13))
    for k, (f, lab) in enumerate(picks):
        x = S["x"](k)
        if f == t_event:
            d.rectangle([x, 50, x + tw + 2 * b - 1, 70], fill=EVENT)
        d.text((x + 3, 53), f"{f}: {lab}", fill=INK if f == t_event else th["ink"], font=_font(12, f == t_event))
    for j in range(1 + len(rep.columns)):
        y = S["y"](j)
        col = None if j == 0 else rep.columns[j - 1]
        d.text((m, y + S["th"] // 2 - 8), REAL_LABEL if j == 0 else col.label, fill=th["ink"], font=_font(14, True))
        if col is not None and col.note:
            d.text((m, y + S["th"] // 2 + 10), col.note, fill=th["dim"], font=_font(11))
        for k, (f, _) in enumerate(picks):
            x = S["x"](k)
            frame = rep.real[row, f] if j == 0 else rep.preds[j - 1][row, f - 1]
            border = th["real"] if j == 0 else (REAL_INPUT if f <= col.context else OWN_INPUT)
            d.rectangle([x, y, x + tw + 2 * b - 1, y + tile_h + 2 * b - 1], fill=border)
            img.paste(_tile(frame, scale), (x + b, y + b))
            if j and f == t_event:
                o = rep.outcomes[j - 1].get((obj, row, f), "not scored")
                _pill(d, (x, y + tile_h + 2 * b + 4), o, OUTCOME_RGB[o], _font(11, True))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out
