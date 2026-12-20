"""Replay GIFs of one seed: the real game next to each model.

    python scripts/replay.py --runs runs --data data --seed 2 --out results/figures/replay
    python scripts/replay.py --runs runs --data data --seed 2 --out docs/assets --theme dark --scale 4

Writes, for that seed (runs that are missing are skipped, and so is a replay without clips):

    replay_fixes_s{seed}.gif         memory on: baseline, return data, tracking loss, data + loss (look-away clips)
    replay_memory_s{seed}.gif        memory off against on, both trained on 50% return clips, no hidden-state loss
    replay_lengths_s{seed}.gif       the best memory-on run at every look-away length
    replay_modes_s{seed}.gif         the best run teacher forced against free-running (test clips)
    replay_ball_s{seed}.gif          the four memory-on runs on test clips where the ball comes back
    replay_{fixes,memory,modes}_s{seed}_clip{i}.png
                                     key frames of each clip in those replays, for the report (always 4x)
    replays_s{seed}.json             each replay's clips, columns and the outcome at every shown return
                                     (read by scripts/site.py)

Models run free (on their own frames) after the first 16 real frames, as in a game,
except the teacher-forced column. Clips are picked by a fixed rule, never by how a
model did: the first clip of each look-away length with a scored candle return, and
the first test clips with a scored return late enough to be in the free-running part.
Each column's note is that run's own score from results.json on the matching split.
"""

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frozen_world import dataset as D, evaluate as E, replay as RP   # noqa: E402
from frozen_world.report import load_model                           # noqa: E402

SHOWN_GAPS = (8, 16, 24)          # look-away lengths in the fixes and memory replays


def find(runs, seed, lineup):
    found = []
    for label, stem in lineup:
        d = Path(runs) / f"{stem}_s{seed}"
        if (d / "model.pt").exists() and (d / "results.json").exists():
            found.append((label, d))
        else:
            print(f"  skipping {label}: no finished run at {d}")
    return found


def note(d, split, obj):
    r = json.loads((d / "results.json").read_text())
    s = f"{100 * r['scores'][split][obj]['correct']:.0f}% correct"
    return s if r.get("scoring_version") == E.SCORING_VERSION else s + " (old scoring)"


def columns(found, cfg, device, split, obj="candle", mode="free"):
    cols = []
    for label, d in found:
        m, c = load_model(d, device)
        if mode == "free":
            cols.append(RP.Column(label, E.rollout(m, cfg, c["rollout_context"]), c["rollout_context"],
                                  note(d, split, obj)))
        else:
            cols.append(RP.Column(label, E.teacher_forced(m, cfg), RP.ALWAYS_REAL, note(d, split, obj)))
    return cols


def captions(rep, kind, obj="candle", min_t=1):
    out = []
    for r, i in enumerate(rep.clips):
        t, g = RP.first_return(rep, r, obj, min_t)
        if kind == "lookaway":
            out.append(f"Look-away clip {i:,}: camera away for {int(rep.states['script_gap'][r])} frames, "
                       f"{obj} back {g} frames after last seen")
        else:
            out.append(f"Test clip {i:,}: {obj} back at frame {t}, {g} frames after last seen")
    return out


def save(rep, out, key, seed, title, stills=False, scale=5, obj="candle", min_t=1, per_line=1, theme="light"):
    """The GIF (plus, with stills, one key-frame PNG per clip); returns its entry for replays_s{seed}.json."""
    name = f"replay_{key}_s{seed}"
    if rep is None:
        print(f"  {name}: no clip meets the rule, skipped")
        return None
    gif, _ = RP.save_gif(rep, out / f"{name}.gif", title, scale, per_line, theme)
    pngs = []
    if stills:
        for r, i in enumerate(rep.clips):
            pngs.append(RP.save_still(rep, out / f"{name}_clip{i}.png", title, row=r, obj=obj, min_t=min_t,
                                      theme=theme).name)
    print(f"  {gif.name}  {gif.stat().st_size / 1e6:.1f} MB" + (f"  + {len(pngs)} stills" if pngs else ""))
    rows = []
    for r, i in enumerate(rep.clips):
        t, g = RP.first_return(rep, r, obj, min_t)
        rows.append({"clip": i, "caption": rep.captions[r], "t": t, "gap": g,
                     "away": int(rep.states["script_gap"][r]) if "script_gap" in rep.states else None,
                     "outcomes": [rep.outcomes[j].get((obj, r, t), "not scored") for j in range(len(rep.columns))]})
    return {"key": key, "title": title, "object": obj, "gif": gif.name, "stills": pngs,
            "columns": [{"label": c.label, "note": c.note} for c in rep.columns], "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--data", default="data")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default="results/figures/replay")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--scale", type=int, default=5, help="pixels per game pixel")
    ap.add_argument("--theme", choices=sorted(RP.THEMES), default="light", help="page colours of GIFs and stills")
    a = ap.parse_args()
    out, dev, s = Path(a.out), a.device, a.seed
    style = dict(scale=a.scale, theme=a.theme)

    look, cfg, _ = D.load(Path(a.data) / "lookaway.npz")
    test, _, _ = D.load(Path(a.data) / "test.npz")
    fixes, memory = find(a.runs, s, RP.FIXES), find(a.runs, s, RP.MEMORY)
    ctx = json.loads((fixes[0][1] / "config.json").read_text())["run"]["rollout_context"] if fixes else 16
    per_gap = RP.first_clips(look, cfg, "candle", min_t=ctx, by=look["script_gap"], device=dev)
    shown = [per_gap[g] for g in SHOWN_GAPS if g in per_gap]
    print(f"look-away clips (first with a scored candle return, per length): {per_gap}")

    def make(cols, states, clips, kind, obj="candle", min_t=1):
        """Build a replay, or None when no clip meets the rule."""
        if not clips:
            return None
        rep = RP.build(cols, states, cfg, clips, device=dev)
        rep.captions = captions(rep, kind, obj, min_t)
        return rep

    entries = []
    if fixes:
        rep = make(columns(fixes, cfg, dev, "lookaway/rollout"), look, shown, "lookaway", min_t=ctx)
        entries.append(save(rep, out, "fixes", s, f"The four models with memory on (seed {s}, look-away clips)",
                            True, min_t=ctx, **style))
    if len(memory) == len(RP.MEMORY):             # the comparison needs both runs
        rep = make(columns(memory, cfg, dev, "lookaway/rollout"), look, shown, "lookaway", min_t=ctx)
        entries.append(save(rep, out, "memory", s, f"Memory off against on, both trained on return data (seed {s})",
                            True, min_t=ctx, **style))
    if fixes:
        best = max(fixes, key=lambda f: json.loads((f[1] / "results.json").read_text())
                   ["scores"]["test/teacher_forced"]["candle"]["correct"])
        print(f"best memory-on run (most candle returns correct on the test set): {best[1].name}")
        rep = make(columns([best], cfg, dev, "lookaway/rollout"), look, list(per_gap.values()), "lookaway", min_t=ctx)
        entries.append(save(rep, out, "lengths", s, f"{best[0]} (best run, seed {s}) at every look-away length",
                            min_t=ctx, per_line=2, scale=max(a.scale - 1, 4), theme=a.theme))

        modes = [*columns([best], cfg, dev, "test/teacher_forced", mode="teacher"),
                 *columns([best], cfg, dev, "test/rollout")]
        modes[0].label, modes[1].label = "Teacher forced", "Free-running"
        late = 2 * ctx            # well into the free-running part, so errors have had time to build up
        rep = make(modes, test, RP.first_clips(test, cfg, "candle", n=2, min_t=late, device=dev), "test", min_t=late)
        entries.append(save(rep, out, "modes", s, f"{best[0]}: real frames as input against its own (seed {s})",
                            True, min_t=late, **style))

        rep = make(columns(fixes, cfg, dev, "test/rollout", obj="ball"), test,
                   RP.first_clips(test, cfg, "ball", n=2, min_t=ctx + 4, device=dev), "test", "ball", ctx + 4)
        entries.append(save(rep, out, "ball", s, f"The ball, the stricter memory test (seed {s}, test clips)",
                            obj="ball", min_t=ctx + 4, **style))

    index = {"seed": s, "scoring_version": E.SCORING_VERSION, "theme": a.theme,
             "replays": [e for e in entries if e is not None]}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"replays_s{s}.json").write_text(json.dumps(index, indent=1))
    print(f"  replays_s{s}.json  {len(index['replays'])} replays")


if __name__ == "__main__":
    main()
