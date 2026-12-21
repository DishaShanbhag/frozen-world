"""Does a conclusion hinge on the brightness cut-off? Every run of the main grid, scored at three cut-offs.

The scoring counts a region as drawn when its mean brightness is at least evaluate.FILL (0.5), and a frame
holds a ghost (a false alarm) when at least 2 pixels of an off-screen object's channel reach that brightness.
Here each run of the main grid is scored once, teacher forced on the test set, and every return of the ball
and of the candle is classified again at each cut-off in CUTOFFS; false alarms are counted at each too.
Nothing else in the scoring changes, and at 0.5 the counts are the normal scoring's (score_run checks this).

The look-away curves (lookaway.py) count the candle at 0.4 and 0.6 for five of the models. This adds the
ball, the other three memory-off runs and the false alarms.
"""

import json
from pathlib import Path

import numpy as np
import torch

from . import dataset as D, evaluate as E, game
from . import lookaway as LA
from .buildup import GRID
from .report import load_model

CUTOFFS = (0.4, 0.5, 0.6)                # the scoring uses evaluate.FILL = 0.5
SET = "test"                             # random camera, both objects come back (the look-away set has few balls)
FORMAT = 1                               # of the saved file; older files are scored again


def name(label, memory):
    """A grid run's name for tables: the fix, or memory off with what it was trained on."""
    return label if memory else f"Memory off, {label[0].lower()}{label[1:]}"


class Solid:
    """Wraps a predictor and marks, per object and cut-off, the frames whose object channel holds a solid copy
    (at least 2 pixels at or above the cut-off), as evaluate() does for false alarms at evaluate.FILL.

    evaluate() calls the predictor batch by batch, in clip order, so the marks line up with the clips."""

    def __init__(self, predict, cutoffs=CUTOFFS):
        self.predict, self.cutoffs = predict, cutoffs
        self.solid = {obj: {f: [] for f in cutoffs} for obj in E.OBJECTS}

    def __call__(self, sb, device):
        pred = self.predict(sb, device)
        for obj, (ch, _) in E.OBJECTS.items():
            for f in self.cutoffs:
                self.solid[obj][f].append(((pred[:, :, ch] >= f).sum((-1, -2)) >= 2).cpu().numpy())
        return pred

    def false_alarms(self, states, cfg, obj):
        """Per cut-off: the share of frames 1 .. T-1 with the object fully off screen that hold a solid copy."""
        off = game.visibility(states, cfg)[f"{obj}_hid"][:, 1:]
        return {f"{f:g}": float((np.concatenate(marks) & off).sum() / max(int(off.sum()), 1))
                for f, marks in self.solid[obj].items()}


def _counts(outcomes):
    return {o: int((outcomes == o).sum()) for o in E.OUTCOMES}


@torch.no_grad()
def score_run(run_dir, states, cfg, device="cpu", cutoffs=CUTOFFS):
    """One saved run, teacher forced, as score() scores it."""
    device = torch.device(device)
    model, c = load_model(run_dir, device)
    predict, score_on, batch = LA.predictor(model, cfg, "teacher_forced", c["rollout_context"], device)
    return score(predict, states, cfg, score_on, batch, cutoffs, what=str(run_dir))


@torch.no_grad()
def score(predict, states, cfg, device="cpu", batch=32, cutoffs=CUTOFFS, what="predictor"):
    """Per object: the returns, their outcome counts at each cut-off and the false alarms at each cut-off;
    the candle also by burn rate. At evaluate.FILL these must equal the normal scoring's, which is computed
    in the same pass, or this raises."""
    keep = {}
    for obj in E.OBJECTS:                                       # one pass keeps the drawings of both objects
        keep[obj] = predict = LA.Keep(predict, states, cfg, obj)
    solid = Solid(predict, cutoffs)
    res, _ = E.evaluate(solid, states, cfg, device, batch=batch)
    out = {}
    for obj in E.OBJECTS:
        r = res[obj]
        drawings = keep[obj].drawings(r)
        at = {f"{f:g}": LA.outcomes_at(*drawings, f) if drawings is not None else np.array([], dtype=object)
              for f in cutoffs}
        rec = {"events": len(r["outcome"]), "at": {f: _counts(v) for f, v in at.items()},
               "false_alarm": solid.false_alarms(states, cfg, obj)}
        fill = f"{E.FILL:g}"
        if fill in at and (rec["at"][fill] != _counts(r["outcome"]) or
                           abs(rec["false_alarm"][fill] - r["false_alarm"]) > 1e-12):
            raise RuntimeError(f"{what}: the {obj} at cut-off {fill} differs from the normal scoring")
        if obj == "candle":
            burn = np.asarray(states["burn_rate"])[r["clip"]]
            rec["by_burn"] = {f"{b:g}": {"events": int((burn == b).sum()),
                                         "at": {f: _counts(v[burn == b]) for f, v in at.items()}}
                              for b in np.unique(burn)}
        out[obj] = rec
    return out


def _write(out_file, saved):
    """Write next to the file, then swap it in: a pass stopped mid-write leaves the last complete file."""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    part = out_file.with_name(out_file.name + ".part")
    part.write_text(json.dumps(saved, indent=1))
    part.replace(out_file)


def collect(runs, data_dir, out_file, seeds=(0, 1, 2), device=None, log=print):
    """Score every main-grid run of every seed found under runs; out_file is reused, so finished runs are
    skipped. Only model.pt and config.json are needed. Returns the contents of out_file."""
    out_file = Path(out_file)
    saved = json.loads(out_file.read_text()) if out_file.exists() else {}
    if (saved.get("scoring_version"), saved.get("format"), saved.get("cutoffs")) != \
            (E.SCORING_VERSION, FORMAT, list(CUTOFFS)):
        saved = {"scoring_version": E.SCORING_VERSION, "format": FORMAT, "cutoffs": list(CUTOFFS),
                 "set": f"{SET}/teacher_forced", "runs": {}}
    data = None
    for seed in seeds:
        for label, stem, memory in GRID:
            d = Path(runs) / f"{stem}_s{seed}"
            if d.name in saved["runs"] or not ((d / "model.pt").exists() and (d / "config.json").exists()):
                continue
            if data is None:
                states, cfg, _ = D.load(Path(data_dir) / f"{SET}.npz")
                data = (states, cfg)
            dev = torch.device(device or LA.best_device())
            log(f"{d.name}: scoring {SET}, teacher forced, at cut-offs {', '.join(f'{f:g}' for f in CUTOFFS)}")
            saved["runs"][d.name] = {"fix": label, "memory": memory, "seed": seed,
                                     "scored_on": f"{dev.type}, {'bfloat16' if LA._amp_dtype(dev) else 'float32'}",
                                     **score_run(d, *data, dev)}
            _write(out_file, saved)                                # after every run, so a stopped pass resumes
    return saved


def check_against_results(saved, runs, tol=0.01):
    """Compare the counts at evaluate.FILL with each run's results.json (same scoring version only), which
    training scored on its own GPU. Returns (compared, worst share gap, off), off listing (run, object, here,
    there) wherever the returns differ or an outcome share or false-alarm rate is off by more than tol."""
    compared, worst, off, fill = 0, 0.0, [], f"{E.FILL:g}"
    for run, rec in saved["runs"].items():
        f = Path(runs) / run / "results.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        if r.get("scoring_version") != E.SCORING_VERSION:
            continue
        for obj in E.OBJECTS:
            mine, theirs = rec[obj], r["scores"][saved["set"]][obj]
            n = max(mine["events"], 1)
            gaps = [abs(mine["at"][fill][o] / n - theirs[o]) for o in E.OUTCOMES if mine["events"]]
            gaps.append(abs(mine["false_alarm"][fill] - theirs["false_alarm"]))
            compared += 1
            worst = max(worst, *gaps)
            if mine["events"] != theirs["events"] or max(gaps) > tol:
                off.append((run, obj, f"{100 * mine['at'][fill]['correct'] / n:.1f}% of {mine['events']}",
                            f"{100 * theirs['correct']:.1f}% of {theirs['events']}"))
    return compared, worst, off


def shares(rec, obj, burn=None):
    """{cut-off: {outcome: share}} of one saved run, for one object (and burn rate, for the candle)."""
    g = rec[obj] if burn is None else rec[obj]["by_burn"].get(f"{burn:g}", {"events": 0, "at": {}})
    n = max(g["events"], 1)
    return {f: {o: c[o] / n for o in E.OUTCOMES} for f, c in g["at"].items()}


def table(saved, obj, burn=None):
    """Rows for report.print_rows: per run, correct / frozen / missing / wrong (%) at each cut-off."""
    rows = []
    for run, rec in sorted(saved["runs"].items(), key=lambda kv: (kv[1]["seed"], not kv[1]["memory"], kv[0])):
        g = rec[obj] if burn is None else rec[obj]["by_burn"].get(f"{burn:g}")
        if not g or not g["events"]:
            continue
        rows.append({"run": name(rec["fix"], rec["memory"]), "seed": rec["seed"], "returns": g["events"],
                     **{f"at {f}": " / ".join(f"{100 * s[o]:.1f}" for o in E.OUTCOMES)
                        for f, s in shares(rec, obj, burn).items()}})
    return rows


def false_alarm_table(saved):
    """Rows for report.print_rows: per run, ball and candle false alarms (%) at each cut-off."""
    return [{"run": name(rec["fix"], rec["memory"]), "seed": rec["seed"],
             **{f"{obj} at {f}": f"{100 * v:.2f}" for obj in E.OBJECTS for f, v in rec[obj]["false_alarm"].items()}}
            for run, rec in sorted(saved["runs"].items(), key=lambda kv: (kv[1]["seed"], not kv[1]["memory"], kv[0]))]


def extremes(saved, best="Return data"):
    """Per object and cut-off, the highest correct and frozen share of any run but the memory-on `best`, and
    of `best` itself: the numbers a conclusion would have to survive."""
    out = {}
    for obj in E.OBJECTS:
        for rec in saved["runs"].values():
            who = "best" if rec["fix"] == best and rec["memory"] else "others"
            for f, s in shares(rec, obj).items():
                for o in ("correct", "frozen"):
                    k = (obj, f, who, o)
                    out[k] = max(out.get(k, 0.0), s[o])
    return out
