import json
import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from frozen_world.config import GameConfig
from frozen_world import dataset, evaluate as E, buildup as B, game, replay as RP
from frozen_world.render import render
from frozen_world.train import RunConfig

CFG = GameConfig()
ORACLE = E.reference("oracle", CFG)


@pytest.fixture(scope="module")
def clips():
    """400 clips with scored returns before frame 16, at frame 16 and at frame 17 (checked below)."""
    return dataset.build_split(400, 0.5, 4, CFG)


def scored(clips, predict=ORACLE, min_t=1):
    """Frames of the scored returns, per object, from the normal scoring."""
    return {o: r["t"] for o, r in E.evaluate(predict, clips, CFG, batch=100, min_t=min_t)[0].items()}


def lag(k):
    """Draws frame t as the real frame t - k: objects that just left the view are drawn as ghosts, returns are missed."""
    def predict(sb, device):
        real = render(sb, CFG, device)
        return real[:, (torch.arange(1, real.shape[1]) - k).clamp_min(0)]
    return predict


def white(sb, device):
    """Every pixel of every channel fully lit: a ghost wherever an object is off screen, and never a clean return."""
    return torch.ones_like(render(sb, CFG, device)[:, 1:])


def switch(base, other, first, last=63):
    """base's drawings, with frames first .. last replaced by other's."""
    def predict(sb, device):
        out = base(sb, device).clone()
        out[:, first - 1:last] = other(sb, device)[:, first - 1:last]
        return out
    return predict


def both(tf, fr):
    return {"teacher_forced": tf, "rollout": fr}


def score(clips, tf, fr):
    return B.score_set(both(tf, fr), clips, CFG, batch=100)


def real_frames(clips):
    """(clips, 64, 3, H, W) real frames, and per object the (clips, 63) mask of frames 1 .. 63 where it is off screen."""
    real = render({k: torch.as_tensor(v) for k, v in clips.items()}, CFG).numpy()
    hid = game.visibility(clips, CFG)
    return real, {o: hid[f"{o}_hid"][:, 1:] for o in E.OBJECTS}


def test_grid_is_the_eight_runs_of_notebook_02():
    names = {stem for _, stem, _ in B.GRID}
    assert names == {RunConfig(memory=m, aux=a, train_file=d, seed=0).name[:-3]
                     for m in (True, False) for a in (0.0, 1.0) for d in ("train_ret00", "train_ret50")}
    assert len(B.GRID) == 8 and {s for _, s in RP.FIXES} | {RP.MEMORY[0][1]} <= names
    assert all(stem.startswith(f"mem{int(memory)}_") for _, stem, memory in B.GRID)
    assert B.frame_bins(16) == [1, 16, 24, 32, 48, 64]
    assert B.frame_bins(40) == [1, 40, 48, 56, 64] and B.frame_bins(1) == [1, 9, 17, 33, 64]     # never past the clip


def test_pairs_put_each_return_in_its_frame_group_with_teacher_forced_in_rows():
    t = np.array([1, 15, 16, 23, 24, 47, 48, 63])
    fr = ["correct", "frozen", "missing", "wrong", "correct", "frozen", "missing", "wrong"]
    a = {"t": t, "outcome": np.array(["correct"] * 8, dtype=object)}
    b = {"t": t, "outcome": np.array(fr, dtype=object)}
    cells = B._pairs(a, b, B.frame_bins(16))
    assert [(c["frames"], c["from"], c["to"], c["events"]) for c in cells] == [
        ("1-15", 1, 15, 2), ("16-23", 16, 23, 2), ("24-31", 24, 31, 1), ("32-47", 32, 47, 1), ("48-63", 48, 63, 2)]
    assert [c["pairs"][0] for c in cells] == [[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1]]
    assert all(sum(map(sum, c["pairs"][1:])) == 0 for c in cells)             # teacher forced was always "correct"
    swapped = B._pairs(b, a, B.frame_bins(16))                                 # now free-running is always "correct"
    assert [[row[0] for row in c["pairs"]] for c in swapped] == [c["pairs"][0] for c in cells]


def test_true_frames_have_no_error_and_every_return_is_correct_both_ways(clips):
    s = score(clips, ORACLE, ORACLE)
    for mode in B.MODES:
        f = s["frames"][mode]
        assert all(max(v) == 0 for v in f["mse"].values()) and len(f["mse"]["scenery"]) == 63
        assert all(sum(v) == 0 for v in f["ghosts"].values()) and B.pixel_error(s, mode) == 0
    assert all(sum(v) > 0 for v in s["off"].values())
    for obj in E.OBJECTS:
        r = B.returns(s, obj, start=1)
        assert r["events"] > 0 and r["teacher_forced"]["correct"] == r["rollout"]["correct"] == r["kept"] == 1
    assert s["check"] == {"error_gap_before": 0.0, "returns_differ_before": 0} and s["clips"] == 400


def test_per_frame_values_match_a_whole_array_computation(clips):
    s = B.score_set(both(ORACLE, lag(6)), clips, CFG, batch=64)               # 400 clips: the last batch is smaller
    real, off = real_frames(clips)
    pred = real[:, np.maximum(np.arange(1, 64) - 6, 0)]
    mse = ((pred - real[:, 1:]) ** 2).mean((0, 3, 4))                         # (63 frames, 3 channels)
    for i, c in enumerate(B.CHANNELS):
        assert np.allclose(s["frames"]["rollout"]["mse"][c], mse[:, i], rtol=1e-3, atol=1e-9)
        assert np.allclose(B.curve(s, "rollout", "mse", c), mse[:, i], rtol=1e-3, atol=1e-9)
    assert np.allclose(B.curve(s, "rollout", "rms"), np.sqrt(mse.mean(1)), rtol=1e-3) and mse.max() > 1e-3
    for o, (ch, _) in E.OBJECTS.items():
        solid = (pred[:, :, ch] >= E.FILL).sum((-1, -2)) >= 2
        ghosts, n = (solid & off[o]).sum(0), off[o].sum(0)
        assert s["off"][o] == n.tolist() and s["frames"]["rollout"]["ghosts"][o] == ghosts.tolist()
        want = np.where(n > 0, ghosts / np.maximum(n, 1), np.nan)             # per frame: a share of the off-screen clips
        assert np.allclose(B.curve(s, "rollout", "ghosts", o), want, equal_nan=True) and np.nanmax(want) > 0.1
        assert not np.isnan(want).any() and (n < s["clips"]).all()            # so dividing by clips would be wrong


@pytest.mark.parametrize("start", [1, 16])
def test_ghosts_errors_and_returns_match_the_normal_scoring(clips, start):
    s = score(clips, ORACLE, lag(6))
    res, pixel = E.evaluate(lag(6), clips, CFG, batch=100, min_t=start)
    summary = E.summarize(res)
    for obj in E.OBJECTS:
        fa = B.false_alarm(s, "rollout", obj, start)
        assert fa > 0.05 and abs(fa - res[obj]["false_alarm"]) < 1e-12
        mine = B.returns(s, obj, start)
        assert mine["events"] == summary[obj]["events"] > 0
        assert all(abs(mine["rollout"][o] - summary[obj][o]) < 1e-12 for o in E.OUTCOMES)
        assert mine["teacher_forced"]["correct"] == 1
    for c in B.CHANNELS:                                       # results.json averages the error over every frame
        assert abs(np.mean(s["frames"]["rollout"]["mse"][c]) / pixel[c] - 1) < 1e-3


def test_the_check_covers_frames_up_to_16_and_no_further(clips):
    t = scored(clips)
    at = lambda f: sum(int((t[o] == f).sum()) for o in E.OBJECTS)
    upto = sum(int((t[o] <= 16).sum()) for o in E.OBJECTS)
    assert at(16) >= 1 and at(17) >= 1 and upto > at(16)                       # the fixture has all three kinds

    s = score(clips, ORACLE, E.reference("copy_last", CFG))                    # differs everywhere: correct vs missing
    assert s["check"]["error_gap_before"] > B.SAME and s["check"]["returns_differ_before"] == upto
    assert B.same_before({"runs": {"r": {"sets": {"test": s}}}}) == [("r", "test")]
    r = B.returns(s, "candle")
    assert r["teacher_forced"]["correct"] == 1 and r["rollout"]["missing"] == 1 and r["kept"] == 0

    s = score(clips, ORACLE, switch(ORACLE, white, 16, 16))                    # differs at frame 16 only: flagged
    assert s["check"]["error_gap_before"] > B.SAME and s["check"]["returns_differ_before"] == at(16)
    assert B.same_before({"runs": {"r": {"sets": {"test": s}}}}) == [("r", "test")]

    s = score(clips, ORACLE, switch(ORACLE, white, 17, 17))                    # differs at frame 17 only: allowed
    assert s["check"] == {"error_gap_before": 0.0, "returns_differ_before": 0}
    assert B.same_before({"runs": {"r": {"sets": {"test": s}}}}) == []
    wrong = sum(c["pairs"][0][3] for o in E.OBJECTS for c in s["returns"][o])  # correct teacher forced, wrong free-running
    assert wrong == at(17)


def test_ghosts_and_pixel_error_are_counted_from_the_right_frame(clips):
    real, off = real_frames(clips)
    sq = ((1 - real[:, 1:]) ** 2).mean((0, 3, 4))                              # error of an all-white frame, (63, 3)

    s = score(clips, ORACLE, switch(ORACLE, white, 16, 16))                    # white at frame 16 only
    for o in E.OBJECTS:
        n = off[o].sum(0)
        assert n[15] > 0 and B.false_alarm(s, "rollout", o, 17) == 0
        assert abs(B.false_alarm(s, "rollout", o, 16) - n[15] / n[15:].sum()) < 1e-12
        assert abs(B.false_alarm(s, "rollout", o, 1) - n[15] / n.sum()) < 1e-12
    assert B.pixel_error(s, "rollout", 17) == 0 and B.pixel_error(s, "teacher_forced") == 0
    assert abs(B.pixel_error(s, "rollout") / np.sqrt(sq[15].sum() / (3 * 48)) - 1) < 1e-3          # frames 16 .. 63
    assert abs(B.pixel_error(s, "rollout", 1) / np.sqrt(sq[15].sum() / (3 * 63)) - 1) < 1e-3       # frames 1 .. 63

    s = score(clips, ORACLE, switch(ORACLE, white, 16))                        # white from frame 16 on
    saved = {"runs": {f"{RP.FIXES[1][1]}_s0": {"fix": RP.FIXES[1][0], "memory": True, "seed": 0, "sets": {"test": s}}}}
    row, = B.table(saved, "test", "candle")
    rms = np.sqrt(sq[15:].mean())
    assert row == {"model": RP.FIXES[1][0], "memory": "on", "seed": 0,
                   "candle returns": int((scored(clips)["candle"] >= 16).sum()),
                   "correct": "100% -> 0%", "kept": "0%", "frozen": "0% -> 0%", "missing": "0% -> 0%",
                   "wrong": "0% -> 100%", "candle ghosts": "0% -> 100%", "pixel error": f"0.0% -> {100 * rms:.1f}%"}
    assert B.false_alarm(s, "rollout", "candle", 1) < 0.9                      # from frame 1 the table would differ
    assert abs(np.sqrt(sq[15:].mean()) - np.sqrt(sq[15:].sum() / 63 / 3)) > 0.05


def test_check_against_results_json_written_the_way_training_writes_it(clips, tmp_path):
    s = score(clips, lag(3), lag(6))
    saved = {"runs": {"run": {"sets": {"test": s}}}}
    theirs = {}
    for mode, predict, min_t in (("teacher_forced", lag(3), 1), ("rollout", lag(6), 16)):     # as train.score does
        res, pixel = E.evaluate(predict, clips, CFG, batch=100, min_t=min_t)
        theirs[f"test/{mode}"] = {"pixel_mse": pixel, **E.summarize(res)}
    f = tmp_path / "run" / "results.json"
    f.parent.mkdir()
    write = lambda scores, v=E.SCORING_VERSION: f.write_text(json.dumps({"scoring_version": v, "scores": scores}))
    write(theirs)
    compared, worst, worst_mse, off = B.check_against_results(saved, tmp_path)
    assert compared == 2 and worst < 1e-12 and worst_mse < 1e-3 and off == []

    t1, t16 = scored(clips, min_t=1), scored(clips, min_t=16)                  # the two modes need different starts
    assert all(len(t16[o]) < len(t1[o]) for o in E.OBJECTS)
    swapped = {"test/teacher_forced": theirs["test/rollout"], "test/rollout": theirs["test/teacher_forced"]}
    write(swapped)
    assert len(B.check_against_results(saved, tmp_path)[3]) == 4               # both objects, both modes

    off_by = json.loads(json.dumps(theirs))
    off_by["test/rollout"]["pixel_mse"]["scenery"] *= 1.25                     # only the error differs: reported
    write(off_by)
    compared, worst, worst_mse, off = B.check_against_results(saved, tmp_path)
    assert abs(worst_mse - 0.2) < 1e-3 and worst < 1e-12 and off == []
    write(theirs, E.SCORING_VERSION - 1)                                       # an older scoring is not compared
    assert B.check_against_results(saved, tmp_path) == (0, 0.0, 0.0, [])


def test_a_model_draws_the_same_frames_both_ways_until_it_runs_on_its_own(clips):
    from frozen_world.models import WorldModel
    torch.manual_seed(0)
    model = WorldModel(memory=True).eval()
    sub = {k: v[:40] for k, v in clips.items()}
    predicts, on, batch = B.predictors(model, CFG, 16, torch.device("cpu"))
    s = B.score_set(predicts, sub, CFG, on, batch, 16)
    assert s["check"] == {"error_gap_before": 0.0, "returns_differ_before": 0}
    tf, fr = ([s["frames"][m]["mse"][c] for c in B.CHANNELS] for m in B.MODES)
    assert [x[:16] for x in tf] == [x[:16] for x in fr]                        # frames 1 .. 16: from real frames
    assert [x[16] for x in tf] != [x[16] for x in fr]                          # frame 17: the first on its own frames
    assert abs(B.curve(s, "rollout", "rms")[16:] / B.curve(s, "teacher_forced", "rms")[16:] - 1).max() > 0.01


def test_returns_pool_from_frame_16_and_split_by_frame():
    pairs = lambda a, b: [[a, 0, b, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]      # correct -> correct, -> missing
    s = {"context": 16, "returns": {"candle": [
        {"frames": "1-15", "from": 1, "to": 15, "events": 5, "pairs": pairs(5, 0)},
        {"frames": "16-23", "from": 16, "to": 23, "events": 4, "pairs": pairs(3, 1)},
        {"frames": "48-63", "from": 48, "to": 63, "events": 4, "pairs": pairs(1, 3)}]}}
    r = B.returns(s)
    assert r["events"] == 8 and r["teacher_forced"]["correct"] == 1 and r["rollout"]["correct"] == r["kept"] == 0.5
    assert r["rollout"]["missing"] == 0.5 and B.returns(s, start=1)["events"] == 13
    split = B.by_frame(s)
    assert list(split) == ["16-23", "48-63"] and split["16-23"]["kept"] == 0.75 and split["48-63"]["kept"] == 0.25
    with pytest.raises(AssertionError):                         # frame 20 is inside a group: refused, not miscounted
        B.returns(s, start=20)


def test_saved_lists_stay_on_one_line():
    saved = {"a": [1.5e-05, 2, 3], "b": {"c": [[1, 2], [3, 4]], "d": []}, "e": "x, y"}
    text = B._dump(saved)
    assert json.loads(text) == saved and "[1.5e-05, 2, 3]" in text and "[1, 2]" in text and '"x, y"' in text


def _save_run(tmp, stem, seed, memory=True):
    from frozen_world.models import WorldModel
    d = tmp / "runs" / f"{stem}_s{seed}"
    d.mkdir(parents=True)
    torch.manual_seed(seed)
    torch.save(WorldModel(memory=memory).state_dict(), d / "model.pt")
    (d / "config.json").write_text(json.dumps({"run": {"memory": memory, "k": 4, "ch": 64, "rollout_context": 16}}))
    return d


def _results_json(rec):
    """A results.json that agrees with the saved scores."""
    scores = {}
    for name, s in rec["sets"].items():
        for mode, start in (("teacher_forced", 1), ("rollout", 16)):
            scores[f"{name}/{mode}"] = {"pixel_mse": {c: float(np.mean(s["frames"][mode]["mse"][c])) for c in B.CHANNELS},
                                        **{o: {"events": B.returns(s, o, start)["events"], **B.returns(s, o, start)[mode],
                                               "false_alarm": B.false_alarm(s, mode, o, start)} for o in E.OBJECTS}}
    return {"scoring_version": E.SCORING_VERSION, "scores": scores}


def test_collect_scores_each_run_once_resumes_and_checks_against_results_json(tmp_path, clips):
    data = tmp_path / "data"
    dataset.save(data / "test.npz", {k: v[:40] for k, v in clips.items()}, CFG)
    dataset.save(data / "lookaway.npz", dataset.build_lookaway(10, 7, CFG, gaps=(8, 16)), CFG)
    label, stem = RP.FIXES[1]
    _save_run(tmp_path, stem, 2)
    logs, out = [], tmp_path / "results" / "buildup.json"
    saved = B.collect(tmp_path / "runs", data, out, log=logs.append)
    (name, rec), = saved["runs"].items()
    assert name == f"{stem}_s2" and (rec["fix"], rec["memory"], rec["seed"]) == (label, True, 2) and len(logs) == 1
    assert set(rec["sets"]) == set(B.SETS) and "float32" in rec["scored_on"] and saved["format"] == B.FORMAT
    assert json.loads(out.read_text()) == saved and not B.same_before(saved) and rec["scored_on"] in logs[0]
    assert [p.name for p in out.parent.iterdir()] == [out.name]                 # no half-written file left behind
    assert all(s["clips"] == n for s, n in zip((rec["sets"]["test"], rec["sets"]["lookaway"]), (40, 20)))
    assert set(rec["sets"]["test"]["frames"]["rollout"]) == {"mse", "ghosts"} and B.mixed(saved) == []
    assert B.check_against_results(saved, tmp_path / "runs") == (0, 0.0, 0.0, [])           # no results.json yet

    f = tmp_path / "runs" / name / "results.json"
    f.write_text(json.dumps(_results_json(rec)))
    compared, worst, worst_mse, off = B.check_against_results(saved, tmp_path / "runs")
    assert compared == 4 and worst < 1e-9 and worst_mse < 1e-9 and off == []
    wrong = _results_json(rec)
    wrong["scores"]["test/rollout"]["candle"]["correct"] += 0.05                 # one share off by 5 points
    wrong["scores"]["lookaway/teacher_forced"]["ball"]["events"] += 1             # and one count of returns
    f.write_text(json.dumps(wrong))
    compared, worst, _, off = B.check_against_results(saved, tmp_path / "runs")
    assert abs(worst - 0.05) < 1e-9 and {w for _, w, _, _ in off} == {"test/rollout candle", "lookaway/teacher_forced ball"}
    f.unlink()

    _save_run(tmp_path, B.GRID[6][1], 0, memory=False)          # a memory-off run of the grid arrives: only it is scored
    again = B.collect(tmp_path / "runs", data, out, log=logs.append)
    assert len(again["runs"]) == 2 and len(logs) == 2 and "_s0" in logs[1] and again["runs"][name] == rec
    rows = B.table(again, "test")
    assert [(r["model"], r["memory"], r["seed"]) for r in rows] == [(label, "on", 2), (B.GRID[6][0], "off", 0)]
    assert all("->" in r["correct"] for r in rows)

    fig = B.figure(again, tmp_path / "figures" / "buildup.png")             # drawn from the saved scores alone
    assert fig.stat().st_size > 10_000 and fig.with_suffix(".pdf").exists()
    first = fig.read_bytes(), fig.with_suffix(".pdf").read_bytes()
    B.figure(again, fig)
    assert (fig.read_bytes(), fig.with_suffix(".pdf").read_bytes()) == first     # same bytes on every run
    assert B.figure({"runs": {}}, tmp_path / "figures" / "none.png") is None
    only_off = {"runs": {k: v for k, v in again["runs"].items() if not v["memory"]}}       # a run the figure leaves out
    assert B.figure(only_off, tmp_path / "figures" / "none.png") is None

    for key, value in (("format", B.FORMAT - 1), ("scoring_version", E.SCORING_VERSION - 1)):
        old = json.loads(out.read_text())                       # an earlier format or scoring: everything is scored again
        old[key] = value
        out.write_text(json.dumps(old))
        before = len(logs)
        fresh = B.collect(tmp_path / "runs", data, out, log=logs.append)
        assert len(logs) == before + 2 and (fresh["format"], fresh["scoring_version"]) == (B.FORMAT, E.SCORING_VERSION)


def test_a_pass_that_stops_partway_leaves_a_file_the_next_pass_resumes_from(tmp_path, monkeypatch):
    data = tmp_path / "data"
    tiny = dataset.build_lookaway(2, 7, CFG, gaps=(8,))
    for name in B.SETS:
        dataset.save(data / f"{name}.npz", tiny, CFG)
    for _, stem, memory in B.GRID[:3]:
        _save_run(tmp_path, stem, 1, memory)
    done = []

    def fake(run_dir, data, todo, device="cpu"):                # stands in for the real scoring
        if len(done) == 1 and run_dir.name not in done:
            raise KeyboardInterrupt("the runtime disconnected")
        done.append(run_dir.name)
        return {name: {"clips": 2} for name in todo}
    monkeypatch.setattr(B, "score_run", fake)
    out = tmp_path / "results" / "buildup.json"
    with pytest.raises(KeyboardInterrupt):
        B.collect(tmp_path / "runs", data, out, log=lambda m: None)
    first = json.loads(out.read_text())                         # the finished run is on disk, the stopped one is not
    assert list(first["runs"]) == done == [f"{B.GRID[0][1]}_s1"] and [p.name for p in out.parent.iterdir()] == [out.name]
    done.clear(); done.append("x")                              # now let the rest through
    monkeypatch.setattr(B, "score_run", lambda run_dir, data, todo, device="cpu": (done.append(run_dir.name),
                                                                                    {n: {"clips": 2} for n in todo})[1])
    again = B.collect(tmp_path / "runs", data, out, log=lambda m: None)
    assert done[1:] == [f"{stem}_s1" for _, stem, _ in B.GRID[1:3]]                        # only the two that were left
    assert list(again["runs"]) == [f"{stem}_s1" for _, stem, _ in B.GRID[:3]] and json.loads(out.read_text()) == again
    assert all(set(r["sets"]) == set(B.SETS) for r in again["runs"].values())


def test_where_a_run_was_scored_never_stops_the_scoring(monkeypatch):
    assert B._where(torch.device("cpu")) == "cpu, float32"
    cuda = torch.device("cuda")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tf32 = bool(getattr(torch.backends.cudnn, "allow_tf32", False))        # PyTorch's own setting, left alone
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda d=None: "Test GPU")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: (7, 5))        # a T4: no TF32
    assert B._where(cuda) == "cuda (Test GPU), float32"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: (8, 0))        # an A100
    assert B._where(cuda) == "cuda (Test GPU), float32" + (", TF32 convolutions" if tf32 else "")

    def broken(d=None):
        raise RuntimeError("no driver")
    monkeypatch.setattr(torch.cuda, "get_device_name", broken)
    assert B._where(cuda) == "cuda, float32"


def _made_up(tf_mse=1e-4, fr_mse=1e-2, pairs=(2, 0, 2, 0), off=(3,) * 63, events=4):
    """A saved score with chosen numbers: every frame the same error, one group of returns at frames 16-23."""
    frames = lambda mse: {"mse": {c: [mse] * 63 for c in B.CHANNELS}, "ghosts": {o: [1] * 63 for o in E.OBJECTS}}
    cell = {"frames": "16-23", "from": 16, "to": 23, "events": events, "pairs": [list(pairs)] + [[0] * 4] * 3}
    return {"clips": 4, "context": 16, "frames": {"teacher_forced": frames(tf_mse), "rollout": frames(fr_mse)},
            "off": {o: list(off) for o in E.OBJECTS}, "returns": {o: [cell] for o in E.OBJECTS},
            "check": {"error_gap_before": 0.0, "returns_differ_before": 0}}


def _run(label, seed, memory=True, **sets):
    stem = next(s for lab, s, m in B.GRID if lab == label and m == memory)
    return f"{stem}_s{seed}", {"fix": label, "memory": memory, "seed": seed, "sets": sets}


def test_figure_draws_where_an_object_is_never_off_screen_at_some_frame(tmp_path):
    s = _made_up(off=(0,) * 5 + (3,) * 58)                      # never off screen in frames 1 to 5
    s["frames"]["rollout"]["ghosts"] = {o: [0] * 5 + [1] * 58 for o in E.OBJECTS}
    assert np.isnan(B.curve(s, "rollout", "ghosts", "ball")[:5]).all()
    saved = {"runs": dict(_run("Return data", seed, test=s) for seed in (0, 2))}
    fig = B.figure(saved, tmp_path / "f.png")                   # warnings are errors in this suite's strict runs
    assert fig.stat().st_size > 10_000


def test_panels_draw_each_mode_from_its_own_scores():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    seeds = [_made_up(pairs=(2, 0, 2, 0)), _made_up(pairs=(0, 0, 4, 0))]        # free-running correct: 50%, then 0%
    groups = {"Return data": seeds}
    lines = lambda ax, mode: [x for x in ax.lines if x.get_linewidth() == B.STYLE[mode]["lw"]]
    fig, (a, b) = plt.subplots(1, 2)
    try:
        B._by_frame_panel(a, groups, lambda s, m: B.curve(s, m, "rms"), "t", "s")
        (tf,), (fr,) = lines(a, "teacher_forced"), lines(a, "rollout")
        assert list(tf.get_xdata()) == list(range(1, 64)) and np.allclose(tf.get_ydata(), 1.0)     # sqrt(1e-4): 1%
        assert np.allclose(fr.get_ydata(), 10.0) and fr.get_color() == B.LA.SERIES["Return data"][0]
        B._returns_panel(b, [("test set", groups), ("look-away set", {})])
        (tf,), (fr,) = lines(b, "teacher_forced"), lines(b, "rollout")
        assert list(tf.get_ydata()) == [100.0] and list(fr.get_ydata()) == [25.0]                  # the mean of the seeds
        assert sorted(float(c.get_offsets()[0][1]) for c in b.collections) == [0.0, 50.0]          # a dot per seed
        assert [t.get_text() for t in b.get_xticklabels()] == ["16–23"]
    finally:
        plt.close(fig)


def test_footnote_names_only_the_seeds_drawn_and_mixed_data_is_refused(tmp_path):
    s = _made_up()
    saved = {"runs": dict([_run("Return data", 2, test=s), _run("Tracking loss", 1, memory=False, test=s)])}
    assert B._seed_note(saved) == "seed 2"                      # seed 1 only has a run the figure leaves out
    saved["runs"].update([_run("Return data", 0, test=s), _run("Baseline", 1, lookaway=s)])
    assert B._seed_note(saved) == "mean of seeds 0, 1 and 2" and B._seed_note(saved, ("test",)) == "mean of seeds 0 and 2"
    assert B.mixed(saved) == [] and B.figure(saved, tmp_path / "ok.png")

    other = _made_up(events=5, pairs=(3, 0, 2, 0))              # the same set, but with another number of returns
    saved["runs"].update([_run("Data + loss", 2, test=other)])
    assert B.mixed(saved) == ["test"]
    with pytest.raises(ValueError, match="different data"):
        B.figure(saved, tmp_path / "no.png")
    assert not (tmp_path / "no.png").exists()


def test_results_saved_under_the_old_model_names_are_read_with_the_new_ones(tmp_path):
    f = tmp_path / "error_buildup.json"                          # written before Dec 20 ("Data fix", "No fix", ...)
    f.write_text(json.dumps({"scoring_version": E.SCORING_VERSION, "format": B.FORMAT, "runs": {
        "mem1_aux0_train_ret50_s2": {"fix": "Data fix", "memory": True, "seed": 2, "sets": {}},
        "mem0_aux0_train_ret00_s2": {"fix": "No fix", "memory": False, "seed": 2, "sets": {}}}}))
    saved = B.collect(tmp_path / "runs", tmp_path, f, seeds=(2,))
    assert {r: rec["fix"] for r, rec in saved["runs"].items()} == {"mem1_aux0_train_ret50_s2": "Return data",
                                                                   "mem0_aux0_train_ret00_s2": "Baseline"}
    assert [n for n, _ in B._ordered(saved)] == ["mem1_aux0_train_ret50_s2", "mem0_aux0_train_ret00_s2"]
