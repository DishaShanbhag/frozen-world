import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from frozen_world.config import GameConfig
from frozen_world import dataset, evaluate as E, lookaway as LA, replay as RP

CFG = GameConfig()
GAPS = (8, 16, 24)


@pytest.fixture(scope="module")
def look():
    return dataset.build_lookaway(40, 7, CFG, gaps=GAPS)


def _cells(name, look):
    res, _ = E.evaluate(E.reference(name, CFG), look, CFG)
    return res, LA.tally(res, look)


@pytest.mark.parametrize("name,expected", [("oracle", "correct"), ("frozen_world", "frozen"), ("copy_last", "missing")])
def test_reference_predictors_get_their_outcome_at_every_length(look, name, expected):
    _, cells = _cells(name, look)
    assert {c["since_seen"] for c in cells} == {str(g + 2) for g in GAPS}      # back (frames away + 2) after last seen
    for c in cells:
        assert c[expected] == c["events"] > 0


def test_counts_add_up_and_follow_the_clip(look):
    res, cells = _cells("oracle", look)
    r = res["candle"]
    assert sum(c["events"] for c in cells) == len(r["outcome"])
    for c in cells:                                            # recount each cell straight from the events
        away = int(c["since_seen"]) - 2
        m = (look["script_gap"][r["clip"]] == away) & (look["burn_rate"][r["clip"]] == c["burn"])
        assert c["events"] == int(m.sum())
    assert {c["burn"] for c in cells} == {LA.SLOW, LA.FAST}


def test_bins_reproduce_the_summary_of_the_normal_scoring():
    states = dataset.build_split(300, 0.5, 11, CFG)
    res, _ = E.evaluate(E.reference("frozen_world", CFG), states, CFG)
    summary = E.summarize(res)["candle"]["by_gap"]
    cells = LA.tally(res, states, E.GAP_BINS)
    for label, s in summary.items():
        mine = [c for c in cells if c["since_seen"] == label]
        assert sum(c["events"] for c in mine) == s["events"]
        assert sum(c["frozen"] for c in mine) == round(s["frozen"] * s["events"])


def test_shares_can_keep_one_burn_rate(look):
    _, cells = _cells("oracle", look)
    score = {"cells": cells}
    both, slow = LA.shares(score), LA.shares(score, LA.SLOW)
    for x in slow:
        assert slow[x]["correct"] == 1.0 and slow[x]["events"] <= both[x]["events"]
        assert slow[x]["events"] == sum(c["events"] for c in cells if c["since_seen"] == x and c["burn"] == LA.SLOW)


def _drawings(predict, look):
    keep = LA.Keep(predict, look, CFG)
    res, _ = E.evaluate(keep, look, CFG)
    return res, keep.drawings(res["candle"])


def test_drawn_height_is_0_for_true_frames_and_1_for_a_frozen_world_at_any_brightness(look):
    oracle, frozen = E.reference("oracle", CFG), E.reference("frozen_world", CFG)
    for predict, want in ((oracle, 0.0), (frozen, 1.0), (lambda sb, d: 0.3 * frozen(sb, d), 1.0)):
        body, height = LA.drawn_height(*_drawings(predict, look)[1])
        assert np.allclose(height, want, atol=1e-4) and len(height) > 20
    _, height = LA.drawn_height(*_drawings(lambda sb, d: 0.5 * oracle(sb, d) + 0.5 * frozen(sb, d), look)[1])
    assert 0.45 < height.mean() < 0.6                              # halfway between the two
    res, dr = _drawings(E.reference("copy_last", CFG), look)
    assert np.isnan(LA.drawn_height(*dr)[1]).all()                 # nothing painted: no height
    assert all(c["traces"] == 0 and c["height_sum"] == 0 for c in LA.tally(res, look, drawings=dr))


def test_other_cut_offs_only_move_faint_or_in_between_drawings(look):
    res, dr = _drawings(E.reference("oracle", CFG), look)
    for fill in (0.4, E.FILL, 0.6):                                 # a solid drawing is the same at every cut-off
        assert (LA.outcomes_at(*dr, fill) == res["candle"]["outcome"]).all()
    assert E.FILL == 0.5                                            # the scoring's own cut-off is put back
    res, dr = _drawings(lambda sb, d: 0.45 * E.reference("frozen_world", CFG)(sb, d), look)
    assert set(res["candle"]["outcome"]) == {"missing"}             # a frozen candle at 45% brightness
    for c in LA.tally(res, look, drawings=dr):
        assert c["missing"] == c["at"]["0.6"]["missing"] == c["traces"] == c["events"]
        assert abs(c["height_sum"] - c["traces"]) < 1e-3 and abs(c["brightness_sum"] / c["events"] - 0.45) < 0.01
    pooled = LA.shares({"cells": LA.tally(res, look, drawings=dr)}, pooled=True)
    assert pooled["events"] == len(res["candle"]["outcome"]) and abs(pooled["height"] - 1) < 1e-3
    assert pooled["at"]["0.4"]["frozen"] > 0.6 and pooled["frozen"] == pooled["at"]["0.6"]["frozen"] == 0   # only at 0.4


def _save_run(tmp, stem, seed, memory=True):
    from frozen_world.models import WorldModel
    d = tmp / "runs" / f"{stem}_s{seed}"
    d.mkdir(parents=True)
    torch.manual_seed(seed)
    torch.save(WorldModel(memory=memory).state_dict(), d / "model.pt")
    (d / "config.json").write_text(json.dumps({"run": {"memory": memory, "k": 4, "ch": 64, "rollout_context": 16}}))
    return d


def test_collect_scores_each_run_once_and_resumes(tmp_path, look):
    data = tmp_path / "data"
    dataset.save(data / "lookaway.npz", look, CFG)
    dataset.save(data / "test.npz", dataset.build_split(40, 0.5, 3, CFG), CFG)
    _save_run(tmp_path, RP.FIXES[1][1], 2)
    logs = []
    out = tmp_path / "results" / "curves.json"
    saved = LA.collect(tmp_path / "runs", data, out, log=logs.append)
    (name, rec), = saved["runs"].items()
    assert name.endswith("_s2") and rec["label"] == RP.FIXES[1][0] and rec["seed"] == 2
    assert set(rec["scores"]) == {"lookaway/teacher_forced", "test/teacher_forced"} and len(logs) == 1
    assert json.loads(out.read_text()) == saved
    lengths = lambda key: {c["since_seen"] for c in rec["scores"][key]["cells"]}
    assert lengths("lookaway/teacher_forced") <= {str(g + 2) for g in GAPS}          # exact lengths on the scripted set
    assert all("-" in x for x in lengths("test/teacher_forced"))                    # bins on the test set

    assert rec["scored_on"].split(", ")[1] in ("float32", "bfloat16") and saved["format"] == LA.FORMAT
    cells = [c for s in rec["scores"].values() for c in s["cells"]]
    assert all({"traces", "height_sum", "brightness_sum", "at"} <= set(c) for c in cells)
    assert LA.check_against_results(saved, tmp_path / "runs") == (0, 0.0, [])       # no results.json yet

    key = "lookaway/teacher_forced"                             # a results.json that agrees, then one that does not
    n = sum(c["events"] for c in rec["scores"][key]["cells"])
    share = {o: sum(c[o] for c in rec["scores"][key]["cells"]) / n for o in E.OUTCOMES}
    write = lambda s: (tmp_path / "runs" / name / "results.json").write_text(json.dumps(
        {"scoring_version": E.SCORING_VERSION, "scores": {k: {"candle": {"events": n, **s}} for k in rec["scores"]}}))
    write(share)
    only = {name: {**rec, "scores": {key: rec["scores"][key]}}}
    assert LA.check_against_results({"runs": only}, tmp_path / "runs") == (1, 0.0, [])
    write({**share, "correct": share["correct"] + 0.05})
    compared, worst, off = LA.check_against_results({"runs": only}, tmp_path / "runs")
    assert compared == 1 and abs(worst - 0.05) < 1e-9 and off[0][:2] == (name, key)
    (tmp_path / "runs" / name / "results.json").unlink()

    _save_run(tmp_path, RP.MEMORY[0][1], 0, memory=False)       # a new seed arrives: only it is scored
    again = LA.collect(tmp_path / "runs", data, out, log=logs.append)
    assert len(again["runs"]) == 2 and len(logs) == 2 and "_s0" in logs[1]
    assert again["runs"][name] == rec
    assert set(LA.by_model(again, "lookaway/teacher_forced")) == {RP.FIXES[1][0], RP.MEMORY[0][0]}
    flipped = {**again, "runs": dict(reversed(list(again["runs"].items())))}       # the order runs were scored in
    twice = {"runs": {**again["runs"], "x": {**rec, "seed": 0}}}                    # the same model in two seeds
    assert LA.by_model(flipped, "lookaway/teacher_forced") == LA.by_model(again, "lookaway/teacher_forced")
    assert list(LA.by_model(twice, "lookaway/teacher_forced")[rec["label"]]) == [0, 2]
    fig = LA.figure(again, tmp_path / "figures" / "curves.png")          # the figures draw from the saved counts
    assert fig.stat().st_size > 10_000 and fig.with_suffix(".pdf").exists()
    fig = LA.robustness_figure(again, tmp_path / "figures" / "robustness.png")
    assert fig.stat().st_size > 10_000 and fig.with_suffix(".pdf").exists()
    assert LA.cutoff_table(again, "lookaway/teacher_forced") and LA.table(again, "lookaway/teacher_forced", outcome="height")

    old = json.loads(out.read_text())                           # a file in the earlier format is scored again
    old.pop("format")
    out.write_text(json.dumps(old))
    LA.collect(tmp_path / "runs", data, out, log=logs.append)
    assert len(logs) == 4 and json.loads(out.read_text())["format"] == LA.FORMAT


def test_free_running_scores_only_what_the_model_generated(tmp_path):
    test = dataset.build_split(120, 0.5, 5, CFG)
    d = _save_run(tmp_path, RP.FIXES[0][1], 1)
    out = LA.score_run(d, {"test": (test, CFG)}, [("test", "teacher_forced"), ("test", "rollout")])
    count = lambda min_t: len(E.evaluate(E.reference("oracle", CFG), test, CFG, min_t=min_t)[0]["candle"]["outcome"])
    n = {k: sum(c["events"] for c in v["cells"]) for k, v in out.items()}
    assert n == {"test/teacher_forced": count(1), "test/rollout": count(16)} and count(16) < count(1)


def test_results_saved_under_the_old_model_names_are_read_with_the_new_ones(tmp_path):
    f = tmp_path / "lookaway_curves.json"                        # written before Dec 20 ("Both fixes", ...)
    f.write_text(json.dumps({"scoring_version": E.SCORING_VERSION, "format": LA.FORMAT, "runs": {
        "mem1_aux1_train_ret50_s0": {"label": "Both fixes", "seed": 0, "scores": {}}}}))
    saved = LA.collect(tmp_path / "runs", tmp_path, f, seeds=(0,))
    assert saved["runs"]["mem1_aux1_train_ret50_s0"]["label"] == "Data + loss" and "Data + loss" in LA.SERIES
