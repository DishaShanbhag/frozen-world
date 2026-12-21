import json

import pytest

torch = pytest.importorskip("torch")

from frozen_world.config import GameConfig
from frozen_world import cutoff as C, dataset, evaluate as E
from frozen_world.buildup import GRID
from frozen_world.render import render

CFG = GameConfig()


@pytest.fixture(scope="module")
def clips():
    return dataset.build_split(120, 0.5, 5, CFG)


def dim(states_fn, brightness):
    """Draws exactly the objects of states_fn(sb) and nothing else, every object pixel at one brightness."""
    def predict(sb, device):
        return (render(states_fn(sb), CFG, device)[:, 1:] >= 0.5).float() * brightness
    return predict


TRUE = lambda sb: sb                                                       # noqa: E731
FROZEN = lambda sb: {k: torch.as_tensor(v) for k, v in                     # noqa: E731
                     E.frozen_world_states({k: v.cpu().numpy() for k, v in sb.items()}, CFG).items()}


def test_a_dim_drawing_counts_up_to_its_brightness_and_is_missing_above_it(clips):
    for states_fn, outcome in ((TRUE, "correct"), (FROZEN, "frozen")):
        out = C.score(dim(states_fn, 0.55), clips, CFG, batch=40)
        for obj in E.OBJECTS:
            n = out[obj]["events"]
            assert n > 0
            assert out[obj]["at"]["0.4"][outcome] == out[obj]["at"]["0.5"][outcome] == n
            assert out[obj]["at"]["0.6"]["missing"] == n
            if states_fn is TRUE:                                         # nothing off screen is drawn
                assert all(v == 0 for v in out[obj]["false_alarm"].values())


def test_false_alarms_at_each_cut_off_and_the_normal_scoring_at_0_5(clips):
    def white(sb, device):                                                # every pixel lit: a ghost everywhere
        return torch.ones_like(render(sb, CFG, device)[:, 1:])
    out = C.score(white, clips, CFG, batch=40)
    assert all(v == 1.0 for obj in E.OBJECTS for v in out[obj]["false_alarm"].values())

    def faint(sb, device):                                                # off-screen objects as ghosts at 0.45
        real = render(sb, CFG, device)
        return real[:, :-1] * 0.45                                        # the previous frame, dimmed
    out = C.score(faint, clips, CFG, batch=40)
    res, _ = E.evaluate(faint, clips, CFG, batch=40)
    for obj in E.OBJECTS:
        assert out[obj]["false_alarm"]["0.5"] == res[obj]["false_alarm"]
        assert out[obj]["false_alarm"]["0.6"] <= out[obj]["false_alarm"]["0.5"] <= out[obj]["false_alarm"]["0.4"]
        assert out[obj]["at"]["0.5"] == {o: int((res[obj]["outcome"] == o).sum()) for o in E.OUTCOMES}


def test_candle_returns_split_by_burn_rate_add_up(clips):
    out = C.score(dim(TRUE, 1.0), clips, CFG, batch=40)
    burn = out["candle"]["by_burn"]
    assert len(burn) == 2 and sum(g["events"] for g in burn.values()) == out["candle"]["events"]
    for f in ("0.4", "0.5", "0.6"):
        assert sum(g["at"][f]["correct"] for g in burn.values()) == out["candle"]["at"][f]["correct"]


def _save_run(tmp, stem, seed, memory):
    from frozen_world.models import WorldModel
    d = tmp / "runs" / f"{stem}_s{seed}"
    d.mkdir(parents=True)
    torch.manual_seed(seed)
    torch.save(WorldModel(memory=memory).state_dict(), d / "model.pt")
    (d / "config.json").write_text(json.dumps({"run": {"memory": memory, "k": 4, "ch": 64, "rollout_context": 16}}))
    return d


def test_collect_scores_each_grid_run_once_resumes_and_checks_against_results_json(tmp_path, clips):
    data = tmp_path / "data"
    dataset.save(data / "test.npz", clips, CFG)
    label, stem, memory = GRID[1]                                          # return data, memory on
    _save_run(tmp_path, stem, 2, memory)
    _save_run(tmp_path, "mem1_aux0_train_ret05", 2, True)                  # a sweep run: not part of the grid
    logs, out = [], tmp_path / "results" / "cutoffs.json"
    saved = C.collect(tmp_path / "runs", data, out, device="cpu", log=logs.append)
    (name, rec), = saved["runs"].items()
    assert name == f"{stem}_s2" and rec["fix"] == label and rec["memory"] and rec["seed"] == 2 and len(logs) == 1
    assert json.loads(out.read_text()) == saved and saved["cutoffs"] == [0.4, 0.5, 0.6]
    assert C.check_against_results(saved, tmp_path / "runs") == (0, 0.0, [])        # no results.json yet

    theirs = {"test/teacher_forced": {obj: {"events": rec[obj]["events"], "false_alarm": rec[obj]["false_alarm"]["0.5"],
                                             **{o: rec[obj]["at"]["0.5"][o] / max(rec[obj]["events"], 1)
                                                for o in E.OUTCOMES}} for obj in E.OBJECTS}}
    f = tmp_path / "runs" / name / "results.json"
    f.write_text(json.dumps({"scoring_version": E.SCORING_VERSION, "scores": theirs}))
    compared, worst, off = C.check_against_results(saved, tmp_path / "runs")
    assert compared == 2 and worst < 1e-12 and off == []
    theirs["test/teacher_forced"]["ball"]["false_alarm"] += 0.05
    f.write_text(json.dumps({"scoring_version": E.SCORING_VERSION, "scores": theirs}))
    compared, worst, off = C.check_against_results(saved, tmp_path / "runs")
    assert abs(worst - 0.05) < 1e-9 and [o[:2] for o in off] == [(name, "ball")]

    label0, stem0, memory0 = GRID[5]                                       # a memory-off run of another seed
    _save_run(tmp_path, stem0, 0, memory0)
    again = C.collect(tmp_path / "runs", data, out, device="cpu", log=logs.append)
    assert len(again["runs"]) == 2 and len(logs) == 2 and again["runs"][name] == rec
    assert {r["run"] for r in C.table(again, "ball")} == {label, C.name(label0, memory0)}
    assert len(C.false_alarm_table(again)) == 2
    ext = C.extremes(again)
    assert {k[2] for k in ext} == {"best", "others"} and all(0 <= v <= 1 for v in ext.values())

    old = json.loads(out.read_text())                                      # a file in another format is scored again
    old["cutoffs"] = [0.5]
    out.write_text(json.dumps(old))
    C.collect(tmp_path / "runs", data, out, device="cpu", log=logs.append)
    assert len(logs) == 4


def test_names_say_when_memory_is_off():
    assert C.name("Return data", True) == "Return data"
    assert C.name("Return data", False) == "Memory off, return data"
