import numpy as np
import pytest

torch = pytest.importorskip("torch")

from frozen_world.config import GameConfig
from frozen_world import dataset, evaluate as E
from frozen_world.models import WorldModel, count_params

CFG = GameConfig()


@pytest.fixture(scope="module")
def small_states():
    return dataset.build_split(400, 0.5, 11, CFG)


@pytest.mark.parametrize("name,expected", [("oracle", "correct"), ("frozen_world", "frozen"),
                                           ("copy_last", "missing")])
def test_reference_predictors_get_the_outcome_they_stand_for(small_states, name, expected):
    res, _ = E.evaluate(E.reference(name, CFG), small_states, CFG)
    for obj in ("ball", "candle"):
        assert len(res[obj]["outcome"]) > 10
        assert (res[obj]["outcome"] == expected).all()


def test_grey_haze_is_never_scored_as_correct_or_frozen(small_states):
    """An untrained model paints everything grey; that must not look like freezing."""
    for level in (0.3, 0.6, 0.9):
        def haze(sb, device, level=level):
            B, T = sb["cam_x"].shape
            return torch.full((B, T - 1, 3, CFG.height, CFG.view_w), level)
        res, _ = E.evaluate(haze, small_states, CFG)
        for obj in ("ball", "candle"):
            assert set(res[obj]["outcome"]) <= {"wrong", "missing"}


def test_events_have_no_trace_of_the_object_in_the_input_window(small_states):
    v = __import__("frozen_world.game", fromlist=["x"]).visibility(small_states, CFG)
    for obj in ("ball", "candle"):
        ev = E.find_events(small_states, CFG, obj)
        for k in range(1, E.MIN_HIDDEN + 1):
            assert v[f"{obj}_hid"][ev["clip"], ev["t"] - k].all()


def test_memory_is_the_only_difference_between_the_two_models():
    torch.manual_seed(0)
    a, b = WorldModel(memory=True), WorldModel(memory=False)
    assert count_params(a) == count_params(b)
    b.load_state_dict(a.state_dict())                    # identical weights
    x = torch.rand(2, 16, 3, 32, 32)
    act = torch.randint(-1, 2, (2, 16))
    x2 = x.clone()
    x2[:, :3] = torch.rand_like(x2[:, :3])              # change frames 0..2
    with torch.no_grad():
        # prediction i uses frames i-3..i, so predictions from i >= 6 never see frames 0..2
        off = (b(x, act)[0][:, 6:] - b(x2, act)[0][:, 6:]).abs().max()
        on = (a(x, act)[0][:, 6:] - a(x2, act)[0][:, 6:]).abs().max()
    assert off == 0 and on > 0


def test_step_by_step_matches_whole_clip():
    torch.manual_seed(1)
    m = WorldModel(memory=True).eval()
    x = torch.rand(2, 10, 3, 32, 32)
    act = torch.randint(-1, 2, (2, 10))
    with torch.no_grad():
        full, _ = m(x, act)
        hist, h, outs = [torch.zeros_like(x[:, 0])] * 3, m.init_state(2, "cpu"), []
        for t in range(9):
            hist.append(x[:, t])
            lo, _, h = m.step(torch.stack(hist[-4:], 1), act[:, t], h)
            outs.append(lo)
    assert torch.allclose(torch.stack(outs, 1), full, atol=1e-5)


def test_training_resumes_and_skips_finished_runs(tmp_path):
    from frozen_world.train import RunConfig, run
    data = tmp_path / "data"
    q = dataset.movement_target(CFG)
    for name, n, frac, seed in (("train_ret50", 64, 0.5, 1), ("val", 32, 0.5, 2), ("test", 32, 0.5, 3)):
        dataset.save(data / f"{name}.npz", dataset.build_split(n, frac, seed, CFG, q=q), CFG)
    dataset.save(data / "lookaway.npz", dataset.build_lookaway(4, 4, CFG, gaps=(8,)), CFG)

    rc = RunConfig(steps=4, batch=2, eval_every=2, ckpt_every=2, ch=16, aux=1.0)
    stopped = []

    def stop_at_2(msg):
        if "step     2" in msg and not stopped:
            stopped.append(1)
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        run(rc, data, tmp_path / "runs", log=stop_at_2)
    out = tmp_path / "runs" / rc.name
    assert (out / "checkpoint.pt").exists() and not (out / "results.json").exists()

    msgs = []
    r = run(rc, data, tmp_path / "runs", log=msgs.append)
    assert any("resuming at step 2" in m for m in msgs)
    assert [h["step"] for h in r["history"]] == [2, 4]
    assert set(r["scores"]) == {"test/teacher_forced", "test/rollout",
                                "lookaway/teacher_forced", "lookaway/rollout"}
    assert not (out / "checkpoint.pt").exists()
    assert "skipping" in run(rc, data, tmp_path / "runs", log=lambda m: msgs.append(m)) or \
        any("skipping" in m for m in msgs)
