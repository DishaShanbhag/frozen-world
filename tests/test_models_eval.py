import json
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
    assert r["scoring_version"] == E.SCORING_VERSION

    # an out-of-date run is rescored in place, with the same model and the same numbers
    from frozen_world.train import rescore_all
    f = out / "results.json"
    old = json.loads(f.read_text())
    old["scoring_version"] = 1
    old["scores"] = {}
    f.write_text(json.dumps(old))
    rescore_all(tmp_path / "runs", data, log=msgs.append)
    new = json.loads(f.read_text())
    same = json.dumps(new["scores"], sort_keys=True) == json.dumps(r["scores"], sort_keys=True)   # NaN-safe
    assert new["scoring_version"] == E.SCORING_VERSION and same
    assert "skipping" in run(rc, data, tmp_path / "runs", log=lambda m: msgs.append(m)) or \
        any("skipping" in m for m in msgs)


def _edge_guesser(height):
    """Knows only the camera action: paints a bar in the strip the camera just revealed."""
    def predict(sb, device):
        B, T = sb["cam_x"].shape
        out = torch.zeros(B, T - 1, 3, CFG.height, CFG.view_w)
        a = sb["action"][:, :-1]
        rows = slice(CFG.height - height, CFG.height)
        for ch in (0, 1):
            out[:, :, ch, rows, -CFG.cam_step:] += (a == 1).float()[..., None, None]
            out[:, :, ch, rows, :CFG.cam_step] += (a == -1).float()[..., None, None]
        return out
    return predict


def test_full_height_bars_from_the_camera_alone_never_score_correct_or_frozen(small_states):
    res, _ = E.evaluate(_edge_guesser(32), small_states, CFG)
    for obj in ("ball", "candle"):
        assert set(res[obj]["outcome"]) <= {"wrong", "missing"}, obj


@pytest.mark.parametrize("height", [4, 8, 12, 16])
def test_blind_guessing_gives_itself_away_with_false_alarms(small_states, height):
    """Short bars can match a short candle by luck, but they also appear where nothing is."""
    guess, _ = E.evaluate(_edge_guesser(height), small_states, CFG)
    truth, _ = E.evaluate(E.reference("oracle", CFG), small_states, CFG)
    assert truth["candle"]["false_alarm"] == 0 and truth["ball"]["false_alarm"] == 0
    assert guess["candle"]["false_alarm"] > 0.05


def test_a_faint_copy_of_the_truth_counts_as_missing(small_states):
    """What a memory-less model did in practice: near-invisible smudges in the right place."""
    oracle = E.reference("oracle", CFG)
    res, _ = E.evaluate(lambda sb, d: 0.15 * oracle(sb, d), small_states, CFG)
    for obj in ("ball", "candle"):
        assert (res[obj]["outcome"] == "missing").all()


@pytest.mark.parametrize("name,expected", [("oracle", "correct"), ("frozen_world", "frozen")])
def test_slightly_blurred_predictions_keep_their_outcome(small_states, name, expected):
    ref = E.reference(name, CFG)
    k = torch.tensor([0.107, 0.786, 0.107])
    kernel = (k[:, None] * k[None, :])[None, None]

    def blurred(sb, device):
        x = ref(sb, device)
        B, T = x.shape[:2]
        y = torch.nn.functional.conv2d(x.reshape(-1, 1, CFG.height, CFG.view_w), kernel, padding=1)
        return y.reshape(x.shape)
    res, _ = E.evaluate(blurred, small_states, CFG)
    for obj in ("ball", "candle"):
        assert (res[obj]["outcome"] == expected).mean() >= 0.9, obj
