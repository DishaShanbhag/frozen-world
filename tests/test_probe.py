import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from frozen_world.config import GameConfig
from frozen_world import dataset, evaluate as E, probe as P, report as R
from frozen_world.models import WorldModel, state_targets

CFG = GameConfig()


@pytest.fixture(scope="module")
def states():
    return dataset.build_split(60, 0.5, 11, CFG)


@pytest.fixture(scope="module")
def data_file(tmp_path_factory, states):
    f = tmp_path_factory.mktemp("data") / "test.npz"
    dataset.save(f, states, CFG, {"split": "test"})
    return f


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("runs") / "mem1_aux1_train_ret50_s9"
    d.mkdir()
    torch.manual_seed(0)
    torch.save(WorldModel(memory=True).state_dict(), d / "model.pt")
    (d / "config.json").write_text(json.dumps({"run": {"memory": True, "aux": 1.0, "k": 4, "ch": 64,
                                                       "rollout_context": 16}}))
    return d


def test_unnormalise_inverts_the_training_targets(states):
    tgt = state_targets({k: torch.as_tensor(v) for k, v in states.items()}, CFG).numpy()
    px = P.unnormalise(tgt, CFG)
    for k in P.COLUMNS:
        assert np.allclose(px[k], states[k][:, 1:], atol=1e-3)


def test_buckets_do_not_overlap_and_returns_are_the_events(states):
    masks = P.bucket_masks(states, CFG)
    for obj in P.OBJ_KEYS:
        m = masks[obj]
        assert not (m["visible"] & m["hidden"]).any()
        assert not (m["visible"] & m["return"]).any() and not (m["hidden"] & m["return"]).any()
        ev = E.find_events(states, CFG, obj)
        assert m["return"].sum() == len(ev["clip"]) > 0
        assert not m["visible"][:, 0].any() and not m["hidden"][:, 0].any()


def test_true_state_has_zero_error_and_frozen_guess_is_exact_while_visible(states):
    """A head that predicts the truth scores 0 px everywhere; the frozen guess is off only where it matters."""
    truth = {k: states[k][:, 1:].astype(np.float64) for k in P.COLUMNS}
    masks = P.bucket_masks(states, CFG)
    table = P.bucket_table(P.pixel_errors(truth, states, CFG), P.pixel_errors(P.frozen_px(states, CFG), states, CFG),
                           masks)
    for obj, keys in P.OBJ_KEYS.items():
        for b in P.BUCKETS:
            for k in keys:
                assert table[obj][b][k]["head"]["mean"] == 0.0 and table[obj][b][k]["head"]["within_2px"] == 1.0
    # while visible, the frozen guess is the previous frame: within one frame of motion
    assert table["ball"]["visible"]["ball_x"]["frozen"]["mean"] <= CFG.ball_speed_max + 1e-6
    assert table["candle"]["visible"]["candle_h"]["frozen"]["mean"] <= max(CFG.burn_rates) + 1e-6
    # at returns it lags behind: the candle has burned while hidden
    assert table["candle"]["return"]["candle_h"]["frozen"]["mean"] > 1.0


def test_crosstab_counts_knows_but_does_not_draw(states):
    """Drawing the last-seen frame (all frozen) with a perfect head = every return is 'knows, doesn't draw'."""
    results, _ = E.evaluate(E.reference("frozen_world", CFG), states, CFG)
    truth = {k: states[k][:, 1:].astype(np.float64) for k in P.COLUMNS}
    ct = P.crosstab(results, truth, states)
    for obj in P.OBJ_KEYS:
        n = len(results[obj]["outcome"])
        assert ct[obj]["events"] == n > 0
        assert ct[obj]["by_outcome"]["frozen"]["events"] == n
        assert ct[obj]["knows_not_draws"] == ct[obj]["knows_not_draws_frozen"] == n
    results, _ = E.evaluate(E.reference("oracle", CFG), states, CFG)
    assert P.crosstab(results, truth, states)["candle"]["knows_not_draws"] == 0


def test_scored_pass_matches_the_repo_scoring(run_dir, states):
    model, _ = R.load_model(run_dir)
    results, pixel, head, fa = P.scored_pass(model, states, CFG)
    ref, ref_pixel = E.evaluate(E.teacher_forced(model, CFG), states, CFG)
    assert head.shape == (len(states["cam_x"]), CFG.clip_len - 1, 6)
    for obj in E.OBJECTS:
        assert list(results[obj]["outcome"]) == list(ref[obj]["outcome"])
        assert results[obj]["false_alarm"] == pytest.approx(ref[obj]["false_alarm"])
        assert len(fa[obj]) == round(ref[obj]["false_alarm"] * ref[obj]["off_frames"])
    assert pixel == pytest.approx(ref_pixel)


def test_head_while_hidden_end_to_end(run_dir, data_file):
    out = P.head_while_hidden(run_dir, data_file, n_clips=20)
    json.dumps(out)
    assert out["clips"] == 20 and out["aux"] == 1.0
    assert set(out["buckets"]) == {"ball", "candle"}
    assert set(out["buckets"]["ball"]["hidden"]) == {"ball_x", "ball_y"}


def test_gallery_writes_a_png(run_dir, data_file, tmp_path):
    f = R.gallery(run_dir, data_file, "candle", tmp_path / "g.png", n_per_outcome=2, n_clips=20)
    assert (tmp_path / "g.png").stat().st_size > 1000 and str(f).endswith("g.png")


def _result(seed, aux, correct, memory=True, train_file="train_ret50", **extra):
    s = {o: {"correct": correct, "frozen": 0.1, "missing": 0.0, "wrong": 0.0, "false_alarm": 0.01, "events": 10}
         for o in ("ball", "candle")}
    s["pixel_mse"] = {"ball": 1e-4, "candle": 2e-4, "scenery": 0.0}
    return {"name": f"r{seed}{aux}",
            "run": {"memory": memory, "aux": aux, "train_file": train_file, "seed": seed, **extra},
            "history": [{"step": 6000, "val_hidden": 0.04 + seed / 100}], "scores": {"test/teacher_forced": s}}


def test_loss_sweep_mean_and_std_over_seeds(tmp_path):
    runs = [_result(0, 1.0, 0.2), _result(1, 1.0, 0.4), _result(0, 0.1, 0.5),
            _result(0, 1.0, 0.9, memory=False), _result(0, 1.0, 0.9, train_file="train_ret00")]
    rows = R.loss_sweep_figure(runs, tmp_path / "s.png")
    assert (tmp_path / "s.png").exists()
    by = {(r["aux"], r["object"]): r for r in rows}
    assert by[(1.0, "candle")]["seeds"] == [0, 1]                       # memory off and ret00 are left out
    assert by[(1.0, "candle")]["correct"] == pytest.approx(30.0)
    assert by[(1.0, "candle")]["correct_std"] == pytest.approx(np.std([20, 40], ddof=1))
    assert by[(1.0, "ball")]["val_hidden"] == pytest.approx(0.045)
    assert by[(0.1, "ball")]["correct"] == pytest.approx(50.0) and np.isnan(by[(0.1, "ball")]["correct_std"])
    assert by[(10.0, "candle")]["seeds"] == [] and np.isnan(by[(10.0, "candle")]["correct"])


def test_loss_sweep_skips_reach_and_other_memories():
    """reach runs and map or attention memories have the same memory/aux/train_file but are other models."""
    runs = [_result(0, 1.0, 0.2), _result(1, 1.0, 0.4, core="gru", reach=False),
            _result(2, 1.0, 0.9, reach=True), _result(3, 1.0, 0.9, core="map"), _result(4, 1.0, 0.9, core="attention")]
    by = {(r["aux"], r["object"]): r for r in R.loss_sweep_rows(runs)}
    assert by[(1.0, "candle")]["seeds"] == [0, 1]
    assert by[(1.0, "candle")]["correct"] == pytest.approx(30.0)
