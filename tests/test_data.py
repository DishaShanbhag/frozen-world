import numpy as np
import pytest

from frozen_world.config import GameConfig
from frozen_world import game, dataset

CFG = GameConfig()


def test_ball_stays_in_world_and_moves_at_its_speed():
    s = game.simulate(2000, np.random.default_rng(0), CFG)
    r = CFG.ball_r
    assert s["ball_x"].min() >= r - 1e-4 and s["ball_x"].max() <= CFG.world_w - r + 1e-4
    assert s["ball_y"].min() >= r - 1e-4 and s["ball_y"].max() <= CFG.height - r + 1e-4
    step = np.hypot(np.diff(s["ball_x"], axis=1), np.diff(s["ball_y"], axis=1))
    assert step.max() <= CFG.ball_speed_max + 1e-4


def test_candle_burns_down_and_stops_at_zero():
    s = game.simulate(2000, np.random.default_rng(1), CFG)
    h = s["candle_h"]
    assert (np.diff(h, axis=1) <= 1e-6).all() and h.min() >= 0
    expected = np.maximum(h[:, :1] - s["burn_rate"][:, None] * np.arange(CFG.clip_len), 0)
    np.testing.assert_allclose(h, expected, atol=1e-4)


def test_camera_follows_actions_and_stays_in_bounds():
    s = game.simulate(2000, np.random.default_rng(2), CFG)
    cam, act = s["cam_x"], s["action"]
    assert cam.min() >= 0 and cam.max() <= CFG.cam_max
    np.testing.assert_array_equal(cam[:, 1:], cam[:, :-1] + act[:, :-1] * CFG.cam_step)
    assert (act[:, -1] == 0).all()


def test_reappearance_label_on_a_hand_made_clip():
    T = CFG.clip_len
    cam = np.zeros((1, T), dtype=np.int16)
    cam[0, 5:12] = 40                 # candle at x=10 hidden for frames 5..11
    states = {
        "cam_x": cam, "action": np.zeros((1, T), dtype=np.int8),
        "ball_x": np.full((1, T), 90.0, np.float32), "ball_y": np.full((1, T), 16.0, np.float32),
        "candle_x": np.array([10.0], np.float32),
        "candle_h": np.linspace(20, 4, T, dtype=np.float32)[None],
    }
    a = game.annotate(states, CFG)
    assert np.nonzero(a["candle_reappear"][0])[0].tolist() == [12]
    assert a["candle_gap"][0, 12] == 8                     # last seen at frame 4
    assert a["candle_frozen_h"][0, 12] == pytest.approx(states["candle_h"][0, 4])
    assert not a["ball_reappear"].any()                    # ball never visible
    assert a["has_return"][0]


def test_lookaway_hides_the_candle_for_at_least_the_gap():
    for gap in dataset.LOOKAWAY_GAPS:
        s = game.simulate(200, np.random.default_rng(gap), CFG, camera="lookaway", gap=gap)
        a = game.annotate(s, CFG)
        assert a["candle_vis"][:, 0].all()                 # starts in view
        re = a["candle_reappear"]
        assert re.any(1).all()                             # always comes back
        first = re.argmax(1)
        assert (a["candle_gap"][np.arange(200), first] > gap).all()


@pytest.mark.parametrize("frac", [0.0, 0.25, 0.5])
def test_splits_hit_the_return_share_with_matched_movement_and_visibility(frac):
    q = dataset.movement_target(CFG)
    s = dataset.build_split(4000, frac, 123, CFG, q=q)
    sm = dataset.summary(s, CFG)
    assert sm["clips"] == 4000
    assert sm["return_share"] == pytest.approx(frac, abs=0.01)
    if 0 < frac:
        assert abs(sm["moves_mean_return"] - sm["moves_mean_no_return"]) < 1.0
        vis_r = sm["ball_visible_share_return"] + sm["candle_visible_share_return"]
        vis_n = sm["ball_visible_share_no_return"] + sm["candle_visible_share_no_return"]
        assert abs(vis_r - vis_n) < 0.03


def test_still_returns_changes_only_whether_returning_objects_move():
    q = dataset.movement_target(CFG)
    s = dataset.build_split(3000, 0.5, 321, CFG, q=q, still_returns=True)
    a = game.annotate(s, CFG)
    ret = a["has_return"]
    assert ret.mean() == pytest.approx(0.5, abs=0.01)
    for k in ("ball_x", "ball_y", "candle_h"):
        assert (np.ptp(s[k][ret], axis=1) == 0).all()
    assert (np.ptp(s["ball_x"][~ret], axis=1) > 0).mean() > 0.95 and (s["burn_rate"][~ret] > 0).all()
    for obj, keys in (("ball", ("x", "y")), ("candle", ("h",))):      # what comes back is what was last seen
        m = a[f"{obj}_reappear"]
        assert m.sum() > 100
        for k in keys:
            np.testing.assert_array_equal(a[f"{obj}_frozen_{k}"][m], s[f"{obj}_{k}"][m])
    sm = dataset.summary(s, CFG)
    assert abs(sm["moves_mean_return"] - sm["moves_mean_no_return"]) < 1.0
    vis = lambda w: sm[f"ball_visible_share_{w}"] + sm[f"candle_visible_share_{w}"]
    assert abs(vis("return") - vis("no_return")) < 0.03
    # candles that return are as tall as in the usual data, so height alone does not set the two apart
    usual = dataset.build_split(3000, 0.5, 321, CFG, q=q)
    u = game.annotate(usual, CFG)["candle_reappear"]
    assert abs(s["candle_h"][a["candle_reappear"]].mean() - usual["candle_h"][u].mean()) < 2


def test_same_seed_same_data_and_save_load_roundtrip(tmp_path):
    a = dataset.build_split(500, 0.5, 7, CFG)
    b = dataset.build_split(500, 0.5, 7, CFG)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    dataset.save(tmp_path / "x.npz", a, CFG, {"split": "test"})
    c, cfg2, info = dataset.load(tmp_path / "x.npz")
    assert cfg2 == CFG and info["split"] == "test"
    for k in a:
        np.testing.assert_array_equal(a[k], c[k])


def test_render_then_readout_recovers_the_state():
    torch = pytest.importorskip("torch")
    from frozen_world.render import render, readout, scenery

    s = game.simulate(128, np.random.default_rng(3), CFG)
    a = game.annotate(s, CFG)
    f = render(s, CFG)
    assert f.shape == (128, CFG.clip_len, 3, CFG.height, CFG.view_w)
    assert 0 <= float(f.min()) and float(f.max()) <= 1
    ro = readout(f, s["cam_x"], CFG)

    vis = torch.as_tensor(a["ball_vis"])
    assert ro["ball_found"][vis].all()
    assert not ro["ball_found"][torch.as_tensor(a["ball_hid"])].any()
    err = (ro["ball_x"] - torch.as_tensor(s["ball_x"]))[vis].abs()
    assert float(err.max()) < 0.1

    h = torch.as_tensor(s["candle_h"])
    lit = torch.as_tensor(a["candle_vis"]) & (h >= 1)
    assert ro["candle_found"][lit].all()
    assert float((ro["candle_h"] - h)[lit].abs().max()) < 1e-3

    bg = scenery(CFG)
    views = {bg[:, c:c + CFG.view_w].tobytes() for c in range(0, CFG.cam_max + 1, CFG.cam_step)}
    assert len(views) == CFG.cam_max // CFG.cam_step + 1   # every camera position looks different
