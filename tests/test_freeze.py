import json
from dataclasses import asdict

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from frozen_world.config import GameConfig
from frozen_world import dataset, evaluate as E, freeze as Z
from frozen_world.lookaway import Keep
from frozen_world.models import WorldModel
from frozen_world.train import RunConfig

CFG = GameConfig()


@pytest.fixture(scope="module")
def returns():
    """For each object: the true and last-seen drawings at every scored return of a small set."""
    states = dataset.build_split(400, 0.5, 11, CFG)
    out = {}
    for obj in E.OBJECTS:
        keep = Keep(E.reference("oracle", CFG), states, CFG, obj)
        res, _ = E.evaluate(keep, states, CFG)
        tru_p, tru, frz = keep.drawings(res[obj])
        idx = np.array([keep.at[(int(c), int(t))] for c, t in zip(res[obj]["clip"], res[obj]["t"])])
        out[obj] = (states, {k: v[idx] for k, v in keep.ev.items()}, tru, frz)
    return out


def score(returns, obj, drawing):
    states, ev, tru, frz = returns[obj]
    p = drawing(tru, frz, states, ev) if callable(drawing) else drawing
    return Z.freeze_scores(p, states, ev, obj, CFG)


@pytest.mark.parametrize("obj", ["ball", "candle"])
def test_true_and_last_seen_drawings_score_0_and_1(returns, obj):
    _, _, tru, frz = returns[obj]
    assert len(tru) > 10
    for p, a in ((tru, 0.0), (frz, 1.0)):
        fs = score(returns, obj, p)
        assert np.abs(fs["alpha"] - a).max() <= 0.1           # candles differ by >= 2 px, so 0.1 is <= 0.2 px
        assert np.nanmax(fs["spread"]) < Z.SMEAR
        dev = np.abs(fs["strength"] - 1)                      # off by up to ~25% only for 1-2 px candle stubs at the edge
        assert np.median(dev) < 0.03 and np.quantile(dev, 0.95) < 0.1


@pytest.mark.parametrize("obj", ["ball", "candle"])
def test_an_in_between_state_scores_its_position_on_the_line(returns, obj):
    for a in (0.25, 0.5, 0.75):
        fs = score(returns, obj, lambda t, f, s, ev, a=a: Z._between(s, ev, obj, CFG, np.array([a]))[0])
        assert np.abs(np.nanmedian(fs["alpha"]) - a) <= 0.05


@pytest.mark.parametrize("obj", ["ball", "candle"])
def test_brightness_does_not_move_the_score_only_the_strength(returns, obj):
    _, _, tru, _ = returns[obj]
    fs = score(returns, obj, 0.4 * tru)
    assert np.abs(fs["alpha"]).max() <= 0.1
    assert np.abs(np.median(fs["strength"]) - 0.4) < 0.05


@pytest.mark.parametrize("obj", ["ball", "candle"])
def test_a_ghost_of_both_is_smeared_not_frozen(returns, obj):
    _, _, tru, frz = returns[obj]
    fs = score(returns, obj, 0.5 * tru + 0.5 * frz)
    s = Z.summary(fs)
    assert s["smeared"] > 0.95
    assert abs(s["median a"] - 0.5) < 0.05


@pytest.mark.parametrize("obj", ["ball", "candle"])
def test_nothing_drawn_has_no_score(returns, obj):
    _, _, tru, _ = returns[obj]
    fs = score(returns, obj, torch.zeros_like(tru))
    assert np.isnan(fs["alpha"]).all()
    assert Z.summary(fs)["not drawn"] == 1.0


@pytest.mark.parametrize("obj", ["ball", "candle"])
def test_haze_and_edge_bars_never_land_on_true_in_between_or_last_seen(returns, obj):
    _, _, tru, _ = returns[obj]
    bar = torch.zeros_like(tru)
    bar[:, :, -3:] = 1
    for p in (torch.full_like(tru, 0.3), torch.full_like(tru, 0.6), bar):
        s = Z.summary(score(returns, obj, p))
        assert s["true"] + s["in between"] + s["last seen"] < 0.03


@pytest.mark.parametrize("obj", ["ball", "candle"])
def test_paint_far_from_every_tried_state_does_not_move_the_score(returns, obj):
    states, ev, tru, _ = returns[obj]
    tried = (Z._between(states, ev, obj, CFG, Z.ALPHAS) > 0.05).any(0)
    far = ~E._dilate(tried, Z.NEAR + 2)
    fs = score(returns, obj, tru + 0.8 * far)
    assert far.float().mean() > 0.2
    assert np.abs(fs["alpha"]).max() <= 0.1


def test_scoring_a_saved_run_writes_every_return_and_skips_it_next_time(tmp_path):
    states = dataset.build_split(60, 0.5, 12, CFG)
    for s in Z.SETS:
        dataset.save(tmp_path / "data" / f"{s}.npz", states, CFG)
    rc = RunConfig(steps=1)
    d = tmp_path / "runs" / rc.name
    d.mkdir(parents=True)
    torch.save(WorldModel(memory=True, k=rc.k, ch=rc.ch).state_dict(), d / "model.pt")
    (d / "config.json").write_text(json.dumps({"run": asdict(rc), "game": CFG.to_dict()}))
    logs = []
    Z.collect([d], tmp_path / "data", tmp_path / "out", device="cpu", log=logs.append)
    Z.collect([d], tmp_path / "data", tmp_path / "out", device="cpu", log=logs.append)
    assert len(logs) == 1                                   # second call skipped the run
    (cfg, recs), = Z.load(tmp_path / "out")
    assert cfg["memory"] is True
    for s in Z.SETS:
        for o in E.OBJECTS:
            r = recs[f"{s}/teacher_forced/{o}"]
            assert len({len(v) for v in r.values()}) == 1   # one value per return in every field
            assert (r["seen_for"] >= 1).all()
