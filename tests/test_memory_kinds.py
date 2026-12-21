import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from frozen_world import dataset, evaluate as E, game
from frozen_world.config import GameConfig, WORLDS
from frozen_world.models import WorldModel, build, count_params
from frozen_world.render import render, scenery
from frozen_world.report import load_model
from frozen_world.train import RunConfig, run

BIG = WORLDS["big"]


def clip(n=2, T=12, seed=0):
    """Random frames with camera moves the game allows."""
    s = game.simulate(n, np.random.default_rng(seed), GameConfig())
    return render(s, GameConfig())[:, :T], torch.as_tensor(s["action"][:, :T])


def test_the_map_is_the_same_network_on_a_wider_grid():
    torch.manual_seed(0)
    a = WorldModel(core="gru")
    torch.manual_seed(0)
    b = WorldModel(core="map")
    assert count_params(a) == count_params(b) == 627_417
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    assert abs(count_params(WorldModel(core="attention")) / count_params(a) - 1) < 0.1


@pytest.mark.parametrize("core", ["map", "attention"])
def test_step_by_step_matches_whole_clip(core):
    torch.manual_seed(1)
    m = WorldModel(core=core, ch=16).eval()
    x, act = clip()
    with torch.no_grad():
        full, _ = m(x, act)
        hist, h, outs = [torch.zeros_like(x[:, 0])] * 3, m.init_state(2, "cpu"), []
        for t in range(x.shape[1] - 1):
            hist.append(x[:, t])
            lo, _, h = m.step(torch.stack(hist[-4:], 1), act[:, t], h)
            outs.append(lo)
    assert torch.allclose(torch.stack(outs, 1), full, atol=1e-4)


@pytest.mark.parametrize("core", ["map", "attention"])
def test_remembers_the_past_and_never_sees_the_future(core):
    torch.manual_seed(2)
    m = WorldModel(core=core, ch=16).eval()
    x, act = clip()
    with torch.no_grad():
        base = m(x, act)[0]
        late, early = x.clone(), x.clone()
        late[:, 6:] = torch.rand_like(late[:, 6:])
        early[:, :2] = torch.rand_like(early[:, :2])
        assert torch.allclose(base[:, :6], m(late, act)[0][:, :6], atol=1e-5)       # predictions 0..5 use frames 0..5
        assert (base[:, 8:] - m(early, act)[0][:, 8:]).abs().max() > 1e-4           # window of 4 no longer holds frames 0, 1


def test_a_spot_on_the_map_stays_put_while_the_camera_leaves_and_returns():
    class Store(torch.nn.Module):                                                    # plain storage instead of the GRU
        def forward(self, new, world):
            return world + new
    m = WorldModel(core="map", ch=8)
    m.core = Store()
    state, mark = m.init_state(1, "cpu"), torch.zeros(1, 8, 8, 8)
    mark[0, 0, 5, 2] = 1
    blank = torch.zeros_like(mark)
    acts = [0] + [1] * 5 + [0] + [-1] * 5
    views = []
    for i, a in enumerate(acts):
        view, state = m._map_step(mark if i == 0 else blank, torch.tensor([a]), state)
        views.append(view[0, 0])
    assert views[0][5, 2] == 1 and views[1][5, 1] == 1                               # camera right, so the spot moves left
    assert all(v.sum() == 0 for v in views[3:8])                                     # out of view
    assert views[-1][5, 2] == 1 and views[-1].sum() == 1


def test_the_map_is_wide_enough_for_every_allowed_camera_path():
    for cfg in WORLDS.values():
        m = build({"memory": True, "k": 4, "ch": 8, "core": "map"}, cfg)
        steps = cfg.cam_max // cfg.cam_step
        for d in (1, -1):
            state = m.init_state(1, "cpu")
            with torch.no_grad():
                for _ in range(steps):
                    view, state = m._map_step(torch.zeros(1, 8, *m.lat_hw), torch.tensor([d]), state)
            assert view.shape[-2:] == m.lat_hw


def test_settings_that_make_no_sense_are_refused(tmp_path):
    for bad in (dict(core="lstm"), dict(core="map", memory=False)):
        with pytest.raises(ValueError):
            WorldModel(**bad)
    with pytest.raises(ValueError):
        run(RunConfig(core="map", aux=1.0), tmp_path, tmp_path)


def test_big_world_has_unique_views_and_the_scoring_still_gives_the_known_answers():
    bg, pos = scenery(BIG), range(0, BIG.cam_max + 1, BIG.cam_step)
    views = [bg[:, c:c + BIG.view_w] for c in pos]
    assert all(np.abs(a - b).sum() > 1 for i, a in enumerate(views) for b in views[:i])
    states = dataset.build_split(150, 0.5, 31, BIG)
    for name, want in (("oracle", "correct"), ("frozen_world", "frozen"), ("copy_last", "missing")):
        res, _ = E.evaluate(E.reference(name, BIG), states, BIG)
        for obj in E.OBJECTS:
            assert len(res[obj]["outcome"]) > 5 and (res[obj]["outcome"] == want).all(), (name, obj)


@pytest.mark.parametrize("world,core", [("big", "gru"), ("big", "map"), ("small", "map"), ("small", "attention")])
def test_trains_scores_and_loads_back(tmp_path, world, core):
    cfg = WORLDS[world]
    q = dataset.movement_target(cfg)
    for name, n, s in (("train_ret50", 8, 1), ("val", 4, 2), ("test", 4, 3)):
        dataset.save(tmp_path / f"data/{name}.npz", dataset.build_split(n, 0.5, s, cfg, q=q), cfg)
    dataset.save(tmp_path / "data/lookaway.npz", dataset.build_lookaway(1, 4, cfg, gaps=(8, 24)), cfg)
    rc = RunConfig(core=core, ch=16, steps=2, batch=2)
    r = run(rc, tmp_path / "data", tmp_path / "runs", log=lambda _: None)
    assert set(r["scores"]) == {"test/teacher_forced", "test/rollout", "lookaway/teacher_forced", "lookaway/rollout"}
    m, c = load_model(tmp_path / "runs" / rc.name)
    assert c["core"] == core == m.kind and m.lat_hw == (cfg.height // 4, cfg.view_w // 4)
