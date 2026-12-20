import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from frozen_world import dataset, evaluate as E, knowledge as K
from frozen_world.config import GameConfig
from frozen_world.models import WorldModel
from frozen_world.train import RunConfig

CFG = GameConfig()


@pytest.fixture(scope="module")
def returns():
    return K.scored_returns(dataset.build_split(300, 0.5, 21, CFG), CFG)


def test_returns_are_the_ones_the_scoring_counts():
    states = dataset.build_split(300, 0.5, 21, CFG)
    res, _ = E.evaluate(E.reference("oracle", CFG), states, CFG)
    _, ev = K.scored_returns(states, CFG)
    for o in E.OBJECTS:
        assert len(ev[o]["t"]) == len(res[o]["t"]) > 10
        assert (ev[o]["t"] == res[o]["t"]).all() and (ev[o]["gap"] == res[o]["gap"]).all()


def test_drawings_are_those_of_the_full_forward_pass(returns):
    states, ev = returns
    torch.manual_seed(0)
    m = WorldModel(ch=16).eval()
    _, drawn = K.read(m, states, ev, CFG, "cpu", batch=7)
    pred, seen = E.teacher_forced(m, CFG), {o: 0 for o in E.OBJECTS}
    for i in range(0, len(states["cam_x"]), 16):                  # in batches: whole-set frames do not fit in memory
        full = pred({k: torch.as_tensor(v[i:i + 16]) for k, v in states.items()}, torch.device("cpu"))
        for o, (ch, _) in E.OBJECTS.items():
            at = np.nonzero((ev[o]["clip"] >= i) & (ev[o]["clip"] < i + 16))[0]
            want = full[torch.as_tensor(ev[o]["clip"][at] - i), torch.as_tensor(ev[o]["t"][at] - 1), ch]
            assert torch.allclose(drawn[o][torch.as_tensor(at)], want, atol=1e-5)
            seen[o] += len(at)
    assert all(seen[o] == len(drawn[o]) > 10 for o in E.OBJECTS)


def test_ridge_finds_a_planted_state_and_nothing_in_noise():
    g = torch.Generator().manual_seed(0)
    x, y = torch.randn(500, 300, generator=g), 10 * torch.randn(500, 1, generator=g).numpy()
    planted = x.clone()
    planted[:, :1] = torch.as_tensor(y) / 10
    err = lambda q: np.median(np.abs(K.ridge(q[:400], y[:400], q[400:]) - y[400:]))
    assert err(planted) < 2 < 5 < err(x)


def test_edge_columns_are_the_side_the_object_enters(returns):
    states, ev = returns
    tru = E.reference("oracle", CFG)({k: torch.as_tensor(v) for k, v in states.items()}, torch.device("cpu"))
    for o, (ch, _) in E.OBJECTS.items():
        left = K.enters_left(states, ev[o], o, CFG)
        img = tru[torch.as_tensor(ev[o]["clip"]), torch.as_tensor(ev[o]["t"] - 1), ch]
        px = 4 * K.EDGE
        inside = torch.where(left, img[..., :px].sum((1, 2)), img[..., -px:].sum((1, 2)))
        assert (inside >= 0.99 * img.sum((1, 2))).float().mean() > 0.95, o
        # a core state that marks each cell with its column: the crop holds the right columns
        g = torch.arange(8.0).expand(len(left), 16, 8, 8).flatten(1)
        edge, rest = K.columns(g, left, True, 16), K.columns(g, left, False, 16)
        n = 16 * 8 * K.EDGE
        assert (edge[left][:, :n].max() if left.any() else 0) <= 2 and (edge[~left][:, n:2 * n].min() if (~left).any() else 9) >= 5
        assert edge.shape[1] == 2 * n + 1 and rest.shape[1] == 2 * 16 * 8 * (8 - K.EDGE) + 1


def test_the_wide_path_starts_silent_and_then_reaches_every_pixel():
    torch.manual_seed(3)
    a = WorldModel(ch=16).eval()
    torch.manual_seed(3)
    b = WorldModel(ch=16, reach=True).eval()
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    h, s1, s2 = torch.rand(1, 16, 8, 8), torch.rand(1, 32, 32, 32), torch.rand(1, 64, 16, 16)
    far = h.clone()
    far[..., 7] += 1                                             # change only the rightmost core column
    with torch.no_grad():
        assert torch.equal(a._decode(h, s1, s2)[0], b._decode(h, s1, s2)[0])
        torch.nn.init.normal_(b.read_all[-1].weight)
        assert not torch.equal(b._decode(h, s1, s2)[0][..., :8], b._decode(far, s1, s2)[0][..., :8])
    # without the path the far column cannot move a left pixel (GroupNorm's shared scale aside, so remove it)
    for m in (a, b):
        for seq in (m.d2[0], m.d2[1], m.d1):
            seq[1] = torch.nn.Identity()
    with torch.no_grad():
        assert torch.equal(a._decode(h, s1, s2)[0][..., :8], a._decode(far, s1, s2)[0][..., :8])


@pytest.mark.parametrize("reach", [False, True])
def test_redraw_changes_only_the_decoder_and_is_scored(tmp_path, reach):
    data = tmp_path / "data"
    for name, n, s in (("train_ret50", 16, 1), ("test", 8, 2)):
        dataset.save(data / f"{name}.npz", dataset.build_split(n, 0.5, s, CFG), CFG)
    dataset.save(data / "lookaway.npz", dataset.build_lookaway(2, 4, CFG, gaps=(8,)), CFG)
    rc = RunConfig(ch=16)
    d = tmp_path / "runs" / rc.name
    d.mkdir(parents=True)
    m = WorldModel(ch=16)
    torch.save(m.state_dict(), d / "model.pt")
    (d / "config.json").write_text(json.dumps({"run": rc.__dict__}))
    r = K.redraw(d, data, tmp_path / "redraw", reach, steps=2, batch=2, device="cpu", log=lambda _: None)
    out = tmp_path / "redraw" / (rc.name + ("_reach" if reach else ""))
    new = torch.load(out / "model.pt")
    assert r["run"]["reach"] == reach == any(k.startswith("read_all") for k in new)
    changed = {k.split(".")[0] for k, v in m.state_dict().items() if not torch.equal(v, new[k])}
    assert changed == {"d1", "d2", "out"}
    assert r["redraw"]["steps"] == 2 and "test/rollout" in r["scores"]

    # stopped while scoring: the trained decoder is scored, not trained again
    (out / "results.json").unlink()
    msgs = []
    again = K.redraw(d, data, tmp_path / "redraw", reach, steps=2, batch=2, device="cpu", log=msgs.append)
    assert not any("step" in m for m in msgs)
    assert json.dumps(again["scores"]) == json.dumps(r["scores"])
