import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

from frozen_world import dataset as D, evaluate as E, train as T
from frozen_world.config import GameConfig
from frozen_world.models import WorldModel
from frozen_world.render import render

CFG = GameConfig()


@pytest.fixture(scope="module")
def states():
    return D.build_split(200, 0.5, 5, CFG)


def _mask(states):
    return T.coming_back(torch.as_tensor(states["action"]), CFG.view_w, CFG.cam_step, 4).numpy()


def test_the_mask_is_what_it_says(states):
    """Against the definition, read off the true camera positions one column at a time."""
    m, cam = _mask(states), states["cam_x"].astype(int)
    for c in range(6):
        for t in range(1, cam.shape[1]):
            for x in range(CFG.view_w):
                shows = [cam[c, s] <= cam[c, t] + x < cam[c, s] + CFG.view_w for s in range(t)]
                assert m[c, t - 1, x] == (any(shows) and not any(shows[-4:]))


def test_the_mask_covers_every_returning_candle_and_few_pixels(states):
    m = _mask(states)
    e = E.find_events(states, CFG, "candle")
    x = states["candle_x"][e["clip"]] - states["cam_x"][e["clip"], e["t"]]
    assert len(e["t"]) > 5
    for c, t, x0 in zip(e["clip"], e["t"], x.astype(int)):
        cols = [i for i in range(x0, x0 + CFG.candle_w) if 0 <= i < CFG.view_w]
        assert m[c, t - 1, cols].all()
    assert 0 < m.mean() < 0.05


def test_mirrored_columns_are_always_in_the_input(states):
    m, cam = _mask(states)[..., ::-1], states["cam_x"].astype(int)
    for c, t, x in zip(*np.nonzero(m)):
        assert cam[c, t] <= cam[c, t + 1] + x < cam[c, t] + CFG.view_w        # the last frame given shows it


def test_weight_one_is_the_ordinary_loss_and_the_weight_goes_where_the_mask_is(states):
    torch.manual_seed(0)
    model = WorldModel()
    sb = {k: torch.as_tensor(v[:3]) for k, v in states.items()}
    frames = render(sb, CFG)
    each = F.binary_cross_entropy_with_logits(model(frames, sb["action"])[0], frames[:, 1:], reduction="none")
    loss = lambda **kw: T.losses(model, sb, CFG, T.RunConfig(**kw))[0]
    assert torch.equal(loss(), F.binary_cross_entropy_with_logits(model(frames, sb["action"])[0], frames[:, 1:]))
    m = torch.as_tensor(_mask({k: v[:3] for k, v in states.items()}))
    for mirror in (False, True):
        w = 1 + 9 * (m.flip(-1) if mirror else m)[:, :, None, None].expand(each.shape).float()
        assert torch.allclose(loss(back=10.0, mirror=mirror), (each * w).sum() / w.sum())


def test_runs_have_their_own_names_and_record_the_weight(tmp_path, states):
    names = {T.RunConfig(back=b, mirror=m).name for b, m in ((1.0, False), (10.0, False), (10.0, True))}
    assert names == {"mem1_aux0_train_ret50_s0", "mem1_aux0_train_ret50_back10_s0", "mem1_aux0_train_ret50_back10mirror_s0"}
    for f in ("train_ret50", "val", "test", "lookaway"):
        D.save(tmp_path / f"{f}.npz", {k: v[:4] for k, v in states.items()}, CFG, {"split": f})
    rc = T.RunConfig(back=10.0, steps=2, batch=2, ckpt_every=1)
    r = T.run(rc, tmp_path, tmp_path / "runs", log=lambda *a: None)
    assert r["run"]["back"] == 10.0 and json.loads((tmp_path / "runs" / rc.name / "results.json").read_text())["name"] == rc.name


def test_other_weights_and_control_seeds_get_their_own_rows(tmp_path):
    spec = importlib.util.spec_from_file_location("weighted_loss", Path(__file__).parents[1] / "scripts" / "weighted_loss.py")
    W = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(W)
    share = lambda c: {"events": 10, "false_alarm": 0.0, "correct": c, "frozen": 0.0, "missing": 1 - c, "wrong": 0.0}
    for back, mirror, seed, c in ((1.0, False, 0, 0.5), (10.0, False, 0, 0.8), (3.0, False, 0, 0.6), (3.0, False, 1, 0.7),
                                  (30.0, False, 0, 0.75), (10.0, True, 0, 0.55), (10.0, True, 2, 0.56)):
        run = {**T.asdict(T.RunConfig(back=back, mirror=mirror, seed=seed)), "steps": 6000}
        f = tmp_path / T.RunConfig(**run).name / "results.json"
        f.parent.mkdir()
        f.write_text(json.dumps({"run": run, "params": 1, "scoring_version": 3, "history": [],
                                 "scores": {s: {o: share(c) for o in W.OBJECTS} for s in W.SPLITS}}))
    saved = W.collect([tmp_path])
    assert W.kinds(saved) == ["original", "weighted", "weight 3", "weight 30", "control"]
    rows = {r["model"]: r["candle, test"] for r in W.table(saved)}
    assert rows["weighted loss, weight 3"].startswith("60.0 / 70.0 / –") and rows["weight in the wrong place"] == "55.0 / – / 56.0"


def test_the_validation_loss_is_always_the_ordinary_one(states):
    model, val = WorldModel(), {k: torch.as_tensor(v) for k, v in states.items()}
    a, b = (T.val_loss(model, val, CFG, T.RunConfig(back=w), torch.device("cpu"), None, n=4) for w in (1.0, 10.0))
    assert a == b
