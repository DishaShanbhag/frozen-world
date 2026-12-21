import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from frozen_world.config import GameConfig
from frozen_world import dataset, demo, evaluate as E, game, lookaway as LA
from frozen_world.render import render, scenery

CFG = GameConfig()
REPO = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")


def test_world_spec_holds_what_the_page_needs():
    s = demo.world_spec(CFG, seed=2)
    assert s["game"]["view_w"] == CFG.view_w and s["game"]["cam_max"] == CFG.cam_max
    assert len(s["scenery"]) == CFG.height * CFG.world_w
    assert np.allclose(np.reshape(s["scenery"], (CFG.height, CFG.world_w)), scenery(CFG), atol=1e-6)
    assert s["scoring"] == {"version": E.SCORING_VERSION, "min_hidden": E.MIN_HIDDEN, "min_mass": E.MIN_MASS,
                            "min_diff_ball": E.MIN_DIFF_BALL, "min_diff_candle": E.MIN_DIFF_CANDLE, "fill": E.FILL,
                            "spill": E.SPILL, "band": E.BAND}
    assert s["model"] == {"k": 4, "context": 16, "memory_shape": [64, 8, 8]} and demo.RUNTIME in s["runtime"]["url"]
    assert [label for label, _ in demo.MODELS] == ["Baseline", "Return data", "Tracking loss", "Data + loss", "Memory off",
                                                    "Map memory"]


def _save_runs(tmp, seed=2, map_memory=True):
    """Random models under tmp/runs, and the map memory under tmp/runs_memory, as the notebooks keep them."""
    from frozen_world.models import build
    for i, (label, stem) in enumerate(demo.MODELS):
        is_map = (label, stem) == demo.MAP
        if is_map and not map_memory:
            continue
        d = tmp / ("runs_memory" if is_map else "runs") / f"{stem}_s{seed}"
        d.mkdir(parents=True)
        run = {"memory": stem.startswith("mem1"), "k": 4, "ch": 64, "rollout_context": 16, "core": "map" if is_map else "gru"}
        torch.manual_seed(i)
        torch.save(build(run, CFG).state_dict(), d / "model.pt")
        (d / "config.json").write_text(json.dumps({"run": run}))
    return [tmp / "runs", tmp / "runs_memory"]


def test_exported_models_match_pytorch_and_share_one_interface(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    runs = _save_runs(tmp_path)
    states = {k: v[:3] for k, v in dataset.build_split(20, 0.5, 3, CFG).items()}
    logs = []
    spec = demo.export(runs, 2, tmp_path / "play", check_states=states, log=logs.append)
    assert [m["label"] for m in spec["models"]] == [label for label, _ in demo.MODELS] and len(logs) == 6
    for m in spec["models"]:
        f = tmp_path / "play" / m["file"]
        g = onnx.load(str(f))
        is_map = m["label"] == demo.MAP[0]
        extra = ["at"] if is_map else []                    # a map memory also carries the camera's column on the map
        assert [i.name for i in g.graph.input] == ["window", "action", "h", *extra]      # memory off keeps h
        assert [o.name for o in g.graph.output] == ["frame", "h_out", *(e + "_out" for e in extra)]
        assert f.stat().st_size == m["bytes"]
        assert m["check"]["step"] < 1e-4                    # the same frames as PyTorch, given real frames
        assert m["memory"] == m["run"].startswith("mem1")
        assert m["memory_shape"] == ([64, 8, 8 + 2 * CFG.cam_max // 4] if is_map else [64, 8, 8])
        assert m.get("at") == (CFG.cam_max // 4 if is_map else None)
    saved = json.loads((tmp_path / "play" / "world.json").read_text())
    assert all("check" not in m for m in saved["models"]) and saved["seed"] == 2 and saved["format"] == demo.FORMAT


def test_a_seed_without_a_map_memory_is_exported_without_it(tmp_path):
    pytest.importorskip("onnx")
    runs = _save_runs(tmp_path, map_memory=False)
    logs = []
    spec = demo.export(runs, 2, tmp_path / "play", log=logs.append)
    assert [m["label"] for m in spec["models"]] == [label for label, _ in demo.MODELS if label != demo.MAP[0]]
    assert any("no map memory" in line for line in logs)


# ---------------------------------------------------------------------------------------------------------------
# The browser's game (docs/play/engine.js) against the Python one, through Node
# ---------------------------------------------------------------------------------------------------------------

def _states(states, i):
    keys = ("ball_x", "ball_y", "ball_vx", "ball_vy", "candle_x", "candle_h", "cam_x")
    T = states["cam_x"].shape[1]
    return [[float(states[k][i] if states[k].ndim == 1 else states[k][i, t]) for k in keys] for t in range(T)]


def _quantised(predict):
    return lambda sb, device: torch.round(predict(sb, device).float() * 255) / 255


def _line(k, side):
    """True frames plus a 1-pixel line k pixels above (or left of) each object: paint in the spill check's outer band."""
    oracle = E.reference("oracle", CFG)

    def shift(x, n):                                          # move the picture n pixels up (or left), zeros come in
        if side == "above":
            return torch.cat([x[..., n:, :], torch.zeros_like(x[..., :n, :])], -2)
        return torch.cat([x[..., n:], torch.zeros_like(x[..., :n])], -1)

    def predict(sb, device):
        o = oracle(sb, device)
        p = o.clone()
        p[:, :, :2] = (o[:, :, :2] + (shift(o, k) - shift(o, k - 1)).clamp(min=0)[:, :, :2]).clamp(0, 1)
        return p
    return predict


def _regions(seed=None, levels=None):
    """Paint only where the true and last-seen objects are, at one brightness for each of the three regions (true
    only, both, last seen only): fixed levels, or random ones from 0.25 to 0.75. Drawings at the scoring's cut-offs.
    Levels (0.45, 0.6, 0.3) on a ball that partly overlaps where it was last seen are missing, and would be wrong if
    missing were judged on the true ball alone."""
    oracle, frozen = E.reference("oracle", CFG), E.reference("frozen_world", CFG)
    g = torch.Generator().manual_seed(seed or 0)

    def predict(sb, device):
        o, f = oracle(sb, device), frozen(sb, device)
        T, F = o[:, :, :2] >= 0.5, f[:, :, :2] >= 0.5
        a = (torch.tensor(levels).reshape(3, 1, 1, 1, 1, 1) if levels else
             torch.rand(3, len(o), 1, 1, 1, 1, generator=g) * 0.5 + 0.25)
        objects = a[0] * (T & ~F) + a[1] * (T & F) + a[2] * (F & ~T)
        return torch.cat([objects, o[:, :, 2:]], 2)
    return predict


def _mix(seed):
    """Random mixtures: the true objects moved a few pixels, plus the last-seen ones, each at a random strength."""
    oracle, frozen, g = E.reference("oracle", CFG), E.reference("frozen_world", CFG), torch.Generator().manual_seed(seed)

    def predict(sb, device):
        o, f = oracle(sb, device), frozen(sb, device)
        a, b = (torch.rand(len(o), 1, 1, 1, 1, generator=g) * 1.2 for _ in range(2))
        dy, dx = (int(torch.randint(-3, 4, (1,), generator=g)) for _ in range(2))
        p = (a * torch.roll(o, (dy, dx), (3, 4)) + b * f).clamp(0, 1)
        p[:, :, 2] = o[:, :, 2]
        return p
    return predict


@pytest.fixture(scope="module")
def js(tmp_path_factory):
    if NODE is None:
        pytest.skip("needs node")
    tmp = tmp_path_factory.mktemp("play")
    rng = np.random.default_rng(5)
    obj = game.sample_objects(30, rng, CFG)
    rolled = game.roll_out_objects(obj, CFG)
    worlds = [{k: float(v[i]) for k, v in obj.items()} for i in range(30)]

    clips = dataset.build_split(500, 0.5, 9, CFG)                     # half of them with a return
    n = len(clips["cam_x"])
    render_clips = 6
    events = {o: E.find_events(clips, CFG, o) for o in E.OBJECTS}
    scored = {o: r for o, r in E.evaluate(E.reference("oracle", CFG), clips, CFG, batch=120)[0].items()}

    oracle, frozen = E.reference("oracle", CFG), E.reference("frozen_world", CFG)
    predictors = {"oracle": oracle, "frozen": frozen, "copy_last": E.reference("copy_last", CFG),
                  "both drawn": lambda sb, d: (0.6 * oracle(sb, d) + 0.6 * frozen(sb, d)).clamp(0, 1),
                  "faint frozen": lambda sb, d: 0.45 * frozen(sb, d),
                  "lag 6": lambda sb, d: render(sb, CFG, d)[:, (torch.arange(1, 64) - 6).clamp_min(0)],
                  "line 4 above": _line(4, "above"), "line 4 left": _line(4, "left"),
                  "line 2 above": _line(2, "above"), **{f"mix {i}": _mix(i) for i in range(4)},
                  **{f"regions {i}": _regions(i) for i in range(3)}, "regions fixed": _regions(levels=(0.45, 0.6, 0.3))}
    drawn, index, want = [], [], []
    for name, predict in predictors.items():
        for o in E.OBJECTS:
            keep = LA.Keep(_quantised(predict), clips, CFG, o)
            res, _ = E.evaluate(keep, clips, CFG, batch=120)
            p, _, _ = keep.drawings(res[o])
            for j in range(len(res[o]["outcome"])):
                index.append({"clip": int(res[o]["clip"][j]), "t": int(res[o]["t"][j]), "obj": o,
                              "offset": len(drawn) * CFG.height * CFG.view_w})
                drawn.append(np.round(p[j].numpy() * 255).astype(np.uint8).ravel())
                want.append((name, res[o]["outcome"][j]))
    vis = game.visibility(clips, CFG)
    both = np.argwhere(vis["ball_vis"] & vis["candle_vis"] & (clips["candle_h"] >= 2))
    read = []
    for i, t in both[:: max(len(both) // 40, 1)][:40]:
        read += [[int(i), int(t), 1.0, False], [int(i), int(t), 0.3, False], [int(i), int(t), 1.0, True]]
    cut = np.argwhere(~vis["candle_vis"] & ~vis["candle_hid"] & (clips["candle_h"] >= 2))   # candle cut by an edge
    read_cut = [[int(i), int(t)] for i, t in cut[:: max(len(cut) // 40, 1)][:40]]

    look = []
    for i, w in enumerate(worlds[:24]):
        fit = [c for c in range(0, CFG.cam_max + 1, CFG.cam_step)
               if c <= w["candle_x"] and w["candle_x"] + CFG.candle_w <= c + CFG.view_w]
        look.append([{**w, "cam0": fit[i % len(fit)]}, (4, 8, 16, 24)[i % 4], (1, -1)[i % 2]])
    far = [c for c in range(0, CFG.cam_max + 1, CFG.cam_step)]
    for i, w in enumerate(worlds[:24]):                                # and from a camera that has to find the candle first
        away = [c for c in far if w["candle_x"] + CFG.candle_w <= c or w["candle_x"] >= c + CFG.view_w]
        if away:
            look.append([{**w, "cam0": away[(5 * i) % len(away)]}, (4, 8, 16)[i % 3], (1, -1)[i % 2]])

    fx = {"game": demo.world_spec(CFG)["game"], "scoring": demo.world_spec(CFG)["scoring"],
          "scenery": demo.world_spec(CFG)["scenery"], "worlds": worlds, "clips": [_states(clips, i) for i in range(n)],
          "render_clips": render_clips, "drawn": index, "read": read, "read_cut": read_cut, "lookaway": look,
          "legal": [[c, a] for c in range(0, CFG.cam_max + 1, CFG.cam_step) for a in (-1, 0, 1)]}
    (tmp / "fx.json").write_text(json.dumps(fx))
    (tmp / "drawn.bin").write_bytes(np.concatenate(drawn).tobytes())
    done = subprocess.run([NODE, str(REPO / "tests" / "play_check.mjs"), str(tmp / "fx.json"), str(tmp / "drawn.bin"),
                           str(tmp)], capture_output=True, text=True)
    assert done.returncode == 0, f"node could not run the browser game:\n{done.stderr[-2000:]}"
    out = json.loads((tmp / "out.json").read_text())
    shape = (render_clips, 64, 3, CFG.height, CFG.view_w)
    world_states = {k: (np.zeros_like(v) if k == "cam_x" else v) for k, v in clips.items()}
    return {"out": out, "rolled": rolled, "clips": clips, "events": events, "scored": scored, "want": want,
            "fx": fx, "frames": np.fromfile(tmp / "frames.bin", np.float32).reshape(shape),
            "world": np.fromfile(tmp / "world.bin", np.float32).reshape(*shape[:3], CFG.height, CFG.world_w),
            "py_frames": render({k: v[:render_clips] for k, v in clips.items()}, CFG).numpy(),
            "py_world": render({k: v[:render_clips] for k, v in world_states.items()},
                               GameConfig(view_w=CFG.world_w)).numpy()}


def test_browser_dynamics_match_the_python_game(js):
    got = np.array(js["out"]["physics"])                               # (worlds, frames, 5)
    r = js["rolled"]
    want = np.stack([r["ball_x"], r["ball_y"], r["ball_vx"], r["ball_vy"], r["candle_h"]], -1)
    assert got.shape == want.shape and np.abs(got - want).max() < 1e-4


def test_browser_frames_match_the_python_renderer(js):
    assert np.abs(js["frames"] - js["py_frames"]).max() < 1e-4
    assert np.abs(js["world"] - js["py_world"]).max() < 1e-4                # the whole world, as the top strip shows it
    assert js["frames"][:, :, 0].max() > 0.99 and js["frames"][:, :, 1].max() > 0.99


def test_browser_camera_and_visibility_match(js):
    pairs = js["fx"]["legal"]
    want = game._legal(np.array([c for c, _ in pairs]), np.array([a for _, a in pairs]), CFG)
    assert js["out"]["legal"] == want.tolist()
    refused = [(c, a) for (c, a), got in zip(pairs, js["out"]["legal"]) if a and not got]
    assert refused == [(0, -1), (CFG.cam_max, 1)]                      # only a step past either edge is refused
    v = game.visibility(js["clips"], CFG)
    want = np.stack([v["ball_vis"], v["ball_hid"], v["candle_vis"], v["candle_hid"]], -1).astype(int)
    assert np.array_equal(np.array(js["out"]["visibility"]), want)


def test_browser_finds_the_same_returns_and_scores_the_same_ones(js):
    got = {(c, o, t, gap, ok) for c, found in enumerate(js["out"]["returns"]) for o, t, gap, ok in found}
    scored = {(int(c), o, int(t)) for o, r in js["scored"].items() for c, t in zip(r["clip"], r["t"])}
    want = {(int(c), o, int(t), int(g), int((int(c), o, int(t)) in scored))
            for o, e in js["events"].items() for c, t, g in zip(e["clip"], e["t"], e["gap"])}
    assert got == want
    assert sum(ok for *_, ok in got) > 100 and sum(1 - ok for *_, ok in got) > 10        # both kinds are covered


def test_browser_outcomes_match_the_python_scoring(js):
    got, want = js["out"]["outcomes"], js["want"]
    assert len(got) == len(want) > 1500
    mismatched = [(w, g) for (w, g) in zip(want, got) if w[1] != g]
    assert not mismatched, mismatched[:5]
    by_kind = {}
    for name, o in want:
        by_kind.setdefault(name.split()[0], set()).add(o)
    assert by_kind["mix"] == set(E.OUTCOMES)                           # the random mixtures reach every outcome
    assert "wrong" in by_kind["line"] and "correct" in by_kind["line"]  # paint 4 px out spills; 2 px out does too


def test_objects_are_read_out_only_where_drawn_solidly_in_one_place(js):
    clips, fx = js["clips"], js["fx"]
    for (i, t, scale, second), (ball, candle) in zip(fx["read"], js["out"]["read"]):
        cam = clips["cam_x"][i, t]
        if scale < 0.5:                                                # faint: left as the model's own pixels
            assert ball is None and candle is None
            continue
        assert candle is not None and candle[0] == clips["candle_x"][i] - cam
        assert abs(candle[1] - clips["candle_h"][i, t]) < 0.06
        copy = clips["ball_x"][i, t] - cam + 12                        # where the dim second ball would be
        if second and copy + CFG.ball_r + 0.5 <= CFG.view_w:           # a second ball in view: not one ball
            assert ball is None
        elif not second or copy - CFG.ball_r - 0.5 >= CFG.view_w:      # one ball in view: read where it is
            assert abs(ball[0] - (clips["ball_x"][i, t] - cam)) < 0.05 and abs(ball[1] - clips["ball_y"][i, t]) < 0.05


def test_look_away_script_hides_the_candle_for_the_asked_time(js):
    starts = set()
    for (w, gap, _), r in zip(js["fx"]["lookaway"], js["out"]["lookaway"]):
        assert r["refused"] == 0 and r["visible_at_end"]
        assert r["back"] == [gap + 2]                                  # as on the look-away set: back after gap + 2
        starts.add(w["cam0"] <= w["candle_x"] and w["candle_x"] + CFG.candle_w <= w["cam0"] + CFG.view_w)
    assert starts == {True, False}                                     # with the candle in view at the start, and not


def test_a_candle_cut_by_the_edge_is_read_where_it_really_is(js):
    clips, cases = js["clips"], js["fx"]["read_cut"]
    sides = set()
    assert len(cases) >= 30
    for (i, t), got in zip(cases, js["out"]["read_cut"]):
        x = clips["candle_x"][i] - clips["cam_x"][i, t]
        sides.add("left" if x < 0 else "right")
        assert got is not None and got[0] == x and abs(got[1] - clips["candle_h"][i, t]) < 0.06
    assert sides == {"left", "right"}


def test_a_wide_block_a_floor_band_or_two_candles_are_not_read_as_one_candle(js):
    assert js["out"]["read_odd"] == {"one candle": [10, 9], "block 10 wide": None, "band along the floor": None,
                                     "two candles": None, "candle and a faint second": [10, 9]}


def test_an_unscored_return_says_why(js):
    clips, why = js["clips"], {}
    for c, found in enumerate(js["out"]["returns"]):
        for (obj, t, gap, ok), reason in zip(found, js["out"]["why"][c]):
            assert (reason is None) == bool(ok)
            if obj == "candle" and clips["candle_h"][c, t] <= 0:
                assert reason == "the candle has burnt out"
            if not ok:
                why[reason] = why.get(reason, 0) + 1
    assert set(why) == {"the candle has burnt out", "too little of the ball is in view yet",
                        "too little of the candle is in view yet", "the place it was last seen is mostly out of view",
                        "it barely changed while away"}
    assert why["it barely changed while away"] < 0.25 * sum(why.values())      # it is the rare reason, not the usual one
