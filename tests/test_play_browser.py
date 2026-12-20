"""The Play section driven in a real browser: the camera, what the models are told, and what is counted.

Needs playwright with Chrome (or its own Chromium), onnxruntime, and a network connection for the page's model
runtime (a CDN). Skipped when any of them is missing.
"""
import functools
import json
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")
sync_api = pytest.importorskip("playwright.sync_api")

from frozen_world import game
from frozen_world.config import GameConfig
from frozen_world.render import render

CFG = GameConfig()
DOCS = Path(__file__).resolve().parents[1] / "docs"
ST = "window.FrozenWorldPlay.state"


class _Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def browser():
    if not (DOCS / "play" / "world.json").exists():
        pytest.skip("the demo is not exported (scripts/export_demo.py)")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(DOCS)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch(channel="chrome")
        except Exception:
            try:
                b = p.chromium.launch()
            except Exception as e:
                pytest.skip(f"no browser to drive: {e}")
        try:
            yield b, f"http://127.0.0.1:{srv.server_address[1]}/index.html"
        finally:
            b.close()
            srv.shutdown()
            srv.server_close()


def _open(browser, world):
    b, url = browser
    page = b.new_page(viewport={"width": 1280, "height": 1000})
    page.goto(f"{url}#world={world}")
    page.wait_for_selector(".pl-start")
    page.click(".pl-start")
    try:
        page.wait_for_function(f"{ST}.loaded", timeout=60000)
    except Exception:
        pytest.skip("the page could not load its model runtime (needs the CDN)")
    return page


def _paused(page):
    if page.evaluate(f"{ST}.running"):
        page.click("[data-act=play]")
    page.wait_for_function(f"!{ST}.running")
    page.locator(".pl-stage").focus()


def _onnx_frames(run, world, actions, context, keep_at=False):
    """The exported model looped in Python as the page should loop it: real frames up to `context`, then its own.
    A map memory also carries its column on the map, from the world file's starting value; keep_at never moves it,
    as a page that lost track of the camera would."""
    keys = ("ball_x0", "ball_y0", "ball_vx0", "ball_vy0", "candle_x", "candle_h0", "burn_rate")
    obj = {k: np.array([world[k]]) for k in keys}
    states = game.roll_out_objects(obj, CFG)
    cam = np.full((1, CFG.clip_len), world["cam0"], np.int16)
    for t, a in enumerate(actions):
        cam[0, t + 1:] = cam[0, t] + a * CFG.cam_step
    states["cam_x"], states["action"] = cam, np.zeros((1, CFG.clip_len), np.int8)
    real = render(states, CFG).numpy()[0]
    sess = ort.InferenceSession(str(DOCS / "play" / "models" / f"{run}.onnx"), providers=["CPUExecutionProvider"])
    m = next(m for m in json.loads((DOCS / "play" / "world.json").read_text())["models"] if m["run"] == run)
    hist, out = [np.zeros_like(real[0])] * 3 + [real[0]], []
    h = np.zeros((1, *m["memory_shape"]), np.float32)
    at = np.array([m["at"]], np.float32) if "at" in m else None
    for t, a in enumerate(actions):
        move = np.zeros((1, 3), np.float32)
        move[0, a + 1] = 1
        feed = {"window": np.concatenate(hist[-4:])[None], "action": move, "h": h}
        if at is None:
            frame, h = sess.run(None, feed)
        else:
            frame, h, moved = sess.run(None, {**feed, "at": at})
            at = at if keep_at else moved
        out.append(frame[0])
        hist.append(real[t + 1] if t + 1 < context else frame[0])
    return np.array(out), cam[0]


def test_the_camera_follows_the_keys_and_the_models_are_told_the_same_moves(browser):
    page = _open(browser, 7)
    _paused(page)
    t0, cam0 = page.evaluate(f"{ST}.t"), page.evaluate(f"{ST}.cam")
    d = 1 if cam0 >= CFG.cam_max // 2 else -1              # toward the nearer edge of the world, and two presses past it
    to_edge = (CFG.cam_max - cam0 if d > 0 else cam0) // CFG.cam_step
    plan = [d] * (to_edge + 2) + [-d, -d, 0, -d, d, d, d, 0, -d, -d, -d, d, 0, d, -d, -d, d, d, d, 0]
    for i, a in enumerate(plan):                          # paused: an arrow steps with a move, "." without one
        page.keyboard.press("ArrowRight" if a > 0 else "ArrowLeft" if a < 0 else ".")
        page.wait_for_function(f"{ST}.t === {t0 + i + 1}")
    st = page.evaluate(ST)
    want, cam = [], cam0
    for a in plan:
        a = 0 if not 0 <= cam + 4 * a <= CFG.cam_max else a
        want.append(a)
        cam += 4 * a
    assert st["actions"][t0:] == want and st["cam"] == cam and st["states"] == st["t"] + 1
    assert want != plan and st["t"] >= 18                  # an edge refused a move; the round is past the run-in
    spec = json.loads((DOCS / "play" / "world.json").read_text())
    run = next(m["run"] for m in spec["models"] if m["key"] == "return_data")
    for mode, context, upto in (("real", 10 ** 9, st["t"]), ("own", spec["model"]["context"], 18)):
        got = np.array(page.evaluate("([w, a, m]) => window.FrozenWorldPlay.rollout('return_data', w, a, m)",
                                     [st["world"], st["actions"], mode])).reshape(-1, 3, CFG.height, CFG.view_w)
        ref, cams = _onnx_frames(run, st["world"], st["actions"], context)
        assert cams[st["t"]] == st["cam"]
        # given real frames every frame matches; on its own frames the first ones do, before rounding gaps can grow
        assert np.abs(got[:upto] - ref[:upto]).max() < 1e-4, mode
    own, real = (_onnx_frames(run, st["world"], st["actions"], c)[0] for c in (spec["model"]["context"], 10 ** 9))
    assert np.abs(own[17] - real[17]).max() > 1e-3         # so a model fed the wrong frames would not pass the above
    page.close()


def test_the_map_memory_opens_next_to_the_return_data_model_and_runs_as_exported(browser):
    spec = json.loads((DOCS / "play" / "world.json").read_text())
    m = next((m for m in spec["models"] if m["key"] == "map_memory"), None)
    if m is None:
        pytest.skip("this export has no map memory")
    page = _open(browser, 11)
    _paused(page)
    st = page.evaluate(ST)
    assert [p["key"] for p in st["panels"]] == ["return_data", "map_memory"]
    t0, cam = st["t"], st["cam"]
    plan = []
    for a in [-1] * 6 + [0, 0] + [1] * 12 + [0, -1, -1, 0]:   # far one way, then the other: the map must follow
        a = 0 if not 0 <= cam + 4 * a <= CFG.cam_max else a
        plan.append(a)
        cam += 4 * a
    for i, a in enumerate(plan):
        page.keyboard.press("ArrowRight" if a > 0 else "ArrowLeft" if a < 0 else ".")
        page.wait_for_function(f"{ST}.t === {t0 + i + 1}")
    st = page.evaluate(ST)
    for mode, context, upto in (("real", 10 ** 9, st["t"]), ("own", spec["model"]["context"], 18)):
        got = np.array(page.evaluate("([w, a, m]) => window.FrozenWorldPlay.rollout('map_memory', w, a, m)",
                                     [st["world"], st["actions"], mode])).reshape(-1, 3, CFG.height, CFG.view_w)
        ref, _ = _onnx_frames(m["run"], st["world"], st["actions"], context)
        assert np.abs(got[:upto] - ref[:upto]).max() < 1e-4, mode
    # so a page that stopped moving the column with the camera would not pass the above. (Where the column starts
    # does not matter: the map treats every column alike, so only where the camera is relative to its start counts.)
    lost, _ = _onnx_frames(m["run"], st["world"], st["actions"], 10 ** 9, keep_at=True)
    right, _ = _onnx_frames(m["run"], st["world"], st["actions"], 10 ** 9)
    assert np.abs(lost - right).max() > 1e-2
    page.close()


def test_a_key_let_go_after_focus_left_does_not_keep_the_camera_moving(browser):
    page = _open(browser, 7)
    page.locator(".pl-stage").focus()
    page.keyboard.down("ArrowRight")
    page.wait_for_timeout(400)
    page.evaluate("document.activeElement.blur()")
    page.keyboard.up("ArrowRight")
    page.wait_for_timeout(300)
    n = len(page.evaluate(f"{ST}.actions"))
    page.wait_for_timeout(1000)
    later = page.evaluate(f"{ST}.actions")
    assert len(later) > n and not any(later[n:])
    page.close()


def test_a_return_while_the_models_still_watch_the_real_game_is_shown_but_not_counted(browser):
    page = _open(browser, 19)                              # in world 19 an 8-frame look-away ends before frame 16
    page.click("[data-look='8']")
    page.wait_for_function(f"{ST}.panels[0].results.some(r => r.obj === 'candle')", timeout=60000)
    _paused(page)
    st = page.evaluate(ST)
    r = next(x for x in st["panels"][0]["results"] if x["obj"] == "candle")
    assert r["t"] < 16 and r["outcome"] != "not scored" and not r["counted"] and st["tally"] == {}
    assert "not counted" in page.locator("[data-panel='0'] .pl-badge").inner_text()
    assert f"after {r['gap'] - 1} frames out of sight" in page.locator(".pl-banner").inner_text()
    page.click("[data-panel='0'] [data-set=mode][data-v=real]")      # the left model shown the real frames: it counts
    done = f"{ST}.panels[0].mode === 'real' && {ST}.panels.every(p => p.frames === {st['t'] + 1})"
    page.wait_for_function(done, timeout=60000)
    page.wait_for_timeout(300)
    st = page.evaluate(ST)
    assert [p["mode"] for p in st["panels"]] == ["real", "own"] and st["mode"] == "mixed"    # each model has its own switch
    assert set(st["tally"]) == {"return_data|real"} and sum(st["tally"]["return_data|real"]["candle"].values()) == 1
    assert "(real frames)" in page.locator(".pl-banner").inner_text()                         # the two feeds are told apart
    page.close()
