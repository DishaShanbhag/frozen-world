import importlib.util
import json
import re
from pathlib import Path

import pytest

pytest.importorskip("torch")
from frozen_world import evaluate as E

spec = importlib.util.spec_from_file_location("site_builder", Path(__file__).parents[1] / "scripts" / "site.py")
site = importlib.util.module_from_spec(spec)
spec.loader.exec_module(site)


def _scores(correct, ball_correct=0.002, ghost=0.25):
    cand = {"events": 2218, "correct": correct, "frozen": 0.05, "missing": 0.9 - correct, "wrong": 0.05, "false_alarm": 0.0,
            "by_gap": {}}
    ball = {"events": 517, "correct": ball_correct, "frozen": 0.0, "missing": 0.8, "wrong": 0.198, "false_alarm": ghost,
            "by_gap": {}}
    return {"lookaway/rollout": {"candle": cand, "ball": dict(ball)}, "test/rollout": {"candle": dict(cand), "ball": ball}}


def _runs(tmp, seeds_current, seeds_old=(), correct=None):
    """A runs folder: the five site models for each seed, with current or old scoring."""
    correct = correct or {}
    for s in list(seeds_current) + list(seeds_old):
        for label, stem in site.STEMS.items():
            d = tmp / "runs" / f"{stem}_s{s}"
            d.mkdir(parents=True)
            r = {"name": f"{stem}_s{s}", "run": {"seed": s}, "scores": _scores(correct.get((s, label), 0.1))}
            if s in seeds_current:
                r["scoring_version"] = E.SCORING_VERSION
            (d / "results.json").write_text(json.dumps(r))
    return tmp / "runs"


def _assets(out):
    a = out / "assets"
    a.mkdir(parents=True)
    rows = [{"clip": 500, "caption": "c", "t": 28, "gap": 10, "away": 8, "outcomes": ["missing", "frozen"]},
            {"clip": 2500, "caption": "c", "t": 40, "gap": 26, "away": 24, "outcomes": ["missing", "correct"]}]
    index = {"seed": 2, "scoring_version": E.SCORING_VERSION, "theme": "dark", "replays": [
        {"key": "memory", "title": "t", "object": "candle", "gif": "replay_memory_s2.gif",
         "stills": ["replay_memory_s2_clip500.png"], "rows": rows,
         "columns": [{"label": "Memory off", "note": "0% correct"}, {"label": "Memory on", "note": "77% correct"}]}]}
    (a / "replays_s2.json").write_text(json.dumps(index))
    for f in ("replay_memory_s2.gif", "replay_memory_s2_clip500.png"):
        (a / f).write_bytes(b"x")


def test_seed_status_comes_from_the_scoring_version(tmp_path):
    runs = _runs(tmp_path, seeds_current=[2], seeds_old=[0])
    info = site.collect(runs)
    assert {s: i["status"] for s, i in info.items()} == {0: "rescoring", 1: "pending", 2: "available"}
    assert set(info[2]["models"]) == set(site.STEMS) and info[0]["models"] == {}


def test_page_shows_the_numbers_links_only_to_real_files_and_no_local_paths(tmp_path):
    runs = _runs(tmp_path, [2], [0], correct={(2, "Data fix"): 0.772})
    _assets(tmp_path / "docs")
    page = site.build(runs, tmp_path / "docs").read_text()
    assert "77.2%" in page and "77%" in page                                # chart value and stat tile
    assert 'data-tip="Being rescored"' in page and 'data-tip="Pending"' in page and 'data-tip="Shown here"' in page
    assert (tmp_path / "docs" / ".nojekyll").exists()
    links = re.findall(r'(?:src|href)="(assets/[^"]+)"', page)
    assert links and all((tmp_path / "docs" / l).exists() for l in links)
    assert links == ["assets/replay_memory_s2.gif"]                         # the replay; the stills are not on the page
    for local in ("file://", "/Users/", "/private/", "/content/"):
        assert local not in page
    assert "Only the model with memory on draws anything when the candle comes back" in page


def test_two_available_seeds_open_on_their_mean(tmp_path):
    runs = _runs(tmp_path, [0, 2], correct={(0, "Data fix"): 0.5, (2, "Data fix"): 0.772})
    _assets(tmp_path / "docs")
    page = site.build(runs, tmp_path / "docs").read_text()
    assert 'data-view="all"' in page and "63.6%" in page                  # (50% + 77.2%) / 2
    shown = re.findall(r'<div class="view" data-view="(\w+)" (hidden)?>', page)
    assert [v for v, h in shown if not h] == ["all"]                       # only the mean is visible at first


def test_build_refuses_without_any_current_runs_or_replays(tmp_path):
    with pytest.raises(SystemExit):
        site.build(_runs(tmp_path, [], [0]), tmp_path / "docs")
    with pytest.raises(SystemExit):
        site.build(_runs(tmp_path / "b", [2]), tmp_path / "docs2")         # no replays_s*.json yet
