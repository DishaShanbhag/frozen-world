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
    runs = _runs(tmp_path, [2], [0], correct={(2, "Return data"): 0.772})
    _assets(tmp_path / "docs")
    page = site.build(runs, tmp_path / "docs").read_text()
    assert "77.2%" in page and "77%" in page                                # chart value and stat tile
    assert f'<a class="gh" href="{site.REPO_URL}" target="_blank" rel="noopener"' in page   # header: the repo, in a new tab
    assert "Seed 2." in page and "The return-data model draws 77% of candle returns correctly." in page
    assert (tmp_path / "docs" / ".nojekyll").exists()
    links = re.findall(r'(?:src|href)="(assets/[^"]+)"', page)
    assert links and all((tmp_path / "docs" / l).exists() for l in links)
    assert links == ["assets/replay_memory_s2.gif"]                         # the replay; the stills are not on the page
    for local in ("file://", "/Users/", "/private/", "/content/"):
        assert local not in page
    assert "Only the model with memory on draws anything when the candle comes back" in page


def test_two_available_seeds_show_their_mean(tmp_path):
    runs = _runs(tmp_path, [0, 2], correct={(0, "Return data"): 0.5, (2, "Return data"): 0.772})
    _assets(tmp_path / "docs")
    page = site.build(runs, tmp_path / "docs").read_text()
    assert "Mean of seeds 0 and 2." in page and "63.6%" in page  # (50% + 77.2%) / 2
    assert "50.0%" not in page and "77.2%" not in page                     # no per-seed numbers


def test_build_refuses_without_any_current_runs_or_replays(tmp_path):
    with pytest.raises(SystemExit):
        site.build(_runs(tmp_path, [], [0]), tmp_path / "docs")
    with pytest.raises(SystemExit):
        site.build(_runs(tmp_path / "b", [2]), tmp_path / "docs2")         # no replays_s*.json yet


def test_play_section_appears_only_when_the_demo_is_exported(tmp_path):
    runs = _runs(tmp_path, [2])
    _assets(tmp_path / "docs")
    page = site.build(runs, tmp_path / "docs").read_text()
    assert 'id="play"' not in page and "play/play.js" not in page
    assert "<canvas" not in page and 'class="scene"' in page                # the opening is text only without the game's files
    play = tmp_path / "docs" / "play"
    (play / "models").mkdir(parents=True)
    spec = {"seed": 2, "scoring": {"version": E.SCORING_VERSION - 1}, "models": [{"file": "models/a.onnx"}]}
    (play / "world.json").write_text(json.dumps(spec))
    with pytest.raises(SystemExit, match="scoring version"):               # exported under an older scoring
        site.build(runs, tmp_path / "docs")
    spec["scoring"]["version"] = E.SCORING_VERSION
    (play / "world.json").write_text(json.dumps(spec))
    with pytest.raises(SystemExit):                                       # a file the page needs is missing
        site.build(runs, tmp_path / "docs")
    for f in (*site.PLAY_FILES, "models/a.onnx"):
        (play / f).write_text("x")
    page = site.build(runs, tmp_path / "docs").read_text()
    assert 'id="play" class="pl" data-world="play/world.json"' in page
    v = site.play_version(tmp_path / "docs")                              # a cached script is never mixed with new files
    assert f'<script type="module" src="play/play.js?v={v}"></script>' in page and f'href="play/play.css?v={v}"' in page
    order = [page.index(f'id="{i}"') for i in ("answers", "play-it", "results", "ball", "replays")]
    assert order == sorted(order)                                         # the game comes before the results
    assert all(f'href="#{i}"' in page for i in ("play-it", "results", "replays"))
    assert 'class="scene live"' in page and page.count("data-case=") == 4
    links = re.findall(r'(?:src|href|data-world)="(play/[^"?]+)', page)
    assert len(links) == 4 and all((tmp_path / "docs" / l).exists() for l in links)
    (play / "play.js").write_text("y")                                    # the game changes: so does its link
    assert f"play/play.js?v={v}" not in site.build(runs, tmp_path / "docs").read_text()


def test_the_answer_follows_the_numbers(tmp_path):
    _assets(tmp_path / "docs")
    clear = {(2, label): 0.05 for label in site.STEMS} | {(2, "Return data"): 0.7}
    page = site.build(_runs(tmp_path / "a", [2], correct=clear), tmp_path / "docs").read_text()
    assert "Which model remembers the candle?" in page and "The return-data model draws 70% of candle returns correctly." in page
    assert "It needs its memory" in page
    close = {(2, label): 0.6 for label in site.STEMS} | {(2, "Baseline"): 0.7}
    page = site.build(_runs(tmp_path / "b", [2], correct=close), tmp_path / "docs").read_text()
    assert "The baseline draws 70% of candle returns correctly." in page and "Memory makes little difference" in page


def test_a_tiny_share_is_not_shown_as_zero():
    assert (site.pct(0), site.pct(0.0002), site.pct(0.0006)) == ("0%", "<0.1%", "0.1%")
    assert (site.big(0.0002), site.big(0.004), site.big(0.776)) == ("under 0.1%", "0.4%", "78%")


def test_fixes_section_reads_the_results_files_and_is_left_out_without_them(tmp_path):
    runs = _runs(tmp_path, [2])
    _assets(tmp_path / "docs")
    assert 'id="improvements"' not in site.build(runs, tmp_path / "docs", results=tmp_path / "none").read_text()
    share = lambda c: {"events": 1045, "correct": c, "frozen": 0.0, "missing": 1 - c, "wrong": 0.0, "false_alarm": 0.0}
    rows = {f"{k}/s{s}": {"setting": k, "seed": s, "scores": {"test/rollout/candle": share(c + s / 100), "test/teacher_forced/ball": share(b)}}
            for k, c, b in (("original", 0.3, 0.001), ("weighted", 0.6, 0.002), ("map", 0.7, 0.07), ("map weighted", 0.78, 0.29), ("longer", 0.5, 0.33),
                             ("map longer", 0.99, 0.65))
            for s in ((2,) if "longer" in k else (0, 1, 2))}
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "weighted_loss.json").write_text(json.dumps({"runs": rows}))
    page = site.build(runs, tmp_path / "docs", results=tmp_path / "results").read_text()
    part = page[page.index('id="improvements"'):page.index('id="replays"')]
    assert "Two improvements help it remember." in part and "79.0%" in part and "31.0%" in part      # means over the three seeds
    assert "99" not in part and "With map + weighted loss it is 29%." in part                    # the longer runs are not in the chart
    assert "Without it, three times the training gets the model to 52%." in part and "The longer runs are seed 2 only." in part
    assert "the return-data model gets 33% and map memory gets 65%." in part and 'href="#longer"' in page and 'id="longer"' in part
    assert page.index('id="ball"') < page.index('id="improvements"') and 'href="#improvements"' in page
    assert "compared further down" in page[page.index('id="results"'):page.index('id="ball"')]
