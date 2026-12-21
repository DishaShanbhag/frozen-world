import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("loss_figures", Path(__file__).parents[1] / "scripts" / "loss_figures.py")
LF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(LF)


def test_merge_knowledge_never_overwrites(tmp_path):
    a, b, dest = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "k.json"
    a.write_text(json.dumps({"x_s0": 1, "shared": 1}))
    b.write_text(json.dumps({"x_s1": 2, "shared": 99}))
    merged, clashes = LF.merge_knowledge([a, b], dest)
    assert merged == {"x_s0": 1, "x_s1": 2, "shared": 1}
    assert [k for k, _ in clashes] == ["shared"]
    assert json.loads(dest.read_text()) == merged


def test_setting_and_seed_names():
    assert LF._setting("mem1_aux1_train_ret50_s2_reach_redraw") == "mem1_aux1_train_ret50_s*_reach_redraw"
    assert LF._seed("runs_reach/mem1_aux1_train_ret50_reach_s0") == 0
