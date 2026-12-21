"""Frozen World: notebook 05 (steps 2 to 4) for seed 1 on Kaggle, GPU T4 x2.

Clones the team repo at feat/map-memory, builds the data, takes the 4 saved seed-1 models from the
output of kernel krishjani/fw-seed1-grid, trains the still and reach runs, redraws decoders, probes,
scores freezing, rescores and packs frozen_world_results_s1.zip the way notebook 05 does.
Only launches the repo's own code; the one patch (fp32 instead of emulated bf16) is listed in RUN_NOTES.md.
"""
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

# ---- CONFIG ----
MODE = 'full'
STEPS = 6000
REDRAW_STEPS = 1500
REDRAW_SPLIT = [['mem1_aux1_train_ret50_s1', 'mem1_aux0_train_ret00_s1'], ['mem1_aux0_train_ret50_s1', 'mem0_aux0_train_ret50_s1']]
# ---- END CONFIG ----

BRANCH = "feat/map-memory"
COMMIT = "a1a5ee9b2a8f8a89b07c746dc37cbfd7d0a05359"   # pinned: the head tested locally
REPO_URL = "https://github.com/DishaShanbhag/frozen-world"
SEED = 1
NAMES = ["mem1_aux1_train_ret50_s1", "mem1_aux0_train_ret50_s1", "mem1_aux0_train_ret00_s1", "mem0_aux0_train_ret50_s1"]
# (output folder, RunConfig kwargs); GPU 0: still + one reach, GPU 1: the other two reach runs
TRAIN = [
    [("runs_still", dict(train_file="train_still50")),
     ("runs_reach", dict(memory=True, aux=1.0, reach=True))],
    [("runs_reach", dict(memory=True, aux=0.0, reach=True)),
     ("runs_reach", dict(memory=False, aux=1.0, reach=True))],
]
ROOT = Path("/kaggle/working")               # the "frozen-world" root: runs/, runs_still/, ... results/
TMP = Path("/tmp/fw")
REPO, DATA = TMP / "frozen-world", TMP / "data"
LOGS = ROOT / "logs"
NOTES, T0 = [], time.time()
PY = sys.executable


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:5.1f}m]", *a, flush=True)


def sh(cmd, **kw):
    log("$", " ".join(map(str, cmd)))
    return subprocess.run(cmd, check=True, **kw)


# Run a repo script (or code) with the fp32 patch applied first. lookaway.py imports _amp_dtype by name,
# so it is patched there too; any module importing it later gets the patched one from train.
WRAP = r'''
import runpy, sys
sys.path.insert(0, {repo!r})
import frozen_world.train as T, frozen_world.lookaway as L
fp32 = lambda device: None          # Kaggle-only patch: T4 has no native bf16, emulated bf16 is ~4.5x slower
T._amp_dtype = fp32
L._amp_dtype = fp32
for m in list(sys.modules.values()):
    if getattr(m, "__name__", "").startswith("frozen_world") and hasattr(m, "_amp_dtype"):
        m._amp_dtype = fp32
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
'''

WORKER = r'''
import sys, time
sys.path.insert(0, {repo!r})
import frozen_world.train as T, frozen_world.lookaway as L
T._amp_dtype = lambda device: None   # Kaggle-only patch: fp32 on T4
L._amp_dtype = T._amp_dtype
import torch
print("worker GPU", torch.cuda.get_device_name(0), "| autocast dtype:", T._amp_dtype(torch.device("cuda")), flush=True)
for out, kw in {jobs!r}:
    rc = T.RunConfig(seed={seed}, steps={steps}, **kw)
    t0 = time.time()
    print("=== start", out, rc.name, time.strftime("%H:%M:%S"), flush=True)
    try:
        res = T.run(rc, {data!r}, {root!r} + "/" + out, log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True))
        print("=== done", out, rc.name, f"{{(time.time() - t0) / 60:.1f}} min steps/s",
              res["history"][-1].get("steps_per_s"), flush=True)
    except Exception as e:
        import traceback; traceback.print_exc()
        print("=== FAILED", rc.name, repr(e), flush=True)
'''


def parallel(jobs, tag):
    """jobs: one argv list per GPU (or None). Each runs as its own process with CUDA_VISIBLE_DEVICES set."""
    procs = []
    for gpu, cmd in enumerate(jobs):
        if not cmd:
            continue
        lf = LOGS / f"{tag}_gpu{gpu}.log"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
        f = open(lf, "w")
        p = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT)
        log(f"{tag}: GPU {gpu} pid {p.pid} -> {lf.name}")
        procs.append((gpu, p, f, lf))
    last = time.time()
    while any(p.poll() is None for _, p, _, _ in procs):
        time.sleep(30)
        if time.time() - last > 900:
            last = time.time()
            for gpu, _, _, lf in procs:
                lines = lf.read_text().strip().splitlines()
                log(f"{tag} GPU {gpu}:", lines[-1][:200] if lines else "(no output yet)")
    codes = []
    for gpu, p, f, lf in procs:
        f.close()
        log(f"{tag}: GPU {gpu} exited {p.returncode}")
        codes.append(p.returncode)
        print("\n".join(lf.read_text().splitlines()[-15:]), flush=True)
    return codes


def wrapped(script, *args):
    return [PY, str(TMP / "fp32_wrap.py"), script, *map(str, args)]


def setup():
    TMP.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    sh(["git", "clone", "-q", REPO_URL, str(REPO)])
    sh(["git", "-C", str(REPO), "fetch", "-q", "origin", BRANCH])
    sh(["git", "-C", str(REPO), "checkout", "-q", COMMIT])
    commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    tip = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "FETCH_HEAD"], text=True).strip()
    assert commit == COMMIT, (commit, COMMIT)
    log("branch", BRANCH, "pinned commit", commit, "| branch tip now", tip)
    NOTES.append(f"- Branch `{BRANCH}`, pinned commit `{commit}` (branch tip at clone time: `{tip}`"
                 f"{'' if tip == commit else ', NEWER than the pinned commit'})")
    reqs = [l.strip() for l in (REPO / "requirements.txt").read_text().splitlines()
            if l.strip() and not l.strip().startswith(("torch", "#"))]
    sh([PY, "-m", "pip", "install", "-q", *reqs])
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    import torch
    from frozen_world import evaluate as E
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    log("torch", torch.__version__, "GPUs", gpus, "bf16 supported:", torch.cuda.is_bf16_supported(),
        "SCORING_VERSION", E.SCORING_VERSION)
    assert E.SCORING_VERSION == 3, f"SCORING_VERSION is {E.SCORING_VERSION}, expected 3: stopping"
    assert len(gpus) >= 2, "expected GPU T4 x2"
    NOTES.append(f"- torch {torch.__version__}, GPUs {gpus}, SCORING_VERSION {E.SCORING_VERSION}")
    (TMP / "fp32_wrap.py").write_text(WRAP.format(repo=str(REPO)))
    r = subprocess.run([PY, "-m", "pytest", "tests", "-q", "-p", "no:warnings"], capture_output=True, text=True)
    last = (r.stdout.strip().splitlines() or ["?"])[-1]
    log("pytest:", last)
    NOTES.append(f"- pytest on Kaggle: {last}")


def build_data():
    sh([PY, "scripts/make_data.py", "--out", str(DATA)])
    sh([PY, "scripts/make_data.py", "--out", str(DATA), "--still"])
    print(json.dumps(json.loads((DATA / "summary.json").read_text()), indent=1), flush=True)


def get_models():
    """The 4 seed-1 models from the attached output of krishjani/fw-seed1-grid."""
    (ROOT / "runs").mkdir(exist_ok=True)
    for n in NAMES:
        found = sorted(Path("/kaggle/input").glob(f"**/{n}/model.pt"))
        assert found, f"{n} not found under /kaggle/input (is krishjani/fw-seed1-grid attached?)"
        src = found[0].parent
        dst = ROOT / "runs" / n
        dst.mkdir(exist_ok=True)
        for f in ("config.json", "results.json", "model.pt"):
            shutil.copy2(src / f, dst / f)
        log("model", n, "from", src)
    NOTES.append("- The 4 seed-1 models in runs/ come from the output of kernel krishjani/fw-seed1-grid "
                 "(attached as a kernel source), copied unchanged")


def train():
    jobs = [[PY, "-c", WORKER.format(repo=str(REPO), jobs=gpu_jobs, seed=SEED, steps=STEPS, data=str(DATA),
                                      root=str(ROOT))] for gpu_jobs in TRAIN]
    parallel(jobs, "train")


def redraw():
    jobs = []
    for i, names in enumerate(REDRAW_SPLIT):
        root = TMP / f"runs_gpu{i}"
        root.mkdir(exist_ok=True)
        for n in names:
            shutil.copytree(ROOT / "runs" / n, root / n, dirs_exist_ok=True)
        jobs.append(wrapped("scripts/knowledge.py", "--runs", root, "--data", DATA, "--out", TMP / f"results_{'ab'[i]}",
                             "--steps", REDRAW_STEPS, "--redraw", *names))
    parallel(jobs, "redraw")
    (ROOT / "runs_redraw").mkdir(exist_ok=True)
    merged = {}
    for i in range(len(REDRAW_SPLIT)):
        for d in sorted((TMP / f"runs_gpu{i}_redraw").glob("*")):
            shutil.copytree(d, ROOT / "runs_redraw" / d.name, dirs_exist_ok=True)
        kf = TMP / f"results_{'ab'[i]}" / "knowledge.json"
        part = json.loads(kf.read_text()) if kf.exists() else {}
        for k, v in part.items():
            if k in merged and merged[k] != v:
                log("knowledge key in both halves, keeping the first:", k)
            merged.setdefault(k, v)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "knowledge.json").write_text(json.dumps(merged, indent=2))
    log("merged knowledge.json keys:", sorted(merged))
    NOTES.append("- Redraws: two knowledge.py processes, one per GPU, each with its own copy of its 2 runs "
                 "(/tmp/fw/runs_gpu{0,1}) so they never probe the same model or write the same folder; their "
                 "<root>_redraw folders were moved into runs_redraw/ and the two knowledge.json files merged by key. "
                 "Folder names and keys are the same as with --runs runs.")


def probe_and_freeze():
    roots = [ROOT / "runs", ROOT / "runs_still", ROOT / "runs_reach"]
    parallel([wrapped("scripts/knowledge.py", "--runs", *roots, "--data", DATA, "--out", ROOT / "results"),
              wrapped("scripts/freeze_scores.py", "--runs", *roots, "--data", DATA, "--out", ROOT / "results" / "freeze")],
             "probe")


def rescore():
    code = ("import frozen_world.train as T\n"
            f"for r in {[str(ROOT / d) for d in ('runs', 'runs_still', 'runs_reach', 'runs_redraw')]!r}:\n"
            f"    T.rescore_all(r, {str(DATA)!r}); print('rescored (no-op if already v3):', r, flush=True)\n")
    (TMP / "rescore.py").write_text(code)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    sh(wrapped(str(TMP / "rescore.py")), cwd=REPO, env=env)


def check_and_pack():
    from collections import Counter
    rows = []
    for root in ("runs", "runs_still", "runs_reach", "runs_redraw"):
        for f in sorted((ROOT / root).glob("*/results.json")):
            r = json.loads(f.read_text())
            s = r["scores"]["test/teacher_forced"]
            rows.append(f"| {root}/{f.parent.name} | {r.get('scoring_version')} | "
                        f"{100 * s['candle']['correct']:.1f} | {100 * s['candle']['missing']:.1f} | "
                        f"{100 * s['candle']['false_alarm']:.2f} | {100 * s['ball']['correct']:.1f} | "
                        f"{100 * s['ball']['missing']:.1f} | {100 * s['ball']['false_alarm']:.2f} |")
    kj = json.loads((ROOT / "results" / "knowledge.json").read_text())
    nfz = len(list((ROOT / "results" / "freeze").glob("*.npz")))
    counts = Counter(r.split("/")[0].strip("| ") for r in rows)
    log("results.json per folder:", dict(counts), "| knowledge keys:", len(kj), "| freeze npz:", nfz)
    NOTES.append(f"\n## Outputs\n\nresults.json per folder: {dict(counts)}; knowledge.json keys: {len(kj)}; "
                 f"freeze .npz files: {nfz}\n\nknowledge.json keys: {sorted(kj)}\n\n"
                 "| run | scoring v | candle correct % | candle missing % | candle FA % | ball correct % | "
                 "ball missing % | ball FA % |\n|---|---|---|---|---|---|---|---|\n" + "\n".join(rows))
    for lf in sorted(LOGS.glob("train_gpu*.log")):
        NOTES.append(f"\n### {lf.name} (start/done lines)\n```\n" + "\n".join(
            l for l in lf.read_text().splitlines() if l.startswith(("===", "worker"))) + "\n```")
    zp = ROOT / "frozen_world_results_s1.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:          # same layout as notebook 05's last cells
        z.write(ROOT / "results" / "knowledge.json", "knowledge.json")
        for f in sorted((ROOT / "results" / "freeze").glob("*.npz")):
            z.write(f, f"freeze/{f.name}")
        for root in ("runs", "runs_still", "runs_reach", "runs_redraw"):
            for f in sorted((ROOT / root).glob("*/results.json")):
                z.write(f, f.relative_to(ROOT))
    with zipfile.ZipFile(zp) as z:
        assert z.testzip() is None
        log("zip:", zp.name, f"{zp.stat().st_size / 1e6:.1f} MB,", len(z.namelist()), "files")


def main():
    NOTES.append(f"# Seed 1, notebook 05 steps 2 to 4, on Kaggle ({MODE})\n")
    NOTES.append(f"- Training steps {STEPS}, redraw steps {REDRAW_STEPS}, redraw split per GPU {REDRAW_SPLIT}")
    NOTES.append("- **Patch:** `_amp_dtype` returns None (fp32) in `frozen_world.train` and `frozen_world.lookaway` "
                 "(which imports it by name), set INSIDE THE KAGGLE PROCESSES ONLY, before any repo code runs. T4 has no "
                 "native bf16; emulated bf16 trained at 0.35 steps/s against 1.6 in fp32 (smoke test, 2026-12-19). "
                 "Redraw training and redraw scoring already run in fp32 in the repo. The repo is unchanged.")
    stages = [("setup", setup), ("data", build_data), ("models", get_models), ("train", train),
              ("redraw", redraw), ("probe+freeze", probe_and_freeze), ("rescore", rescore), ("pack", check_and_pack)]
    try:
        for name, fn in stages:
            t = time.time()
            log(f"##### stage {name}")
            fn()
            NOTES.append(f"- stage {name}: {(time.time() - t) / 60:.1f} min")
    finally:
        (ROOT / "RUN_NOTES.md").write_text("\n".join(NOTES) + "\n")
        log("wrote RUN_NOTES.md")


if __name__ == "__main__":
    main()
