"""Frozen World, seed 1 on Kaggle (GPU T4 x2).

Clones the team repo, builds the data, runs the tests, then trains a list of runs
split over the two GPUs (one worker process per GPU). Training settings, model, data
and scoring are the repo's own: this script only launches `frozen_world.train`.

The values between the CONFIG markers are filled in per kernel by make_kernels.py.
"""
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

# ---- CONFIG ----
MODE = 'full'
STEPS = 6000
FORCE_FP32 = True
GPU_RUNS = [[(1, 0, 'train_ret00'), (1, 1, 'train_ret00'), (0, 0, 'train_ret00'), (0, 1, 'train_ret00')], [(1, 0, 'train_ret50'), (1, 1, 'train_ret50'), (0, 0, 'train_ret50'), (0, 1, 'train_ret50')]]
OUT_NAME = 'runs'
ZIP_NAME = 'seed1_runs.zip'
SEED = 1
# ---- END CONFIG ----

REPO_URL = "https://github.com/DishaShanbhag/frozen-world"
WORK = Path("/kaggle/working")
REPO = Path("/tmp/fw/frozen-world")     # outside /kaggle/working so the repo is not in the output
DATA = Path("/tmp/fw/data")             # rebuilt from fixed seeds, no need to keep it
RUNS = WORK / OUT_NAME
LOGS = WORK / "logs"
NOTES = []
T_START = time.time()


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - T_START) / 60:5.1f}m]", *a, flush=True)


def sh(cmd, **kw):
    log("$", cmd if isinstance(cmd, str) else " ".join(map(str, cmd)))
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=True, **kw)


def setup():
    REPO.parent.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    if not REPO.exists():
        sh(["git", "clone", "-q", REPO_URL, str(REPO)])
    commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    log("repo commit:", commit)
    NOTES.append(f"- Repo commit: `{commit}`")
    reqs = [l.strip() for l in (REPO / "requirements.txt").read_text().splitlines()
            if l.strip() and not l.strip().startswith("torch")]
    sh([sys.executable, "-m", "pip", "install", "-q", *reqs])
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    import torch
    log("torch", torch.__version__, "cuda", torch.version.cuda, "gpus", torch.cuda.device_count(),
        [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    NOTES.append(f"- torch {torch.__version__}, CUDA {torch.version.cuda}, GPUs: "
                 f"{[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}")
    assert torch.cuda.device_count() >= 2, "expected GPU T4 x2"
    from frozen_world import evaluate as E
    log("SCORING_VERSION", E.SCORING_VERSION)
    assert E.SCORING_VERSION >= 3, E.SCORING_VERSION
    NOTES.append(f"- SCORING_VERSION {E.SCORING_VERSION}")
    return commit


def build_data():
    sh([sys.executable, "scripts/make_data.py", "--out", str(DATA)])
    summ = json.loads((DATA / "summary.json").read_text())
    print(json.dumps(summ, indent=1)[:6000], flush=True)
    log("matched-dataset check (README: moves 25.7 vs 25.6 return / no-return):")
    for name, s in summ["files"].items():
        log(f"  {name}: " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                      for k, v in s.items() if not isinstance(v, (dict, list))))


def run_tests():
    r = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "-x", "-p", "no:warnings"],
                       capture_output=True, text=True)
    print(r.stdout[-4000:], r.stderr[-2000:], flush=True)
    if r.returncode != 0:
        raise SystemExit("pytest failed: stopping before training")
    NOTES.append("- pytest: " + r.stdout.strip().splitlines()[-1])


def bench(steps=40):
    """Training steps/s on GPU 0 with the dtype train._amp_dtype picks, and with fp32."""
    import torch
    from frozen_world import train as T, dataset as D
    from frozen_world.models import WorldModel
    dev = torch.device("cuda:0")
    picked = T._amp_dtype(dev)
    log("torch.cuda.is_bf16_supported():", torch.cuda.is_bf16_supported(),
        "| train._amp_dtype picked:", picked)
    states, cfg, _ = D.load(DATA / "train_ret50.npz")
    tr = {k: torch.as_tensor(v[:2048]).to(dev) for k, v in states.items()}
    rc = T.RunConfig()
    rates = {}
    for name, amp in (("picked", picked), ("fp32", None)):
        torch.manual_seed(0)
        model = WorldModel(memory=True, k=rc.k, ch=rc.ch, height=cfg.height, width=cfg.view_w).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=rc.lr)
        for i in range(steps + 5):
            if i == 5:
                torch.cuda.synchronize(); t0 = time.time()
            idx = torch.randint(len(tr["cam_x"]), (rc.batch,), device=dev)
            sb = {k: v[idx] for k, v in tr.items()}
            with torch.autocast("cuda", dtype=amp or torch.float32, enabled=amp is not None):
                pix, hid = T.losses(model, sb, cfg, rc)
            loss = pix + hid
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        torch.cuda.synchronize()
        rates[name] = steps / (time.time() - t0)
        log(f"bench {name} ({amp}): {rates[name]:.2f} steps/s")
        del model, opt
        torch.cuda.empty_cache()
    return picked, rates


WORKER = r'''
import sys, time, json
sys.path.insert(0, {repo!r})
import frozen_world.train as T
if {fp32!r}:
    T._amp_dtype = lambda device: None      # Kaggle-only patch: T4 has no native bf16
import torch
dev = torch.device("cuda")
print("worker GPU", torch.cuda.get_device_name(0), "| autocast dtype:", T._amp_dtype(dev), flush=True)
for memory, aux, train_file in {runs!r}:
    rc = T.RunConfig(memory=bool(memory), aux=float(aux), train_file=train_file, seed={seed}, steps={steps})
    t0 = time.time()
    print("=== start", rc.name, time.strftime("%H:%M:%S"), flush=True)
    try:
        res = T.run(rc, {data!r}, {out!r}, log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True))
        h = res["history"][-1] if res.get("history") else {{}}
        print("=== done", rc.name, f"{{(time.time() - t0) / 60:.1f}} min",
              "steps/s", h.get("steps_per_s"), flush=True)
    except Exception as e:
        import traceback; traceback.print_exc()
        print("=== FAILED", rc.name, repr(e), flush=True)
'''


def launch(fp32_per_gpu):
    procs = []
    for gpu, runs in enumerate(GPU_RUNS):
        if not runs:
            continue
        out = RUNS / f"gpu{gpu}_{'fp32' if fp32_per_gpu[gpu] else 'default'}" if MODE == "smoke" else RUNS
        code = WORKER.format(repo=str(REPO), fp32=fp32_per_gpu[gpu], runs=runs, seed=SEED, steps=STEPS,
                             data=str(DATA), out=str(out))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
        f = open(LOGS / f"gpu{gpu}.log", "w")
        p = subprocess.Popen([sys.executable, "-c", code], cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT)
        log(f"GPU {gpu}: pid {p.pid}, runs {runs}")
        procs.append((gpu, p, f))
    last = 0
    while any(p.poll() is None for _, p, _ in procs):
        time.sleep(30)
        if time.time() - last > 600:          # progress every 10 min in the kernel log
            last = time.time()
            for gpu, _, _ in procs:
                lines = (LOGS / f"gpu{gpu}.log").read_text().strip().splitlines()
                log(f"GPU {gpu}:", lines[-1] if lines else "(no output yet)")
    for gpu, p, f in procs:
        f.close()
        log(f"GPU {gpu} worker exited with {p.returncode}")


def summarize():
    rows = []
    for f in sorted(RUNS.glob("**/results.json")):
        r = json.loads(f.read_text())
        s = r["scores"]["test/teacher_forced"]
        rows.append(f"| {f.parent.relative_to(RUNS)} | {r['history'][-1]['steps_per_s']:.2f} | "
                    f"{100 * s['candle']['correct']:.1f} | {100 * s['ball']['correct']:.1f} | "
                    f"{100 * s['candle']['false_alarm']:.2f} | {r['scoring_version']} |")
    expected = sum(len(r) for r in GPU_RUNS)
    log(f"{len(rows)}/{expected} runs finished")
    for line in rows:
        print(line, flush=True)
    NOTES.append(f"\n## Runs finished: {len(rows)}/{expected}\n\n"
                 "| run | steps/s | candle correct % (test, TF) | ball correct % | candle false alarm % | scoring v |\n"
                 "|---|---|---|---|---|---|\n" + "\n".join(rows))
    for gpu in range(2):
        lf = LOGS / f"gpu{gpu}.log"
        if lf.exists():
            NOTES.append(f"\n### GPU {gpu} log (start/done lines)\n```\n" + "\n".join(
                l for l in lf.read_text().splitlines() if l.startswith(("===", "worker"))) + "\n```")


def main():
    setup()
    build_data()
    run_tests()
    if FORCE_FP32 is None:
        picked, rates = bench()
    else:                                   # decided from the smoke test: skip the slow bf16 benchmark
        import torch
        from frozen_world import train as T
        picked = T._amp_dtype(torch.device("cuda:0"))
        log("torch.cuda.is_bf16_supported():", torch.cuda.is_bf16_supported(), "| train._amp_dtype picked:", picked)
        rates = {"picked": float("nan"), "fp32": float("nan")}
    if FORCE_FP32 is None:
        fp32 = picked is not None and rates["fp32"] > 1.1 * rates["picked"]
    else:
        fp32 = FORCE_FP32
    import torch
    NOTES.append(f"- torch.cuda.is_bf16_supported() = {torch.cuda.is_bf16_supported()}; train._amp_dtype picked `{picked}`")
    if FORCE_FP32 is None:
        NOTES.append(f"- Benchmark (GPU 0, 40 steps, memory on): picked dtype {rates['picked']:.2f} steps/s, "
                     f"fp32 {rates['fp32']:.2f} steps/s")
    else:
        NOTES.append("- Smoke test (krishjani/fw-seed1-smoke) on T4: emulated bf16 0.35 steps/s, fp32 1.60 steps/s")
    if fp32 and picked is not None:
        NOTES.append("- **dtype patch:** `train._amp_dtype` was monkeypatched INSIDE THIS KAGGLE SCRIPT ONLY to "
                     "return None (full fp32), because T4 has no native bf16 and emulated bf16 was slower. "
                     "The repo is unchanged. Seed 0 (Colab L4) trained in bf16, so seed 1 differs in precision only.")
    if MODE == "smoke":
        per_gpu = [False, True]      # GPU 0: repo default dtype, GPU 1: fp32 patch, same run: compare speed
        NOTES.append("- Smoke test: GPU 0 trained with the repo's dtype, GPU 1 with the fp32 patch")
    else:
        per_gpu = [fp32, fp32]
        log("training dtype:", "fp32 (patched)" if fp32 and picked is not None else picked)
    launch(per_gpu)
    summarize()
    (RUNS / "RUN_NOTES.md").write_text(f"# Seed {SEED} on Kaggle ({MODE})\n\n" + "\n".join(NOTES) + "\n")
    (WORK / "RUN_NOTES.md").write_text((RUNS / "RUN_NOTES.md").read_text())
    with zipfile.ZipFile(WORK / ZIP_NAME, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(RUNS.rglob("*")):
            if p.is_file() and p.name != "checkpoint.pt":
                z.write(p, p.relative_to(WORK))
        for p in sorted(LOGS.glob("*")):
            z.write(p, p.relative_to(WORK))
    log("wrote", WORK / ZIP_NAME, f"{(WORK / ZIP_NAME).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
