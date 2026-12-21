# Kaggle kernels for seed 1

Seed 1 was trained and scored on Kaggle (GPU T4 x2) with these three script kernels, instead of Colab.
Each folder holds the exact script that ran (`run.py`) and its `kernel-metadata.json`. Every kernel clones
this repo, builds the data with `scripts/make_data.py` (fixed seeds, so it matches everyone's data), and
only calls the repo's own training and scoring code. Two worker processes, one per GPU
(`CUDA_VISIBLE_DEVICES=0` and `1`), each run their share of the runs in order.

| Kernel | Runs | Time on T4 x2 |
|---|---|---|
| `fw-seed1-grid` | main grid, seed 1: memory {on, off} x aux {0, 1} x {train_ret00, train_ret50}, 6000 steps, 4 runs per GPU | about 4.7 h |
| `fw-seed1-losssweep` | loss sweep, seed 1: memory on, train_ret50, aux 0.1 and 10, one run per GPU | about 1.2 h |
| `fw-seed1-knowledge` | notebook 05 steps 2 to 4 on branch `feat/map-memory`, pinned to commit `a1a5ee9`: the still50 run and 3 reach runs, decoder redraws of 4 saved models, probes (`scripts/knowledge.py`), freeze scores (`scripts/freeze_scores.py`), rescoring, and `frozen_world_results_s1.zip` laid out like the notebook's zip. Takes the 4 saved models from the output of `fw-seed1-grid`, attached as a kernel source | about 3.9 h |

Each output holds the run folders (`results.json`, `model.pt`, `config.json`), worker logs, and a `RUN_NOTES.md`
with the commit, the patch, timings and a results table.

## The fp32 patch

The T4 has no native bfloat16, but `torch.cuda.is_bf16_supported()` returns True (emulated), so
`train._amp_dtype` picks bfloat16. On the T4 that trained at **0.35 steps/s, against 1.60 steps/s in fp32**
(measured in a 300-step smoke test). So each kernel sets `_amp_dtype` to return None (full fp32) inside its own
Python processes, before any training or scoring runs. The knowledge kernel also sets it in `frozen_world.lookaway`,
which imports it by name. The repo is unchanged. Seeds 0 and 2 trained in bf16 on Colab (L4, A100), so seed 1
differs from them in precision only.

## Push and download

```bash
kaggle kernels push -p scripts/kaggle/fw-seed1-grid --accelerator NvidiaTeslaT4      # GPU T4 x2
kaggle kernels status <owner>/fw-seed1-grid
kaggle kernels output <owner>/fw-seed1-grid -p ./seed1_out --page-size 200
```

Change `id` in `kernel-metadata.json` to your own `<owner>/<slug>` first (and `kernel_sources` for the knowledge
kernel). Use `--page-size 200` when downloading: with the default 20-file pages, downloads of the larger outputs
stalled after the first page. A kernel stops at 12 hours, so keep each one under about 10.
