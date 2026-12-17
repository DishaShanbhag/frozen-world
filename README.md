# Frozen World

**Why does a neural world model freeze what it cannot see?**

Deep Learning, Fall 2026, NYU Tandon. Project 3.

> Status: in progress. No results yet.

## Question

Neural networks can now act as game engines. They take the recent frames and a player action, then draw the next frame. When the camera turns away from a moving object and comes back, these models often show the object where it was left, as if time stopped.

Recent benchmarks document this failure in large video models and suggest possible causes, but we want to test the causes directly by training models. We build a small 2D game where the true state is always known, train a network to imitate it, and ask which of three things is responsible.

| Suspect | Off (baseline) | On (fix) |
|---|---|---|
| Data | Camera leaves and never returns | Camera leaves and returns |
| Loss | Visible pixels only | Visible pixels plus the hidden object state |
| Memory | Last 4 frames | Recurrent state |

The amount of camera movement is the same in both data settings, and the two networks are kept at about the same size.

## Experiments

1. **Main grid.** All 2 x 2 x 2 = 8 combinations, 3 seeds each.
2. **Data sweep.** Share of look-away-and-return clips: 0%, 5%, 25%, 50%.
3. **Loss sweep.** Weight of the hidden-state penalty.
4. **Memory test.** Error as the time spent looking away increases.

Each return is scored as **correct**, **frozen** (object is where it was left) or **missing** (object is gone). We also report the distance between the predicted and true position.

## Team

| Name | Area | Builds |
|---|---|---|
| TBD | Data | Game and clip generator |
| TBD | Loss | Training loop, scoring, plots |
| TBD | Memory | Networks and playable demo |

Every member trains the full grid with one seed.

## Repository layout

```
frozen_world/        game simulator, renderer, dataset builder (Python package)
  config.py          all game settings
  game.py            physics, camera policies, visibility and reappearance labels
  render.py          states -> RGB frames (torch, runs on GPU), frames -> states
  dataset.py         matched training sets, splits, save/load, torch Dataset
scripts/
  make_data.py       builds every dataset
  preview.py         GIF of clips with the full world shown above the camera view
notebooks/
  01_data.ipynb      Colab: tests, data generation, checks, preview
tests/               pytest checks for physics, labels, matching and rendering
results/figures/     saved figures
```

## Setup

**Colab.** Open `notebooks/01_data.ipynb` in Colab and run all cells. It clones this repo, mounts Google Drive and writes the datasets to `MyDrive/frozen-world/data`.

**Local or NYU HPC.**

```bash
git clone https://github.com/DishaShanbhag/frozen-world
cd frozen-world
pip install -r requirements.txt
python -m pytest tests                        # about 15 s
python scripts/make_data.py --out data        # about 75 s on one CPU core, 55 MB
```

## Data

### The game

| | |
|---|---|
| World | 96 x 32 px, edges are walls |
| Camera | 32 x 32 px window, moves only left or right, 4 px per action, 17 positions |
| Actions | left, stay, right. `action[t]` moves the camera between frame t and t+1 |
| Ball (red) | radius 2, constant speed 0.5 to 1.5 px/frame, bounces off the walls |
| Candle (green) | 3 px wide, starts 12 to 24 px tall, burns at 0.25 or 0.5 px/frame, stays at 0 once out |
| Scenery (blue) | fixed bars; every camera position sees a different slice |
| Clip | 64 frames |

Clips are stored as states (positions, heights, camera), not pixels. `frozen_world.render.render` turns a batch into frames of shape `(B, 64, 3, 32, 32)` on the GPU inside the training loop.

### Labels for scoring

`frozen_world.game.annotate` marks every frame where the ball or candle comes back into full view after being fully hidden for at least 3 frames. For each such frame it gives the number of frames since the object was last seen and its state at that moment, which is what a model that freezes the world would draw. `frozen_world.render.readout` reads ball position and candle height back out of any frame, real or predicted.

### Datasets

| File | Clips | Return share | Use |
|---|---|---|---|
| `train_ret00.npz` | 20,000 | 0% | training, data experiment |
| `train_ret05.npz` | 20,000 | 5% | training, data experiment |
| `train_ret25.npz` | 20,000 | 25% | training, data experiment |
| `train_ret50.npz` | 20,000 | 50% | training (default) and data experiment |
| `val.npz` | 2,000 | 49% | model selection |
| `test.npz` | 2,000 | 49% | final numbers |
| `lookaway.npz` | 1,800 | 100% | memory test: watch the candle, look away for 4 to 24 frames, look back |

A *return* clip is one where the ball or the candle reappears after being hidden.

### Matching

In unmatched random clips, return clips had more camera movement (32.9 vs 22.0 moves per clip, 50,000 clips) and showed objects on screen more often. Either difference could explain a result on its own. The builder therefore picks clips so that every training set has the same joint histogram of camera moves and visible object-frames. Measured on the generated training sets:

| File | Moves, return clips | Moves, no-return clips | Ball + candle visible, return | Ball + candle visible, no-return |
|---|---|---|---|---|
| `train_ret05` | 25.7 | 25.6 | 0.592 | 0.594 |
| `train_ret25` | 25.7 | 25.6 | 0.596 | 0.593 |
| `train_ret50` | 25.7 | 25.6 | 0.597 | 0.594 |

All splits use fixed seeds, listed in `frozen_world/dataset.py`. `data/summary.json` holds these checks for every file.

![preview](results/figures/lookaway_preview.gif)

## References

- Ma et al. *Out of Sight, Out of Mind? Evaluating State Evolution in Video World Models.* [arXiv:2603.13215](https://arxiv.org/abs/2603.13215)
- Lu et al. *Current World Models Lack a Persistent State Core.* [arXiv:2606.20545](https://arxiv.org/abs/2606.20545)
- *Flow Equivariant World Models: Memory for Partially Observed Dynamic Environments.* [arXiv:2601.01075](https://arxiv.org/abs/2601.01075)
