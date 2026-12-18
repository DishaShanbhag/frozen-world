# Frozen World

**Why does a neural world model freeze what it cannot see?**

Deep Learning, Fall 2026, NYU Tandon. Project 3.

> Status: in progress. No results yet.

## Question

Neural networks can now act as game engines. They take the recent frames and a player action, then draw the next frame. When the camera turns away from a moving object and comes back, these models often show the object where it was left, as if time stopped.

Recent benchmarks document this failure in large video models and suggest possible causes, but we want to test the causes directly by training models. We build a small 2D game where the true state is always known, train a network to imitate it, and ask which of three things is responsible.

| Suspect | Off (baseline) | On (fix) |
|---|---|---|
| Data | No training clip shows a hidden object coming back | 50% of training clips do |
| Loss | Next-frame pixels only | Pixels plus a loss on the true ball and candle state, visible or not |
| Memory | Sees only the last 4 frames | Carries a recurrent state through the whole clip |

Training sets are matched on camera movement and on how often objects are visible, and the two networks have the same parameter count, so each suspect is a single change. Every return of a hidden object is scored as **correct**, **frozen** (shown where it was last seen) or **missing** (not shown). Details are in [Scoring](#scoring) and [Experiments](#experiments).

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
  models.py          world model with memory on or off, hidden-state head
  evaluate.py        reappearance events, outcome scoring, reference predictors
  train.py           training loop with checkpoints and resume
  report.py          tables, figures and replay GIFs from finished runs
scripts/
  make_data.py       builds every dataset
  preview.py         GIF of clips with the full world shown above the camera view
notebooks/
  01_data.ipynb      Colab: tests, data generation, checks, preview
  02_train_data_loss.ipynb   Colab: pilot, main grid, data and loss sweeps, results
tests/               pytest checks for physics, labels, matching and rendering
results/figures/     saved figures
```

## Setup

**Colab.** Open `notebooks/02_train_data_loss.ipynb` in Colab with a GPU runtime and run all cells. It clones this repo, mounts Google Drive, builds the data if needed and writes everything to `MyDrive/frozen-world/`. If Colab disconnects, run all cells again: finished runs are skipped and unfinished runs resume from their last checkpoint. `notebooks/01_data.ipynb` only builds and inspects the data.

**Local or NYU HPC.**

```bash
git clone https://github.com/DishaShanbhag/frozen-world
cd frozen-world
pip install -r requirements.txt
python -m pytest tests                        # about 15 s
python scripts/make_data.py --out data        # about 2 min on one CPU core
python -m frozen_world.train --memory 1 --aux 1 --train-file train_ret50 --seed 0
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

## Model

One network, with memory switched on or off. Both versions have the same layers and 627,417 parameters.

| Part | Details |
|---|---|
| Input per step | last 4 frames and the camera action (one-hot, as image channels) |
| Encoder | convolutions down to an 8 x 8 grid with 64 channels |
| Core | ConvGRU. Memory on: its state is carried through the clip. Memory off: reset to zero every step |
| Decoder | upsampling with skip connections back to a 32 x 32 RGB frame |
| Hidden-state head | predicts the true ball position and velocity, candle height and candle position for the next frame |

Loss: binary cross-entropy on the next frame's pixels, plus `aux` x mean squared error of the hidden-state head. With `aux = 0` the head is untrained, so every run has the same parameters.

Training defaults: 6,000 steps, batch 32, AdamW (lr 1e-3, weight decay 1e-4), 200 warmup steps then cosine decay, gradient clipping at 1.0, bf16 on GPUs that support it. Full backpropagation through all 64 frames.

## Scoring

An *event* is the first frame where the ball or candle is back on screen, even partly, after being fully hidden for at least 4 frames (the input window), having been seen before. None of the frames the model receives for that prediction contains any trace of the object.

At each event the predicted object channel is compared with two renderings of that frame: the object where it really is now, and the object as it was last seen. The comparison is a shape match (correlation over the frame). The outcome is **correct** or **frozen** for whichever rendering matches best, if the match is at least 0.5. Otherwise it is **missing** if almost nothing is drawn, and **wrong** if something is drawn (blurry, misplaced or grey haze). Events count only when the two renderings differ clearly: by half a ball's mass for the ball, or 2 px of height for the candle.

A plain pixel-distance comparison was tried first and rejected. A model painting the frame light grey scored 100% *frozen* on the candle, because the last-seen candle is always taller and grey pixels sit closer to more lit pixels. With the shape match, grey haze at any level scores only *wrong* or *missing*, and a test checks this.

Each model is scored two ways:

* **Teacher forced:** each frame is predicted from the real frames before it.
* **Free-running:** after 16 real frames the model feeds on its own output, as it would in a game. Errors can build up here.

Three fixed predictors check the scoring. On the test set they score exactly as they should:

| Predictor | Ball | Candle |
|---|---|---|
| true frames | 100% correct | 100% correct |
| objects stop while unseen | 100% frozen | 100% frozen |
| repeat the previous frame | 100% missing | 100% missing |

The test set has 544 ball and 1,165 candle events; the look-away set has 2,257 candle events.

## Experiments

`notebooks/02_train_data_loss.ipynb` runs, per seed:

| Step | Runs |
|---|---|
| Pilot | memory on + no fixes; memory on + both fixes; memory off. 2,000 steps each |
| Main grid | memory {off, on} x hidden-state loss {0, 1} x return share {0%, 50%} |
| Data sweep | memory on, aux 0, return share 5% and 25% |
| Loss sweep | memory on, 50% returns, aux 0.1 and 10 |

## References

- Ma et al. *Out of Sight, Out of Mind? Evaluating State Evolution in Video World Models.* [arXiv:2603.13215](https://arxiv.org/abs/2603.13215)
- Lu et al. *Current World Models Lack a Persistent State Core.* [arXiv:2606.20545](https://arxiv.org/abs/2606.20545)
- *Flow Equivariant World Models: Memory for Partially Observed Dynamic Environments.* [arXiv:2601.01075](https://arxiv.org/abs/2601.01075)
