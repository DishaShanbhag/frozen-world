<h1 align="center">Frozen World</h1>

<p align="center">
  <b>Why does a neural world model freeze what it cannot see?</b><br>
  Disha Shanbhag &nbsp;·&nbsp; Krish Jani &nbsp;·&nbsp; Shreyansh Saurabh<br>
  Deep Learning, Fall 2026 - Project 03<br>
  <a href="https://dishashanbhag.github.io/frozen-world/"><b>Website</b></a> &nbsp;|&nbsp;
  <a href="https://dishashanbhag.github.io/frozen-world/#play-it">Live Game</a>
</p>

## Problem

Neural networks can now act as game engines. They take the recent frames and a player action, then draw the next frame. When the camera turns away from a moving object and comes back, these models often show the object where it was left, as if time stopped.

<p align="center">
  <img src="docs/assets/site_intro.gif" width="100%" alt="The opening of the results site: the camera watches a candle burn, looks away, and looks back.">
</p>

**Our question:** recent benchmarks document this failure in large video models and suggest possible causes. We test the causes directly, by training models: which of three things is responsible?

**Our approach:** we build a small 2D game where the true state is always known, train a network to imitate it, and switch each suspect on or off.

| Suspect | Off (baseline) | On (fix) |
|---|---|---|
| **Data** | No training clip shows a hidden object coming back | 50% of training clips do |
| **Loss** | Next-frame pixels only | Pixels plus a loss on the true ball and candle state, visible or not |
| **Memory** | Sees only the last 4 frames | Carries a recurrent state through the whole clip |

Training sets are matched on camera movement and on how often objects are visible, and the two networks have the same parameter count, so each suspect is a single change.

**How a return is scored.** Each time a hidden object comes back into view, the model's drawing counts as one of:

<p align="center">
  <img src="docs/assets/site_outcomes.png" width="100%" alt="The four outcomes, shown with the candle. Correct: as it really is now, shorter because it kept burning. Frozen: as it was last seen. Missing: nothing is drawn. Wrong: something else, a smear or both versions at once.">
</p>

Details are in [Scoring](#scoring) and [Experiments](#experiments).

## Contents

1. [Problem](#problem)
2. [Methodology](#methodology)
    - [Data](#data)
    - [Model](#model)
    - [Scoring](#scoring)
    - [Experiments](#experiments)
3. [Results](#results)
    - [Main grid](#main-grid)
    - [Look-away curves](#look-away-curves)
    - [Teacher forced against free-running](#teacher-forced-against-free-running)
    - [Why it freezes, and does it know?](#why-it-freezes-and-does-it-know)
    - [Can a better memory fix it?](#can-a-better-memory-fix-it)
    - [Can a better loss fix it?](#can-a-better-loss-fix-it)
    - [Does the map memory freeze too?](#does-the-map-memory-freeze-too)
4. [Playable demo](#playable-demo)
5. [Setup](#setup)
6. [Repository layout](#repository-layout)
7. [Ownership](#ownership)
8. [References](#references)

## Methodology

We train one small network to draw the next frame of a 2D game, and switch each of the three suspects on or off, in every combination.

- **Baseline.** The main grid: memory off or on, hidden-state loss 0 or 1, and 0% or 50% return clips, all 8 combinations, each with seeds 0, 1 and 2. The improvements are compared with the *return-data model*: memory on, 50% return clips and no hidden-state loss. It brings the candle back far more often than the other seven, which draw it correctly in at most 10% of returns on any set.
- **Proposed approach.** Two changes to that model, tested alone and together: the **map memory**, which keeps a place for everything the camera can reach, and the **weighted loss**, which counts the pixels that come back into view 10 times. These models, and the return-data model itself, are also trained three times longer.
- **Experimental setup.** Each model trains for 6,000 steps (18,000 for the longer runs) on 20,000 clips of 64 frames. It is scored on held-out clips: the test set, where the camera moves at random, and the look-away set, where it watches the candle, looks away for 4 to 24 frames and looks back. Every model is scored teacher forced (given the real frames) and free-running (on its own frames after the first 16).

### Data

Every clip is 64 frames of a small 2D game. `scripts/make_data.py` generates every dataset with fixed seeds. Clips are stored as states (positions, heights, camera), not pixels: `frozen_world.render.render` turns a batch into frames of shape `(B, 64, 3, 32, 32)` on the GPU inside the training loop.

#### The game

| | |
|---|---|
| World | 96 x 32 px, edges are walls |
| Camera | 32 x 32 px window, moves only left or right, 4 px per action, 17 positions |
| Actions | left, stay, right. `action[t]` moves the camera between frame t and t+1 |
| Camera in random clips | holds left, stay or right (35%, 30%, 35%) for 1 to 12 frames at a time |
| Ball (red) | radius 2, constant speed 0.5 to 1.5 px/frame, bounces off the walls |
| Candle (green) | 3 px wide, starts 12 to 24 px tall, burns at 0.25 or 0.5 px/frame, stays at 0 once out |
| Scenery (blue) | fixed bars; every camera position sees a different slice |
| Clip | 64 frames |

<p align="center">
  <img src="docs/assets/data_clip.gif" width="70%" alt="One look-away clip from the data: the whole world with the camera as a white box, and the camera view the model gets. The candle burns from 16.0 px to 7.8 px while the camera looks away for 16 frames.">
</p>

#### What counts as a return

`frozen_world.game.annotate` marks every frame where the ball or candle comes back into full view after being fully hidden for at least 3 frames. For each such frame it gives the number of frames since the object was last seen and its state at that moment, which is what a model that freezes the world would draw. A *return* clip is one where the ball or the candle reappears after being hidden. `frozen_world.render.readout` reads ball position and candle height back out of any frame, real or predicted.

#### Datasets

| File | Clips | Return share | Use |
|---|---|---|---|
| `train_ret00.npz` | 20,000 | 0% | training, data experiment |
| `train_ret05.npz` | 20,000 | 4.9% | training, data experiment |
| `train_ret25.npz` | 20,000 | 25.0% | training, data experiment |
| `train_ret50.npz` | 20,000 | 50.0% | training (default) and data experiment |
| `train_still50.npz` | 20,000 | 50.0% | `train_ret50` with one change: in its return clips nothing moves (notebooks 05 and 07) |
| `val.npz` | 2,000 | 49.5% | model selection |
| `test.npz` | 6,000 | 49.9% | final numbers |
| `lookaway.npz` | 3,000 | 100% | memory test: watch the candle, look away for 4, 8, 12, 16, 20 or 24 frames (500 clips each), look back |

The same files, except `train_still50`, are built for the 64 x 64 world of notebook 06 (`--world big`, in `data_big/`).

#### Matching

In unmatched random clips, the two kinds differ. In the 100,000 random clips the builder uses as its reference, 65% are return clips, and these have more camera movement (33.0 vs 22.0 moves per clip) and show the objects on screen more often (0.67 vs 0.51 objects fully visible per frame, out of 2). Either difference could explain a result on its own. The builder therefore picks clips so that every training, validation and test set has the same joint histogram of camera moves and visible object-frames (in bins of 4 moves and 8 object-frames). In each bin, the target is the overlap of return and no-return reference clips. Measured on the generated training sets:

| File | Moves, return clips | Moves, no-return clips | Objects visible per frame, return clips | Objects visible per frame, no-return clips |
|---|---|---|---|---|
| `train_ret05` | 25.7 | 25.6 | 0.593 | 0.593 |
| `train_ret25` | 25.7 | 25.6 | 0.596 | 0.594 |
| `train_ret50` | 25.7 | 25.6 | 0.597 | 0.594 |
| `train_still50` | 25.7 | 25.6 | 0.596 | 0.594 |

All splits use fixed seeds, listed in `frozen_world/dataset.py`. `data/summary.json` holds these checks for every file; `train_still50.npz` keeps its own inside the file.

### Model

One network, with memory switched on or off. Both versions have the same layers and 627,417 parameters.

<p align="center">
  <img src="docs/assets/model_architecture.png" width="100%" alt="Model architecture: the last 4 frames and the camera action go through an encoder to a ConvGRU memory, which is kept for the next frame (memory on) or reset to zero (memory off); a decoder with skip connections draws the next frame, and a hidden-state head reads the ball and candle state from the memory.">
</p>

| Part | Details |
|---|---|
| Input per step | last 4 frames and the camera action (one-hot, as image channels) |
| Encoder | convolutions down to an 8 x 8 grid with 64 channels |
| Core | ConvGRU. Memory on: its state is carried through the clip. Memory off: reset to zero every step |
| Decoder | upsampling with skip connections back to a 32 x 32 RGB frame |
| Hidden-state head | predicts the true ball position and velocity, candle height and candle position for the next frame |

Loss: binary cross-entropy on the next frame's pixels, plus `aux` x mean squared error of the hidden-state head. With `aux = 0` the head is untrained, so every run has the same parameters.

The two improvements each change one part and keep the 627,417 parameters. The **map memory** runs the same ConvGRU on a grid as wide as the camera can travel, fixed to the world instead of the view ([Can a better memory fix it?](#can-a-better-memory-fix-it)). The **weighted loss** changes how much each pixel counts in the pixel loss ([Can a better loss fix it?](#can-a-better-loss-fix-it)).

Training defaults: 6,000 steps, batch 32, AdamW (lr 1e-3, weight decay 1e-4), 200 warmup steps then cosine decay, gradient clipping at 1.0, bf16 on GPUs that support it. Full backpropagation through all 64 frames.

Training time per run: about 26 minutes on a Colab L4 (3.9 steps/s) and about 11 minutes on a Colab A100 (9.3 steps/s), plus about 1 minute of scoring. The 8-run main grid takes about 3.5 hours on an L4 and about 1.5 hours on an A100.

### Scoring

An *event* is the first frame where the ball or candle is back on screen, even partly, after being fully hidden for at least 4 frames (the input window), having been seen before. None of the frames the model receives for that prediction contains any trace of the object.

Teacher forced, the test set has 544 ball and 1,138 candle events, and the look-away set has 2,218 candle events.

#### Outcomes

At each event the predicted object channel is compared with two renderings of that frame: the object where it really is now (true), and as it was last seen (frozen). Pixels are split into regions (only-true, only-frozen, both), and a region counts as drawn if its mean brightness is at least 0.5.

| Outcome | Rule |
|---|---|
| **correct** | the true object is drawn, the only-frozen part is not, and nothing spills around it |
| **frozen** | the last-seen object is drawn, the only-true part is not, and nothing spills around it |
| **missing** | neither is drawn and the surroundings are empty |
| **wrong** | anything else: paint spills above, below or beside the object, both are drawn, a blur between them |

"Spill" is checked separately in the bands above, below, left and right of the object (3 px wide, starting 1 px out), so a bar running up the side of the frame is caught even when the other sides are empty. A band spills if its mean brightness is 0.25 or more. Events count only when both renderings show at least a quarter of the object and the two differ clearly: by half a ball's mass for the ball, or 2 px of height for the candle.

#### False alarms

Scoring only at returns would never penalise a model that draws objects everywhere. So every result also reports the share of frames where an object is fully off screen but the prediction has a solid copy of it (at least 2 pixels at brightness 0.5 or more). A high correct share counts as memory only if false alarms stay low.

#### Teacher forced and free-running

Each model is scored two ways:

* **Teacher forced:** each frame is predicted from the real frames before it.
* **Free-running:** after 16 real frames the model feeds on its own output, as it would in a game. Errors can build up here.

#### How the scoring was checked

Predictors whose right answer is known, run on the test set:

| Predictor | Ball | Candle | Candle false alarms |
|---|---|---|---|
| true frames | 100% correct | 100% correct | 0% |
| objects stop while unseen | 100% frozen | 100% frozen | 0% |
| repeat the previous frame | 100% missing | 100% missing | 1.8% |
| true frames at 15% brightness | all missing | all missing | |
| uniform grey at 0.15, 0.3, 0.6 | missing or wrong | missing or wrong | |
| full-height bar where the camera just revealed new space | 100% wrong | 100% wrong | |
| 8 px bar where the camera just revealed new space | 0% correct | 42% correct | 42% |
| slightly blurred true / last-seen frames | at least 90% kept | at least 90% kept | |

The candle is easy to guess: it always enters through the strip the camera just revealed, and it is often short by then. The ball is not: blind guessing scores at most 1.5% correct. Read candle results together with false alarms, and treat the ball as the stricter memory test.

Two earlier versions of the scoring were replaced. Plain pixel distance scored grey haze as 100% *frozen* on the candle, because the last-seen candle is taller. A shape match (correlation) ignored brightness, and a memory-off model that drew only faint smudges where candles enter scored 92% correct or frozen. Finished runs are rescored with `frozen_world.train.rescore_all` (no retraining); `results.json` records the scoring version.

### Experiments

`notebooks/02_train_data_loss.ipynb` trains:

| Step | Runs |
|---|---|
| Pilot | baseline and data + loss, both with memory on; memory off. 2,000 steps each |
| Main grid | memory {off, on} x hidden-state loss {0, 1} x return share {0%, 50%} |
| Data sweep | memory on, aux 0, return share 5% and 25% |
| Loss sweep | memory on, 50% returns, aux 0.1 and 10 |

`notebooks/03_memory.ipynb` then scores the saved models, with no training:

| Step | What it measures |
|---|---|
| Look-away curves | how often a returning candle is drawn correctly, by frames since it was last seen, on the look-away set and the test set; how tall it is drawn; and its outcomes at brightness cut-offs 0.4 and 0.6 |
| Replays | the real game next to each model, frame by frame, with each model's outcome at every return |
| Teacher forced against free-running | every grid run on real frames and on its own frames, scored on the same returns from frame 16; pixel error and ghost objects frame by frame |
| Brightness cut-off check | every grid run, ball and candle, on the test set at cut-offs 0.4, 0.5 and 0.6, with false alarms at each |

The later notebooks each answer one question:

| Notebook | What it does |
|---|---|
| `04_freeze.ipynb` | no training: freeze scores of the saved runs, where each returning object is drawn between its true and last-seen state |
| `05_knowledge.ipynb` | does a model that draws nothing still know where the object is? Memory probes, decoders retrained on a frozen memory, and new runs |
| `06_map_memory.ipynb` | map and transformer memories against the original one, and the 64 x 64 world |
| `07_map_frozen_clips.ipynb` | the map memory trained on return clips where nothing moves |
| `08_weighted_loss.ipynb` | the weighted loss with both memories, the wrong-place control, weights 3 and 30, and three times longer training |

## Results

What the experiments found, in order: which suspect brings the candle back, how long the memory lasts, why the model freezes, and what fixes it. Every number comes from the files in `results/`.

### Main grid

Main grid on the test set, teacher forced: share of returns scored **correct** (%), scoring version 3, seeds 0, 1 and 2, with the candle's mean ± standard deviation across the three seeds.

| Memory | Hidden-state loss | Return clips | Candle, seed 0 | Candle, seed 1 | Candle, seed 2 | **Candle, mean ± SD** | Ball, seed 0 | Ball, seed 1 | Ball, seed 2 |
|---|---|---|---|---|---|---|---|---|---|
| off | 0 | 0% | 0.0 | 0.0 | 0.0 | 0.0 ± 0.0 | 0.0 | 0.0 | 0.0 |
| off | 0 | 50% | 0.0 | 0.0 | 0.0 | 0.0 ± 0.0 | 0.0 | 0.0 | 0.0 |
| off | 1 | 0% | 0.0 | 0.0 | 0.0 | 0.0 ± 0.0 | 0.0 | 0.0 | 0.0 |
| off | 1 | 50% | 0.0 | 0.0 | 0.0 | 0.0 ± 0.0 | 0.0 | 0.0 | 0.0 |
| on | 0 | 0% | 1.4 | 1.8 | 0.9 | 1.4 ± 0.5 | 0.0 | 0.0 | 0.0 |
| on | 0 | 50% | 66.4 | 62.7 | 46.7 | **58.6 ± 10.4** | 0.0 | 0.2 | 0.2 |
| on | 1 | 0% | 0.0 | 0.0 | 0.0 | 0.0 ± 0.0 | 0.0 | 0.0 | 0.0 |
| on | 1 | 50% | 0.2 | 0.0 | 0.0 | 0.1 ± 0.1 | 0.0 | 0.0 | 0.0 |

False alarms are at most 0.1% in every run above. Almost every return not scored correct was scored missing: frozen is at most 1.6% and wrong at most 3.1% (seed 0: 1.6% and 1.8%; seed 1: 1.3% and 3.1%, the ball; seed 2: 0.7% and 1.3%).

### Look-away curves

How often a returning candle is drawn correctly, by how long it was out of view. Teacher forced, scoring version 3, seeds 0, 1 and 2. Made by `scripts/lookaway_curves.py`, and every count is in `results/lookaway_curves.json`.

<p align="center">
  <img src="results/figures/lookaway_curves.png" width="100%" alt="look-away curves">
</p>

The solid lines are slow-burning candles (0.25 px per frame), because the same candles are scored at every length. A return is only scored when the candle visibly changed while hidden and has not burned out, so fewer fast-burning candles (dashed) are scored at longer lengths.

Return data with memory on, slow-burning candles: share of returns drawn correctly (%).

| Look-away set, frames since last seen | 10 | 14 | 18 | 22 | 26 |
|---|---|---|---|---|---|
| Seed 0 | 93 | 93 | 90 | 79 | 72 |
| Seed 1 | 95 | 95 | 93 | 87 | 82 |
| Seed 2 | 94 | 91 | 89 | 76 | 60 |

| Test set, frames since last seen | 8–15 | 16–23 | 24–31 | 32–63 |
|---|---|---|---|---|
| Seed 0 | 83 | 74 | 52 | 19 |
| Seed 1 | 79 | 70 | 50 | 17 |
| Seed 2 | 63 | 53 | 29 | 4 |

* **Memory fades with time out of view.** It fades faster on the test set, where the camera moves at random, than on the scripted look-away set.
* **Only the return-data model brings the candle back.** Baseline, tracking loss, data + loss and memory off stay under 10% for slow-burning candles. Their highest value anywhere is 22% (baseline, fast-burning candles, 6 frames, seed 1).
* **Slow-burning candles are almost never drawn frozen:** under 1% of returns. When a model fails on them, it draws nothing or draws too faintly (missing).
* **Fast-burning candles are drawn too tall**, between the true height and the last-seen height. For the return-data model they count as frozen in 6 to 31% of returns on the look-away set and 0 to 13% on the test set, and that share depends on the scoring's brightness cut-off (below).
* **It is not guessing.** Candle false alarms are at most 0.07% in every run.

**Does it hinge on the brightness cut-off?** The scoring counts a region as drawn at a mean brightness of 0.5. A candle drawn at a height between the true one and the last-seen one can count as correct at one cut-off and frozen at another. Two checks on the look-away set:

<p align="center">
  <img src="results/figures/lookaway_robustness.png" width="100%" alt="drawn height and outcomes by cut-off">
</p>

*How tall the candle is drawn*, wherever a model paints anything, from 0 (the true height) to 1 (as tall as when last seen). No cut-off is involved. For the return-data model, slow-burning candles are drawn at 0.07 to 0.12 at every length. Fast-burning candles are drawn at 0.33 to 0.37 after 6 frames, rising to about 0.5 after 26, in all three seeds. A fast-burning candle that had burned at the slow rate would sit at 0.5.

*Outcomes at cut-offs 0.4, 0.5 and 0.6*: return data, all lengths together, seed 0 / seed 1 / seed 2 (%).

| | Cut-off 0.4 | 0.5 (the scoring) | 0.6 |
|---|---|---|---|
| Slow-burning, correct | 91 / 94 / 90 | 86 / 91 / 82 | 79 / 85 / 68 |
| Slow-burning, frozen | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Fast-burning, correct | 53 / 55 / 62 | 78 / 77 / 78 | 84 / 88 / 81 |
| Fast-burning, frozen | 43 / 42 / 33 | 15 / 18 / 13 | 4 / 4 / 4 |

The same on the test set, where the camera moves at random: return data, all lengths together, seed 0 / seed 1 / seed 2 (%).

| | Cut-off 0.4 | 0.5 (the scoring) | 0.6 |
|---|---|---|---|
| Slow-burning, correct | 66 / 63 / 49 | 59 / 56 / 39 | 49 / 46 / 28 |
| Slow-burning, frozen | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Fast-burning, correct | 77 / 75 / 67 | 85 / 80 / 65 | 82 / 75 / 54 |
| Fast-burning, frozen | 17 / 16 / 9 | 5 / 5 / 2 | 0 / 2 / 0 |

At all three cut-offs and on both sets, only the return-data model brings the candle back (the other four models reach at most 16% correct on the look-away set and 4% on the test set, all lengths together), and slow-burning candles are frozen in under 1% of returns. What depends on the cut-off is whether a fast-burning candle drawn too tall counts as correct or frozen, and on the test set that happens less often (frozen at cut-off 0.4: 17 / 16 / 9%, against 43 / 42 / 33% on the look-away set). Every run of the grid, and the ball, are checked below.

Seeds 0 and 2 were scored in full precision on an Apple GPU, seed 0 from its saved models, and seed 1 in bfloat16 on an A100. Against each run's `results.json` the returns are identical and every outcome share is within 0.5 points for seeds 0 and 2 and 0.8 points for seed 1.

**Every run of the main grid, ball and candle.** `scripts/cutoff_check.py` (notebook 03, Step 4) scores all 24 runs of the grid once more, teacher forced on the test set, and classifies every return of both objects at the three cut-offs; false alarms are counted at each as well. At 0.5 the counts are the normal scoring's, within 0.6 points of each run's `results.json`. Scored in bfloat16 on an A100, and every count is in `results/cutoffs.json`.

Share of returns drawn correctly, seed 0 / seed 1 / seed 2 (%):

| | Cut-off 0.4 | 0.5 (the scoring) | 0.6 |
|---|---|---|---|
| Candle, return data | 69.4 / 66.3 / 54.3 | 66.4 / 62.6 / 46.7 | 59.4 / 54.6 / 35.7 |
| Candle, highest of the other 7 runs | 3.1 / 3.3 / 1.8 | 1.4 / 1.8 / 0.9 | 0.8 / 0.9 / 0.2 |
| Ball, return data | 0.0 / 0.4 / 0.4 | 0.0 / 0.2 / 0.2 | 0.0 / 0.0 / 0.0 |
| Ball, highest of the other 7 runs | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |

* **No conclusion changes with the cut-off.** Only the return-data model brings the candle back, at every cut-off. The four memory-off runs score 0.0% correct for both objects at every cut-off.
* **The ball is not drawn at any cut-off:** at most 0.4% of returns (2 of 544, return data, seeds 1 and 2, at 0.4).
* **Failures stay missing, not frozen.** Frozen is at most 5.3% (return data, seed 0, at 0.4, where 59 of its 60 frozen returns are fast-burning candles drawn too tall) and at most 0.2% for every other model. Wrong is at most 2.8% (the ball, return data, seed 1) at every cut-off.
* **False alarms stay under 0.15%** at every cut-off, for both objects.

### Teacher forced against free-running

Every run of the main grid, scored two ways on the same clips. **Teacher forced**, the model gets the real frame before every frame it draws. **Free-running**, it gets the first 16 real frames and then only its own drawings, as when it runs as a game. Scoring version 3, seeds 0, 1 and 2. Made by `scripts/error_buildup.py`, and every number is in `results/error_buildup.json`.

<p align="center">
  <img src="results/figures/error_buildup.png" width="100%" alt="error build-up">
</p>

<p align="center">
  <img src="docs/assets/site_candle.png" width="90%" alt="Which model remembers the candle? (results site)"><br>
  <sub>From the results site: candle returns on the look-away set, each model on its own frames, mean of seeds 0, 1 and 2.</sub>
</p>

Both modes are compared on the same returns, those from frame 16 on: 1,045 candle and 517 ball returns on the test set, 2,218 and 109 on the look-away set. Teacher forced from frame 1 would also count 93 candle returns on the test set that free-running never scores.

Return data with memory on: share of candle returns drawn correctly (%), teacher forced → free-running. **Kept** is the share of the returns drawn correctly teacher forced that are still correct free-running (%).

| | Seed 0 | Kept | Seed 1 | Kept | Seed 2 | Kept |
|---|---|---|---|---|---|---|
| Test set (random camera) | 64 → 40 | 58 | 60 → 40 | 64 | 44 → 21 | 45 |
| Look-away set (scripted camera) | 82 → 75 | 86 | 84 → 81 | 92 | 80 → 77 | 87 |

Test set, by the frame the candle comes back:

| Frame the candle comes back | 16–23 | 24–31 | 32–47 | 48–63 |
|---|---|---|---|---|
| Seed 0, correct | 89 → 82 | 86 → 69 | 61 → 31 | 38 → 8 |
| Seed 0, kept | 90 | 75 | 45 | 15 |
| Seed 1, correct | 85 → 80 | 80 → 67 | 57 → 31 | 34 → 9 |
| Seed 1, kept | 93 | 82 | 50 | 19 |
| Seed 2, correct | 72 → 50 | 64 → 36 | 38 → 12 | 21 → 4 |
| Seed 2, kept | 69 | 54 | 27 | 14 |

* **Errors build up as soon as a model runs on its own frames.** On the test set, the pixel error (root mean squared, in % of full brightness) is 1.0 to 1.2% teacher forced in every run. Free-running it is 2.0 to 2.6% at frame 17, the first frame built on the model's own drawing, and 9 to 12% by frame 63.
* **The return-data model loses about half of its candle returns on the test set, and few on the look-away set.** It keeps 45 to 64% on the test set and 86 to 92% on the look-away set. Why the test set suffers more is not tested here; its camera moves about 26 times per clip, against about 7 on the look-away set.
* **On the test set, the later a candle comes back, the less survives.** Kept falls from 90% to 15% (seed 0), from 93% to 19% (seed 1) and from 69% to 14% (seed 2) across the frame groups; on the look-away set it stays at 81 to 97%. Both lines of the figure fall for later returns, because by then the candle has been out of view for longer. What running on its own frames costs is the gap between them.
* **Free-running failures are mostly missing candles.** On the test set, missing rises from 35% to 49% (seed 0), from 39% to 53% (seed 1) and from 56% to 75% (seed 2). Wrong rises from under 1% to 9%, 5% and 3%, and frozen stays under 3%. On the look-away set, frozen rises from 7% to 12% (seed 0), from 8% to 11% (seed 1) and from 6% to 8% (seed 2).
* **No other run draws the candle, in either mode.** The other 21 runs reach at most 2.3% correct on the test set and 9.7% on the look-away set (baseline, memory on, seed 0).
* **Free-running models draw objects that are not there.** Teacher forced, ghosts are at most 0.1% in every run. Free-running on the test set, a ball is drawn in 24 to 27% of the frames where it is off screen with memory on and no hidden-state loss, 35 to 41% with the hidden-state loss, and 40 to 58% with memory off. Ghost candles are rarer: at most 0.3% with memory on and no hidden-state loss, up to 5% with it, and up to 16% with memory off.
* **The ball is not drawn correctly in either mode:** at most 1.4% of returns on the test set and 1.8% on the look-away set. Free-running, 9 to 22% of ball returns on the test set are scored wrong instead of missing: the model paints something, but not the ball where it is.
* **The hidden-state loss mostly lowers the free-running pixel error; its effect on ghosts depends on memory.** On the test set the free-running pixel error is 7.8 to 8.8% with the loss and 8.0 to 9.9% without it. With memory on it is lower with the loss in every seed, by 0.1 to 1.3 points (seed 1 shows the smallest gap). With memory off it is lower in seeds 0 and 2, but not in seed 1 (8.6 and 8.8% with the loss, 8.8 and 8.9% without). With memory on, the loss brings more ghost balls (24 to 27% without it, 35 to 41% with it). With memory off it brings fewer, though barely in seed 1 (47 to 58% without it, 40 to 47% with it).

Both modes run the same step-by-step loop in full precision and differ only in what the loop is fed from frame 16 on, so frames 1 to 16 are drawn identically; this held in all 48 scores. A return at frame 16 itself is still drawn from real frames and has the same outcome in both modes; it is kept so that the free-running numbers are those of `results.json`. Scored on an A100. Against seed 2's `results.json` the returns are identical in all 32 scores, and every outcome share and false-alarm rate is within 1.8 points (2 of the 109 ball returns on the look-away set, in one run). Against seed 0's, the returns are also identical in all 32 scores, and every share is within 0.9 points. Against seed 1's, the returns are identical in all 32 scores, and every share is within 1.8 points (2 of the 109 ball returns on the look-away set, in one run).

### Why it freezes, and does it know?

`notebooks/05_knowledge.ipynb` asks two questions with new runs, seeds 0, 1 and 2. Made by `scripts/why_it_freezes.py` from the notebook's results zip; every number is in `results/why_it_freezes.json`.

<p align="center">
  <img src="results/figures/why_it_freezes.png" width="100%" alt="why it freezes">
</p>

**1. Freezing comes from the training clips.** Same model and settings as the return-data model (memory on, no hidden-state loss, 50% return clips), with one change: in the return clips nothing moves, so whatever comes back into view looks just as it did when it left. The test clips are unchanged, and the candle keeps burning while hidden.

Candle returns, seed 0 / seed 1 / seed 2 (%):

| | Return clips move | Nothing moves in return clips |
|---|---|---|
| Test set, correct | 66.4 / 62.7 / 46.7 | 12.4 / 15.1 / 14.5 |
| Test set, frozen | 1.6 / 1.3 / 0.7 | **77.2 / 74.3 / 72.7** |
| Look-away set, correct | 82.2 / 83.9 / 80.6 | 3.9 / 6.3 / 6.1 |
| Look-away set, frozen | 6.9 / 8.3 / 5.9 | **93.5 / 91.9 / 91.0** |
| Free-running, test set, frozen | 1.9 / 2.6 / 0.9 | 41.4 / 48.5 / 43.5 |

* **Not an artefact of the brightness cut-off.** With no cut-off (freeze score, all three seeds pooled), 62% of test-set candle returns are drawn sharply at the last-seen height (median freeze score 0.89, where 1 is the last-seen height), and 69% on the look-away set (median 0.94). The return-data model draws 0.0% there on both sets.
* **The ball freezes too, a little.** Frozen 3.3 / 3.3 / 3.1% of ball returns and wrong 8.6 / 8.8 / 8.6%, against at most 0.4% and 3.1% for the return-data model.
* **The pixel loss barely shows it.** Validation pixel loss is 0.01553 / 0.01549 / 0.01554, against 0.01519 / 0.01517 / 0.01521 for the return-data model.

So, with this model and game, what the training clips show about returning objects decides whether it brings them back right, drops them, or freezes them. This shows that such data can cause freezing; it does not show that this is why any particular game engine freezes.

**2. The memory knows more than the picture shows.** At every return we read the memory with a linear probe (ridge regression, fitted on the returns of 10,000 training clips) and ask for the candle's height and the ball's position. The probe is scored on the test set against two references: the last-seen value (candle 5.8 px, ball 11.0 px median error) and one constant guess (candle 3.2 px, ball 18.5 px).

| Seed 0 / seed 1 / seed 2 | Probe error, candle (px) | Candle drawn correctly (%) | Probe error, ball (px) | Ball drawn correctly (%) |
|---|---|---|---|---|
| Memory off, every setting | 3.3 / 3.3 / 3.3 | 0.0 / 0.0 / 0.0 | 7.2 to 7.4 | 0.0 / 0.0 / 0.0 |
| Memory on, no return clips | 1.85 / 1.99 / 2.02 | 1.4 / 1.8 / 0.9 | 6.10 / 5.99 / 5.65 | 0.0 / 0.0 / 0.0 |
| Memory on, return clips | 1.41 / 1.44 / 1.49 | 66.4 / 62.7 / 46.7 | 5.91 / 4.96 / 5.54 | 0.0 / 0.2 / 0.2 |
| Memory on, return clips, hidden-state loss | 1.46 / 1.45 / 1.55 | 0.2 / 0.0 / 0.0 | 2.22 / 2.03 / 2.32 | 0.0 / 0.0 / 0.0 |

* **Every memory-on model knows the candle**, 1.3 to 2.0 px from the truth in every run (memory off: 3.3 px, no better than a constant guess). Whether it draws it ranges from 0 to 67%.
* **The hidden-state loss teaches the memory where the ball is**: 1.8 to 2.6 px in every run with it, against 4.9 to 7.0 px in every memory-on run without it. **The ball is still not drawn**: at most 1.5% of ball returns are correct in any run (hidden-state loss 0.1, seed 2).

**3. Is it only the decoder?** Two tests, both of which say no.

* *Retrain the decoder alone* (1,500 steps on the 50% return clips, everything else frozen). The model with the hidden-state loss goes from 0.2 / 0.0 / 0.0% to 0.5 / 0.0 / 0.0% candle correct. The return-data model goes from 66.4 / 62.7 / 46.7% to 70.3 / 67.7 / 53.9%.
* *Give the decoder the whole memory* (a second path that reads all of it, added to the usual local one, 892,841 parameters instead of 627,417). Retraining that decoder alone: 0.9 / 0.5 / 0.2%. Training the hidden-state-loss model from scratch with it: 4.1 / 9.1 / 0.3%.

So the knowledge is there and a decoder that can see all of it still does not learn to use it in 1,500 steps, and with the hidden-state loss on, 6,000 steps from scratch bring the candle to at most 9.1%. Why is open.

**The wider decoder does not reliably help the return-data model:** candle correct 67.3 / 62.4 / 60.7% (from 66.4 / 62.7 / 46.7%), look-away 85.1 / 81.6 / 85.9% (from 82.2 / 83.9 / 80.6%), and free-running 46.0 / 42.6 / 35.5% (from 40.3 / 39.8 / 21.1%). Most of the gain is in seed 2, seed 1 gains nothing teacher forced, and the model is 42% larger, so this is not a result.

### Can a better memory fix it?

`notebooks/06_map_memory.ipynb` keeps everything else and changes only the memory. Seeds 0, 1 and 2. Made by `scripts/map_memory.py` from the notebook's results zip; every number is in `results/map_memory.json`.

* **Original memory**: the 8 x 8 grid that moves with the camera, so whatever leaves the view has no place of its own in it.
* **Map memory**: the same network (627,417 parameters, the same as the original) on a grid as wide as the camera can travel. Each step it writes what it sees where the camera is, updates the whole map, including the parts nobody is looking at, and reads the part where the camera goes next. Its position on the map is the sum of the camera moves. That gives it two facts the original memory has to learn: how far one move shifts the view, and how far the camera can go. It is close to *Flow Equivariant World Models* (references, below).
* **Transformer**: two attention layers over every past frame, 648,313 parameters.
* **Big world**: 64 x 64 view, 256 px wide, with objects, speeds and camera step doubled; 1,020,633 parameters for both memories.

<p align="center">
  <img src="results/figures/map_memory.png" width="100%" alt="map memory">
</p>

Candle returns drawn correctly, seed 0 / seed 1 / seed 2 (%):

| | Original memory | **Map memory** | Transformer |
|---|---|---|---|
| Small world, test set | 66.4 / 62.7 / 46.7 | **90.8 / 88.0 / 83.0** | 22.5 / 16.5 / 17.5 |
| Small world, look-away set | 82.2 / 83.9 / 80.6 | **94.6 / 93.8 / 89.5** | 39.9 / 27.3 / 27.2 |
| Small world, free-running (test set) | 40.3 / 39.8 / 21.1 | **74.7 / 73.9 / 70.6** | 10.9 / 8.1 / 6.7 |
| Small world, **no return clips**, test set | 1.4 / 1.8 / 0.9 | **55.1 / 70.0 / 52.2** | 0.0 / 0.0 / 0.0 |
| Big world, test set | 63.4 / 63.7 / 59.9 | **96.6 / 97.0 / 97.7** | |
| Big world, look-away set | 85.4 / 87.4 / 80.5 | **97.5 / 97.6 / 97.1** | |
| Big world, free-running (test set) | 35.6 / 36.8 / 28.2 | **79.3 / 77.1 / 82.5** | |

* **The map wins in every seed.** In every row above, the map's worst seed beats the original memory's best seed.
* **The map brings the candle back without return clips.** Trained without them, it draws 52 to 70% of candle returns correctly; the original memory draws at most 1.8%. With return clips, it reaches 83 to 91%.
* **It holds up on its own frames.** Free-running, the map keeps 82 to 85% of its teacher-forced score in the small world and the original memory 45 to 64%; in the big world, 80 to 84% against 47 to 58%.
* **It scales.** In the 64 x 64 world the map draws 97 to 98% of candle returns correctly and the original memory 60 to 64%. Memory off still draws none.
* **It rarely freezes on these training clips, and does not guess.** With return clips, frozen is at most 1.2% on the test set and 4.5% on the look-away set (both seed 2) in the small world, and at most 0.2% in the big one. Candle false alarms are 0.0%.
* **It depends less on the seed.** With return clips in the small world, its three test-set scores lie within 8 points, the original memory's within 20.
* **Attention over past frames does worse than the original memory**: 16.5 to 22.5% with return clips, 0.0% without. What helps is where the memory keeps things, not a bigger or more general memory.
* **The validation loss hardly moves:** 0.01512 to 0.01515 for the map, 0.01517 to 0.01521 for the original memory, 0.01523 to 0.01529 for the transformer.

**What it does not fix.**

* **The ball, at this training length.** (Trained three times longer, the map draws 67.6 / 64.9 / 64.7% of ball returns in the small world: see [below](#can-a-better-loss-fix-it).) The map draws 7.0 / 9.7 / 3.9% of ball returns correctly in the small world (the original memory at most 0.2%) and 3.5 / 5.3 / 3.7% in the big world. About 13% and 14 to 17% are scored wrong: something is drawn, but not the ball where it is.
* **Ghost balls when free-running.** On the test set, a ball is drawn in 33 to 37% of the frames where it is off screen, against 25 to 27% for the original memory. In the big world the seeds disagree: 37 / 14 / 32% against 19 / 25 / 33%.
* **It is given the camera's position.** The map adds up the camera moves to know where it is. Every model gets the same moves as input, and the game turns moves past the edge into "stay", so the sum is exact. But the map is told how far one move shifts the view and how far the camera can go, which the original memory has to learn.

### Can a better loss fix it?

The ordinary loss counts every pixel the same, and the pixels that only memory can fill in are about 2% of the picture. So training hardly rewards remembering. The **weighted loss** counts those pixels 10 times: the columns that an earlier frame of the clip showed but none of the 4 input frames does. They are found from the camera moves alone, with no object positions. The model, the data and the number of steps stay the same. `notebooks/08_weighted_loss.ipynb` trains it with the original memory and with the map memory, seeds 0, 1 and 2. Made by `scripts/weighted_loss.py`; every number is in `results/weighted_loss.json`.

<p align="center">
  <img src="results/figures/weighted_loss.png" width="100%" alt="weighted loss">
</p>

Returns drawn correctly, seed 0 / seed 1 / seed 2 (%):

| | Original memory, ordinary loss | Original memory, **weighted loss** | Map memory, ordinary loss | Map memory, **weighted loss** |
|---|---|---|---|---|
| Candle, test set | 66.4 / 62.7 / 46.7 | **79.3 / 80.1 / 77.9** | 90.8 / 88.0 / 83.0 | **93.4 / 92.4 / 94.2** |
| Candle, look-away set | 82.2 / 83.9 / 80.6 | **89.9 / 91.9 / 89.7** | 94.6 / 93.8 / 89.5 | **97.6 / 97.2 / 95.9** |
| Candle, free-running (test set) | 40.3 / 39.8 / 21.1 | **61.1 / 62.0 / 59.4** | 74.7 / 73.9 / 70.6 | **77.6 / 76.1 / 79.7** |
| Ball, test set | 0.0 / 0.2 / 0.2 | 0.2 / 0.4 / 0.2 | 7.0 / 9.7 / 3.9 | **26.7 / 34.9 / 26.1** |
| Ball, free-running (test set) | 1.4 / 0.2 / 0.2 | 0.4 / 0.0 / 0.4 | 4.8 / 3.9 / 3.9 | **8.5 / 12.2 / 8.5** |

* **It brings the candle back more often, with both memories.** On all three candle rows, every seed with the weighted loss is above every seed with the ordinary one. The gain is large for the original memory and smaller for the map, which has less left to gain.
* **It depends less on the seed.** With the original memory the three test-set scores lie within 3 points instead of 20.
* **It matters which pixels count more.** With the same weight on as many columns at the opposite edge, which the input already shows, the original memory gets 62.5 / 65.9 / 56.4% on the test set: close to the ordinary loss, and below every seed with the weight in the right place. Free-running it gets 33.0 / 48.3 / 31.8%.
* **It does not add candles that are not there.** Candle false alarms stay at 0.0%, and frozen is at most 1.8% on the test set.
* **The ordinary validation loss does not show the gain.** For seed 2 it is slightly worse with the weighted loss (0.01528 against 0.01521), while the candle comes back 31 points more often.

<p align="center">
  <img src="docs/assets/site_improvements.png" width="90%" alt="Two improvements help it remember (results site)"><br>
  <sub>From the results site: candle returns on the test set, each model on its own frames, mean of seeds 0, 1 and 2.</sub>
</p>

**How much weight.** The original memory, seed 0 / seed 1 / seed 2 (%):

| Weight | Candle, test set | Candle, look-away set | Candle, free-running (test set) |
|---|---|---|---|
| 1 (ordinary loss) | 66.4 / 62.7 / 46.7 | 82.2 / 83.9 / 80.6 | 40.3 / 39.8 / 21.1 |
| 3 | 75.9 / 76.3 / 74.5 | 88.5 / 89.0 / 86.7 | 53.4 / 56.3 / 47.8 |
| **10** | **79.3 / 80.1 / 77.9** | **89.9 / 91.9 / 89.7** | **61.1 / 62.0 / 59.4** |
| 30 | 79.7 / 80.1 / 79.6 | 91.2 / 88.9 / 89.1 | 63.1 / 66.1 / 63.7 |

* **Every weight above 1 helps, and the gain levels off.** Weight 3 is above the ordinary loss on every seed and set, and 10 is above 3. From 10 to 30 the test and look-away scores move by at most 3 points; free-running, 30 is 2 to 4 points higher on every seed.
* **The ball does not change:** at most 0.6% of ball returns are drawn correctly at any weight, and false candles stay at 0.0%.

**Training three times longer.** 18,000 steps instead of 6,000, mean of seeds 0, 1 and 2 (%):

| | Original memory, ordinary | Original memory, weighted | Map memory, ordinary | Map memory, weighted |
|---|---|---|---|---|
| Candle, test set | 58.6 → 78.5 | 79.1 → 82.5 | 87.2 → 96.5 | 93.4 → **97.8** |
| Candle, look-away set | 82.3 → 86.2 | 90.5 → 90.6 | 92.7 → 97.1 | 96.9 → **98.8** |
| Candle, free-running (test set) | 33.7 → 60.5 | 60.8 → 65.4 | 73.1 → 84.1 | 77.8 → **86.1** |
| Ball, test set | 0.1 → 34.1 | 0.2 → 23.6 | 6.9 → **65.7** | 29.2 → 62.1 |
| Ball, free-running (test set) | 0.6 → 13.0 | 0.3 → 6.3 | 4.2 → **33.1** | 9.7 → 30.5 |

* **The weighted loss mostly makes the model learn to remember sooner.** With the original memory, 6,000 steps with it match 18,000 steps without it on the candle (79.1 against 78.5% on the test set, 60.8 against 60.5% free-running). With the map memory they do not, except on the look-away set (93.4 against 96.5% on the test set, 77.8 against 84.1% free-running). After 18,000 steps it is still ahead in every seed, but by less.
* **Longer training is what brings the ball back.** The original memory goes from 0.1% to 34.1% and the map from 6.9% to 65.7% with the ordinary loss. The weighted loss does not add to that here. So the low ball scores elsewhere in this README describe 6,000 steps; those other settings were not trained longer.

**Limits.** The weighted loss was picked from several ideas tried on seed 2; seeds 0 and 1, and the weights 3 and 30, were trained after that choice. It needs to know how the camera moved. Weighting newly shown pixels has been used for video prediction (Gao et al.) and weighting by the effect of an action for world models (CAER); here the weight goes only to what was seen before and has left the input.

### Does the map memory freeze too?

The **map memory** is the same network with the same 627,417 parameters, but its memory is a grid that stays fixed to the world instead of moving with the camera. `notebooks/07_map_frozen_clips.ipynb` trains it, for seeds 0, 1 and 2, on a training set where half the clips are return clips and nothing moves in those (`train_still50`). Trained on those clips, the original memory mostly freezes; the question is whether a better memory helps. The test clips are the usual ones, where the candle keeps burning while hidden. Made by `scripts/map_frozen_clips.py`; every number is in `results/map_frozen_clips.json`.

<p align="center">
  <img src="results/figures/map_frozen_clips.png" width="100%" alt="map memory on frozen clips">
</p>

Candle returns, seed 0 / seed 1 / seed 2 (%), by what the return clips used for training show:

| | Original memory, clips move | Original memory, nothing moves | Map memory, clips move | Map memory, nothing moves |
|---|---|---|---|---|
| Test set, correct | 66.4 / 62.7 / 46.7 | 12.4 / 15.1 / 14.5 | 90.8 / 88.0 / 83.0 | 19.6 / 12.4 / 5.3 |
| Test set, frozen | 1.6 / 1.3 / 0.7 | 77.2 / 74.3 / 72.7 | 0.1 / 0.4 / 1.2 | **79.7 / 86.5 / 94.1** |
| Test set, missing | 32.0 / 36.0 / 52.5 | 9.8 / 10.5 / 11.8 | 9.1 / 11.7 / 15.8 | 0.6 / 0.9 / 0.4 |
| Look-away set, correct | 82.2 / 83.9 / 80.6 | 3.9 / 6.3 / 6.1 | 94.6 / 93.8 / 89.5 | 9.4 / 7.7 / 5.3 |
| Look-away set, frozen | 6.9 / 8.3 / 5.9 | 93.5 / 91.9 / 91.0 | 0.0 / 0.6 / 4.5 | **89.9 / 90.9 / 92.7** |
| Free-running, test set, correct | 40.3 / 39.8 / 21.1 | 7.1 / 9.5 / 8.6 | 74.7 / 73.9 / 70.6 | 17.4 / 12.7 / 6.9 |
| Free-running, test set, frozen | 1.9 / 2.6 / 0.9 | 41.4 / 48.5 / 43.5 | 3.3 / 3.8 / 3.4 | **64.8 / 67.9 / 75.9** |

* **The map memory freezes too, in all three seeds.** Trained on clips where nothing moves, it redraws 80 to 94% of candle returns on the test set, and 90 to 93% on the look-away set, at the height it last saw. Trained on clips that move, the same network freezes at most 1.2% and 4.5%.
* **It almost never loses the candle.** Missing is at most 0.9% on the test set, against 10 to 12% for the original memory on the same clips. It seems to remember the candle but bring it back in the wrong state.
* **It freezes about as much as the original memory, and possibly more.** On the test set every map seed freezes more than every original seed, but the map's seeds spread over 14 points and the two are about level on the look-away set, so three seeds are too few to be sure. Free-running the gap is wider, 65 to 76% against 41 to 49%; there the original memory more often draws nothing or something wrong.
* **The ball freezes about as rarely as with the original memory:** frozen 2.0 / 3.5 / 2.8% on the test set, against 3.3 / 3.3 / 3.1%. Correct is at most 0.4%.

This suggests that the memory mostly affects whether the candle comes back, and the training clips mostly affect in what state. In these runs, a better memory did not undo what the clips taught.

**Limit.** In these return clips nothing moves for the whole clip, not only while the object is hidden, so a model could learn to tell them from the other clips. This shows that such clips can make the map memory freeze, not how it would act on clips where objects stop only while out of view.

## Playable demo

The results site has a [**Live game**](https://dishashanbhag.github.io/frozen-world/#play-it) section: the real game with two of seed 0's models next to it, running in your browser. It opens with the return-data model (the original memory) next to the map memory; four other models can be picked. Move the camera, look away from the candle, look back, and see what each model draws. Each return is scored with the same rules as above.

<p align="center">
  <img src="docs/assets/site_live_game.png" width="75%" alt="The live game on the results site"><br>
  <sub>The live game: the real game next to the return-data model and the map memory.</sub>
</p>

* **Two ways to run a model.** By default a model watches 16 real frames and then runs on its own frames, as in the results. Each model also has a switch that feeds it the real frames instead.
* **Game and Raw views.** *Game* redraws a ball or candle the model painted solidly as a clean shape. *Raw* shows the model's own pixels, and scoring always uses those.
* **How it runs.** The game is ported to JavaScript (`docs/play/engine.js`) and the models are exported to ONNX, about 2 MB each (`scripts/export_demo.py`). The map memory also passes the camera's column on the map from one frame to the next. Nothing runs on a server.
* **How it was checked.** The browser game and its scoring match the Python ones (`tests/test_demo.py`), and the page is driven in Chrome (`tests/test_play_browser.py`). The exported models match PyTorch within 0.00005 when given the real frames. On their own frames tiny rounding gaps can grow, so a few frames can differ from the report's runs.

To export another seed and rebuild the page:

```bash
pip install onnx onnxruntime
python scripts/export_demo.py --runs runs runs_memory --seed 0 --data data --out docs/play
python scripts/site.py --runs runs --out docs
python -m http.server -d docs      # then open http://localhost:8000 (the page needs a server, not a file)
```

## Setup

**Colab.** Open `notebooks/02_train_data_loss.ipynb` in Colab with a GPU runtime and run all cells. It clones this repo, mounts Google Drive, builds the data if needed and writes everything to `MyDrive/frozen-world/`. If Colab disconnects, run all cells again: finished runs are skipped and unfinished runs resume from their last checkpoint. `notebooks/01_data.ipynb` runs the tests and builds and checks the data, without training.

**Local or NYU HPC.**

```bash
git clone https://github.com/DishaShanbhag/frozen-world
cd frozen-world
pip install -r requirements.txt
python -m pytest tests                        # about 6 to 9 minutes on a laptop
python scripts/make_data.py --out data        # about 2 min on one CPU core
python -m frozen_world.train --memory 1 --aux 1 --train-file train_ret50 --seed 0
```

## Repository layout

<details>
<summary><b>Show the files and folders</b></summary>

```
frozen_world/        game simulator, renderer, dataset builder (Python package)
  config.py          all game settings
  game.py            physics, camera policies, visibility and reappearance labels
  render.py          states -> RGB frames (torch, runs on GPU), frames -> states
  dataset.py         matched training sets, splits, save/load, torch Dataset
  models.py          world model with memory on or off, the map and transformer memories, hidden-state head
  evaluate.py        reappearance events, outcome scoring, reference predictors
  train.py           training loop with checkpoints and resume, and the weighted loss
  report.py          tables, figures and replay GIFs from finished runs
  replay.py          replays: the real game next to each model, as GIFs and key-frame stills
  lookaway.py        look-away curves: candle returns by time out of view and burn rate
  buildup.py         error build-up: every grid run scored teacher forced and free-running, frame by frame
  cutoff.py          brightness cut-off check: every grid run, ball and candle, at cut-offs 0.4, 0.5 and 0.6
  freeze.py          freeze score: where a returning object is drawn, from true (0) to last seen (1), no cut-off
  knowledge.py       know or draw: what the memory holds at a return, and decoders retrained on a frozen memory
  probe.py           does the hidden-state head know where a hidden object is, even when the frame does not show it
  demo.py            the playable demo: one seed's models exported for the browser (ONNX), and the game settings
scripts/
  make_data.py       builds every dataset
  preview.py         GIF of clips with the full world shown above the camera view
  replay.py          builds the replays for one seed
  lookaway_curves.py scores every seed's saved models and draws the look-away figure
  error_buildup.py   scores every seed's grid runs both ways and draws the error build-up figure
  cutoff_check.py    scores every seed's grid runs at three brightness cut-offs
  map_frozen_clips.py the numbers of notebook 07 in one file, and its figure (no models or GPU needed)
  freeze_scores.py   freeze scores of every saved run, one file per run
  knowledge.py       probes every saved run and retrains the decoders of chosen ones
  why_it_freezes.py  the numbers of notebook 05 in one file, and its figure (no models or GPU needed)
  map_memory.py      the numbers of notebook 06 in one file, and its figure (no models or GPU needed)
  weighted_loss.py   the numbers of notebook 08 in one file, and its figure (no models or GPU needed)
  loss_analysis.py   hidden-state head probe, event galleries and the loss sweep, over a runs folder
  loss_followup.py   follow-up checks for the loss sweep (memory on, 50% return clips, aux 0 to 10)
  loss_figures.py    the loss figures and tables over every seed (results/loss_tables.md)
  export_demo.py     exports one seed's models into docs/play and checks them against PyTorch
  site.py            builds the results site in docs/
notebooks/
  01_data.ipynb      Colab: tests, data generation, checks, preview
  02_train_data_loss.ipynb   Colab: pilot, main grid, data and loss sweeps, results
  03_memory.ipynb    Colab: look-away curves, replays, error build-up and the cut-off check from the saved models
  04_freeze.ipynb    Colab: freeze scores, where each returning object is drawn between its true and last-seen state
  05_knowledge.ipynb Colab: does a model that draws nothing still know where the object is? Includes new training runs
  06_map_memory.ipynb Colab: map and transformer memories against the original one, and the 64 x 64 world
  07_map_frozen_clips.ipynb Colab: the map memory trained on return clips where nothing moves
  08_weighted_loss.ipynb Colab: a loss that counts what comes back into view ten times, with both memories
tests/               pytest checks for physics, labels, matching, rendering, scoring, replays, look-away curves, error build-up, the cut-off check, the site, and the browser game against the Python one (needs node; the page test needs Playwright)
results/             saved numbers (lookaway_curves.json, error_buildup.json, cutoffs.json, why_it_freezes.json, map_memory.json, map_frozen_clips.json, weighted_loss.json), loss_tables.md, seed1_loss/ and figures/
docs/                results site, served by GitHub Pages
  assets/            the replays shown on the site, and the pictures in this README
  play/              the playable demo: engine.js (the game, renderer and scoring), paint.js, play.js, the exported models; scene.js is the site's opening
```

</details>

## Ownership

| Name | Area | Seed | Built |
|---|---|---|---|
| Disha Shanbhag | Data | 0 | Game, datasets, model, training loop and scoring; why it freezes; the map memory |
| Krish Jani | Loss | 1 | Loss analysis: hidden-state probe, loss sweep checks, loss figures and tables |
| Shreyansh Saurabh | Memory | 2 | Look-away, replay and free-running analyses; the map memory on frozen clips; the weighted loss; results site and live game |

Each member trained the main grid with their own seed.

## References

- Ma et al. *Out of Sight, Out of Mind? Evaluating State Evolution in Video World Models.* [arXiv:2603.13215](https://arxiv.org/abs/2603.13215)
- Lu et al. *Current World Models Lack a Persistent State Core.* [arXiv:2606.20545](https://arxiv.org/abs/2606.20545)
- Lillemark et al. *Flow Equivariant World Models: Structured Memory for Dynamic Environments.* [arXiv:2601.01075](https://arxiv.org/abs/2601.01075)
- Gao et al. *Disentangling Propagation and Generation for Video Prediction.* [arXiv:1812.00452](https://arxiv.org/abs/1812.00452)
- Fang et al. *CAER: Causal Action Effect Reweighting for World Model Training.* [arXiv:2608.30897](https://arxiv.org/abs/2608.30897)
- Ballas et al. *Delving Deeper into Convolutional Networks for Learning Video Representations.* [arXiv:1511.06432](https://arxiv.org/abs/1511.06432)
- Loshchilov and Hutter. *Decoupled Weight Decay Regularization.* [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)
- Alain and Bengio. *Understanding intermediate layers using linear classifier probes.* [arXiv:1610.01644](https://arxiv.org/abs/1610.01644)
