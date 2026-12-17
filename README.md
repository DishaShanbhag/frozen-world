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

## Planned layout

```
game/        2D game and clip generator
models/      short-window and recurrent networks
train/       training loop and losses
eval/        scoring and plots
demo/        playable demo
configs/     one config per run
results/     saved metrics and figures
```

## Setup and reproduction

To be added with the first working baseline: environment, commands, hyperparameters, and compute used.

## References

- Ma et al. *Out of Sight, Out of Mind? Evaluating State Evolution in Video World Models.* [arXiv:2603.13215](https://arxiv.org/abs/2603.13215)
- Lu et al. *Current World Models Lack a Persistent State Core.* [arXiv:2606.20545](https://arxiv.org/abs/2606.20545)
- *Flow Equivariant World Models: Memory for Partially Observed Dynamic Environments.* [arXiv:2601.01075](https://arxiv.org/abs/2601.01075)
