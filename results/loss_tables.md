# Loss figures: numbers behind each figure

All values are on `test/teacher_forced`, mean ± sample std (ddof=1) over the seeds listed. With one seed only the value is shown. Shares are % of return events (false alarm: % of off-screen frames).

## Seeds per setting

| setting | seeds |
|---|---|
| `knowledge.json:mem0_aux0_train_ret00_s*` | 0, 2 |
| `knowledge.json:mem0_aux0_train_ret50_s*` | 0, 1, 2 |
| `knowledge.json:mem0_aux0_train_ret50_s*_reach_redraw` | 0, 1, 2 |
| `knowledge.json:mem0_aux0_train_ret50_s*_redraw` | 0, 1, 2 |
| `knowledge.json:mem0_aux1_train_ret00_s*` | 0, 2 |
| `knowledge.json:mem0_aux1_train_ret50_s*` | 0, 2 |
| `knowledge.json:mem1_aux0_train_ret00_s*` | 0, 1, 2 |
| `knowledge.json:mem1_aux0_train_ret00_s*_reach_redraw` | 0, 1, 2 |
| `knowledge.json:mem1_aux0_train_ret00_s*_redraw` | 0, 1, 2 |
| `knowledge.json:mem1_aux0_train_ret05_s*` | 0, 2 |
| `knowledge.json:mem1_aux0_train_ret25_s*` | 0, 2 |
| `knowledge.json:mem1_aux0_train_ret50_s*` | 0, 1, 2 |
| `knowledge.json:mem1_aux0_train_ret50_s*_reach_redraw` | 0, 1, 2 |
| `knowledge.json:mem1_aux0_train_ret50_s*_redraw` | 0, 1, 2 |
| `knowledge.json:mem1_aux0p1_train_ret50_s*` | 0, 2 |
| `knowledge.json:mem1_aux10_train_ret50_s*` | 0, 2 |
| `knowledge.json:mem1_aux1_train_ret00_s*` | 0, 2 |
| `knowledge.json:mem1_aux1_train_ret50_s*` | 0, 1, 2 |
| `knowledge.json:mem1_aux1_train_ret50_s*_reach_redraw` | 0, 1, 2 |
| `knowledge.json:mem1_aux1_train_ret50_s*_redraw` | 0, 1, 2 |
| `knowledge.json:runs_reach/mem0_aux1_train_ret50_reach_s*` | 0, 1, 2 |
| `knowledge.json:runs_reach/mem1_aux0_train_ret50_reach_s*` | 0, 1, 2 |
| `knowledge.json:runs_reach/mem1_aux1_train_ret50_reach_s*` | 0, 1, 2 |
| `knowledge.json:runs_still/mem1_aux0_train_still50_s*` | 0, 1, 2 |
| `runs/mem0_aux0_train_ret00_s*` | 0, 1, 2 |
| `runs/mem0_aux0_train_ret50_s*` | 0, 1, 2 |
| `runs/mem0_aux1_train_ret00_s*` | 0, 1, 2 |
| `runs/mem0_aux1_train_ret50_s*` | 0, 1, 2 |
| `runs/mem1_aux0_train_ret00_s*` | 0, 1, 2 |
| `runs/mem1_aux0_train_ret05_s*` | 0, 2 |
| `runs/mem1_aux0_train_ret25_s*` | 0, 2 |
| `runs/mem1_aux0_train_ret50_s*` | 0, 1, 2 |
| `runs/mem1_aux0p1_train_ret50_s*` | 0, 1, 2 |
| `runs/mem1_aux10_train_ret50_s*` | 0, 1, 2 |
| `runs/mem1_aux1_train_ret00_s*` | 0, 1, 2 |
| `runs/mem1_aux1_train_ret50_s*` | 0, 1, 2 |
| `runs_reach/mem0_aux1_train_ret50_reach_s*` | 0, 1, 2 |
| `runs_reach/mem1_aux0_train_ret50_reach_s*` | 0, 1, 2 |
| `runs_reach/mem1_aux1_train_ret50_reach_s*` | 0, 1, 2 |
| `runs_redraw/mem0_aux0_train_ret50_s*` | 0, 1, 2 |
| `runs_redraw/mem0_aux0_train_ret50_s*_reach` | 0, 1, 2 |
| `runs_redraw/mem1_aux0_train_ret00_s*` | 0, 1, 2 |
| `runs_redraw/mem1_aux0_train_ret00_s*_reach` | 0, 1, 2 |
| `runs_redraw/mem1_aux0_train_ret50_s*` | 0, 1, 2 |
| `runs_redraw/mem1_aux0_train_ret50_s*_reach` | 0, 1, 2 |
| `runs_redraw/mem1_aux1_train_ret50_s*` | 0, 1, 2 |
| `runs_redraw/mem1_aux1_train_ret50_s*_reach` | 0, 1, 2 |
| `runs_still/mem1_aux0_train_still50_s*` | 0, 1, 2 |

## fig_loss_sweep

Memory on, 50% return clips, plain runs (`report.loss_sweep_rows`).

| object | aux | seeds | % correct | % missing | % frozen | % false alarm |
|---|---|---|---|---|---|---|
| candle | 0 | 0, 1, 2 | 58.6 ± 10.4 | 40.2 ± 10.9 | 1.2 ± 0.5 | 0.03 ± 0.01 |
| candle | 0.1 | 0, 1, 2 | 21.7 ± 6.0 | 77.9 ± 6.2 | 0.3 ± 0.2 | 0.08 ± 0.02 |
| candle | 1 | 0, 1, 2 | 0.1 ± 0.1 | 99.9 ± 0.1 | 0.0 ± 0.0 | 0.04 ± 0.02 |
| candle | 10 | 0, 1, 2 | 0.0 ± 0.1 | 100.0 ± 0.1 | 0.0 ± 0.0 | 0.06 ± 0.02 |
| ball | 0 | 0, 1, 2 | 0.1 ± 0.1 | 97.7 ± 1.2 | 0.1 ± 0.2 | 0.00 ± 0.00 |
| ball | 0.1 | 0, 1, 2 | 1.0 ± 0.4 | 98.1 ± 0.6 | 0.0 ± 0.0 | 0.02 ± 0.00 |
| ball | 1 | 0, 1, 2 | 0.0 ± 0.0 | 99.9 ± 0.1 | 0.0 ± 0.0 | 0.02 ± 0.00 |
| ball | 10 | 0, 1, 2 | 0.0 ± 0.0 | 99.9 ± 0.1 | 0.0 ± 0.0 | 0.01 ± 0.01 |

## fig_knows_vs_draws

Candle, memory on, 50% return clips. From `knowledge.json`: probe = median px error of a linear probe on the memory; last seen / constant = the two reference guesses; % correct / % missing = what the decoder draws.

| group | seeds | probe px | last seen px | constant px | % drawn correct | % missing |
|---|---|---|---|---|---|---|
| aux 0 | 0, 1, 2 | 1.4 ± 0.0 | 5.8 ± 0.0 | 3.2 ± 0.0 | 58.6 ± 10.3 | 40.3 ± 10.7 |
| aux 1 | 0, 1, 2 | 1.5 ± 0.1 | 5.8 ± 0.0 | 3.2 ± 0.0 | 0.1 ± 0.1 | 99.9 ± 0.1 |
| aux 1 + reach redraw | 0, 1, 2 | 1.5 ± 0.1 | 5.8 ± 0.0 | 3.2 ± 0.0 | 0.5 ± 0.4 | 99.5 ± 0.4 |
| aux 1 trained with reach | 0, 1, 2 | 1.5 ± 0.1 | 5.8 ± 0.0 | 3.2 ± 0.0 | 4.4 ± 4.4 | 95.4 ± 4.7 |

Keys used: aux 0: `mem1_aux0_train_ret50_s0`, `mem1_aux0_train_ret50_s1`, `mem1_aux0_train_ret50_s2`; aux 1: `mem1_aux1_train_ret50_s0`, `mem1_aux1_train_ret50_s1`, `mem1_aux1_train_ret50_s2`; aux 1 + reach redraw: `mem1_aux1_train_ret50_s0_reach_redraw`, `mem1_aux1_train_ret50_s1_reach_redraw`, `mem1_aux1_train_ret50_s2_reach_redraw`; aux 1 trained with reach: `runs_reach/mem1_aux1_train_ret50_reach_s0`, `runs_reach/mem1_aux1_train_ret50_reach_s1`, `runs_reach/mem1_aux1_train_ret50_reach_s2`

## fig_gallery_candle

Seed 1, test set (1000 clips), teacher forced. aux 1 run draws nothing ('missing') on 196 of 196 candle return events; 131 candidates (also aux 0 = correct), 3 picked with `numpy.random.default_rng(0)`.

| event | clip | t | gap | aux 0 outcome | aux 1 outcome |
|---|---|---|---|---|---|
| 1 | 526 | 20 | 15 | correct | missing |
| 2 | 691 | 17 | 7 | correct | missing |
| 3 | 887 | 52 | 23 | correct | missing |

## Main grid, teacher forced

Test set, `test/teacher_forced`, plain runs (no reach, gru memory). Memory {on, off} × aux {0, 1} × return clips in training {0%, 50%}.

| object | memory | aux | returns | seeds | % correct | % missing | % frozen | % false alarm |
|---|---|---|---|---|---|---|---|---|
| candle | on | 0 | 0% | 0, 1, 2 | 1.4 ± 0.5 | 98.6 ± 0.5 | 0.1 ± 0.1 | 0.02 ± 0.01 |
| candle | on | 0 | 50% | 0, 1, 2 | 58.6 ± 10.4 | 40.2 ± 10.9 | 1.2 ± 0.5 | 0.03 ± 0.01 |
| candle | on | 1 | 0% | 0, 1, 2 | 0.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.01 ± 0.01 |
| candle | on | 1 | 50% | 0, 1, 2 | 0.1 ± 0.1 | 99.9 ± 0.1 | 0.0 ± 0.0 | 0.04 ± 0.02 |
| candle | off | 0 | 0% | 0, 1, 2 | 0.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.01 ± 0.00 |
| candle | off | 0 | 50% | 0, 1, 2 | 0.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.02 ± 0.00 |
| candle | off | 1 | 0% | 0, 1, 2 | 0.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.04 ± 0.00 |
| candle | off | 1 | 50% | 0, 1, 2 | 0.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.04 ± 0.00 |
| ball | on | 0 | 0% | 0, 1, 2 | 0.0 ± 0.0 | 99.9 ± 0.1 | 0.0 ± 0.0 | 0.00 ± 0.00 |
| ball | on | 0 | 50% | 0, 1, 2 | 0.1 ± 0.1 | 97.7 ± 1.2 | 0.1 ± 0.2 | 0.00 ± 0.00 |
| ball | on | 1 | 0% | 0, 1, 2 | 0.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.02 ± 0.00 |
| ball | on | 1 | 50% | 0, 1, 2 | 0.0 ± 0.0 | 99.9 ± 0.1 | 0.0 ± 0.0 | 0.02 ± 0.00 |
| ball | off | 0 | 0% | 0, 1, 2 | 0.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.01 ± 0.00 |
| ball | off | 0 | 50% | 0, 1, 2 | 0.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.01 ± 0.00 |
| ball | off | 1 | 0% | 0, 1, 2 | 0.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.03 ± 0.00 |
| ball | off | 1 | 50% | 0, 1, 2 | 0.0 ± 0.0 | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.01 ± 0.00 |

## Main grid and aux sweep, free running

Test set, `test/rollout` (the model runs on its own predictions after the context frames). The 8 main-grid settings plus aux 0.1 and 10 with memory on and 50% return clips.

| object | memory | aux | returns | seeds | % correct | % missing | % frozen | % false alarm |
|---|---|---|---|---|---|---|---|---|
| candle | on | 0 | 0% | 0, 1, 2 | 1.5 ± 0.7 | 97.5 ± 0.9 | 0.0 ± 0.1 | 0.13 ± 0.05 |
| candle | on | 0 | 50% | 0, 1, 2 | 33.7 ± 11.0 | 58.8 ± 13.9 | 1.8 ± 0.9 | 0.16 ± 0.08 |
| candle | on | 1 | 0% | 0, 1, 2 | 0.1 ± 0.1 | 99.2 ± 0.9 | 0.0 ± 0.0 | 3.41 ± 2.84 |
| candle | on | 1 | 50% | 0, 1, 2 | 0.1 ± 0.1 | 97.4 ± 1.4 | 0.0 ± 0.0 | 2.31 ± 1.93 |
| candle | off | 0 | 0% | 0, 1, 2 | 0.0 ± 0.0 | 99.9 ± 0.2 | 0.0 ± 0.0 | 0.70 ± 0.98 |
| candle | off | 0 | 50% | 0, 1, 2 | 0.1 ± 0.1 | 99.6 ± 0.4 | 0.0 ± 0.0 | 1.24 ± 0.76 |
| candle | off | 1 | 0% | 0, 1, 2 | 0.1 ± 0.1 | 98.8 ± 0.9 | 0.0 ± 0.0 | 8.59 ± 5.17 |
| candle | off | 1 | 50% | 0, 1, 2 | 0.3 ± 0.3 | 97.3 ± 1.3 | 0.0 ± 0.1 | 12.15 ± 3.23 |
| candle | on | 0.1 | 50% | 0, 1, 2 | 7.3 ± 1.4 | 86.8 ± 2.5 | 0.7 ± 0.5 | 0.29 ± 0.04 |
| candle | on | 10 | 50% | 0, 1, 2 | 0.1 ± 0.1 | 94.1 ± 4.0 | 0.0 ± 0.0 | 11.37 ± 6.88 |
| ball | on | 0 | 0% | 0, 1, 2 | 0.3 ± 0.2 | 79.2 ± 3.3 | 1.1 ± 0.3 | 24.73 ± 0.59 |
| ball | on | 0 | 50% | 0, 1, 2 | 0.6 ± 0.7 | 82.5 ± 3.9 | 0.9 ± 0.3 | 26.09 ± 0.88 |
| ball | on | 1 | 0% | 0, 1, 2 | 0.4 ± 0.2 | 84.4 ± 2.3 | 0.7 ± 0.2 | 36.23 ± 1.23 |
| ball | on | 1 | 50% | 0, 1, 2 | 0.6 ± 0.3 | 84.3 ± 3.6 | 1.0 ± 0.1 | 39.84 ± 2.81 |
| ball | off | 0 | 0% | 0, 1, 2 | 0.1 ± 0.1 | 90.5 ± 0.8 | 0.6 ± 0.1 | 47.88 ± 1.25 |
| ball | off | 0 | 50% | 0, 1, 2 | 0.1 ± 0.1 | 87.5 ± 0.6 | 1.5 ± 1.0 | 55.25 ± 4.23 |
| ball | off | 1 | 0% | 0, 1, 2 | 0.0 ± 0.0 | 89.1 ± 1.5 | 1.4 ± 0.7 | 43.20 ± 2.71 |
| ball | off | 1 | 50% | 0, 1, 2 | 0.1 ± 0.1 | 87.2 ± 2.0 | 1.3 ± 0.2 | 44.73 ± 1.66 |
| ball | on | 0.1 | 50% | 0, 1, 2 | 1.2 ± 0.1 | 77.8 ± 1.1 | 1.4 ± 0.6 | 31.12 ± 2.06 |
| ball | on | 10 | 50% | 0, 1, 2 | 0.1 ± 0.1 | 83.6 ± 0.5 | 1.0 ± 0.2 | 40.54 ± 2.75 |

## Pixel MSE per channel

Memory on, 50% return clips. Mean squared error per pixel of each rendered channel, × 1e4, on the test set.

| aux | seeds | ball (TF) | candle (TF) | scenery (TF) | ball (rollout) | candle (rollout) | scenery (rollout) |
|---|---|---|---|---|---|---|---|
| 0 | 0, 1, 2 | 1.74 ± 0.01 | 2.09 ± 0.05 | 0.18 ± 0.01 | 50.06 ± 0.92 | 18.73 ± 0.64 | 107.99 ± 23.24 |
| 0.1 | 0, 1, 2 | 1.85 ± 0.04 | 2.31 ± 0.03 | 0.30 ± 0.01 | 51.51 ± 1.30 | 20.70 ± 0.08 | 92.89 ± 19.72 |
| 1 | 0, 1, 2 | 2.20 ± 0.06 | 2.65 ± 0.06 | 0.59 ± 0.05 | 56.82 ± 0.89 | 23.73 ± 1.06 | 64.45 ± 1.97 |
| 10 | 0, 1, 2 | 2.33 ± 0.12 | 2.82 ± 0.08 | 0.94 ± 0.11 | 56.25 ± 1.42 | 32.75 ± 5.39 | 35.43 ± 3.38 |

TF: teacher forced (`test/teacher_forced`); rollout: free running (`test/rollout`).
