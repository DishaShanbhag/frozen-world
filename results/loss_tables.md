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
