# Loss analysis: seed 1 (main grid + loss sweep, trained on Kaggle)

The figures are not committed (PNG). Rebuild them with `python scripts/loss_analysis.py --runs <seed-1 runs> --data data --out results/seed1_loss`.

Made by `scripts/loss_analysis.py`. Probe on `test.npz`, 6000 clips, teacher forced.

## Loss sweep

Memory on, 50% return clips, test set, teacher forced. Mean ± std over seeds (std needs 2+ seeds). val hidden is the last validation hidden-state loss in the run's history.

| aux | object | seeds | correct % | frozen % | false alarm % | pixel MSE (x1e4) | val hidden |
|---|---|---|---|---|---|---|---|
| 0 | ball | 1 | 0.2 | 0.4 | 0.00 | 1.72 | 0.2739 |
| 0 | candle | 1 | 62.7 | 1.3 | 0.02 | 2.06 | 0.2739 |
| 0.1 | ball | 1 | 0.9 | 0.0 | 0.02 | 1.81 | 0.0378 |
| 0.1 | candle | 1 | 25.1 | 0.4 | 0.11 | 2.30 | 0.0378 |
| 1 | ball | 1 | 0.0 | 0.0 | 0.02 | 2.26 | 0.0375 |
| 1 | candle | 1 | 0.0 | 0.0 | 0.03 | 2.65 | 0.0375 |
| 10 | ball | 1 | 0.0 | 0.0 | 0.01 | 2.43 | 0.0378 |
| 10 | candle | 1 | 0.0 | 0.0 | 0.06 | 2.83 | 0.0378 |

![loss sweep](figures/loss_sweep.png)

## Hidden-state head while the object is hidden

Mean absolute error of the hidden-state head in pixels (head / frozen guess). *visible*: object fully on screen; *hidden*: fully off screen; *return*: first frame back after 4+ hidden frames (evaluate.find_events). Frames before the object was first shown are left out. With aux 0 the head is never trained, so its numbers are only a reference.

| run | aux | ball x vis | ball x hidden | ball x return | ball y hidden | ball y return | candle h vis | candle h hidden | candle h return |
|---|---|---|---|---|---|---|---|---|---|
| mem1_aux0_train_ret50_s1 | 0 | 39.54 / 0.64 | 40.62 / 9.19 | 39.02 / 10.89 | 18.50 / 6.36 | 18.66 / 7.24 | 7.39 / 0.26 | 5.43 / 4.85 | 4.93 / 6.23 |
| mem1_aux0p1_train_ret50_s1 | 0.1 | 2.02 / 0.64 | 3.41 / 9.19 | 3.97 / 10.89 | 1.36 / 6.36 | 1.15 / 7.24 | 0.69 / 0.26 | 1.38 / 4.85 | 1.63 / 6.23 |
| mem1_aux1_train_ret50_s1 | 1 | 1.92 / 0.64 | 3.04 / 9.19 | 3.21 / 10.89 | 1.27 / 6.36 | 1.08 / 7.24 | 0.72 / 0.26 | 1.46 / 4.85 | 1.69 / 6.23 |
| mem1_aux10_train_ret50_s1 | 10 | 1.77 / 0.64 | 2.97 / 9.19 | 3.10 / 10.89 | 1.34 / 6.36 | 1.13 / 7.24 | 0.74 / 0.26 | 1.43 / 4.85 | 1.69 / 6.23 |

Head against what was drawn, at scored returns. *head ok*: head within 2 px (ball: distance in x, y; candle: height). *knows, doesn't draw*: head ok but the drawn object is frozen or missing.

| run | aux | object | returns | correct (head ok) | frozen (head ok) | missing (head ok) | wrong (head ok) | knows, doesn't draw |
|---|---|---|---|---|---|---|---|---|
| mem1_aux0_train_ret50_s1 | 0 | ball | 544 | 1 (0) | 2 (0) | 524 (0) | 17 (0) | 0 (0.0%) |
| mem1_aux0_train_ret50_s1 | 0 | candle | 1138 | 713 (35) | 15 (2) | 410 (76) | 0 (0) | 78 (6.9%) |
| mem1_aux0p1_train_ret50_s1 | 0.1 | ball | 544 | 5 (2) | 0 (0) | 530 (174) | 9 (1) | 174 (32.0%) |
| mem1_aux0p1_train_ret50_s1 | 0.1 | candle | 1138 | 286 (202) | 5 (5) | 847 (427) | 0 (0) | 432 (38.0%) |
| mem1_aux1_train_ret50_s1 | 1 | ball | 544 | 0 (0) | 0 (0) | 544 (212) | 0 (0) | 212 (39.0%) |
| mem1_aux1_train_ret50_s1 | 1 | candle | 1138 | 0 (0) | 0 (0) | 1138 (616) | 0 (0) | 616 (54.1%) |
| mem1_aux10_train_ret50_s1 | 10 | ball | 544 | 0 (0) | 0 (0) | 543 (224) | 1 (0) | 224 (41.2%) |
| mem1_aux10_train_ret50_s1 | 10 | candle | 1138 | 0 (0) | 0 (0) | 1138 (661) | 0 (0) | 661 (58.1%) |

## Galleries

- [gallery_mem1_aux0_train_ret50_s1_candle.png](figures/gallery_mem1_aux0_train_ret50_s1_candle.png)
- [gallery_mem1_aux0_train_ret50_s1_ball.png](figures/gallery_mem1_aux0_train_ret50_s1_ball.png)
- [gallery_mem1_aux0p1_train_ret50_s1_candle.png](figures/gallery_mem1_aux0p1_train_ret50_s1_candle.png)
- [gallery_mem1_aux0p1_train_ret50_s1_ball.png](figures/gallery_mem1_aux0p1_train_ret50_s1_ball.png)
- [gallery_mem1_aux1_train_ret50_s1_candle.png](figures/gallery_mem1_aux1_train_ret50_s1_candle.png)
- [gallery_mem1_aux1_train_ret50_s1_ball.png](figures/gallery_mem1_aux1_train_ret50_s1_ball.png)
- [gallery_mem1_aux10_train_ret50_s1_candle.png](figures/gallery_mem1_aux10_train_ret50_s1_candle.png)
- [gallery_mem1_aux10_train_ret50_s1_ball.png](figures/gallery_mem1_aux10_train_ret50_s1_ball.png)
