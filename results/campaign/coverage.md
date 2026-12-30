# Coverage, traversal and parameter transfer

[Protocol](../../docs/coverage-transfer.md) / [Registration](coverage.json) / [Previous rounds](scale.md) / [Feedback](https://github.com/sidagarwal-labs/portfolio/issues/177)

42 of 42 starts used, including the previous phase and continuations. Results below are from independently replayed jobs.

## Does coverage change the value of looping?

H21: **inconclusive**. Three-minus-five loss gap: +0.00495 at 0%, +0.00029 at 25%. Change (0% minus 25%): +0.00466 nats/token; 3/5 pairs support the prediction.

Frozen predictions vs. a mix-blind constant (+0.00262 nats/token):
- Round 75: +0.00396. Measured +0.01580; absolute errors: coverage 0.01184, constant 0.01318.
- Round 76: +0.00238. Measured -0.00085; absolute errors: coverage 0.00323, constant 0.00346.
- Round 78: +0.00396. Unscored.
- Round 79: +0.00396. Unscored.
- Round 80: +0.00396. Measured +0.00936; absolute errors: coverage 0.00540, constant 0.00674.

Coverage beat the constant on 3/5 targets (3 scored). Transfer criterion not met.

## Round 73: 8-digit addition: 0% targeted draws, width 128, 1/3/5 passes

Fixed learning rate 0.001. Total training 1.156 h; job time 1.204 h, excluding test scoring.

- Three passes: middle `ABCBCBCD`, width 128, 796,685 parameters, 24,000 updates, 1,536,000 draws (0% targeted), 0.406 PFLOPs.
- Five passes: middle `ABCBCBCBCBCD`, width 128, 796,685 parameters, 16,000 updates, 1,024,000 draws (0% targeted), 0.405 PFLOPs.
- One pass: middle `ABCD`, width 128, 796,685 parameters, 48,000 updates, 3,072,000 draws (0% targeted), 0.406 PFLOPs.

| Model | Hard test accuracy | Token loss | Learned | Mean wall s |
| --- | ---: | ---: | ---: | ---: |
| Three passes | 74.64% | 0.139410 | 5/5 | 229.1 |
| Five passes | 68.39% | 0.134462 | 5/5 | 225.9 |
| One pass | 85.12% | 0.057186 | 5/5 | 259.1 |

**inconclusive.** Three minus five loss (nats/token): +0.00495; unadjusted paired 95% interval [-0.20339, +0.21329].

Mean training draws per seed (targeted / all hard / fully traversed hard):
- 3 passes: 0 / 97,416.2 / 41,450.8.
- 5 passes: 0 / 64,857.8 / 27,589.0.
- 1 passes: 0 / 194,348.8 / 82,697.6.

C95: median estimated training TFLOPs (seeds reaching / 5). Repeat requires two consecutive checks; `>` means the median was not reached.

| Carry length (active n) | Passes | Active C95 | Active repeat | All possible C95 |
| --- | --- | --- | --- | --- |
| 2 (93) | 3 | 212.9 (5/5) | 212.9 (5/5) | 202.8 (5/5) |
| 2 (93) | 5 | 202.7 (5/5) | 223.0 (5/5) | 223.0 (5/5) |
| 2 (93) | 1 | 111.6 (5/5) | 111.6 (5/5) | 111.6 (5/5) |
| 3 (79) | 3 | 253.5 (5/5) | 324.4 (4/5) | 304.2 (5/5) |
| 3 (79) | 5 | 263.5 (4/5) | 314.2 (4/5) | 273.7 (4/5) |
| 3 (79) | 1 | 131.9 (4/5) | 172.5 (4/5) | 152.2 (4/5) |
| 4 (92) | 3 | 334.6 (4/5) | 385.3 (3/5) | >405.6 (2/5) |
| 4 (92) | 5 | 344.6 (3/5) | >405.4 (1/5) | >405.4 (2/5) |
| 4 (92) | 1 | 253.7 (4/5) | 345.1 (4/5) | 243.6 (4/5) |
| 5 (74) | 3 | 405.6 (3/5) | >405.6 (1/5) | >405.6 (1/5) |
| 5 (74) | 5 | >405.4 (2/5) | >405.4 (0/5) | >405.4 (1/5) |
| 5 (74) | 1 | 253.7 (4/5) | >406.0 (2/5) | 365.4 (4/5) |
| 6 (71) | 3 | >405.6 (1/5) | >405.6 (1/5) | >405.6 (1/5) |
| 6 (71) | 5 | >405.4 (2/5) | >405.4 (0/5) | >405.4 (0/5) |
| 6 (71) | 1 | >406.0 (2/5) | >406.0 (1/5) | >406.0 (1/5) |
| 7 (63) | 3 | 385.3 (3/5) | >405.6 (1/5) | >405.6 (1/5) |
| 7 (63) | 5 | >405.4 (1/5) | >405.4 (0/5) | >405.4 (0/5) |
| 7 (63) | 1 | 314.6 (3/5) | >406.0 (1/5) | >406.0 (1/5) |

[Plan](round-73/plan.json) / [Pilots](round-73/selection.json) / [Per-seed evidence](round-73/complete.json)

## Round 74: 8-digit addition: 25% targeted draws, width 128, 1/3/5 passes

Fixed learning rate 0.001. Total training 1.034 h; job time 1.072 h, excluding test scoring.

- Three passes: middle `ABCBCBCD`, width 128, 796,685 parameters, 24,000 updates, 1,536,000 draws (25% targeted), 0.406 PFLOPs.
- Five passes: middle `ABCBCBCBCBCD`, width 128, 796,685 parameters, 16,000 updates, 1,024,000 draws (25% targeted), 0.405 PFLOPs.
- One pass: middle `ABCD`, width 128, 796,685 parameters, 48,000 updates, 3,072,000 draws (25% targeted), 0.406 PFLOPs.

| Model | Hard test accuracy | Token loss | Learned | Mean wall s |
| --- | ---: | ---: | ---: | ---: |
| Three passes | 99.94% | 0.000302 | 5/5 | 209.8 |
| Five passes | 100.00% | 0.000016 | 5/5 | 203.7 |
| One pass | 99.89% | 0.000403 | 5/5 | 229.8 |

**inconclusive.** Three minus five loss (nats/token): +0.00029; unadjusted paired 95% interval [-0.00033, +0.00090].

Mean training draws per seed (targeted / all hard / fully traversed hard):
- 3 passes: 384,000 / 457,086.4 / 170,490.2.
- 5 passes: 256,000 / 304,588.8 / 113,709.2.
- 1 passes: 768,000 / 913,773.0 / 340,805.0.

C95: median estimated training TFLOPs (seeds reaching / 5). Repeat requires two consecutive checks; `>` means the median was not reached.

| Carry length (active n) | Passes | Active C95 | Active repeat | All possible C95 |
| --- | --- | --- | --- | --- |
| 2 (93) | 3 | 121.7 (5/5) | 141.9 (5/5) | 121.7 (5/5) |
| 2 (93) | 5 | 172.3 (5/5) | 172.3 (5/5) | 141.9 (5/5) |
| 2 (93) | 1 | 60.9 (5/5) | 81.2 (5/5) | 81.2 (5/5) |
| 3 (79) | 3 | 152.1 (5/5) | 152.1 (5/5) | 141.9 (5/5) |
| 3 (79) | 5 | 162.2 (5/5) | 162.2 (5/5) | 152.0 (5/5) |
| 3 (79) | 1 | 71.0 (5/5) | 71.0 (5/5) | 81.2 (5/5) |
| 4 (92) | 3 | 172.4 (5/5) | 172.4 (5/5) | 152.1 (5/5) |
| 4 (92) | 5 | 162.2 (5/5) | 172.3 (5/5) | 162.2 (5/5) |
| 4 (92) | 1 | 71.0 (5/5) | 71.0 (5/5) | 81.2 (5/5) |
| 5 (74) | 3 | 131.8 (5/5) | 172.4 (5/5) | 131.8 (5/5) |
| 5 (74) | 5 | 162.2 (5/5) | 162.2 (5/5) | 162.2 (5/5) |
| 5 (74) | 1 | 71.0 (5/5) | 71.0 (5/5) | 81.2 (5/5) |
| 6 (71) | 3 | 111.5 (5/5) | 121.7 (5/5) | 121.7 (5/5) |
| 6 (71) | 5 | 121.6 (5/5) | 131.8 (5/5) | 121.6 (5/5) |
| 6 (71) | 1 | 71.0 (5/5) | 71.0 (5/5) | 71.0 (5/5) |
| 7 (63) | 3 | 81.1 (5/5) | 111.5 (5/5) | 101.4 (5/5) |
| 7 (63) | 5 | 91.2 (5/5) | 101.4 (5/5) | 101.4 (5/5) |
| 7 (63) | 1 | 50.7 (5/5) | 50.7 (5/5) | 60.9 (5/5) |

[Plan](round-74/plan.json) / [Pilots](round-74/selection.json) / [Per-seed evidence](round-74/complete.json)

## Round 75: 8-digit addition: 1% targeted draws, width 128, 1/3/5 passes

Fixed learning rate 0.001. Total training 1.034 h; job time 1.072 h, excluding test scoring.

- Three passes: middle `ABCBCBCD`, width 128, 796,685 parameters, 24,000 updates, 1,536,000 draws (1% targeted), 0.406 PFLOPs.
- Five passes: middle `ABCBCBCBCBCD`, width 128, 796,685 parameters, 16,000 updates, 1,024,000 draws (1% targeted), 0.405 PFLOPs.
- One pass: middle `ABCD`, width 128, 796,685 parameters, 48,000 updates, 3,072,000 draws (1% targeted), 0.406 PFLOPs.

| Model | Hard test accuracy | Token loss | Learned | Mean wall s |
| --- | ---: | ---: | ---: | ---: |
| Three passes | 90.72% | 0.023298 | 5/5 | 209.8 |
| Five passes | 97.18% | 0.007497 | 5/5 | 203.6 |
| One pass | 99.95% | 0.000359 | 5/5 | 229.7 |

**inconclusive.** Three minus five loss (nats/token): +0.01580; unadjusted paired 95% interval [-0.03319, +0.06480].

Mean training draws per seed (targeted / all hard / fully traversed hard):
- 3 passes: 15,360 / 111,816.6 / 46,620.4.
- 5 passes: 10,240 / 74,465.4 / 31,024.4.
- 1 passes: 30,720 / 223,121.2 / 93,009.8.

C95: median estimated training TFLOPs (seeds reaching / 5). Repeat requires two consecutive checks; `>` means the median was not reached.

| Carry length (active n) | Passes | Active C95 | Active repeat | All possible C95 |
| --- | --- | --- | --- | --- |
| 2 (93) | 3 | 172.4 (5/5) | 202.8 (5/5) | 152.1 (5/5) |
| 2 (93) | 5 | 192.6 (5/5) | 192.6 (5/5) | 192.6 (5/5) |
| 2 (93) | 1 | 101.5 (5/5) | 101.5 (5/5) | 101.5 (5/5) |
| 3 (79) | 3 | 273.7 (4/5) | 273.7 (3/5) | 294.0 (4/5) |
| 3 (79) | 5 | 243.2 (5/5) | 283.8 (5/5) | 253.4 (5/5) |
| 3 (79) | 1 | 142.1 (5/5) | 172.5 (5/5) | 111.6 (5/5) |
| 4 (92) | 3 | 354.9 (4/5) | 354.9 (3/5) | 304.2 (3/5) |
| 4 (92) | 5 | 283.8 (5/5) | 283.8 (4/5) | 283.8 (4/5) |
| 4 (92) | 1 | 192.8 (5/5) | 213.1 (5/5) | 142.1 (5/5) |
| 5 (74) | 3 | 354.9 (3/5) | 375.1 (3/5) | 354.9 (3/5) |
| 5 (74) | 5 | 324.3 (5/5) | 354.7 (5/5) | 314.2 (5/5) |
| 5 (74) | 1 | 192.8 (5/5) | 192.8 (5/5) | 172.5 (5/5) |
| 6 (71) | 3 | 334.6 (3/5) | 334.6 (3/5) | 304.2 (3/5) |
| 6 (71) | 5 | 283.8 (5/5) | 314.2 (4/5) | 283.8 (4/5) |
| 6 (71) | 1 | 192.8 (5/5) | 192.8 (5/5) | 172.5 (5/5) |
| 7 (63) | 3 | 253.5 (5/5) | 253.5 (4/5) | 263.6 (4/5) |
| 7 (63) | 5 | 212.8 (5/5) | 283.8 (5/5) | 263.5 (5/5) |
| 7 (63) | 1 | 142.1 (5/5) | 172.5 (5/5) | 131.9 (5/5) |

[Plan](round-75/plan.json) / [Pilots](round-75/selection.json) / [Per-seed evidence](round-75/complete.json)

## Round 76: 8-digit addition: 5% targeted draws, width 128, 1/3/5 passes

Fixed learning rate 0.001. Total training 1.034 h; job time 1.072 h, excluding test scoring.

- Three passes: middle `ABCBCBCD`, width 128, 796,685 parameters, 24,000 updates, 1,536,000 draws (5% targeted), 0.406 PFLOPs.
- Five passes: middle `ABCBCBCBCBCD`, width 128, 796,685 parameters, 16,000 updates, 1,024,000 draws (5% targeted), 0.405 PFLOPs.
- One pass: middle `ABCD`, width 128, 796,685 parameters, 48,000 updates, 3,072,000 draws (5% targeted), 0.406 PFLOPs.

| Model | Hard test accuracy | Token loss | Learned | Mean wall s |
| --- | ---: | ---: | ---: | ---: |
| Three passes | 99.88% | 0.000478 | 5/5 | 209.8 |
| Five passes | 99.71% | 0.001327 | 5/5 | 203.7 |
| One pass | 100.00% | 0.000021 | 5/5 | 229.5 |

**inconclusive.** Three minus five loss (nats/token): -0.00085; unadjusted paired 95% interval [-0.00434, +0.00264].

Mean training draws per seed (targeted / all hard / fully traversed hard):
- 3 passes: 76,800 / 169,369.2 / 67,223.0.
- 5 passes: 51,200 / 112,835.6 / 44,778.8.
- 1 passes: 153,600 / 338,273.4 / 134,422.2.

C95: median estimated training TFLOPs (seeds reaching / 5). Repeat requires two consecutive checks; `>` means the median was not reached.

| Carry length (active n) | Passes | Active C95 | Active repeat | All possible C95 |
| --- | --- | --- | --- | --- |
| 2 (93) | 3 | 172.4 (5/5) | 182.5 (5/5) | 182.5 (5/5) |
| 2 (93) | 5 | 141.9 (5/5) | 172.3 (5/5) | 131.8 (5/5) |
| 2 (93) | 1 | 91.3 (5/5) | 91.3 (5/5) | 91.3 (5/5) |
| 3 (79) | 3 | 212.9 (5/5) | 243.3 (5/5) | 223.1 (5/5) |
| 3 (79) | 5 | 172.3 (5/5) | 182.4 (5/5) | 182.4 (5/5) |
| 3 (79) | 1 | 91.3 (5/5) | 111.6 (5/5) | 111.6 (5/5) |
| 4 (92) | 3 | 212.9 (5/5) | 243.3 (5/5) | 223.1 (5/5) |
| 4 (92) | 5 | 172.3 (5/5) | 223.0 (4/5) | 212.8 (5/5) |
| 4 (92) | 1 | 111.6 (5/5) | 111.6 (5/5) | 111.6 (5/5) |
| 5 (74) | 3 | 212.9 (5/5) | 243.3 (5/5) | 223.1 (5/5) |
| 5 (74) | 5 | 172.3 (5/5) | 253.4 (5/5) | 202.7 (5/5) |
| 5 (74) | 1 | 91.3 (5/5) | 111.6 (5/5) | 111.6 (5/5) |
| 6 (71) | 3 | 212.9 (5/5) | 233.2 (5/5) | 192.6 (5/5) |
| 6 (71) | 5 | 182.4 (5/5) | 223.0 (5/5) | 182.4 (5/5) |
| 6 (71) | 1 | 101.5 (5/5) | 111.6 (5/5) | 101.5 (5/5) |
| 7 (63) | 3 | 121.7 (5/5) | 152.1 (5/5) | 162.2 (5/5) |
| 7 (63) | 5 | 162.2 (5/5) | 162.2 (5/5) | 172.3 (5/5) |
| 7 (63) | 1 | 81.2 (5/5) | 81.2 (5/5) | 91.3 (5/5) |

[Plan](round-76/plan.json) / [Pilots](round-76/selection.json) / [Per-seed evidence](round-76/complete.json)

## Round 77: 32-node pointer chasing: untied, looped and written paths

Fixed learning rate 0.001. Total training 0.202 h; job time 0.205 h, excluding test scoring.

- Eight untied: whole `ABCDEFGH`, width 128, 1,595,941 parameters, 24,500 updates, 1,568,000 draws (direct endpoint), 0.527 PFLOPs.
- Looped: middle `ABCBCBCD`, width 128, 802,853 parameters, 24,500 updates, 1,568,000 draws (direct endpoint), 0.527 PFLOPs.
- Written: whole `ABCD`, width 128, 802,853 parameters, 34,000 updates, 2,176,000 draws (written path), 0.538 PFLOPs.

**learning-limited**. Validation pilots only; no held-out claim.

[Plan](round-77/plan.json) / [Pilots](round-77/selection.json) / [Per-seed evidence](round-77/complete.json)

## Round 78: 12-digit addition: 1% targeted draws, width 128, 1/3/5 passes

Fixed learning rate 0.0003. Total training 0.151 h; job time 0.157 h, excluding test scoring.

- Three passes: middle `ABCBCBCD`, width 128, 796,685 parameters, 16,800 updates, 1,075,200 draws (1% targeted), 0.416 PFLOPs.
- Five passes: middle `ABCBCBCBCBCD`, width 128, 796,685 parameters, 11,200 updates, 716,800 draws (1% targeted), 0.416 PFLOPs.
- One pass: middle `ABCD`, width 128, 796,685 parameters, 33,600 updates, 2,150,400 draws (1% targeted), 0.417 PFLOPs.

**learning-limited**. Validation pilots only; no held-out claim.

[Plan](round-78/plan.json) / [Pilots](round-78/selection.json) / [Per-seed evidence](round-78/complete.json)

## Round 79: 12-digit addition: 1% targeted draws, width 180, 1/3/5 passes

Fixed learning rate 0.0003. Total training 0.248 h; job time 0.256 h, excluding test scoring.

- Three passes: middle `ABCBCBCD`, width 180, 1,569,613 parameters, 16,800 updates, 1,075,200 draws (1% targeted), 0.811 PFLOPs.
- Five passes: middle `ABCBCBCBCBCD`, width 180, 1,569,613 parameters, 11,200 updates, 716,800 draws (1% targeted), 0.811 PFLOPs.
- One pass: middle `ABCD`, width 180, 1,569,613 parameters, 33,600 updates, 2,150,400 draws (1% targeted), 0.812 PFLOPs.

**learning-limited**. Validation pilots only; no held-out claim.

[Plan](round-79/plan.json) / [Pilots](round-79/selection.json) / [Per-seed evidence](round-79/complete.json)

## Round 80: 12-digit addition: 1% targeted draws, width 256, 1/3/5 passes

Fixed learning rate 0.0003. Total training 2.382 h; job time 2.450 h, excluding test scoring.

- Three passes: middle `ABCBCBCD`, width 256, 3,166,221 parameters, 16,800 updates, 1,075,200 draws (1% targeted), 1.624 PFLOPs.
- Five passes: middle `ABCBCBCBCBCD`, width 256, 3,166,221 parameters, 11,200 updates, 716,800 draws (1% targeted), 1.624 PFLOPs.
- One pass: middle `ABCD`, width 256, 3,166,221 parameters, 33,600 updates, 2,150,400 draws (1% targeted), 1.625 PFLOPs.

| Model | Hard test accuracy | Token loss | Learned | Mean wall s |
| --- | ---: | ---: | ---: | ---: |
| Three passes | 70.62% | 0.079276 | 4/5 | 488.7 |
| Five passes | 70.94% | 0.069920 | 5/5 | 483.5 |
| One pass | 69.49% | 0.050248 | 5/5 | 508.9 |

**inconclusive.** Three minus five loss (nats/token): +0.00936; unadjusted paired 95% interval [-0.07261, +0.09132].

Mean training draws per seed (targeted / all hard / fully traversed hard):
- 3 passes: 10,752 / 113,946.4 / 51,412.4.
- 5 passes: 7,168 / 76,018.2 / 34,260.2.
- 1 passes: 21,504 / 227,830.6 / 102,619.2.

C95: median estimated training TFLOPs (seeds reaching / 5). Repeat requires two consecutive checks; `>` means the median was not reached.

| Carry length (active n) | Passes | Active C95 | Active repeat | All possible C95 |
| --- | --- | --- | --- | --- |
| 2 (92) | 3 | 928.0 (4/5) | 1102.0 (4/5) | 870.0 (4/5) |
| 2 (92) | 5 | 985.8 (4/5) | 1217.7 (4/5) | 1043.8 (4/5) |
| 2 (92) | 1 | 928.4 (5/5) | 928.4 (5/5) | 870.4 (5/5) |
| 3 (94) | 3 | 1333.9 (3/5) | 1565.9 (3/5) | 1449.9 (4/5) |
| 3 (94) | 5 | 1507.7 (3/5) | >1623.7 (2/5) | 1623.7 (3/5) |
| 3 (94) | 1 | 1508.7 (4/5) | >1624.8 (2/5) | 1508.7 (3/5) |
| 4 (89) | 3 | 1565.9 (4/5) | >1623.9 (2/5) | >1623.9 (2/5) |
| 4 (89) | 5 | >1623.7 (2/5) | >1623.7 (2/5) | >1623.7 (2/5) |
| 4 (89) | 1 | >1624.8 (1/5) | >1624.8 (1/5) | >1624.8 (1/5) |
| 5 (77) | 3 | >1623.9 (1/5) | >1623.9 (1/5) | >1623.9 (1/5) |
| 5 (77) | 5 | >1623.7 (2/5) | >1623.7 (2/5) | >1623.7 (2/5) |
| 5 (77) | 1 | >1624.8 (0/5) | >1624.8 (0/5) | >1624.8 (0/5) |
| 6 (85) | 3 | >1623.9 (1/5) | >1623.9 (1/5) | >1623.9 (1/5) |
| 6 (85) | 5 | >1623.7 (2/5) | >1623.7 (1/5) | >1623.7 (2/5) |
| 6 (85) | 1 | >1624.8 (0/5) | >1624.8 (0/5) | >1624.8 (0/5) |
| 7 (84) | 3 | >1623.9 (1/5) | >1623.9 (1/5) | >1623.9 (1/5) |
| 7 (84) | 5 | >1623.7 (1/5) | >1623.7 (1/5) | >1623.7 (2/5) |
| 7 (84) | 1 | >1624.8 (0/5) | >1624.8 (0/5) | >1624.8 (0/5) |
| 8 (84) | 3 | >1623.9 (2/5) | >1623.9 (1/5) | >1623.9 (1/5) |
| 8 (84) | 5 | >1623.7 (1/5) | >1623.7 (1/5) | >1623.7 (1/5) |
| 8 (84) | 1 | >1624.8 (0/5) | >1624.8 (0/5) | >1624.8 (0/5) |
| 9 (76) | 3 | >1623.9 (1/5) | >1623.9 (1/5) | >1623.9 (1/5) |
| 9 (76) | 5 | >1623.7 (1/5) | >1623.7 (0/5) | >1623.7 (1/5) |
| 9 (76) | 1 | >1624.8 (0/5) | >1624.8 (0/5) | >1624.8 (0/5) |
| 10 (70) | 3 | >1623.9 (1/5) | >1623.9 (1/5) | >1623.9 (1/5) |
| 10 (70) | 5 | >1623.7 (1/5) | >1623.7 (1/5) | >1623.7 (2/5) |
| 10 (70) | 1 | >1624.8 (0/5) | >1624.8 (0/5) | >1624.8 (0/5) |
| 11 (50) | 3 | 1102.0 (4/5) | 1565.9 (3/5) | 1565.9 (3/5) |
| 11 (50) | 5 | 1159.8 (3/5) | >1623.7 (2/5) | >1623.7 (2/5) |
| 11 (50) | 1 | 754.4 (5/5) | >1624.8 (1/5) | >1624.8 (1/5) |

[Plan](round-80/plan.json) / [Pilots](round-80/selection.json) / [Per-seed evidence](round-80/complete.json)

## Next decision

Registered campaign limit reached. Stop for review.
