# Coverage, traversal and parameter transfer

[Protocol](../../docs/coverage-transfer.md) / [Registration](coverage.json) / [Previous rounds](scale.md) / [Feedback](https://github.com/sidagarwal-labs/portfolio/issues/177)

35 of 42 starts used, including the previous phase and continuations. Results below are from independently replayed jobs.

## Does coverage change the value of looping?

H21: waiting for the paired 0% and 25% comparisons.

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

## Next decision

Measure the loop advantage as hard-example coverage changes. 8-digit addition: 25% targeted draws, width 128, 1/3/5 passes.
