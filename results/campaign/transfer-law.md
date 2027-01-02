# Loop transfer (H26/H27)

[Protocol](../../docs/transfer-law.md) / [Registration](transferlaw.json) / [Previous phase](loop-law.md) / [Feedback](https://github.com/sidagarwal-labs/portfolio/issues/177)

29 of 60 starts used, including continuations. Each round is one IsoFLOP slice: loop counts at matched training FLOPs. L* is the vertex of a quadratic through mean log held-out hard loss against log2 loops; edges count at the best measured loop count.

## Pre-registered decisions

H26 bounded law: **pending**. Closer on 1/1; mean absolute log2 error 0.148 vs. compute 0.716 (raw joint 0.148).
H27 fourfold update reserve: **pending**. 1/1 slices have at least two learnable arms; 0 choices differ from width alone. Lower log loss ratio is better.
- All (1), mean log loss ratio: reserve 0.000, width 0.000, bounded 0.000, compute 0.372, fixed-1 0.372, fixed-2 0.000, fixed-4 0.347, fixed-8 1.550.
- Learnable (1), mean log loss ratio: reserve 0.000, width 0.000, bounded 0.000, compute 0.372, fixed-1 0.372, fixed-2 0.000, fixed-4 0.347, fixed-8 1.550.

## Slices

| Round | Line | Digits | Width | PFLOPs | Loops | L* | Verdict |
| ---: | :---: | ---: | ---: | ---: | :--- | ---: | :--- |
| 107 | H | 10 | 64 | 0.1 | 1/2/4/8 | 2.01 | interior |

## Round 107: 10-digit addition, width 64, 0.1 PFLOPs per run, 1/2/4/8 loops, held-out prediction

Transfer test 1 of 16: 10-digit addition, width 64, 0.1 PFLOPs per run, 1/2/4/8 loops, held-out prediction. Bounded law 2.23, compute only 1.22, fourfold update reserve 2 loops.

Measured winner: 2; learnable panel: True. Absolute log2 errors: bounded 0.148, compute 0.716. Reserve log loss ratio: 0.000.

**interior**: L* = 2.01 at 0.099 PFLOPs (per-seed 2.53, 1.16, 1.90, 1.46, 2.54).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.001 | 73,280 | 0.42635 | 18.91% | 3/5 | 193.1 |
| 2 | 0.006 | 36,640 | 0.29376 | 34.96% | 4/5 | 152.1 |
| 4 | 0.006 | 18,320 | 0.41577 | 19.31% | 3/5 | 137.8 |
| 8 | 0.003 | 9,160 | 1.38444 | 0.12% | 0/5 | 143.4 |

[Plan](round-107/plan.json) / [Pilots](round-107/selection.json) / [Per-seed evidence](round-107/complete.json)

## Next decision

Transfer test 2 of 16: 14-digit addition, width 64, 0.1 PFLOPs per run, 1/2/4/8 loops, held-out prediction. Bounded law 1.62, compute only 1.22, fourfold update reserve 1 loops.
