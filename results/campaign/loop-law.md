# Loop-law study (H22)

[Protocol](../../docs/loop-law.md) / [Registration](looplaw.json) / [Previous phase](coverage.md) / [Feedback](https://github.com/sidagarwal-labs/portfolio/issues/177)

28 of 60 starts used, including continuations. Each round is one IsoFLOP slice: loop counts at matched training FLOPs. L* is the vertex of a quadratic through mean log held-out hard loss against log2 loops; edges count at the best measured loop count.

## Pre-registered decisions

H22.1 replication (8 digits, width 128): **supported**. Exponent +1.114 (Experiment 11: +0.483); seed exponents +0.984, +1.075, +0.570. Mean absolute log2 error of the frozen Experiment 11 law: 0.78.
H22.2 task length (16 vs. 8 digits, width 128): **opposite: longer additions need fewer loops**. Mean -1.21 log2 units (0.1: -0.19, 0.2: -0.16, 0.4: -2.18, 0.8: -2.30).
H22.3 width (256 vs. 64, 8 digits): **supported: parameters substitute for loops**. Mean -1.63 log2 units (0.1: -1.40, 0.2: -1.74, 0.4: -1.75).
H22.4 joint law on 20 core slices: log2 L* = +1.75 +0.375 log2(C/1 PF) -0.939 log2(digits/8) -0.485 log2(N/N128). Compute only: exponent +0.254.
- 16 digits, width 256, 0.2 PF: measured 1.00; joint 0.49 (error 1.02), compute-only 1.47 (error 0.55).
- 12 digits, width 64, 0.1 PF: measured 1.35; joint 1.88 (error 0.48), compute-only 1.22 (error 0.14).
- 16 digits, width 256, 0.4 PF: measured 1.00; joint 0.63 (error 0.66), compute-only 1.74 (error 0.80).
- 12 digits, width 64, 0.2 PF: measured 2.18; joint 2.43 (error 0.16), compute-only 1.46 (error 0.58).
- 16 digits, width 256, 0.8 PF: measured 2.00; joint 0.82 (error 1.28), compute-only 2.08 (error 0.05).
- 12 digits, width 64, 0.4 PF: measured 7.24; joint 3.16 (error 1.20), compute-only 1.74 (error 2.06).
H22.4 held-out prediction: **not supported**. Joint law closer on 3/6 scored slices; mean absolute log2 error 0.80 vs. 0.70.

## Slices

| Round | Line | Digits | Width | PFLOPs | Loops | L* | Verdict |
| ---: | :---: | ---: | ---: | ---: | :--- | ---: | :--- |
| 81 | A | 8 | 128 | 0.1 | 1/2/4/8 | 1.14 | interior |
| 82 | B | 12 | 128 | 0.1 | 1/2/4/8 | 1.00 | lower edge |
| 83 | C | 16 | 128 | 0.1 | 1/2/4/8 | 1.00 | lower edge |
| 84 | D | 8 | 256 | 0.1 | 1/2/4/8 | 1.00 | lower edge |
| 85 | E | 8 | 64 | 0.1 | 1/2/4/8 | 2.65 | interior |
| 86 | A | 8 | 128 | 0.2 | 1/2/4/8 | 1.12 | interior |
| 87 | B | 12 | 128 | 0.2 | 1/2/4/8 | 1.00 | lower edge |
| 88 | C | 16 | 128 | 0.2 | 1/2/4/8 | 1.00 | lower edge |
| 89 | D | 8 | 256 | 0.2 | 1/2/4/8 | 1.00 | lower edge |
| 90 | E | 8 | 64 | 0.2 | 1/2/4/8 | 3.33 | interior |
| 91 | A | 8 | 128 | 0.4 | 1/2/4/8 | 4.54 | interior |
| 92 | B | 12 | 128 | 0.4 | 1/2/4/8 | 1.00 | lower edge |
| 93 | C | 16 | 128 | 0.4 | 1/2/4/8 | 1.00 | lower edge |
| 94 | D | 8 | 256 | 0.4 | 1/2/4/8 | 1.00 | lower edge |
| 95 | E | 8 | 64 | 0.4 | 1/2/4/8 | 3.36 | interior |
| 96 | A | 8 | 128 | 0.8 | 2/4/8/16 | 9.29 | interior |
| 97 | B | 12 | 128 | 0.8 | 1/2/4/8 | 2.52 | interior |
| 98 | C | 16 | 128 | 0.8 | 1/2/4/8 | 1.88 | interior |
| 99 | D | 8 | 256 | 0.8 | 1/2/4/8 | 1.79 | interior |
| 100 | D | 8 | 256 | 1.6 | 1/2/4/8 | 1.00 | lower edge |
| 101 | F | 16 | 256 | 0.2 | 1/2/4/8 | 1.00 | lower edge |
| 102 | G | 12 | 64 | 0.1 | 1/2/4/8 | 1.35 | interior |
| 103 | F | 16 | 256 | 0.4 | 1/2/4/8 | 1.00 | lower edge |
| 104 | G | 12 | 64 | 0.2 | 1/2/4/8 | 2.18 | interior |
| 105 | F | 16 | 256 | 0.8 | 1/2/4/8 | 2.00 | no interior fit |
| 106 | G | 12 | 64 | 0.4 | 1/2/4/8 | 7.24 | interior |

## Round 81: 8-digit addition, width 128, 0.1 PFLOPs per run, 1/2/4/8 loops

IsoFLOP slice 1 of 26: 8-digit addition, width 128, 0.1 PFLOPs per run, 1/2/4/8 loops.

**interior**: L* = 1.14 at 0.100 PFLOPs (per-seed 1.00, 2.09, 1.91).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.006 | 23,680 | 0.29689 | 42.50% | 3/3 | 93.8 |
| 2 | 0.003 | 11,840 | 0.49561 | 21.90% | 2/3 | 75.2 |
| 4 | 0.001 | 5,920 | 0.44242 | 29.81% | 2/3 | 64.4 |
| 8 | 0.003 | 2,960 | 1.54116 | 0.07% | 0/3 | 61.7 |

[Plan](round-81/plan.json) / [Pilots](round-81/selection.json) / [Per-seed evidence](round-81/complete.json)

## Round 82: 12-digit addition, width 128, 0.1 PFLOPs per run, 1/2/4/8 loops

IsoFLOP slice 2 of 26: 12-digit addition, width 128, 0.1 PFLOPs per run, 1/2/4/8 loops.

**lower edge**: L* = 1.00 at 0.099 PFLOPs (per-seed 1.00, 2.00, 1.00).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.003 | 16,000 | 0.52720 | 13.23% | 2/3 | 101.4 |
| 2 | 0.001 | 8,000 | 0.87849 | 12.10% | 1/3 | 83.6 |
| 4 | 0.003 | 4,000 | 1.77970 | 0.15% | 0/3 | 80.4 |
| 8 | 0.003 | 2,000 | 1.84249 | 0.03% | 0/3 | 79.9 |

[Plan](round-82/plan.json) / [Pilots](round-82/selection.json) / [Per-seed evidence](round-82/complete.json)

## Round 83: 16-digit addition, width 128, 0.1 PFLOPs per run, 1/2/4/8 loops

IsoFLOP slice 3 of 26: 16-digit addition, width 128, 0.1 PFLOPs per run, 1/2/4/8 loops.

**lower edge**: L* = 1.00 at 0.100 PFLOPs (per-seed 1.00, 1.00, 1.00).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.001 | 12,160 | 1.74427 | 0.00% | 0/3 | 88.1 |
| 2 | 0.001 | 6,080 | 1.86025 | 0.12% | 0/3 | 77.8 |
| 4 | 0.006 | 3,040 | 1.97113 | 0.02% | 0/3 | 70.7 |
| 8 | 0.003 | 1,520 | 1.94974 | 0.00% | 0/3 | 72.9 |

[Plan](round-83/plan.json) / [Pilots](round-83/selection.json) / [Per-seed evidence](round-83/complete.json)

## Round 84: 8-digit addition, width 256, 0.1 PFLOPs per run, 1/2/4/8 loops

IsoFLOP slice 4 of 26: 8-digit addition, width 256, 0.1 PFLOPs per run, 1/2/4/8 loops.

**lower edge**: L* = 1.00 at 0.101 PFLOPs (per-seed 1.00, 1.00, 1.00).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0005 | 6,080 | 1.38056 | 0.06% | 0/3 | 57.3 |
| 2 | 0.0005 | 3,040 | 1.55810 | 0.61% | 0/3 | 48.7 |
| 4 | 0.0005 | 1,520 | 1.66963 | 0.03% | 0/3 | 50.0 |
| 8 | 0.0005 | 760 | 1.66370 | 0.03% | 0/3 | 50.6 |

[Plan](round-84/plan.json) / [Pilots](round-84/selection.json) / [Per-seed evidence](round-84/complete.json)

## Round 85: 8-digit addition, width 64, 0.1 PFLOPs per run, 1/2/4/8 loops

IsoFLOP slice 5 of 26: 8-digit addition, width 64, 0.1 PFLOPs per run, 1/2/4/8 loops.

**interior**: L* = 2.65 at 0.100 PFLOPs (per-seed 8.00, 1.58, 2.65).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.006 | 90,880 | 0.19035 | 51.31% | 3/3 | 178.0 |
| 2 | 0.003 | 45,440 | 0.02373 | 79.01% | 3/3 | 155.7 |
| 4 | 0.001 | 22,720 | 0.16438 | 52.43% | 2/3 | 133.1 |
| 8 | 0.006 | 11,360 | 0.13484 | 55.18% | 2/3 | 126.5 |

[Plan](round-85/plan.json) / [Pilots](round-85/selection.json) / [Per-seed evidence](round-85/complete.json)

## Round 86: 8-digit addition, width 128, 0.2 PFLOPs per run, 1/2/4/8 loops

IsoFLOP slice 6 of 26: 8-digit addition, width 128, 0.2 PFLOPs per run, 1/2/4/8 loops.

**interior**: L* = 1.12 at 0.199 PFLOPs (per-seed 1.00, 1.00, 2.13).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.006 | 47,040 | 0.04897 | 79.04% | 3/3 | 148.0 |
| 2 | 0.001 | 23,520 | 0.15205 | 66.18% | 3/3 | 125.0 |
| 4 | 0.001 | 11,760 | 0.10574 | 74.69% | 3/3 | 113.3 |
| 8 | 0.003 | 5,880 | 1.38546 | 0.14% | 0/3 | 108.9 |

[Plan](round-86/plan.json) / [Pilots](round-86/selection.json) / [Per-seed evidence](round-86/complete.json)

## Round 87: 12-digit addition, width 128, 0.2 PFLOPs per run, 1/2/4/8 loops

IsoFLOP slice 7 of 26: 12-digit addition, width 128, 0.2 PFLOPs per run, 1/2/4/8 loops.

**lower edge**: L* = 1.00 at 0.200 PFLOPs (per-seed 1.54, 1.00, 1.00).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.006 | 32,320 | 0.25861 | 43.73% | 3/3 | 156.1 |
| 2 | 0.003 | 16,160 | 0.30674 | 39.42% | 3/3 | 119.0 |
| 4 | 0.003 | 8,080 | 1.06668 | 8.62% | 1/3 | 110.6 |
| 8 | 0.006 | 4,040 | 1.88111 | 0.02% | 0/3 | 115.3 |

[Plan](round-87/plan.json) / [Pilots](round-87/selection.json) / [Per-seed evidence](round-87/complete.json)

## Round 88: 16-digit addition, width 128, 0.2 PFLOPs per run, 1/2/4/8 loops

IsoFLOP slice 8 of 26: 16-digit addition, width 128, 0.2 PFLOPs per run, 1/2/4/8 loops.

**lower edge**: L* = 1.00 at 0.200 PFLOPs (per-seed 1.00, 1.00, 1.00).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.006 | 24,320 | 0.37513 | 8.67% | 3/3 | 95.6 |
| 2 | 0.006 | 12,160 | 1.90855 | 0.10% | 0/3 | 84.6 |
| 4 | 0.003 | 6,080 | 1.86976 | 0.01% | 0/3 | 82.4 |
| 8 | 0.003 | 3,040 | 1.93369 | 0.28% | 0/3 | 84.7 |

[Plan](round-88/plan.json) / [Pilots](round-88/selection.json) / [Per-seed evidence](round-88/complete.json)

## Round 89: 8-digit addition, width 256, 0.2 PFLOPs per run, 1/2/4/8 loops

IsoFLOP slice 9 of 26: 8-digit addition, width 256, 0.2 PFLOPs per run, 1/2/4/8 loops.

**lower edge**: L* = 1.00 at 0.202 PFLOPs (per-seed 1.00, 1.00, 1.00).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0005 | 12,160 | 0.73479 | 10.03% | 1/3 | 70.3 |
| 2 | 0.0005 | 6,080 | 0.91486 | 10.22% | 1/3 | 64.8 |
| 4 | 0.0005 | 3,040 | 1.62629 | 0.08% | 0/3 | 63.2 |
| 8 | 0.0005 | 1,520 | 1.67378 | 0.04% | 0/3 | 63.3 |

[Plan](round-89/plan.json) / [Pilots](round-89/selection.json) / [Per-seed evidence](round-89/complete.json)

## Round 90: 8-digit addition, width 64, 0.2 PFLOPs per run, 1/2/4/8 loops

IsoFLOP slice 10 of 26: 8-digit addition, width 64, 0.2 PFLOPs per run, 1/2/4/8 loops.

**interior**: L* = 3.33 at 0.199 PFLOPs (per-seed 3.20, 2.75, 8.00).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.001 | 181,760 | 0.18074 | 52.60% | 3/3 | 407.3 |
| 2 | 0.003 | 90,880 | 0.02676 | 83.25% | 3/3 | 316.0 |
| 4 | 0.001 | 45,440 | 0.01034 | 95.72% | 3/3 | 276.2 |
| 8 | 0.003 | 22,720 | 0.05866 | 75.86% | 3/3 | 260.7 |

[Plan](round-90/plan.json) / [Pilots](round-90/selection.json) / [Per-seed evidence](round-90/complete.json)

## Round 91: 8-digit addition, width 128, 0.4 PFLOPs per run, 1/2/4/8 loops

IsoFLOP slice 11 of 26: 8-digit addition, width 128, 0.4 PFLOPs per run, 1/2/4/8 loops.

**interior**: L* = 4.54 at 0.399 PFLOPs (per-seed 1.00, 3.76, 8.00).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.006 | 94,400 | 0.09016 | 70.74% | 3/3 | 360.1 |
| 2 | 0.006 | 47,200 | 0.04793 | 74.01% | 3/3 | 274.7 |
| 4 | 0.001 | 23,600 | 0.06496 | 71.14% | 3/3 | 233.8 |
| 8 | 0.001 | 11,800 | 0.05159 | 75.90% | 3/3 | 221.4 |

[Plan](round-91/plan.json) / [Pilots](round-91/selection.json) / [Per-seed evidence](round-91/complete.json)

## Round 92: 12-digit addition, width 128, 0.4 PFLOPs per run, 1/2/4/8 loops

IsoFLOP slice 12 of 26: 12-digit addition, width 128, 0.4 PFLOPs per run, 1/2/4/8 loops.

**lower edge**: L* = 1.00 at 0.399 PFLOPs (per-seed 1.00, 1.00, 1.96).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.006 | 64,320 | 0.22105 | 42.92% | 3/3 | 233.2 |
| 2 | 0.003 | 32,160 | 0.34528 | 38.70% | 3/3 | 193.1 |
| 4 | 0.006 | 16,080 | 0.43240 | 28.86% | 2/3 | 189.9 |
| 8 | 0.001 | 8,040 | 1.02330 | 4.89% | 1/3 | 177.2 |

[Plan](round-92/plan.json) / [Pilots](round-92/selection.json) / [Per-seed evidence](round-92/complete.json)

## Round 93: 16-digit addition, width 128, 0.4 PFLOPs per run, 1/2/4/8 loops

IsoFLOP slice 13 of 26: 16-digit addition, width 128, 0.4 PFLOPs per run, 1/2/4/8 loops.

**lower edge**: L* = 1.00 at 0.400 PFLOPs (per-seed 1.00, 1.00, 1.00).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.003 | 48,640 | 0.37584 | 33.95% | 3/3 | 185.5 |
| 2 | 0.006 | 24,320 | 0.69624 | 11.49% | 2/3 | 166.4 |
| 4 | 0.003 | 12,160 | 1.74277 | 0.02% | 0/3 | 162.4 |
| 8 | 0.003 | 6,080 | 1.90449 | 0.08% | 0/3 | 157.3 |

[Plan](round-93/plan.json) / [Pilots](round-93/selection.json) / [Per-seed evidence](round-93/complete.json)

## Round 94: 8-digit addition, width 256, 0.4 PFLOPs per run, 1/2/4/8 loops

IsoFLOP slice 14 of 26: 8-digit addition, width 256, 0.4 PFLOPs per run, 1/2/4/8 loops.

**lower edge**: L* = 1.00 at 0.399 PFLOPs (per-seed 1.00, 1.68, 1.00).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0015 | 24,000 | 0.35202 | 20.28% | 2/3 | 129.3 |
| 2 | 0.0005 | 12,000 | 0.81653 | 6.32% | 0/3 | 124.9 |
| 4 | 0.0005 | 6,000 | 0.55457 | 17.79% | 2/3 | 120.5 |
| 8 | 0.0005 | 3,000 | 1.63386 | 0.10% | 0/3 | 115.7 |

[Plan](round-94/plan.json) / [Pilots](round-94/selection.json) / [Per-seed evidence](round-94/complete.json)

## Round 95: 8-digit addition, width 64, 0.4 PFLOPs per run, 1/2/4/8 loops

IsoFLOP slice 15 of 26: 8-digit addition, width 64, 0.4 PFLOPs per run, 1/2/4/8 loops.

**interior**: L* = 3.36 at 0.398 PFLOPs (per-seed 3.27, 2.75, 7.29).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.001 | 363,840 | 0.10544 | 68.00% | 3/3 | 777.8 |
| 2 | 0.001 | 181,920 | 0.00356 | 91.29% | 3/3 | 683.6 |
| 4 | 0.001 | 90,960 | 0.00947 | 94.69% | 3/3 | 561.4 |
| 8 | 0.001 | 45,480 | 0.01542 | 94.24% | 3/3 | 529.0 |

[Plan](round-95/plan.json) / [Pilots](round-95/selection.json) / [Per-seed evidence](round-95/complete.json)

## Round 96: 8-digit addition, width 128, 0.8 PFLOPs per run, 2/4/8/16 loops

IsoFLOP slice 16 of 26: 8-digit addition, width 128, 0.8 PFLOPs per run, 2/4/8/16 loops. The previous slice on this line chose at least 4 loops, so the window shifts up.

**interior**: L* = 9.29 at 0.798 PFLOPs (per-seed 9.67, 16.00, 4.56).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.006 | 94,400 | 0.05070 | 77.33% | 3/3 | 526.4 |
| 4 | 0.006 | 47,200 | 0.00641 | 98.32% | 3/3 | 457.4 |
| 8 | 0.001 | 23,600 | 0.02988 | 87.18% | 3/3 | 406.0 |
| 16 | 0.001 | 11,800 | 0.00977 | 96.71% | 3/3 | 474.5 |

[Plan](round-96/plan.json) / [Pilots](round-96/selection.json) / [Per-seed evidence](round-96/complete.json)

## Round 97: 12-digit addition, width 128, 0.8 PFLOPs per run, 1/2/4/8 loops

IsoFLOP slice 17 of 26: 12-digit addition, width 128, 0.8 PFLOPs per run, 1/2/4/8 loops.

**interior**: L* = 2.52 at 0.798 PFLOPs (per-seed 3.30, 2.44, 2.00).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.001 | 128,640 | 0.23898 | 39.27% | 3/3 | 475.3 |
| 2 | 0.001 | 64,320 | 0.08053 | 77.75% | 3/3 | 418.9 |
| 4 | 0.006 | 32,160 | 0.22549 | 50.10% | 3/3 | 397.4 |
| 8 | 0.001 | 16,080 | 0.23194 | 38.48% | 2/3 | 387.1 |

[Plan](round-97/plan.json) / [Pilots](round-97/selection.json) / [Per-seed evidence](round-97/complete.json)

## Round 98: 16-digit addition, width 128, 0.8 PFLOPs per run, 1/2/4/8 loops

IsoFLOP slice 18 of 26: 16-digit addition, width 128, 0.8 PFLOPs per run, 1/2/4/8 loops.

**interior**: L* = 1.88 at 0.798 PFLOPs (per-seed 1.10, 1.00, 3.09).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.001 | 96,960 | 0.53554 | 17.22% | 2/3 | 364.9 |
| 2 | 0.006 | 48,480 | 0.57244 | 19.80% | 1/3 | 340.1 |
| 4 | 0.001 | 24,240 | 0.50842 | 26.48% | 2/3 | 338.6 |
| 8 | 0.001 | 12,120 | 1.61510 | 0.01% | 0/3 | 317.6 |

[Plan](round-98/plan.json) / [Pilots](round-98/selection.json) / [Per-seed evidence](round-98/complete.json)

## Round 99: 8-digit addition, width 256, 0.8 PFLOPs per run, 1/2/4/8 loops

IsoFLOP slice 19 of 26: 8-digit addition, width 256, 0.8 PFLOPs per run, 1/2/4/8 loops.

**interior**: L* = 1.79 at 0.797 PFLOPs (per-seed 2.33, 1.00, 4.00).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0015 | 48,000 | 0.20637 | 43.18% | 3/3 | 293.3 |
| 2 | 0.0005 | 24,000 | 0.26807 | 44.90% | 2/3 | 268.6 |
| 4 | 0.0005 | 12,000 | 0.20544 | 55.04% | 3/3 | 251.2 |
| 8 | 0.0005 | 6,000 | 1.34872 | 0.18% | 0/3 | 237.7 |

[Plan](round-99/plan.json) / [Pilots](round-99/selection.json) / [Per-seed evidence](round-99/complete.json)

## Round 100: 8-digit addition, width 256, 1.6 PFLOPs per run, 1/2/4/8 loops

IsoFLOP slice 20 of 26: 8-digit addition, width 256, 1.6 PFLOPs per run, 1/2/4/8 loops.

**lower edge**: L* = 1.00 at 1.600 PFLOPs (per-seed 8.00, 1.00, 1.00).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0005 | 96,320 | 0.18929 | 44.69% | 3/3 | 947.0 |
| 2 | 0.0015 | 48,160 | 0.54003 | 14.86% | 1/3 | 632.1 |
| 4 | 0.0015 | 24,080 | 0.49791 | 21.56% | 1/3 | 602.5 |
| 8 | 0.0005 | 12,040 | 0.29895 | 45.38% | 2/3 | 600.9 |

[Plan](round-100/plan.json) / [Pilots](round-100/selection.json) / [Per-seed evidence](round-100/complete.json)

## Round 101: 16-digit addition, width 256, 0.2 PFLOPs per run, 1/2/4/8 loops, held-out prediction

IsoFLOP slice 21 of 26: 16-digit addition, width 256, 0.2 PFLOPs per run, 1/2/4/8 loops, held-out prediction. Frozen forecasts: joint law 0.49 loops, compute-only 1.47.

**lower edge**: L* = 1.00 at 0.204 PFLOPs (per-seed 2.68, 1.00, 1.00).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0015 | 6,400 | 1.81689 | 0.08% | 0/3 | 92.3 |
| 2 | 0.0005 | 3,200 | 1.94243 | 0.02% | 0/3 | 85.6 |
| 4 | 0.0005 | 1,600 | 1.93630 | 0.68% | 0/3 | 83.9 |
| 8 | 0.0005 | 800 | 1.94943 | 0.00% | 0/3 | 100.2 |

[Plan](round-101/plan.json) / [Pilots](round-101/selection.json) / [Per-seed evidence](round-101/complete.json)

## Round 102: 12-digit addition, width 64, 0.1 PFLOPs per run, 1/2/4/8 loops, held-out prediction

IsoFLOP slice 22 of 26: 12-digit addition, width 64, 0.1 PFLOPs per run, 1/2/4/8 loops, held-out prediction. Frozen forecasts: joint law 1.88 loops, compute-only 1.22.

**interior**: L* = 1.35 at 0.099 PFLOPs (per-seed 1.63, 1.00, 1.60).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.003 | 61,120 | 0.32783 | 34.73% | 3/3 | 355.4 |
| 2 | 0.003 | 30,560 | 0.23002 | 61.68% | 3/3 | 161.7 |
| 4 | 0.003 | 15,280 | 0.68624 | 8.95% | 1/3 | 141.9 |
| 8 | 0.003 | 7,640 | 1.24768 | 0.01% | 0/3 | 141.8 |

[Plan](round-102/plan.json) / [Pilots](round-102/selection.json) / [Per-seed evidence](round-102/complete.json)

## Round 103: 16-digit addition, width 256, 0.4 PFLOPs per run, 1/2/4/8 loops, held-out prediction

IsoFLOP slice 23 of 26: 16-digit addition, width 256, 0.4 PFLOPs per run, 1/2/4/8 loops, held-out prediction. Frozen forecasts: joint law 0.63 loops, compute-only 1.74.

**lower edge**: L* = 1.00 at 0.398 PFLOPs (per-seed 1.00, 1.00, 1.00).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0005 | 12,480 | 1.05100 | 2.76% | 1/3 | 145.6 |
| 2 | 0.0005 | 6,240 | 1.82804 | 0.01% | 0/3 | 159.9 |
| 4 | 0.0005 | 3,120 | 1.93765 | 0.00% | 0/3 | 164.8 |
| 8 | 0.0015 | 1,560 | 1.94752 | 0.46% | 0/3 | 128.6 |

[Plan](round-103/plan.json) / [Pilots](round-103/selection.json) / [Per-seed evidence](round-103/complete.json)

## Round 104: 12-digit addition, width 64, 0.2 PFLOPs per run, 1/2/4/8 loops, held-out prediction

IsoFLOP slice 24 of 26: 12-digit addition, width 64, 0.2 PFLOPs per run, 1/2/4/8 loops, held-out prediction. Frozen forecasts: joint law 2.43 loops, compute-only 1.46.

**interior**: L* = 2.18 at 0.199 PFLOPs (per-seed 2.48, 1.59, 2.40).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.006 | 122,240 | 0.24039 | 39.74% | 3/3 | 269.8 |
| 2 | 0.006 | 61,120 | 0.09488 | 72.75% | 3/3 | 226.6 |
| 4 | 0.001 | 30,560 | 0.20465 | 51.52% | 3/3 | 206.3 |
| 8 | 0.001 | 15,280 | 0.75393 | 18.32% | 1/3 | 196.7 |

[Plan](round-104/plan.json) / [Pilots](round-104/selection.json) / [Per-seed evidence](round-104/complete.json)

## Round 105: 16-digit addition, width 256, 0.8 PFLOPs per run, 1/2/4/8 loops, held-out prediction

IsoFLOP slice 25 of 26: 16-digit addition, width 256, 0.8 PFLOPs per run, 1/2/4/8 loops, held-out prediction. Frozen forecasts: joint law 0.82 loops, compute-only 2.08.

**no interior fit**: L* = 2.00 at 0.795 PFLOPs (per-seed 2.39, 1.00, 1.00).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0015 | 24,960 | 1.10756 | 2.71% | 1/3 | 224.6 |
| 2 | 0.0005 | 12,480 | 1.02098 | 9.18% | 1/3 | 213.1 |
| 4 | 0.0005 | 6,240 | 1.84901 | 0.04% | 0/3 | 212.1 |
| 8 | 0.0015 | 3,120 | 1.94213 | 0.01% | 0/3 | 214.6 |

[Plan](round-105/plan.json) / [Pilots](round-105/selection.json) / [Per-seed evidence](round-105/complete.json)

## Round 106: 12-digit addition, width 64, 0.4 PFLOPs per run, 1/2/4/8 loops, held-out prediction

IsoFLOP slice 26 of 26: 12-digit addition, width 64, 0.4 PFLOPs per run, 1/2/4/8 loops, held-out prediction. Frozen forecasts: joint law 3.16 loops, compute-only 1.74.

**interior**: L* = 7.24 at 0.398 PFLOPs (per-seed 8.00, 8.00, 3.33).

| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.001 | 244,800 | 0.30233 | 29.35% | 3/3 | 536.9 |
| 2 | 0.006 | 122,400 | 0.10285 | 66.10% | 3/3 | 450.7 |
| 4 | 0.006 | 61,200 | 0.09640 | 63.26% | 3/3 | 409.4 |
| 8 | 0.001 | 30,600 | 0.06525 | 73.87% | 3/3 | 389.3 |

[Plan](round-106/plan.json) / [Pilots](round-106/selection.json) / [Per-seed evidence](round-106/complete.json)

## Next decision

All registered loop-law slices complete. Stop for review.
