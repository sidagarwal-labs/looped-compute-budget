| Budget | H1: mean D | Seeds with D > 0 | H1 | Best loops by cascade | H2 | H0 |
| ---: | ---: | ---: | --- | --- | --- | --- |
| 12,000 | +12.7 | 4/5 | supported | 0: 1, 1: 1, 2: 1, 3: 1, 4: 3 | supported | holds |
| 24,000 | -5.1 | 1/5 | not supported | 0: 3, 1: 1, 2: 1, 3: 1, 4: 3 | not supported | holds |
| 48,000 | +21.2 | 5/5 | supported | 0: 3, 1: 3, 2: 3, 3: 3, 4: 3 | not supported | rejected |

### Budget 12,000

Mean accuracy (%) by cascade length:

| Arm | cascade 0 | cascade 1 | cascade 2 | cascade 3 | cascade 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2x1 | 43.8 | 40.4 | 34.7 | 25.4 | 27.2 |
| 2x2 | 19.7 | 14.7 | 11.1 | 5.8 | 16.6 |
| 2x3 | 18.1 | 14.8 | 10.7 | 8.2 | 29.5 |
| 2x4 | 0.0 | 0.1 | 0.5 | 1.9 | 14.0 |
| 2x6 | 0.0 | 0.1 | 0.4 | 1.9 | 21.5 |
| 6x1 | 37.5 | 32.1 | 21.9 | 19.5 | 30.9 |

H1 per seed, D (points): seed 1: +22.1, seed 2: -36.9, seed 3: +58.7, seed 4: +11.8, seed 5: +7.7
- Exploratory, 6x1 minus 2x3 (points): cascade 0: +19.3 (4/5 seeds > 0), cascade 1: +17.4 (4/5 seeds > 0), cascade 2: +11.3 (4/5 seeds > 0), cascade 3: +11.2 (4/5 seeds > 0), cascade 4: +1.4 (3/5 seeds > 0)

### Budget 24,000

Mean accuracy (%) by cascade length:

| Arm | cascade 0 | cascade 1 | cascade 2 | cascade 3 | cascade 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2x1 | 99.7 | 98.7 | 83.2 | 58.2 | 45.8 |
| 2x2 | 98.0 | 89.2 | 63.8 | 50.4 | 40.2 |
| 2x3 | 100.0 | 95.0 | 74.8 | 49.6 | 48.5 |
| 2x4 | 38.4 | 34.8 | 25.4 | 18.0 | 6.2 |
| 2x6 | 0.0 | 0.1 | 0.3 | 0.5 | 39.1 |
| 6x1 | 100.0 | 99.5 | 89.5 | 64.4 | 61.6 |

H1 per seed, D (points): seed 1: -2.7, seed 2: -7.2, seed 3: -28.1, seed 4: -4.7, seed 5: +16.9
- Exploratory, 6x1 minus 2x3 (points): cascade 0: +0.0 (0/5 seeds > 0), cascade 1: +4.5 (5/5 seeds > 0), cascade 2: +14.8 (5/5 seeds > 0), cascade 3: +14.8 (5/5 seeds > 0), cascade 4: +13.1 (3/5 seeds > 0)

### Budget 48,000

Mean accuracy (%) by cascade length:

| Arm | cascade 0 | cascade 1 | cascade 2 | cascade 3 | cascade 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2x1 | 100.0 | 99.5 | 91.0 | 59.8 | 34.5 |
| 2x2 | 99.0 | 98.0 | 91.0 | 72.9 | 57.0 |
| 2x3 | 100.0 | 100.0 | 96.5 | 76.6 | 76.0 |
| 2x4 | 73.8 | 72.5 | 59.4 | 47.1 | 27.9 |
| 2x6 | 61.0 | 58.0 | 46.7 | 25.5 | 22.6 |
| 6x1 | 100.0 | 99.9 | 96.2 | 78.9 | 77.4 |

H1 per seed, D (points): seed 1: +51.0, seed 2: +14.6, seed 3: +20.4, seed 4: +19.2, seed 5: +0.9
- H0 counterexample: 2x2 beats 2x1 at cascade 3 by +13.2 points (4 seeds agree).
- H0 counterexample: 2x3 beats 2x1 at cascade 2 by +5.5 points (4 seeds agree).
- H0 counterexample: 2x3 beats 2x1 at cascade 3 by +16.9 points (5 seeds agree).
- H0 counterexample: 2x3 beats 2x1 at cascade 4 by +41.4 points (4 seeds agree).
- Exploratory, 6x1 minus 2x3 (points): cascade 0: +0.0 (0/5 seeds > 0), cascade 1: -0.1 (0/5 seeds > 0), cascade 2: -0.4 (2/5 seeds > 0), cascade 3: +2.3 (2/5 seeds > 0), cascade 4: +1.4 (2/5 seeds > 0)
