| Budget | H1: mean D | Seeds with D > 0 | H1 | Best loops by cascade | H2 | H0 |
| ---: | ---: | ---: | --- | --- | --- | --- |
| 48,000 | -2.2 | 3/5 | not supported | 0: 1, 1: 3, 2: 3, 3: 1, 4: 1 | not supported | rejected |

### Budget 48,000

Mean accuracy (%) by cascade length:

| Arm | cascade 0 | cascade 1 | cascade 2 | cascade 3 | cascade 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2x1 | 100.0 | 99.8 | 69.6 | 41.3 | 37.4 |
| 2x3 | 100.0 | 99.8 | 74.6 | 38.9 | 28.1 |
| 2x6 | 62.0 | 56.1 | 26.8 | 12.6 | 2.3 |
| 6x1 | 100.0 | 99.9 | 66.2 | 46.1 | 31.9 |

H1 per seed, D (points): seed 1: +9.3, seed 2: +9.8, seed 3: +8.8, seed 4: -34.2, seed 5: -4.8
- H0 counterexample: 2x3 beats 2x1 at cascade 2 by +5.0 points (4 seeds agree).
- Exploratory, 6x1 minus 2x3 (points): cascade 0: +0.0 (0/5 seeds > 0), cascade 1: +0.1 (1/5 seeds > 0), cascade 2: -8.3 (1/5 seeds > 0), cascade 3: +7.3 (4/5 seeds > 0), cascade 4: +3.9 (3/5 seeds > 0)
