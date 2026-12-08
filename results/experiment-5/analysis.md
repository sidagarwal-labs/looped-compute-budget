# Experiment 5: learning onset at each arm's best learning rate

2 blocks, loops 1, 2, 3, 4, 6; 6,000 optimizer steps at a constant rate after warmup, validated every 100 steps, stopped at onset (cascade-0 validation accuracy >= 90%). Rates 1e-3 and 3e-3 are the Experiment 4 runs. Each arm uses the rate with the lowest median onset over seeds 1-5; never reached counts as 6,000. H7 is supported if the 95% interval of b lies above -0.3, rejected if it lies below -0.7 (docs/protocol-5.md).

## Median steps to onset (seeds reaching), selected rate in bold

| Loops | lr 0.00025 | lr 0.0005 | lr 0.001 | lr 0.002 | lr 0.003 | Selected |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 |  | 3,100 (5/5) | **2,300 (5/5)** | 2,800 (5/5) | 5,900 (3/5) | 0.001 |
| 2 |  | 2,300 (5/5) | **2,100 (5/5)** | 3,200 (5/5) | 4,000 (3/5) | 0.001 |
| 3 | 4,400 (4/5) | **2,500 (5/5)** | 2,800 (5/5) | 3,100 (5/5) | 3,500 (4/5) | 0.0005 |
| 4 |  | 3,500 (5/5) | **2,400 (5/5)** | 3,800 (5/5) | 4,900 (4/5) | 0.001 |
| 6 |  | 3,400 (5/5) | 3,600 (5/5) | **3,000 (5/5)** | >6,000 (2/5) | 0.002 |

## H7: slope b of log(onset steps) on log(loops), best rate per arm

- H7: b = +0.14, 95% interval [-0.19, +0.47], 5 seeds, never reached: none. Shape: between bands. Verdict: **supported**.
  - Per seed: seed 1: +0.31, seed 2: +0.01, seed 3: +0.28, seed 4: +0.36, seed 5: -0.26

## Secondary

- Slope of log(selected rate) on log(loops): +0.26 (descriptive; coarse grid).
- Median block-steps to onset at the selected rate: 1 loop: 4,600, 2 loops: 8,400, 3 loops: 15,000, 4 loops: 19,200, 6 loops: 36,000.

## Exploratory: fastest rate per seed and arm

Picks the minimum over rates for every run, so it favours noisier arms.

- Oracle slope: b = +0.05, 95% interval [-0.25, +0.35], 5 seeds, never reached: none. Shape: between bands. Verdict: **supported**.
  - Per seed: seed 1: +0.31, seed 2: -0.14, seed 3: +0.22, seed 4: +0.11, seed 5: -0.26
