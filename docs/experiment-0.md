# Experiment 0: pilot on 2-digit addition

**Question:** with equal stored parameters and equal optimizer steps, does applying
2 Transformer blocks 3 times beat applying them once?

**Status:** complete and exploratory. It is not compute-matched; it motivates
[Experiment 1](protocol.md).

## Setup

| | dense 2×1 | looped 2×3 | dense 6×1 |
| --- | ---: | ---: | ---: |
| Stored parameters | 400,398 | 400,398 | 1,193,486 |
| Block applications per token | 2 | 6 | 6 |
| Optimizer steps | 1,000 | 1,000 | 1,000 |

- Task: 2-digit operands, prompts like `03+09=`, answers like `12~`. Exact match from greedy decoding.
- Data: 2,048 fixed training pairs; 128 validation and 128 test pairs per seed, disjoint by unordered pair.
- Training: AdamW at a constant learning rate of 3e-4, batch 64, FP32, on an RTX 2070.
- Seeds: 42, 43 and 44. The seed sets initialization and batch order; the dataset is fixed.
- Code: [pilot/looped_addition.py](../pilot/looped_addition.py) (frozen). Raw numbers: [runs.csv](../results/experiment-0/runs.csv).

## Results (held-out test)

| Model | Correct of 128, seeds 42/43/44 | Mean | Carry problems | 3-digit problems | Train time per run |
| --- | --- | ---: | ---: | ---: | ---: |
| dense 2×1 | 42 / 59 / 69 | 44.3% | 43.5% | 0 / 384 | 20–26 s |
| looped 2×3 | 73 / 83 / 80 | 61.5% | 61.6% | 0 / 384 | 38–50 s |
| dense 6×1 | 104 / 106 / 88 | 77.6% | 78.6% | 0 / 384 | 35–46 s |

## Findings

1. At equal parameters and equal steps, looping beat a single pass on the test set in every seed, by +31, +24 and +11 problems.
2. At equal depth (6 block applications), unique blocks beat reused blocks in every seed.
3. No model solved any 3-digit problem.

## Limitations

- **Not compute-matched.** The looped model used 3× the block applications of dense 2×1 and took about 2× the wall time. Its advantage may come from compute alone.
- **Validation disagreed in one seed.** In seed 44, dense 2×1 scored 85/128 against 73/128 for the looped model.
- There was one untuned learning rate, 3 seeds and 128 test problems per seed. The small fixed training set allows memorization.
- The 3-digit test changes length and operand range together, so its failure has no single cause.
