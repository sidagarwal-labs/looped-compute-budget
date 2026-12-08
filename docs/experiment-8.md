# Experiment 8: the 96,000 loop advantage survives fresh-seed confirmation

Protocol: [protocol-8.md](protocol-8.md). Results: [analysis](../results/experiment-8/analysis.md),
[per-seed CSV](../results/experiment-8/test.csv), [figure](../results/experiment-8/test.png).

**Status:** done. Five new rate-selection runs and ten confirmation runs finished; all ten
confirmation checkpoints have test scores. Final scoring was recovered after a code-version
mismatch, without retraining or replacing any existing scores (details below).

## Setup

The comparison is 2 stored blocks applied once (2x1) or three times (2x3), with **400,141
parameters in either arm** and a budget of 96,000 block-steps. This buys 48,000 optimizer
updates for 2x1 and 16,000 for 2x3. Width 128, four heads, batch 64, FP32, eager AdamW and
the warmup/cosine schedule remain unchanged.

Rates were selected by final validation macro accuracy on seeds 1-5, reusing the existing
three-rate grid. The registered one-time extension added 6e-3 for 2x1. It selected **6e-3
for 2x1 and 1e-3 for 2x3**. The baseline's validation macro improved only from 92.50% at
3e-3 to 92.88% at 6e-3, and the new choice is still the upper grid edge.

Confirmation uses fresh training seeds **11-15**, not the selection seeds. Each checkpoint
is test-scored on the same 400 problems per cascade at evaluation seed **20261209**.
The primary metric is the mean of cascades 2 and 3, not the five-bucket macro average.

## Primary result

**H12 supported:** three loops minus one loop is **+13.3 percentage points**, with a
95% paired-seed t-interval of **[+4.2, +22.4]** and a positive gap in **5/5 seeds**.

| Arm | Mean test accuracy, cascades 2-3 | Seeds reaching the learning threshold |
| --- | ---: | ---: |
| 2x1, rate 6e-3 | 82.1% | 5/5 |
| 2x3, rate 1e-3 | 95.4% | 5/5 |

The learning threshold is final validation cascade-0 accuracy >= 90%. Both arms meet it
in every seed, so this comparison is not driven by one arm failing to start learning.

| Training seed | 2x1 (%) | 2x3 (%) | Paired gap (points) |
| ---: | ---: | ---: | ---: |
| 11 | 81.750 | 90.625 | +8.875 |
| 12 | 89.875 | 92.625 | +2.750 |
| 13 | 83.625 | 100.000 | +16.375 |
| 14 | 82.250 | 100.000 | +17.750 |
| 15 | 73.000 | 93.750 | +20.750 |

The pre-registered rule requires a mean gap >= 5 points and a positive gap in at least
4/5 seeds; it does not require the interval to exclude zero. Here both the rule and a
positive lower interval bound hold. The interval is across **five paired training seeds**,
not thousands of independent test samples.

![Test accuracy by cascade; error bars are standard deviations across seeds](../results/experiment-8/test.png)

## Secondary results (descriptive)

| Arm | Cascade 0 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2x1 | 100.0 | 100.0 | 94.1 | 70.1 | 67.7 |
| 2x3 | 100.0 | 100.0 | 99.5 | 91.3 | 68.8 |

Values are percentages rounded to one decimal. The largest gain is on cascade 3:
**+21.2 points**, versus +5.4 on cascade 2. Cascade 4 has only one possible answer and
is excluded from the primary comparison.

Including cascade 4, the mean gap on cascades 2-4 is **+9.2 points**, interval
**[-7.2, +25.7]**, positive in **3/5 seeds**. That secondary aggregate is less consistent;
the primary finding should not be described as a win on every difficulty measure.

## What this adds

- [Experiment 6](experiment-6.md) and its exploratory rate check suggested +6.3 points
  at 96,000, interval [-0.7, +13.4], 4/5 seeds. Experiment 8 confirms the direction with
  a wider baseline rate grid, new training seeds and a mostly new test sample.
- [Experiment 7](experiment-7.md) found no supported advantage at 48,000 and a large
  disadvantage at 24,000 after tuning. Recurrence helps here only at the largest of the
  freshly checked budgets, not automatically at every budget.
- This supports a **budget-dependent loop advantage on fixed-width addition**. It does
  not establish a universal scaling law, the exact crossover budget, or the optimal
  loop count. Experiment 8 compares only one and three loops.

## Limitations

- One synthetic task, one width, five confirmation seeds, and one budget in this experiment.
- Both arms trained with all cascade lengths available. This is not a new test of
  generalization to unseen cascade lengths or longer numbers.
- Different budgets in Experiments 7 and 8 use different seed groups and selected rates;
  their results are not a controlled scaling curve.
- The test problems remain in the previously inspected hash-based test partition.
  Exactly 18/800 primary problems overlap the old test sample; none enter training.
- Rate selection uses macro accuracy over cascades 0-4, including the single-answer
  cascade-4 bucket, as registered. The selected 2x1 rate remains a grid edge.
- Block-steps are a training-compute budget, not matched wall-clock time or inference cost.

## Execution interruption and recovery

Training ended at 16:59 on 2026-12-08. The runner scored nine checkpoints, then failed loading
the tenth: its already-imported `TrainConfig` did not recognize the newly saved
`cuda_graph=False` field. The opt-in speed-up had been deployed while the runner was alive,
so its last spawned worker loaded a newer schema than the parent process.

At 17:26, the unchanged restartable runner was invoked in a fresh process. It skipped all
finished training and all nine existing test evaluations, scored the remaining checkpoint,
and wrote the report. SHA-256 checks verified that all ten checkpoints, ten training
metrics files and nine prior test evaluations stayed byte-for-byte unchanged. All ten
configs were checked against the protocol; **none used CUDA graphs**.

The eager training path had been checked against the previous version before deployment
on both CPU and CUDA. Nevertheless, this was an avoidable execution/provenance
interruption: future pipelines should keep a fixed code version through final scoring,
with development in a separate worktree.

Selections, per-example outcome counts, per-seed gaps, intervals and the decision were
independently recomputed from the saved files. The current 42-test suite also passes.
