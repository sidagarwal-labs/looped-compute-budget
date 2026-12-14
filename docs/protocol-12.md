# Experiment 12: staged multidimensional scaling

Registered before research training. Experiment 11 found increasing fitted optimal
loop counts over its tested compute range, but only at one width, with two seeds
and a sparse loop grid. This follow-up expands several axes without conflating them
in a large Cartesian product. It is a bounded screening study, not a search that
continues until a law appears.

## What increases

| Axis | Settings in this study | Control |
| --- | --- | --- |
| Width / parameters | 128 / 400,141; 256 / 1,586,701; 512 / 6,319,117 | Same 48,000 updates, 2 stored blocks, 2 loops, 8 digits |
| Stored blocks | 2, 4, 8 (400,141; 796,685; 1,589,773 parameters at width 128) | Same updates, width, loops and task |
| Task length | 8, 12, 16 digits (27, 39, 51 input tokens) | Same architecture and updates; separately trained tasks |
| Unique training pool | 262,144 and 1,048,576 pairs; online baseline | Same architecture, updates and number of draws |
| Training exposure | 48,000, 96,000, 192,000 updates at 2 loops | Same architecture, batch and task; more training compute |
| Recurrent depth | 1, 2, 3, 4, 6, 8, 16 loops at 768,000 block-steps | Same parameters and approximately the same FLOPs |

The largest loop budget doubles Experiment 11's ceiling of 384,000 block-steps.
At 768,000, one loop gets 384,000 updates / 24,576,000 example draws; sixteen
loops get 24,000 updates / 1,536,000 draws. Repeated blocks add computation, not
stored parameters. The 64-token context is unchanged; every tested length fits.

Wider/deeper models deliberately spend more FLOPs at equal exposure. This avoids
starving them of updates, but does **not** isolate parameter count independently
of training compute. Heads stay at four, so head dimension changes with width.
The eight-digit online baseline is reused across stages, not counted as separate
replications. Width 512 and sixteen digits are not combined in this first study.

## Fixed settings

- Two stored blocks, width 128, two loops, eight digits, 48,000 updates and online
  sampling unless the cell explicitly varies that dimension.
- Batch 64; plain most-significant-digit-first answers; answer-token cross-entropy.
- FP32 CUDA graphs, capturable AdamW, weight decay 0.01, gradient clipping 1.0,
  5% warmup and cosine decay to 10% of the peak rate.
- One GPU worker. No parallel training workers on the shared RTX 2070 after the
  earlier driver reset. Other applications are not stopped or modified.
- Ten validation checkpoints, 200 problems per cascade, validation seed 20261208.
- Rate-selection training seeds **601, 602**.
- Fresh confirmation training seeds **701-705**, paired across cells.
- Initialization and minibatch seeds equal the listed training seed.
- Test seed **20261214**, 400 problems per cascade. Selection checkpoints are
  never evaluated on the test split.
- Fixed budgets; no accuracy-based early stopping, adaptive cell selection, seed
  replacement or changes in response to interim results.

The existing symmetric unordered-pair train/validation/test hash partition is
unchanged. A fresh test sampling seed is not a new partition; overlap with
previous test samples is possible. Historical scores are context, not pooled
into the current comparisons.

## Stages and cell count

1. **Capacity (5 cells):** baseline, widths 256/512, stored blocks 4/8.
2. **Length (2 cells):** 12 and 16 digits, compared descriptively with the baseline.
3. **Data (2 cells):** the two finite pools, with online baseline context.
4. **Compute (8 cells):** 384,000 block-steps at two loops as a bridge, then all seven
   loop counts at 768,000 block-steps.

There are **17 distinct cells**, each with independent rate selection followed by
five confirmation seeds. Each stage completes and is reported before the next
starts. Stages are fixed in advance; results do not decide whether the next stage
runs. The study ends after all four stages, or stops on an infrastructure error.

## Learning-rate selection

For each cell:

1. Train both selection seeds at each of three rates:
   - Width 128 / two stored blocks: **0.001, 0.003, 0.006**.
   - Wider models or more stored blocks: **0.0003, 0.001, 0.003**.
2. Select by arithmetic mean validation output-token loss over cascades
   `0..digits-1`, then equally over selection seeds; ties choose the lower rate.
3. If an endpoint wins, add one rate, half the lowest or twice the highest, on
   both selection seeds. Reselect once and report any remaining boundary choice.
4. Freeze the stage's choices and hashes of selection metrics and loss evaluations
   before training any confirmation seed in that stage.
5. Train all five confirmation seeds, then evaluate test loss and exact match.

Run count: **187-221** (102 initial selection, 0-34 edge-extension, 85
confirmation). Numerically divergent runs are retained with zero accuracy and
`ln(13)` loss by the existing convention. Other errors stop the pipeline rather
than becoming success-shaped results; failed seeds are not replaced.

## Metrics and interpretation

- Primary descriptive metrics: arithmetic mean hard output-token cross-entropy
  and hard exact-match accuracy, each over cascades `2..digits-1`.
- The all-nines final cascade has one possible answer and is excluded.
- Per-cascade values and every seed are exported, not just averages.
- Length comparisons also report **common cascades 2-7**. Even this metric changes
  task and answer length; it is not evidence of length extrapolation or one
  shared scaling curve.
- Final validation cascade-0 >=90% marks a learned run. A contrast is flagged
  learning-limited if either arm has fewer than four learned confirmation seeds.
- Training draws are not unique online examples. Finite pools are nested within
  a seed, using the existing pool generator, and record actual unique entries
  visited, pool hash, cascade counts and setup time in the run metrics.

Five pre-specified contrasts are summarized as paired accuracy differences:

1. Width 512 minus width 128 at equal updates.
2. Eight stored blocks minus two at equal updates.
3. 1,048,576-pair pool minus 262,144-pair pool at equal updates and compute.
4. Two loops at 768,000 minus 192,000 block-steps (four times the updates).
5. Four loops minus two at 768,000 block-steps.

Report mean gaps, positive-seed counts and unadjusted 95% paired-seed t intervals
(`df=4`, critical value `2.776`). These are **descriptive**, not five significance
tests or a pass/fail law-finding rule. Loss and accuracy can disagree. Retain
floor/ceiling cells and learning failures without turning saturation into proof
of equivalence.

The largest-budget loop optimum is reported by the measured grid, including
three and six loops, rather than a quadratic between four sparse points. This
study alone does not estimate a multi-budget loop exponent or interactions among
width, length and depth. Its purpose is to identify which dimension deserves a
subsequent controlled replication.

## Resource calibration

Before registration, 600-update probes at seed 9002 measure runtime and peak GPU
memory for the exact configurations. Only timing/resource fields are inspected;
accuracy is not used to select the design or rates, and temporary checkpoints are
deleted. [timing.json](../results/experiment-12/timing.json) preserves these
measurements, including full 400-per-bucket scoring.

No rented GPU or paid service is used. Runtime estimates scale measured update
times and include setup/scoring; they are not deadlines and depend on GPU sharing.
The finite plan bounds the work even if some larger configurations are slower.
Measured projections total **35.4-41.9 hours** for 187-221 runs. Allow roughly
**40-50 hours** with additional validation checkpoints and process overhead on an
otherwise available GPU; gaming or other load can extend this. The widest model
projects to about 22 minutes per run. Maximum PyTorch-allocated memory in the
probes, including scoring, was 472.2 MiB (not total driver or system GPU usage).

## Provenance, restart and display

Runner: [run_experiment_12.py](../scripts/run_experiment_12.py).

Publish this protocol, runner and tests before training. Run from a clean detached
worktree pinned to the registration commit, with outputs directed to the main
checkout. Keep the pinned source unchanged until scoring finishes.

The runner freezes `plan.json`, configuration tables, stage-specific rate choices
and hashes of completed stage evidence. Before reuse, it checks configs, runtime
and source, full update budgets, checkpoint hashes and evaluation identities.
Incomplete runs restart from their deterministic seed, not a new seed.
A lock prevents duplicate pipelines; stale locks require verifying the old
process has stopped before removal.

- Results: `results/experiment-12/`, with an interim report and six-panel figure
  after each stage.
- Logs: `runs/exp12-pipeline.log`.
- Dashboard-visible runs: `runs/exp12-select/` and `runs/exp12/`.
- CPU/CUDA software checks use separate `*-smoke` directories and are not research.

The pipeline does not automatically launch another study after this one.
