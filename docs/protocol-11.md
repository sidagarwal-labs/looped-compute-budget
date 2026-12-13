# Experiment 11 protocol: compute-optimal loop counts (IsoFLOP study)

Pre-register before the first research training run. Experiments 1-10 compared
loop counts at a few matched budgets and found that the sign of the loop effect
depended on the budget. They also found, descriptively, that runs with too few
optimizer updates often failed to learn at all. This experiment measures the
whole loss-against-loops curve at five compute budgets that double each time.
It asks whether the best loop count moves with compute in a regular, power-law
way, as compute-optimal model size does in Chinchilla-style IsoFLOP studies.

## Questions and hypotheses

Training compute is counted in block-steps: optimizer updates x stored blocks x
loops. At a fixed budget, every extra loop costs updates.

- **H16 (compute-optimal loops grow with compute):** let L*(B) be the
  loss-minimizing loop count at budget B. H16 is supported if the least-squares
  slope of log2 L* on log2 B is positive, the same slope is positive when each
  seed is analysed alone, and L* at the largest budget is at least twice L* at
  the smallest. The mirror rule (all slopes negative and a ratio of at most 0.5)
  is reported as "optimal loops shrink with compute". Anything else is "not
  supported". The slope is the reported exponent: L* ~ compute^slope.
- **H17 (optimizer updates gate learning):** for each learning rate, find the
  threshold that best separates runs that learned (final validation cascade-0
  accuracy at least 90%) from runs that did not, using the rule "learned if and
  only if the value is at least the threshold". Do this once for updates and
  once for block-steps, and sum misclassified runs over rates. H17 is supported
  if updates misclassify fewer runs than block-steps and classify at least 90%
  correctly. The mirror is "compute gates learning"; otherwise "not supported".
  Only grid-rate runs count, so every cell contributes the same rates.
- **E1 (exploratory, no decision):** fit loss = E + A (U/u0)^-alpha + B L^-beta,
  with U the number of updates, L the number of loops, and E, A, B >= 0. At a
  fixed budget this form implies L* ~ compute^(alpha/(alpha+beta)). Fit it once
  to the four smaller budgets, predicting the losses and L* at the largest
  budget, and once to all budgets. Report the fitted constants and errors.

A positive H16 result would be a description of this task, width and range,
not a general law for language models.

## Fixed settings

| Setting | Value |
| --- | --- |
| Task | Eight-digit addition, ordinary most-significant-digit-first output |
| Architecture | Two stored Transformer blocks, width 128, four heads (400,141 parameters) |
| Loops | 1, 2, 4, 8 (same weights reused; one loop runs both blocks once) |
| Budgets | 24,000; 48,000; 96,000; 192,000; 384,000 block-steps |
| Updates | budget / (2 x loops): 1,500 to 192,000, batch 64 |
| Optimizer | FP32 CUDA graph, capturable AdamW; weight decay 0.01; clip 1.0 |
| Schedule | 5% warmup; cosine decay to 10% of the peak learning rate |
| Learning-rate grid | 0.001, 0.003, 0.006, chosen separately for each cell |
| Seeds | 501 and 502 at every rate; init seed equals data seed |
| Validation | 10 checkpoints; 200 problems per cascade; seed 20261208 |
| Test | Seed 20261213; 400 problems per cascade |

A cell is one loop count at one budget. The 20 cells form a lattice: cells on
the same anti-diagonal share an update count, so equal-update comparisons
across loop counts come from the same runs. All runs use the default online
sampler and the existing hashed train/validation/test split. Two worker
processes share the RTX 2070; the worker count only changes wall time.

## Selection procedure

Budgets run in ascending order. For each budget:

1. Train every cell at every grid rate for both seeds.
2. Score each finished run on the validation split with teacher-forced
   output-token cross-entropy per cascade. The selection score is the mean of
   cascades 0-7, averaged over seeds. A diverged run scores ln 13 (chance).
3. Pick the lowest score; ties go to the lower rate. If 0.001 or 0.006 is
   picked, train 0.0003 or 0.012 respectively for both seeds, once, and pick
   again among all tried rates. Report a choice still at the edge.
4. Freeze `rates-B<budget>.json`, including hashes of the validation records,
   before any test scoring for that budget.
5. Score every tried rate on the test split (exact match and loss).

Only the selected rate of each cell enters H16. Runs at every rate are kept and
shown in a fixed-rate robustness figure. Expected run count: 120 grid runs plus
0-80 extension runs. Divergence counts as described; other errors stop the
study. No run is replaced or repeated.

## Metrics

- **Primary (H16):** test hard loss, the mean output-token cross-entropy on
  cascades 2-7 (cascade 8 has one possible answer). A cell's value is the mean
  over seeds of log(hard loss), a geometric mean. For each budget, fit a
  quadratic in log2(loops) to the four cell values; L* is 2 to the power of the
  vertex. If the parabola opens downward or the vertex is outside 1-8 loops, L*
  is the best observed loop count and is reported as an edge value.
- **Secondary:** the same analysis on test hard accuracy (exact match on
  cascades 2-7, maximized). Loss is primary because it keeps changing after
  accuracy reaches 0% or 100%, which happened often in earlier experiments.
- **Learning:** final validation cascade-0 accuracy of at least 90%. Also
  record the first validation checkpoint (in updates) that reaches it.

## Analysis rules

- H16 is decided on the pooled cell values and repeated for each seed alone,
  always at the rates selected from both seeds. Report every L*, whether it is
  interior or an edge value, and the fitted exponent.
- Interim reports are written after each budget and labelled INTERIM. Nothing
  in the design changes in response to them.
- Figures: IsoFLOP curves of loss and accuracy against loops by budget, with
  fitted optima; L* against compute on log-log axes; heatmaps of loss and
  learning over the loop-update lattice; learning curves against updates and
  against block-steps (collapse check); and curves at each fixed rate.

## Limitations

- One task, one width, two stored blocks and four loop counts. A quadratic
  through four points leaves one degree of freedom, and L* between grid points
  is an interpolation.
- Two seeds. Rates are selected on validation data from the same seeds that are
  then scored on test data, which can favour all cells slightly. The split
  reduces this but does not remove it.
- Five budgets span a factor of 16. An exponent fitted over that range
  describes it; extrapolation is not claimed.
- Block-steps ignore the small embedding and output-layer cost; estimated FLOPs
  within a budget differ by less than 0.4% across loop counts.
- Earlier experiments suggest some low-update cells will not learn at all,
  which may make loss curves flat or non-convex at the smallest budgets.

## Execution and provenance

Publish this protocol and runner before research training. Run from a clean,
detached worktree pinned to the registration commit; direct outputs to the
ordinary checkout for dashboard visibility. The runner freezes design and
runtime provenance and each budget's rate choices. It checks configs, update
and draw counts and checkpoint hashes, validates evaluation seeds and
checkpoint identity, and locks against duplicate runs. Resume only from the
same pinned source and environment.

The runner is `scripts/run_experiment_11.py`; the analysis rules live in
`loopbudget/isoflop.py`. Outputs are written to `results/experiment-11/`; the
pipeline log is `runs/exp11-pipeline.log`. Software smoke tests use separate
`*-smoke` output names and are not research.
