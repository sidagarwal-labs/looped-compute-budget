# Experiment 10 protocol: width scaling at equal optimizer updates

Pre-register before the first research training run. Experiment 9 found that
the wider model often failed to learn the easy bucket under matched estimated
FLOPs, because a wider model received fewer updates. This experiment fixes the
number of updates and sampled examples across widths; compute is intentionally
not matched.

## Question and hypothesis

At equal optimizer updates, does increasing width from 128 to 256 improve
eight-digit addition exact-match accuracy on longer carry cascades?

- **H15:** width 256 minus width 128 has a mean primary-accuracy gain of at
  least 5 percentage points and is positive in at least 4 of 5 paired seeds.
- Mirror the rule for “width 128 better”; otherwise report “not supported”.
- If either arm reaches the easy cascade-0 learning threshold in fewer than
  4 of 5 confirmation seeds, flag the comparison as learning-limited.

This tests equal training exposure, not equal compute or an intrinsic
parameter-count effect independent of training time. Width 256 requires more
estimated FLOPs per update.

## Fixed settings

| Setting | Value |
| --- | --- |
| Task | Eight-digit addition, ordinary most-significant-digit-first output |
| Architecture | Two stored Transformer blocks, four heads, sinusoidal positions |
| Widths | 128 and 256 (400,141 and 1,586,701 parameters) |
| Loops | One for both widths |
| Training | 48,000 optimizer updates; batch 64; 3,072,000 example draws per run |
| Optimizer | FP32 CUDA graph, capturable AdamW; weight decay 0.01; clip 1.0 |
| Schedule | 5% warmup; cosine decay to 10% of selected peak learning rate |
| Validation | 10 checkpoints; 200 problems per cascade; seed 20261208 |
| Selection seeds | 301, 302, 303; init seed equals data seed |
| Confirmation seeds | 401, 402, 403, 404, 405, paired across widths |
| Test | Seed 20261211; 400 problems per cascade; confirmation runs only |
| Learning-rate grid | 0.0003, 0.001, 0.003, 0.006, selected separately per width |

No loss, sampling, output-format or loop-count changes are included. Training
uses the default online sampler and the existing hashed train/validation/test
split. All runs use graph mode and one worker on the RTX 2070.

## Selection procedure

1. Train each width at every listed rate on all three selection seeds.
2. Select by mean final validation exact-match averaged equally across
   cascades 0-7 and then across seeds; ties go to the lower rate.
3. If 0.0003 or 0.006 is selected, test 0.00015 or 0.012, respectively, on all
   selection seeds. Extend at most once.
4. Freeze the selected rate and hashes of its validation records before
   training any confirmation seed. Report a remaining boundary choice.

Expected run count is 34-40: 24 grid-selection runs, 0-6 edge-extension runs,
and 10 confirmation runs. Divergence scores zero; other errors stop the study.
Do not replace a failed confirmation seed.

## Primary metric and decision

Primary accuracy is the unweighted exact-match mean on cascades 2-7; cascade 8
is excluded because it has only one possible answer. Compute the width-256
minus width-128 difference per paired confirmation seed. Support requires a
mean of at least +5 points and a positive gap in at least 4/5 seeds. Apply the
mirrored rule for width 128. Otherwise the result is not supported. Report the
paired-seed 95% t interval (df=4, critical value 2.776), as descriptive context,
not as the decision rule.

Flag learning-limited if either arm has fewer than 4/5 confirmation runs with
final validation cascade-0 accuracy at least 90%. Do not call a learning-limited
gap a capacity or reasoning-specific advantage. Also report per-seed outcomes,
accuracy by cascade, divergence, LR boundary status and actual estimated
compute per width.

## Limitations

- Equal updates and example draws cost roughly four times more estimated
  training FLOPs at width 256; this is a deliberate contrast with Experiment 9.
- One task, two widths, one loop count and one update budget cannot establish a
  scaling law, optimal size or general reasoning result.
- Intervals are conditional on one test sample, unadjusted for multiplicity,
  and descriptive.
- Test scoring occurs only after rate choices and all confirmation runs are
  complete. The test seed and thresholds must not be changed after viewing
  results.

## Execution and provenance

Publish this protocol and runner before research training. Run from a clean,
detached worktree pinned to the registration commit; direct outputs to the
ordinary checkout for dashboard visibility. The runner freezes design and
runtime provenance, checks configs, update/draw counts and checkpoint hashes,
validates test seed and checkpoint identity, and locks against duplicate runs.
Resume only from the same pinned source and environment.

The runner is `scripts/run_experiment_10.py`. Outputs are written to
`results/experiment-10/`; the pipeline log is `runs/exp10-pipeline.log`.
Software smoke tests use separate `*-smoke` output names and are not research.
