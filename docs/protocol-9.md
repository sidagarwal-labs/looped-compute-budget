# Experiment 9 protocol: scaling width, loops, compute and data diversity

Pre-registered on 2026-12-09 before any eight-digit research run in this study.
Already seen: Experiments 0-8. Prior eight-digit, 200-update runs at widths
128/256/512 were timing/memory probes only; their accuracy was not used for design
or selection and their checkpoints were deleted. Small disposable pipeline tests
are software validation, not research results.
Before launch, six 600-update probes at selection-external seed 9001 measured
throughput for the four width/loop settings and two pools. Their validation scores
were not inspected or used for selection; temporary checkpoints were deleted.

Changes after the registration commit belong under Deviations, with reasons.

## Questions

1. Does the three-loop advantage survive on a harder task and a larger model?
2. At the same estimated training compute, how should we allocate compute between
   width, recurrent depth and optimizer updates?
3. Holding model, loops and updates fixed, does access to more unique training
   problems improve generalization?

This is a bounded first scaling grid, not a search until something looks novel.
It does not establish a universal scaling law or an optimal loop count.

## Fixed settings

| Setting | Value |
| --- | --- |
| Task | Eight-digit addition, zero-padded operands; ordinary most-significant-digit-first answer |
| Architecture | Two stored Transformer blocks, four heads, sinusoidal positions, context limit 64; input length 27 |
| Widths | 128 and 256: 400,141 and 1,586,701 parameters |
| Recurrent depth | One or three loops through the same two blocks |
| Training | Batch 64, FP32 CUDA graphs, capturable AdamW; one worker on the RTX 2070 |
| Loss | Existing answer-token cross-entropy, including the stop token; prompts masked |
| Optimizer settings | Weight decay 0.01, gradient clipping 1.0, 5% warmup, cosine decay to 10% of peak rate |
| Stopping | Fixed allocated budget, no accuracy-based early stopping |
| Validation | Ten checkpoints, 200 problems per cascade, seed 20261208 |
| Selection seeds | 100, 101, 102; initialization seed equals data seed |
| Confirmation seeds | 201, 202, 203, 204, 205, paired across every cell |
| Test | Seed 20261210, 400 problems per cascade; confirmation checkpoints only |

All arms use graph mode. Historical eager results are context, not extra cells in
this controlled comparison. No loss, sampling-balance or output-format changes
are bundled into the width/loop comparison.

## Part A: matched-compute grid

Eight cells: two widths x two loop counts x two compute targets. Targets are the
estimated FLOPs of width 128, one loop, eight digits at 96,000 and 192,000
block-steps. They are **203.397267456 and 406.794534912 TFLOPs** per run.
Reference block-steps are labels for the target, not a shared budget for all widths.

For length `T`, width `w`, vocabulary size `V=13`, stored blocks times loops `A`,
batch size `B` and updates `S`, the existing estimator is:

```text
F = 3 * [2 * (A * 12 * w^2 + w * V) + A * 4 * T * w] * T * B * S
S_cell = floor(F_target / F_cell_per_update)
block_step_budget_cell = S_cell * blocks * loops
```

It estimates forward and backward matrix multiplications, not measured hardware
FLOPs. It excludes norms, softmax, biases, optimizer work, validation and setup.
The output projection is not repeated by loops, so exact matching gives slightly
more than one third as many updates to a three-loop model at the same width.

| Reference budget | Width | Loops | Actual block-step budget | Updates | Example draws |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 96,000 | 128 | 1 | 96,000 | 48,000 | 3,072,000 |
| 96,000 | 128 | 3 | 96,258 | 16,043 | 1,026,752 |
| 96,000 | 256 | 1 | 24,462 | 12,231 | 782,784 |
| 96,000 | 256 | 3 | 24,492 | 4,082 | 261,248 |
| 192,000 | 128 | 1 | 192,000 | 96,000 | 6,144,000 |
| 192,000 | 128 | 3 | 192,522 | 32,087 | 2,053,568 |
| 192,000 | 256 | 1 | 48,926 | 24,463 | 1,565,632 |
| 192,000 | 256 | 3 | 48,990 | 8,165 | 522,560 |

Every cell is at or below target by less than one update; the largest shortfall
is approximately 0.022108% (less than 0.023%). Actual and target FLOPs, updates,
parameters and draws are exported.
This tests **compute allocation**, not an isolated causal effect of parameters:
increasing width or loops reduces updates and data exposure at fixed compute.

Training draws are fresh uniform operands with replacement, excluding validation
and test via the existing symmetric unordered-pair hash split. No cascades are
deliberately excluded. Long cascades are naturally rare; eight-digit cascades
near seven may be effectively unseen. Duplicate online draws are allowed.

## Part B: unique-data ablation

At width 256, three loops and the high compute target:

- Fixed pools of **32,768** and **262,144** unique unordered training pairs.
- Both get **8,165 updates / 522,560 example draws** with replacement.
- Compare against the online cell from Part A; that baseline is reused, not an
  independent replication.
- Retune each pool's learning rate with the same selection procedure.

Pools use a separate deterministic RNG tagged by digit count and data seed, so
construction does not consume the minibatch RNG. Within each seed the smaller
pool is a prefix of the larger one. Operand swaps count as the same unique pair;
the first sampled orientation is retained. Every pair passes the training split
and any configured cascade restriction. Infeasible pool sizes fail explicitly.

Available pool size is **not** the number of examples actually visited. Record
the number of unique pool entries visited, a pool SHA-256, pool cascade counts
and construction time. Pool construction is excluded from training time and
reported separately. Online unique-example counts are not measured; example
draws are. Larger pools can change both diversity and rare-cascade coverage.

## Learning-rate selection

For each of the ten cells independently:

1. Train `3e-4`, `1e-3`, `3e-3` on all three selection seeds.
2. Select by mean final validation exact-match accuracy, first averaging equally
   over cascades **0-7**, then equally over seeds. Ties go to the lower rate.
3. If the selected grid rate is `3e-4`, add `1.5e-4` on all selection seeds;
   if it is `3e-3`, add `6e-3`. Extend at most once per cell, on one side only.
4. Reselect over the tried grid. Freeze the choices and hashes of the selection
   records before training any confirmation seed.

A remaining boundary choice is reported, not silently extended again.
Numerically divergent runs count as zero on every cascade; other errors stop
the pipeline rather than being scored as valid results. Failed seeds are not
replaced. This is **140-170 training runs**: 90 initial selection, at most
30 edge-extension, and 50 confirmation runs.

No test scores are produced for selection runs. Test scoring starts only after
all rates are frozen and every confirmation run has completed or diverged.

## Primary metrics and decisions

Primary accuracy: unweighted mean exact-match accuracy over test cascades
**2-7**. The all-9s cascade-8 bucket has only one answer and is excluded from
selection and primary decisions.

- **H13:** at width 256 / high compute, online training, three loops beat one.
- **H14:** at width 256 / three loops / high compute, the large fixed pool beats
  the small fixed pool.

For each contrast, compute the candidate-minus-baseline gap per paired seed.
Supported if the mean is at least **5 percentage points** and positive in at
least **4/5 seeds**; the mirrored rule gives "baseline better"; otherwise not
supported. Report the 95% paired-seed t interval (df=4, critical value 2.776);
the interval is not the decision rule.

Call the comparison uninformative if both arms' seed-mean accuracy is >=98% on
every primary cascade, or both are <=2% on every primary cascade. An arm at the
ceiling versus another at the floor is not discarded by this rule.

Flag **learning-limited** if either arm has fewer than 4/5 seeds with final
validation cascade-0 >=90%. A positive raw performance rule in that situation
is not evidence of a reasoning-specific improvement.

These are two pre-specified heuristic performance decisions, not two
family-wise-error-controlled significance tests. Intervals are unadjusted;
other comparisons are descriptive.

## Secondary outputs

- Every cell's per-seed accuracy, cascade 0/1/8 accuracy, seed-mean primary
  accuracy, seed intervals and loop gaps by width and compute.
- Actual carry-ripple breakdown, preserving per-seed counts and outcomes' order.
- Validation selection scores, selected rates and boundary flags.
- Final validation cascade-0 learned-seed counts; failed runs and failure status.
- Parameters, requested compute, allocated/actual completed updates, draws,
  pool coverage, training/setup time and recorded environment.
- A width-by-compute plot with one/three-loop curves, plus a separate data-pool
  panel. Error bars on the figure are seed standard deviations, not t intervals.

Two widths and two budgets are insufficient to fit a defensible scaling
exponent. Do not mix Experiment 8's four-digit/eager accuracy into the curve,
claim length extrapolation, or call this natural-language chain-of-thought/RL.
If a stable effect survives, a later protocol can add width 512, more loop
counts, another task/representation and independent replication before renting GPUs.

## Execution and provenance

Publish this protocol and tested runner before research training. Execute from
a dedicated detached Git worktree pinned to that commit, while `--root` points
at the ordinary checkout for dashboard-visible outputs. Keep that code snapshot
unchanged through scoring; develop in another worktree.

The runner freezes `plan.json` (design plus Git/runtime provenance) and
`learning-rates.json`, checks saved configs and full budgets before reusing a
run, verifies checkpoint hashes, validates test seed/bucket counts and checkpoint
identity on resume, and checks the source/runtime
between runs. A lock prevents two pipeline copies. After a hard crash, inspect
the PID in the lock and remove it only after confirming the old process stopped.
Incomplete runs are retrained from the start; finished ones are not overwritten.

Output groups: `runs/exp9-select`, `runs/exp9`, `runs/exp9-pools-select`,
`runs/exp9-pools`. Log: `runs/exp9-pipeline.log`. Reports:
`results/experiment-9/{plan.json,plan.csv,learning-rates.json,selection-validation.csv,
test.csv,ripple.csv,analysis.md,test.png}`.

Example from the ordinary checkout, after committing and pushing registration:

```powershell
git worktree add --detach ..\looped-compute-budget-exp9 HEAD
.\.venv\Scripts\python.exe ..\looped-compute-budget-exp9\scripts\run_experiment_9.py --plan
.\.venv\Scripts\python.exe ..\looped-compute-budget-exp9\scripts\run_experiment_9.py --root .
# Same command resumes. Rebuild completed reports without training:
.\.venv\Scripts\python.exe ..\looped-compute-budget-exp9\scripts\run_experiment_9.py --root . --write
```

For software validation only, `--smoke --device cpu --root <temporary-directory>`
uses three digits, widths 16/32, much smaller budgets/pools and separate output
names. `--smoke --device cuda` exercises CUDA graphs. Never count either as
research evidence.

## Deviations

None at registration.
