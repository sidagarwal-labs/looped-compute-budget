# Experiment 8 protocol: fresh-seed confirmation of the 96,000 loop lead

Pre-registered on 2026-12-08, before any seed 11-15 run existed. Already seen:
- Experiments 1-7, including their test results.
- The exploratory 96,000 rate grid, which selected 3e-3 for 2x1 and 1e-3 for 2x3
  on seeds 1-5; the 2x1 selection was at the top of the original grid.

Changes after this commit go under Deviations, with reasons.

## Question

At 96,000 block-steps, does the modest 2x3-versus-2x1 lead persist when:
1. the 2x1 rate grid is extended once above its selected edge, and
2. each arm is evaluated on new training seeds?

## Design

| Setting | Value |
| --- | --- |
| Arms | 2x1 and 2x3 |
| Budget | 96,000 block-steps |
| Initial rate grid | 3e-4, 1e-3, 3e-3; existing runs on seeds 1-5 are reused |
| Grid edge | Per arm, if 3e-4 is selected add 1.5e-4; if 3e-3 is selected add 6e-3; select once over the expanded grid |
| Selection | Seeds 1-5; highest mean final validation macro accuracy, ties to lower rate |
| Confirmation | Seeds 11-15, new initialization and training data for both arms |
| Everything else | Experiment 1 settings: width 128, 4 heads, batch 64, FP32, AdamW, cosine schedule, 5% warmup and final rate 10% of peak |
| Test | Confirmation runs only; 400 examples per cascade; test evaluation seed 20261209 |

Existing selection runs are read from `runs/exp6` and `runs/exp1-rate-check`.
New selection runs go to `runs/exp8-select`; confirmation runs go to `runs/exp8`;
the report goes to `results/experiment-8/`.

The test seed changes the sampled examples while keeping them in the existing hash-based
test split, so they remain excluded from training. The seed was fixed without inspecting
model outcomes. Compared with the previously used test seed 20261208, the selected 20261209
set overlaps by cascade as follows at 400 examples per bucket: 0, 0, 1, 17 and 290
examples (cascades 0-4). The primary cascades 2-3 therefore have 18 overlapping examples
out of 800. Cascade 4 remains secondary and is not part of the decision.

## Primary metric and decision rule

Primary metric: paired per-seed difference on test cascades 2-3, 2x3 minus 2x1.

- **H12:** 2x3 beats 2x1 at 96,000 block-steps.
- Supported if the mean difference is at least 5 percentage points and positive in at least
  4 of 5 seeds.
- "1 loop better" under the mirrored rule; otherwise not supported.
- The 95% t-interval is reported but does not decide the verdict.

## Secondary (reported, no claims)

1. Test accuracy by cascade and the gap on cascades 2-4.
2. The selected validation rate and score for every candidate rate.
3. Number of confirmation runs with final validation cascade-0 accuracy >= 90%.
4. Compare the result with Experiment 6 and the exploratory 96,000 grid.

## Limitations

- One task, one width and one compute budget.
- Selection reuses seeds 1-5 and previously reported validation results.
- The confirmation training seeds are new, but the fixed hash-based test split has been
  inspected in earlier experiments; the primary buckets have only 18 overlapping examples
  with the previous 20261208 test sample.
- The 6e-3 extension is tested once if selected; it remains a grid-edge limitation.

## Commands

```powershell
.\.venv\Scripts\python.exe scripts\run_experiment_8.py
.\.venv\Scripts\python.exe scripts\run_experiment_8.py --write
```

## Deviations

No changes to the registered scientific settings or decision rule.

**Execution/provenance interruption (2026-12-08):** opt-in CUDA-graph support was deployed
while the eager pipeline was still alive. The final spawned worker saved the new
`cuda_graph=False` config field, but the already-imported parent did not recognize it.
Training finished at 16:59; after nine test evaluations, loading the tenth checkpoint failed.

At 17:26 the runner was restarted in a fresh process. It skipped all completed training
and existing evaluations, scored the remaining checkpoint using the registered test seed
and sample size, and finished the report. All ten training configs were checked against
this protocol and remained eager. SHA-256 checks confirmed all ten checkpoints, ten
training metrics files and nine prior test evaluations were unchanged. The default eager
path had been regression-checked against the earlier code on CPU and CUDA before deployment.
See the [report](experiment-8.md) for the result and recovery details.
