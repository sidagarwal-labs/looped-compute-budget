# Experiment 7 protocol: the loop advantage with tuned rates on fresh seeds

Pre-registered. Written on 2026-12-08 at 07:45 (commit `fe12b1f`). Already seen at that point:
- all results of Experiments 1, 2, 4 and 5, including the test split;
- the exploratory rate check ([log](log.md)): at 48,000 block-steps, 2x1 at 1e-3 scored
  83.5% on test cascades 2-3 against 75.4% at 3e-3, and 2x3 (1e-3) led it by +3.1 points
  (3/5 seeds); final validation of 2x1 and 2x3 at 3e-4 at 48,000;
- seed-1 validation of some Experiment 6 runs at 96,000, and console logs of Experiments 3
  and 6 in progress.

No run with seeds 6-10 existed. At 24,000, no seed 1-5 run existed except at Experiment 1's
rates. Changes after this commit go under Deviations, with reasons.

## Question

Experiment 1 found that 2 blocks × 3 loops beat 1 loop at 48,000 block-steps but not at
24,000. Each arm's rate was tuned on seed 0 at 24,000 only, and the rate check showed that the
48,000 result depends on that choice. This experiment repeats the comparison with each arm's
rate tuned at each budget on seeds 1-5, and decides it on fresh seeds 6-10.

## Design

| Setting | Value |
| --- | --- |
| Arms | 2x1 and 2x3 |
| Budgets | 24,000 and 48,000 block-steps |
| Rate grid | 3e-4, 5e-4, 1e-3, 2e-3, 3e-3 |
| Selection seeds | 1-5. Existing runs are reused: Experiment 1 (its rates) and the rate check (3e-4 and 1e-3 for 2x1, 3e-4 and 3e-3 for 2x3, at 48,000) |
| Confirmation seeds | 6-10: new weights and new training data (data seed = seed) |
| Everything else | Experiment 1's (cosine schedule, warmup 5%, final rate 10% of peak, batch 64, width 128) |
| Test | Confirmation runs only, scored once after all train; 400 problems per cascade |

Left out:
- 12,000: 2x3 gets 2,000 optimizer steps, below its median onset in Experiment 5 (2,500).
- 96,000: Experiment 6 covers it, and its seed-1 runs were near 100% on every cascade, so a
  comparison there is likely uninformative.

Runs go to `runs/exp7-select` (new grid cells) and `runs/exp7` (seeds 6-10). Results go to
`results/experiment-7/`. The runner starts when the rate grid finishes and shares the GPU with
Experiments 3 and 6.

Cost: 12 new grid cells (1.92 million block-steps), up to 0.72 million for the grid edge, and
0.72 million for confirmation.

## Rate selection

For each arm and budget, select the rate with the highest mean final validation macro accuracy
(mean over cascades 0-4, 200 problems each) over seeds 1-5. Ties go to the lower rate. A
diverged run counts as 0. This is Experiment 1's rule, applied at each budget on 5 seeds.

**Grid edge.** If the selected rate is 3e-4, train 1.5e-4; if it is 3e-3, train 6e-3 (seeds
1-5). Then select again over all of that arm's rates. This happens once; a selected extension
rate is reported as a limitation.

## Primary metric

Mean test accuracy on cascades 2 and 3, as in [Experiment 6](protocol-6.md) (cascade 4 has
one answer, which models that have not learned can score on).

## Decision rules

Per seed, gap = accuracy(2x3) - accuracy(2x1), with each arm at its selected rate for that
budget. The rule is `loopbudget.analysis.compare_arms` with `cascades=(2, 3)`: supported if the
mean gap is >= 5 points and > 0 in >= 4 of 5 seeds; "1 loop better" under the mirrored rule;
uninformative if both arms are >= 98% or <= 2% on every cascade; otherwise not supported. The
95% t-interval is reported but does not decide.

- **H10 (primary): at 48,000, 2x3 beats 2x1** on seeds 6-10.
- **H11: at 24,000, the same rule.** Experiment 1 predicts "not supported" or "1 loop better".

Reading:
- H10 supported, H11 not: Experiment 1's finding (loops pay off above a budget) holds with
  tuned rates.
- H10 not supported: Experiment 1's 48,000 win was mostly rate tuning.

## Secondary (reported, no claims)

1. The selection table: validation macro and cascades 2-3 for every arm, budget and rate.
2. Test accuracy per cascade at the selected rates, and seeds with final validation cascade-0
   accuracy >= 90%.
3. The gaps on cascades 2-4.
4. Experiment 1's gaps (its rates, seeds 1-5) beside the new ones.
5. Whether selecting on validation cascades 2-3 instead of macro would pick a different rate.

## Limitations

- One task, one width, one schedule.
- Test results at Experiment 1's rates are known for seeds 1-5. Selection uses validation only,
  and the verdicts use seeds 6-10 only.
- Grid points are 1.5 to 3 times apart; a better rate may lie between them.

## Commands

```powershell
.\.venv\Scripts\python.exe scripts\run_experiment_7.py           # train, write
.\.venv\Scripts\python.exe scripts\run_experiment_7.py --write   # rewrite results only
```

## Deviations

None yet.
