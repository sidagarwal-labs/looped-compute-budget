# Experiment 6 protocol: does the loop advantage survive more compute?

Pre-registered. Written on 2026-12-08 at 05:10. Already seen at that point:
- all Experiment 1 results, including the test split ([report](experiment-1.md));
- all Experiment 4 results;
- console logs of Experiments 2 and 5 in progress.

No run at 96,000 block-steps existed. Changes after this commit go under Deviations, with
reasons.

## Question

In Experiment 1, one loop was best at 12,000 and 24,000 block-steps, and 2 blocks × 3 loops
was best at 48,000. That leaves two readings:

- **Loops raise a ceiling.** One pass through 2 blocks handles long carry chains poorly
  however long it trains, so the loop advantage persists or grows with more compute.
- **Steps substitute for loops.** 2x1 was still improving at 48,000. With enough optimizer
  steps it catches up, and the advantage shrinks.

This experiment doubles the budget to 96,000 block-steps and checks which reading holds.

## Design

| Setting | Value |
| --- | --- |
| Arms | Experiment 1's: 2x1, 2x2, 2x3, 2x4, 2x6, 6x1 |
| Budget | 96,000 block-steps, so 2xL gets 48,000 / L optimizer steps |
| Learning rates | Experiment 1's, unchanged (`results/experiment-1/learning-rates.json`): 3e-3 for 2x1, 2x2, 2x4; 1e-3 for 2x3, 2x6, 6x1 |
| Seeds | 1-5 |
| Everything else | Experiment 1's (cosine schedule, warmup 5%, final rate 10% of peak, batch 64, 10 validation checkpoints) |
| Test | Scored once after all 30 runs finish; 400 problems per cascade |

Runs go to `runs/exp6`; results go to `results/experiment-6/`. The runner waits for
Experiment 5 to finish, then shares the GPU with Experiment 3. Cost: 2.88 million
block-steps, roughly 5 hours on the shared GPU.

## Primary metric

Mean test accuracy on cascades 2 and 3. Experiment 1's "hard" set also included cascade 4,
but cascade 4 has a single answer (`09999~`), and models that have not learned score
there. For example, 2x6 at 24,000 scored at most 0.5% on cascades 0-3 and 39.1% on cascade 4.
Cascades 2-4 are reported as secondary.

At 48,000, 2x3 led 2x1 on this metric by +11.2 points (4/5 seeds); this was known when this
protocol was written.

## Decision rules

- **H8 (primary): at 96,000 block-steps, 2x3 still beats 2x1 on cascades 2-3.**
  - Per seed, gap = accuracy(2x3) - accuracy(2x1).
  - Supported if the mean gap is >= 5 points and the gap is > 0 in >= 4 of 5 seeds. This is
    the rule used for H1 and H3 (`loopbudget.analysis.compare_arms` with
    `cascades=(2, 3)`).
  - "1 loop better" under the mirrored rule; otherwise not supported.
  - Uninformative if both arms are >= 98% or <= 2% at every cascade.
  - The 95% t-interval of the mean gap is reported but does not decide the verdict.
- **H9: the best loop count does not fall.** Among the 2-block arms, the loop count with the
  highest mean accuracy on cascades 2-3 at 96,000 is >= 3 (ties go to fewer loops;
  `loopbudget.analysis.best_loops`). Supported if so; otherwise not supported.

Reading: H8 and H9 supported fit "loops raise a ceiling"; H8 not supported or "1 loop
better" fits "steps substitute for loops".

## Secondary (reported, no claims)

1. The H8 gap on cascades 2-4, and Experiment 1's H1, H2 and H0 rules applied at 96,000.
2. The H8 gap at 48,000 beside the gap at 96,000 (descriptive; same seeds, separate runs).
3. Mean accuracy on cascades 2-3 and 2-4 for every arm at 12,000, 24,000, 48,000
   (Experiment 1) and 96,000, with the best 2-block loop count at each budget.
4. Learning: every arm gets at least 2.2 times Experiment 4's median onset steps at its
   rate, so every arm is predicted to learn. Reported: seeds whose final validation cascade-0
   accuracy is >= 90%. At 48,000, 2x4 and 2x6 learned in 3 of 5 seeds.
5. Whether 4 or 6 loops overtake 3 loops.

## Exploratory

6x1 minus 2x3 at 96,000 (3x the parameters at the same block applications).

## Limitations

- The rates were chosen at 24,000 on seed 0 and not re-tuned; the cosine schedule is twice
  as long.
- One more budget, so a trend over four budgets with one task and one width.
- Seed spread is large, especially for 2x4 and 2x6.

## Commands

```powershell
.\.venv\Scripts\python.exe scripts\run_experiment_6.py           # train, write
.\.venv\Scripts\python.exe scripts\run_experiment_6.py --write   # rewrite results only
```

## Deviations

None yet.
