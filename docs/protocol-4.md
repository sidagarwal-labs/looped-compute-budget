# Experiment 4 protocol: do loops change how many steps a model needs to learn?

Pre-registered. Written on 2026-12-08 while Experiment 1's confirmatory stage was running
(seed 1 of 5). The seed-0 validation histories of Experiment 1's learning-rate stage were
seen and motivated the question; so were the console logs of runs in progress. No
confirmatory analysis and no test results had been seen. Changes after this commit go
under Deviations, with reasons.

## Question

At a fixed number of optimizer steps, does looping the same blocks more times change how
many steps a model needs before it learns to add? Two outcomes have different meanings:

- **Steps fixed** (b = 0 below): a looped model needs as many updates as an unlooped one,
  so at fixed compute it must spend L times more compute just to start learning. Loops
  lose small budgets by starving the optimizer of steps, not by lacking capacity.
- **Compute fixed** (b = -1): L loops cut the steps needed by L, so loops and steps are
  interchangeable.

**Motivation (exploratory, not evidence).** In Experiment 1's learning-rate stage (seed 0,
24,000 block-steps, cosine schedule), at each arm's best rate, the first checkpoint with
cascade-0 accuracy >= 90% came after 1,600-3,600 optimizer steps for every arm that got
there. Block-steps rose with loops (7,200 for 2x1, 21,600 for 2x4); 2x6, with 2,000 steps,
never got there. That is one seed, checkpoints 200-1,200 steps apart and schedules of
different lengths. This experiment matches steps, schedule and checkpoints.

Related: at matched training compute, shared recurrences raise language-model loss
(Schwethelm et al. 2026), and looping and data should be scaled together (Parcae, Prairie
et al. 2026); see [related-work.md](related-work.md). Neither measures when learning
starts as a function of loop count.

## Design

| Setting | Value |
| --- | --- |
| Arms | 2x1, 2x2, 2x3, 2x4, 2x6 (weight-shared, 400,141 parameters) and 6x1 (6 untied blocks, same block applications as 2x3) |
| Optimizer steps | 6,000 for every arm: budget = 6,000 x blocks x loops block-steps |
| Schedule | Linear warmup for 300 steps, then constant (`final_lr = 1`); identical for every arm |
| Learning rates | Primary 1e-3; secondary 3e-3. Each was chosen for some arm in Experiment 1. |
| Seeds | 1-5 (`init_seed = data_seed`) |
| Validation | Every 100 steps (60 checkpoints), validation split, 200 problems per cascade bucket (0-4) |
| Test | Final checkpoint, test split, 400 problems per bucket |
| Everything else | Experiment 1 defaults: width 128, 4 heads, batch 64, AdamW (weight decay 0.01), plain answers, all cascades in training |

Runs go to `runs/exp4`; results go to `results/experiment-4/`. The runner shares the GPU
with Experiments 1-3; this changes wall-clock times (`train_seconds`) only, which no
protocol uses. About 230,000 block-steps per seed and rate, so about 2.5 GPU-hours alone.

## Measure and decision rule

**Onset** T = the first validation checkpoint (in optimizer steps) at which cascade-0
accuracy is >= 90%. A run that never gets there, or diverges, counts as 6,000.

For each seed, fit b = least-squares slope of log T on log L over the 2-block arms,
L in {1, 2, 3, 4, 6} (`loopbudget.analysis.loop_slope`). Report the mean b over the 5 seeds
with a 95% t-interval (t = 2.776, 4 degrees of freedom).

- **H6 (primary, rate 1e-3): loops do not substantially cut the optimizer steps needed to
  learn.** Supported if the interval lies above -0.3; rejected if it lies below -0.7;
  otherwise inconclusive. If any 2x1 run never reaches onset, H6 cannot be supported
  (a censored value at L = 1 would bias b upwards).
- **Shape (descriptive):** step-invariant if the interval lies within [-0.3, 0.3],
  compute-invariant if within [-1.3, -0.7], slower per step if above 0.3.

Block-steps to onset grow as L^(1 + b). Under H6, six loops cut the steps needed by at
most 6^0.3 = 1.7x while each step costs 6x.

## Secondary (reported, no claims)

1. The same slope at rate 3e-3, and for cascades 1-4 at 90% at both rates.
2. Untied depth: onset steps of 6x1 against 2x3 per seed.
3. Equal steps, test split: 2xL against 2x1 (L = 2, 3, 4, 6) and 6x1 against 2x3 on
   cascades 2-4, with protocol-3's paired rule (mean gap >= 5 points, > 0 in at least 4 of
   5 seeds). Here loops get more compute, so this shows what loops buy when compute is free.

## Exploratory

For each Experiment 1 arm and budget, predict "learns" if its step count is at least
Experiment 4's median onset at the same rate. Compare with whether Experiment 1's final
validation cascade-0 accuracy is >= 90%. Experiment 1 uses a cosine schedule, so this is
a rough check.

## Limitations

- Onset depends on the schedule; the constant rate here differs from Experiment 1.
- Two rates only. Looped arms were sensitive to the rate in Experiment 1, and a loop count
  may learn faster at a rate not tried.
- Resolution is 100 steps. The primary measure uses one cascade and one threshold; the
  others are secondary.
- One task, one width, tiny models.

## Commands

```powershell
.\.venv\Scripts\python.exe scripts\run_experiment_4.py           # train, evaluate, write
.\.venv\Scripts\python.exe scripts\run_experiment_4.py --write   # rewrite results only
```

## Deviations

None yet.
