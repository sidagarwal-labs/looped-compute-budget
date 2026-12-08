# Experiment 5 protocol: does H6 hold at each arm's best learning rate?

Pre-registered. Written on 2026-12-08 at 03:20. Already seen at that point:
- all Experiment 4 results at rate 1e-3, including the test split;
- the console logs of the first three Experiment 4 runs at 3e-3 (seed 1: 2x1, 2x2, 2x3);
- Experiment 1's learning-rate stage, and console logs of its confirmatory runs in progress.

No run at rates 5e-4 or 2e-3 existed. Changes after this commit go under Deviations, with
reasons.

## Question

Experiment 4 found that more loops do not cut the optimizer steps needed before a model
learns (H6, b = +0.14, 95% interval [-0.19, +0.47]), but every arm used the same rate.
If looped models need a different rate, a shared rate could slow them for that reason
alone. Experiment 1 already showed loop-dependent rate sensitivity. In seed 1 of
Experiment 4 at 3e-3, 2x1 reached onset only at step 5,900 and 2x2 never did, while 2x3
did at step 3,300. This experiment gives each arm its best rate from a grid and repeats
the H6 test.

## Design

| Setting | Value |
| --- | --- |
| Arms | 2x1, 2x2, 2x3, 2x4, 2x6 (weight-shared, 400,141 parameters) |
| Rate grid | 5e-4, 1e-3, 2e-3, 3e-3. The 1e-3 and 3e-3 cells are the Experiment 4 runs (identical settings); 5e-4 and 2e-3 are new |
| Optimizer steps | At most 6,000; warmup 300 steps, then constant (`final_lr = 1`), as in Experiment 4 |
| Early stop | New runs stop at the first checkpoint with cascade-0 validation accuracy >= 90% (`stop_accuracy = 0.9`). Onset is that same checkpoint, so stopping does not change it |
| Seeds | 1-5 (`init_seed = data_seed`) |
| Validation | Every 100 steps, validation split, 200 problems per cascade bucket |
| Everything else | Experiment 4 settings |

Runs go to `runs/exp5`; results go to `results/experiment-5/`. The runner waits for
Experiment 4 to finish, then shares the GPU with Experiments 1-3 (wall-clock times only).
New runs cost at most about 1.9 million block-steps (about 2 GPU-hours alone), less with
early stopping.

## Rate selection

Onset T is defined as in Experiment 4: the first checkpoint with cascade-0 accuracy
>= 90%, or 6,000 if never reached. For each arm, select the rate with the lowest median T
over seeds 1-5. Ties go to the lower mean T, then the lower rate
(`loopbudget.analysis.select_onset_rates`).

**Grid edge.** If an arm's selected rate is 5e-4, train that arm at 2.5e-4 (seeds 1-5). If
it is 3e-3, train it at 6e-3. Then select again over all of that arm's rates. This
extension happens once; a selected extension rate is reported as a limitation.

## Decision rule

At each arm's selected rate, fit b per seed (the least-squares slope of log T on log L,
L in {1, 2, 3, 4, 6}) and take the 95% t-interval of the mean over 5 seeds, as in
Experiment 4.

- **H7 (primary): with each arm at its best rate, loops still do not substantially cut
  the optimizer steps needed to learn.**
  - Supported if the interval lies above -0.3.
  - Rejected if it lies below -0.7.
  - Otherwise inconclusive.
  - If any 2x1 run at its selected rate never reaches onset, H7 cannot be supported.
- **Shape (descriptive):** the same bands as Experiment 4.

**Selection bias.** The rate is chosen on the same seeds it is scored on, which lowers each
arm's median T. Arms with noisier onsets gain more from this. At 1e-3, the 2x6 onsets
spread from 1,800 to 5,000 steps; 2x1, apart from one seed, spread from 1,600 to 2,700. So
the bias most likely pushes b down, which makes "supported" harder to reach, not easier.

## Secondary (reported, no claims)

1. The selected rate for each loop count, and the slope of log(selected rate) on
   log(loops). The grid is coarse, so this is descriptive.
2. Median block-steps to onset at each arm's selected rate.

## Exploratory

The oracle slope: for each run, take the fastest onset over all rates tried, then fit b.
This favours noisier arms even more than the selection above.

## Limitations

- Four or five rates, a factor of 1.5-2 apart; a better rate may lie between them.
- Constant schedule only; onset depends on the schedule.
- The H6 and H7 data overlap: the 1e-3 and 3e-3 cells are shared.
- One task, one width, tiny models.

## Commands

```powershell
.\.venv\Scripts\python.exe scripts\run_experiment_5.py           # train, write
.\.venv\Scripts\python.exe scripts\run_experiment_5.py --write   # rewrite results only
```

## Deviations

None yet.
