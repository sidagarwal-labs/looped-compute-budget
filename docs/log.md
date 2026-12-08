# Research log

Dated entries, newest last. Each entry states what was done, what was found and
what comes next.

## 2026-12-08: setup and calibration

- Moved the pilot into this repository as [Experiment 0](experiment-0.md): 3 seeds, held-out test.
- Built `loopbudget`, which provides:
  - fixed-width 4-digit addition labelled by carry-cascade length, with hashed train/validation/test splits;
  - compute budgets counted in block-steps;
  - sweeps and per-cascade scoring;
  - the decision rules, implemented as code.
- **Calibration** (2×1 and 2×3, seed 0, validation):
  - Both arms learn the task completely by 64,000 block-steps.
  - Hard-problem accuracy swings by up to 79 points between checkpoints before that.
  - From this, I chose budgets of 12,000, 24,000 and 48,000 block-steps. Details are in the [protocol](protocol.md#calibration-completed-validation-only).
- I fixed the [protocol](protocol.md) and smoke-tested the full pipeline at tiny budgets.
- **Next:** run Experiment 1 with `scripts\run_experiment_1.py`: 18 learning-rate runs, then 90 confirmatory runs, about 5 GPU-hours.
