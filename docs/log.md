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

## 2026-12-08: Experiment 1 started; Experiment 2 pre-registered

- Experiment 1 started at 01:00 from commit `c90a8dc`, with a clean tree.
- **Provenance note:** each run records `git_commit` when it *finishes*, but the pipeline keeps the code it loaded at 01:00.
  - Later commits only add opt-in features with unchanged defaults: `train_max_cascade`, `Problem.ripple`, the `explore` command.
  - So every Experiment 1 run executes `c90a8dc` code, even where its metadata shows a later commit.
  - Edits are now made in a separate worktree, so no run is marked dirty.
- Found while designing Experiment 2:
  - **Cascade** counts runs of sum-9 columns whether or not a carry enters them.
  - Most cascade 2–3 problems need the model to rule out a carry, not pass one along. For example, cascade 2 is 1.71% of problems without a carry through the run and 0.855% with one.
  - I added **ripple** (columns a carry actually passes through) as an exploratory breakdown.
- Pre-registered [Experiment 2](protocol-2.md):
  - Training rejects cascades >= 2 (2.80% of data).
  - Arms 2×1, 2×3, 2×6 and 6×1 at 48,000 block-steps, with seeds 1–5 and the learning rates from Experiment 1.
  - Primary rule H3: the H1 statistic on cascades that training never shows.
- **Next:** `scripts\run_experiment_2.py` waits for Experiment 1 to finish, then runs Experiment 2 (about 1.6 GPU-hours) and the exploratory test-time-loop evaluations.
