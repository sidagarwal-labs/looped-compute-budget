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

## 2026-12-08: Experiment 3 pre-registered

- Added an opt-in `answer_format` (default `plain`, unchanged):
  - `reversed`: least significant digit first, no extra tokens.
  - `carries`: writes each column's carry bit, then the sum (`1111=10000~` for 4999+5001).
  - Budgets still count block-steps at the plain length. A longer format gets proportionally fewer steps, so training FLOPs stay matched within 1%.
  - Scoring is strict: written carries must be right too. A test confirms one-pass scoring equals greedy decoding with a scratchpad.
- Pre-registered [Experiment 3](protocol-3.md), written versus latent carries at the same parameters and training compute:
  - **H4:** carries 2×1 beats plain 2×3 on cascades 2–4 (all cascades trained).
  - **H5:** the same with cascades >= 2 never trained, against Experiment 2's runs.
  - The plain arms reuse the Experiment 1 and 2 runs. A new 2×1 run shares initial weights and training problems with the plain 2×1 run of the same seed.
  - Exploratory: a faithfulness probe flips one written carry bit and checks whether the sum follows it.
- Learning-rate stage, seed 0 validation curves (seen before this entry; not a result): 2×1 at 3e-3 reached about 94% on cascades >= 2 by 24,000 block-steps, while 2×3 barely learned at 3e-3 and at 3e-4. Looped models may be more sensitive to the learning rate.
- Runs take about 1.6 minutes per 24,000 block-steps, so Experiment 1 should end around 04:30, Experiment 2 around 05:45 and Experiment 3 around 07:30.
- **Next:** `scripts\run_experiment_3.py` waits for Experiment 2, then runs about 1.6 GPU-hours.

## 2026-12-08: Experiment 1 learning rates chosen

- Seed 0, 24,000 block-steps, validation ([table](../results/experiment-1/lr-validation.md), [curves](../results/experiment-1/lr-curves.png)). Chosen: 2×1, 2×2, 2×4 at 3e-3; 2×3, 2×6, 6×1 at 1e-3.
- Looped arms are far more sensitive to the learning rate. Validation macro accuracy at 3e-4 / 1e-3 / 3e-3:
  - 2×1: 64.8 / 78.6 / 96.5
  - 2×3: 17.0 / 84.7 / 8.8
  - 2×6: 10.0 / 10.1 / 6.8, so no rate works in 2,000 steps.
- 2×6 scores about 0% on cascades 0–3 but 45–48% on cascade 4, whose only answer is `09999~`. This is the cascade-4 caveat in the [protocol](protocol.md) seen in practice: a collapsed model can score there.
- **Exploratory, seed 0 only, coarse checkpoints:** cascade-0 accuracy jumps up sharply. At each arm's best rate, the first checkpoint at >= 90% comes after a similar number of *optimizer steps*: 3,600 (2×1), 2,400 (2×2), 2,400 (2×3), 2,700 (2×4), 1,600 (6×1). In block-steps the jump comes later as loops increase: 7,200, 9,600, 14,400 and 21,600. If this holds across seeds, then at matched compute, loops delay the point where learning starts.
- **Next:** test the optimizer-step pattern on the 5-seed confirmatory runs.

## 2026-12-08: Experiment 4 pre-registered

- The onset pattern above came from one seed, checkpoints up to 1,200 steps apart and cosine schedules of different lengths, so it cannot separate loops from schedule length.
- [Experiment 4](protocol-4.md) isolates it:
  - every arm (2×1 to 2×6, plus 6×1) gets 6,000 optimizer steps at a constant rate after warmup;
  - validation every 100 steps; 5 seeds at 1e-3 (primary), then at 3e-3.
- **H6:** the slope b of log(onset steps) on log(loops) has a 95% interval above -0.3. b = 0 means loops do not change the steps needed; b = -1 means loops replace steps one for one.
- Added `onset_steps` and `loop_slope` (`loopbudget/analysis.py`) and tests, including a check that a censored 2×1 run blocks "supported".
- Experiment 4 shares the GPU with Experiments 1–3 (GPU utilization was 25%). Only wall-clock times change.

## 2026-12-08: Experiment 4 primary result

- Rate 1e-3, seeds 1–5, finished at 03:12 ([report](experiment-4.md)).
- **H6 supported:** b = +0.14, 95% interval [-0.19, +0.47], no censored runs. Median onset: 2,300, 2,100, 2,800, 2,400 and 3,600 steps for 1, 2, 3, 4 and 6 loops.
- 6×1 reached onset before 2×3 in all 5 seeds, but at equal steps 2×3 beat 6×1 on cascades 2–4 by 12.9 points (0/5 seeds favour 6×1).
- At equal steps, 2×2, 2×3 and 2×4 beat 2×1 on cascades 2–4 (+5.3, +13.8, +9.4 points); 2×6 did not pass the rule (3/5 seeds).
- **Next:** rate 3e-3 (running), then compare with Experiment 1 at matched compute.

## 2026-12-08: Experiment 5 pre-registered

- Experiment 4 gave every arm the same rate. In its seed 1 at 3e-3, 2x1 reached onset only at step 5,900 and 2x2 never did, while 2x3 did at 3,300. So the best rate may depend on loops, and a shared rate could explain H6.
- [Experiment 5](protocol-5.md) adds rates 5e-4 and 2e-3 to Experiment 4's 1e-3 and 3e-3, picks each arm's rate with the lowest median onset, and refits b (**H7**, same bands as H6). If an arm's best rate is at the grid edge, the grid is extended by one rate for that arm.
- Added `stop_accuracy` to `TrainConfig` (off by default): new runs stop at onset, which roughly halves their cost without changing onset. Added `select_onset_rates` and tests (28 pass).
- **Next:** Experiment 5 starts automatically when Experiment 4 finishes.

## 2026-12-08: Experiment 4 finished; Experiment 5 started

- Rate 3e-3 finished at 04:36 ([report](experiment-4.md#rate-3e-3-secondary)). A constant 3e-3 slowed onset for every arm, and 13 of 30 runs never reached it. The slope is inconclusive (+0.10, [-0.30, +0.49]) because two 2x1 runs never reached onset.
- Untied 6x1 broke down at 3e-3 (1/5 seeds reached onset, against 4/5 for 2x3), although it learned fastest at 1e-3.
- Experiment 5 started at 04:36, when Experiment 4 finished. Its grid is 5e-4, 1e-3, 2e-3 and 3e-3. Since 3e-3 was the slowest rate for every arm, the selected rates should fall in 5e-4 to 2e-3.

## 2026-12-08: Experiment 1 finished

- All 90 confirmatory runs finished at 04:59 with none diverged; the test split was scored once ([report](experiment-1.md)).
- **48,000 block-steps:** 2x3 beat 2x1 on cascades 2-4 (83.0% against 61.8%, 5/5 seeds), with both at least 99.9% on cascade 0. H1 supported (mean D +21.2) and H0 rejected. The result holds without the cascade-4 bucket (exploratory D +11.2, 4/5).
- **24,000:** H1 not supported (mean D -5.1, 1/5). 2x1 led 2x3 on cascades 2-4.
- **12,000:** H1 and H2 pass by the rules, but this is an artifact. 2x3 was at most 0.25% on cascade 0 in 4 of 5 seeds; D was positive because it lost by less on hard cascades, and H2 rests on the single-answer cascade 4. Reported as is; the report flags it.
- Exploratory: the best 2-block loop count by hard accuracy was 1, 1 and 3 at the three budgets. Experiment 4's onset steps predicted which arms had learned in 16 of 18 arm-budget cells. Together these fit the picture that loops need about L times the compute to start learning, and only then help.
- Experiment 2 started automatically at 04:59.

## 2026-12-08: Experiment 6 pre-registered

- Experiment 1 leaves two readings: loops raise a ceiling on long carry chains (the advantage persists), or 2x1 just needs more steps (it catches up). 2x1 was still improving at 48,000 (cascades 2-3: 70.7% at 24,000, 75.4% at 48,000), so the data do not yet separate them.
- [Experiment 6](protocol-6.md) reruns Experiment 1's arms and rates at 96,000 block-steps. **H8:** 2x3 still beats 2x1 on cascades 2-3. **H9:** the best 2-block loop count stays >= 3.
- The primary metric drops cascade 4, whose single answer lets unlearned models score; cascades 2-4 are secondary.
- Added a `cascades` option to `compare_arms` (default unchanged) and `best_loops`, with tests (30 pass). The analysis was dry-run on Experiment 1's 48,000 runs relabelled as 96,000, then deleted.
- **Next:** Experiment 6 starts automatically when Experiment 5 finishes (about 5 hours).

## 2026-12-08: Experiment 5 finished; exploratory rate check for 2x1

- Experiment 5 finished at 06:14 ([report](experiment-5.md)). **H7 supported:** with each loop count at its best rate, b = +0.14, 95% interval [-0.19, +0.47] (per-seed slopes differ from H6's; the mean matches by coincidence). Block-steps to onset: 4,600 for 1 loop, 36,000 for 6.
- 3 loops selected the lowest rate, 5e-4, so 2.5e-4 was added; it was slower (median 4,400) and 5e-4 stayed selected.
- Experiment 6 started at 06:14.
- **Exploratory check, stated before running.** Experiment 1 tuned each arm's rate on one seed at 24,000 block-steps and reused it at 48,000. 2x1 got 3e-3; a lower peak rate may suit longer training, so 2x1 may have been under-tuned at 48,000, which would inflate the loop advantage. Check: 2x1 at 1e-3, budgets 48,000 then 96,000, seeds 1-5, Experiment 1 settings otherwise (`runs/exp1-rate-check`). Readout: mean test accuracy on cascades 2-3, paired by seed, against 2x1 at 3e-3 and 2x3 at 1e-3 at the same budget. If 2x1 at 1e-3 comes within 5 points of 2x3 at 48,000, the 48,000 loop advantage is at least partly a tuning artifact.

## 2026-12-08: Experiment 2 finished; Experiment 3 started

- Experiment 2 finished at 06:30 ([report](experiment-2.md)). **H3 not supported:** with cascades 2-4 never in training, D = -2.2, 95% interval [-25.7, +21.2], 3/5 seeds. 2x1 and 2x3 were 100% on cascade 0 in every seed, so the test was informative.
- The H0 analogue is rejected only at the threshold: 2x3 beat 2x1 on cascade 2 by exactly 5.0 points (4/5 seeds), and lost on cascades 3-4.
- Exploratory: holding out long cascades cost 2x3 more than 2x1 (cascade 3: 37.7 against 18.5 points). Extra test-time loops never helped: every arm that had learned peaked on cascade 0 at its training loop count. The ripple split showed no consistent pattern (the cascade-3 ripple-3 gap flipped sign between Experiments 1 and 2), so no claim is made.
- Experiment 3 started at 06:38.

## 2026-12-08: Rate check at 48,000: the loop advantage is partly a tuning artifact

- 2x1 at 1e-3 (instead of Experiment 1's 3e-3) at 48,000 block-steps, seeds 1-5, test cascades 2-3: **83.5%** against 75.4% at 3e-3 (+8.1, 4/5 seeds). Validation agrees (+9.3, 4/5), so this is not a test-picked rate.
- 2x3 at 1e-3 scored 86.6%. Its lead over 2x1 at 1e-3 is +3.1 points, 95% interval [-11.6, +17.8], 3/5 seeds. By the readout stated before running, **Experiment 1's 48,000 loop advantage is at least partly a rate-tuning artifact**: the rates were tuned on one seed at 24,000 and 3e-3 was too high for 2x1 at 48,000. The pre-registered Experiment 1 verdict stands under its protocol, but it is not robust to this.
- **Symmetric check, stated before running.** 2x3's rate was also tuned only at 24,000. Fill Experiment 1's grid (3e-4, 1e-3, 3e-3) at 48,000 for both arms: new runs 2x3 at 3e-4, 2x1 at 3e-4, 2x3 at 3e-3, seeds 1-5 (`runs/exp1-rate-check`). Each arm takes the rate with the highest mean final validation macro accuracy over seeds 1-5 (Experiment 1's selection metric; ties to the lower rate). Readout: test cascades 2-3, 2x3 minus 2x1 at the selected rates, Experiment 1's rule (mean >= 5 points and > 0 in at least 4 of 5 seeds).
- The 96,000 2x1 runs at 1e-3 are running; they give the same check for Experiment 6, whose 2x1 arm uses 3e-3.

## 2026-12-08: Experiment 7 pre-registered

- [Protocol](protocol-7.md). The rate check suggests Experiment 1's 48,000 loop win depends on its rate choice (tuned on seed 0 at 24,000 only). Experiment 7 tunes 2x1 and 2x3 separately at 24,000 and 48,000 on a five-rate grid (3e-4 to 3e-3, seeds 1-5, validation macro), then decides on fresh seeds 6-10. H10: 2x3 beats 2x1 at 48,000 on test cascades 2-3. H11: the same at 24,000.
- The runner waits for the rate grid, then shares the GPU with Experiments 3 and 6. Fixed before any 5e-4 or 2e-3 run, any 24,000 grid run, or any seed 6-10 run existed.
- Process note: the rate check's final `evaluate` call stopped at the first run already scored (`FileExistsError`), so the 96,000 runs and 2x3 at 3e-4 were test-scored afterwards with a loop that skips scored runs. Same settings (400 per cascade).

## 2026-12-08: Rate grid at 48,000: the loop win does not survive tuning both arms

- Grid finished at 07:59 ([report](rate-check.md)). By the rule stated before the runs, both arms select 1e-3 (validation macro: 2x1 86.2, 2x3 89.5). On test cascades 2-3, 2x3 leads 2x1 by **+3.1 points, 95% interval [-11.6, +17.8], 3/5 seeds**: below the rule. Checked against the raw `eval-test.json` counts with a separate script.
- At Experiment 1's rates the lead was +11.2 (4/5). Moving 2x1 from 3e-3 to 1e-3 accounts for 8.1 of those points. Validation and test rank the rates identically for both arms.
- 2x3 is the more rate-sensitive arm (cascades 2-3 range 53.6-86.6 across the grid, 2x1 75.4-83.5).
- Experiment 7 started training at 07:59 (the 24,000 grid first).

## 2026-12-08: Experiment 3 finished: output format beats loops

- Finished at 09:32 ([report](experiment-3.md)). **H4 and H5 supported.** Written carries on 2x1 minus plain 2x3, test cascades 2-4 at 48,000: +17.0 points, 95% interval [+3.8, +30.2], 4/5 seeds (seen cascades); +52.8, [+46.1, +59.5], 5/5 (cascades 2-4 never in training).
- Both new formats (written carries, reversed output) scored 100% on every cascade at 48,000, in both regimes. Across all 40 new-format runs the test split had 2 errors in 80,000 problems.
- Rate caveat (exploratory): against plain 2x1 at 1e-3, its best rate in the rate check, carries still lead by +23.9, [+9.1, +38.7], 5/5.
- Exploratory faithfulness: flipping one written carry bit almost never leaves the sum unchanged (0.1-0.7% of flips). A post hoc rule, digit i = clamp(a_i + b_i + carry into i - 10 × carry out of i, 0, 9), predicts the whole written sum in 98.0% of flips on average (`scripts/carry_rule.py`). Found after looking at one run, so exploratory.
- The H4/H5 numbers were checked against the raw `eval-test.json` counts with a separate script.
## 2026-12-08: Why runs are slow; live dashboard

- From the timestamped pipeline logs (376 runs, 01:00-10:39): 19.8 job-hours of training. Median wall time per optimizer step with one job on the GPU is about 4.5 ms + 3.6 ms × block applications (11.7 ms for 2, 26.1 for 6, 47.5 for 12). A second concurrent job slowed each job by 0-9%; a third by 7-34%.
- The PyTorch profiler (run while other experiments shared the GPU) shows the GPU busy for 16-22% of each step, about 0.2 TFLOP/s against the RTX 2070's ~7.5 TFLOP/s fp32 peak. The model is tiny (width 128, batch 64, 15 tokens, fp32), so steps are bound by Python and kernel-launch overhead (115 kernels per step for 2x1, 615 for 2x6), not arithmetic. Validation takes under 1.1% of wall time and data generation 0.85 ms per step.
- Runs inside a pipeline are sequential, and pipelines waited on each other. More parallel jobs, larger batches, CUDA graphs or a Linux GPU would help later experiments; none were changed mid-protocol.
- Added `python -m loopbudget dashboard` (read-only, stdlib only): pipeline progress with ETAs from the logs, a run table with validation/test accuracy by cascade, per-run curves, and the reports and figures.

## 2026-12-08: Experiment 6 finished: a smaller loop lead at 96,000

- Finished at 10:44 ([report](experiment-6.md)). **H8 supported, narrowly:** 2x3 minus 2x1 on test cascades 2-3 at 96,000 block-steps, +6.3 points, 95% interval [-0.7, +13.4], 4/5 seeds (seed 1 tied). **H9 not supported:** 2 loops scored highest (97.6%), then 3 (94.9%) and 4 (94.8%); 1 loop 88.6%, 6 loops 85.7%.
- Every arm learned in every seed. The 2x3 lead was +11.2 at 48,000 (separate runs).
- Rate check at 96,000 (exploratory, partial grid): validation picks 2x1's 3e-3 over 1e-3 (92.5 against 88.5), so unlike at 48,000 the 2x1 rate does not explain the gap. 2x3 was run at 1e-3 only.
- H8, H9 and the validation means were checked against the raw `eval-test.json` and `metrics.json` files with a separate script.

## 2026-12-08: Parallel training jobs

- Each training process keeps one CPU core busy while the GPU idles most of each step (see "Why runs are slow"), so several processes can share the GPU. Benchmark: k identical 2x3 jobs (1,500 steps) started together while Experiment 7 kept training, so k + 1 trainers. Total steps/s over the k jobs: 20.5, 30.6, 42.5, 44.5 for k = 1-4 (mean ms/step per job 48.8, 66.3, 72.0, 91.2). Adding Experiment 7's own rate, combined block-steps/s were 215, 257, 327 and 341 for 2-5 trainers: little gain past 4. With 4 trainers the CPU was 93-95% busy and the GPU 31%.
- All 10 benchmark jobs ended with the same weights (identical SHA-256) and loss. Concurrency changes wall time (`train_seconds`) only, as [protocol 4](protocol-4.md) assumed.
- Added `sweep --workers N` (N long-lived worker processes; the parent alone writes the log, prefixing each line with `[wN]`) and `sweep --log PATH` (timestamped pipeline log ending in `Done:`). A/B on a 6-run sweep (2x1 and 2x3, 6,000 block-steps, seeds 1-3, Experiment 7 training throughout): 582 s with 1 worker, 244 s with 3 (2.38x; 61.8 against 147.3 block-steps/s). All 6 runs had tensor-identical weights and identical per-example validation outcomes in both modes. The summed `train_seconds` barely moved (543.5 against 543.6 s); the gap to 3x is worker start-up (10-35 s each) and the last run training alone.
- The dashboard's "Running now" view lists every concurrent job with its worker, progress and end time; the stage ETA counts parallel workers.
- Experiment 7 keeps its sequential schedule: it was not changed mid-run, although protocols fix what is trained, not how runs are scheduled.

## 2026-12-08: Rate grid at 96,000 (exploratory), rule stated before running

- Experiment 6's limitation: at 96,000 only 2x1 at 1e-3 and 3e-3 and 2x3 at 1e-3 exist. Fill the rest of Experiment 1's grid: 2x3 at 3e-4 and 3e-3, 2x1 at 3e-4, seeds 1-5 (15 runs in `runs/exp1-rate-check`, test-scored with 400 problems per cascade like the others).
- Same rule as at 48,000 ([rate check](rate-check.md)): each arm takes the rate with the highest mean final validation macro accuracy over seeds 1-5 (ties to the lower rate). Readout: 2x3 minus 2x1 on test cascades 2-3, paired by seed; Experiment 1's rule, mean >= 5 points and > 0 in at least 4 of 5 seeds. Exploratory: the rates are selected and scored on the same seeds.
- First real use of `sweep --workers 2`, sharing the GPU with Experiment 7 (`runs/rate-grid-96k.log`).

## 2026-12-08: Experiment 7 finished: the 48,000 loop win does not survive tuned rates

- Finished at 12:39 ([report](experiment-7.md)). Every arm selected 1e-3 at both budgets. **H10 not supported:** 2x3 minus 2x1 on test cascades 2-3 at 48,000, -0.2 points, 95% interval [-21.4, +20.9], 2/5 seeds. **H11: 1 loop better** at 24,000: -45.9, [-82.5, -9.2], 0/5; 2x3 learned in only 2/5 fresh seeds.
- By the protocol's reading, Experiment 1's 48,000 win was mostly rate tuning. At 48,000, 2x3 was 7.3 points lower than 2x1 on cascade 2 and 6.8 and 18.4 points higher on cascades 3 and 4 (descriptive).
- Exploratory: seed s gives both arms the same initial weights and batches. The seeds where 2x3 never learned at 24,000 (6, 8, 9) were the three slowest 2x3 seeds at 48,000 (onset at 4,000 steps or later; 2x3 gets 4,000 steps at 24,000), as the onset account predicts.
- Selections, gaps, intervals and verdicts were checked against the raw `eval-test.json` and `metrics.json` files with a separate script.

## 2026-12-08: Faster training steps (benchmark only, nothing changed)

- One 2x3 training step (batch 64), five ways, 3 interleaved rounds of 150 steps, while two 96,000 grid runs shared the GPU (absolute times are inflated). Median ms per step: eager (current code) 38.0; eager without data generation 36.7; eager at batch 320 47.8 (5x the examples for 1.26x the time); the whole step captured as one CUDA graph 11.7 (3.25x faster); 5 independent models in one process with `torch.func.vmap` 108.9 per step, 21.8 per model (1.74x; PyTorch has no batching rule for the attention backward and falls back to a slower path).
- The CUDA graph needs `AdamW(capturable=True)` with the rate held in a tensor. Replaying the graph matched eager training with the capturable optimizer exactly (largest parameter difference 0 after 1, 10 and 300 steps). The capturable optimizer itself differs from the default by 7.5e-9 after 1 step, growing to 1.4e-3 after 300, so it cannot reproduce existing runs bit for bit: new experiments only.
- `torch.compile` was not tried (triton is not installed).

## 2026-12-08: Rate grid at 96,000: the loop lead survives tuning (exploratory)

- Finished at 13:24 ([rate check](rate-check.md)). By the rule stated before the runs, both arms keep Experiment 1's rates: 2x1 at 3e-3 (validation macro 92.5; 88.5 at 1e-3, 87.5 at 3e-4) and 2x3 at 1e-3 (95.9; 95.0 at 3e-3, 84.5 at 3e-4). The tuned gap is therefore Experiment 6's H8 gap: +6.3 points, 95% interval [-0.7, +13.4], 4/5 seeds, which meets the rule.
- 2x1's selected rate is the top of the grid; a higher rate was not run. Rates were selected and scored on the same seeds.
- With Experiment 7: once both arms are tuned, 3 loops do not beat 1 at 48,000 but lead modestly at 96,000. A pre-registered test at 96,000 on fresh seeds would decide it.
- Checked against the raw files with a separate script. The 15 runs used `sweep --workers 2` with no errors.

## 2026-12-08: CUDA graphs on an idle GPU (benchmark only, nothing changed)

- Same 2x3 step as above, 45 s per setting, k processes started together, nothing else training. Total steps/s: eager 33.3 (1 process), 87.1 (3), 126.6 (5); CUDA graph 182.4 (1), 146.1 (3), 146.8 (5). nvidia-smi utilization: eager 35, 97, 99%; graph 92, 100, 100%. CPU: eager 94% and 98% with 3 and 5 processes; graph 38-61%.
- One graph process ran 5.5x the steps of one eager process and 2.1x three eager workers (the current setup). With graphs, one process keeps the GPU busy, so more processes lower the total. By `training_flops`, 182.4 steps/s is 1.27 TFLOP/s (0.23 for one eager process), about 17% of the RTX 2070's ~7.5 TFLOP/s fp32 peak.

## 2026-12-08: Opt-in CUDA graphs implemented and checked end to end

- Added `train --cuda-graph` and `sweep --cuda-graph`. Eager remains the default; Experiment 8
  keeps its original eager training settings. The graph captures forward, backward, clipping,
  capturable AdamW and loss accumulation. Warm-up initializes optimizer state outside capture;
  weights, moments, optimizer step counts and the accumulated loss are reset before capture.
  Dummy warm-up data do not consume the training-data stream or optimizer-step budget.
- New experiments only: capturable AdamW is not bitwise identical to the old optimizer.
  Graph runs record the flag, use a `-graph` suffix and cannot be mixed into an eager sweep
  directory. Capture setup time is recorded separately as `cuda_graph_setup_seconds`;
  `train_seconds` still excludes setup and validation.
- All 42 tests passed, including GPU tests: 300 changing-data updates with warmup/cosine
  decay and three validation interruptions matched capturable eager training exactly in
  weights, losses and per-example validation outcomes. Early stopping, restart skipping,
  CPU checkpoint evaluation and non-finite-loss reporting were also tested.
- Separately, the default eager path matched the previous main exactly on CPU and CUDA:
  the CUDA check used 300 updates, width 128, batch 64 and 3 loops. Old checkpoints load
  with graph mode disabled. A CLI graph sweep also trained, CPU-evaluated, parsed correctly
  in the dashboard and skipped finished work on rerun.
- Integrated benchmark at commit `fd38fad`, on the RTX 2070 while Experiment 8 shared the
  GPU: `scripts/benchmark_cuda_graph.py --steps 1200 --rounds 3 --loops 1 3`.
  Each mode used width 128, batch 64, matching seeds/batches and ten validation checkpoints
  of 200 problems per cascade. Mode order alternated by round; table entries are medians.

| Loops | Eager training (s) | Graph training (s) | Training speed-up | Eager full run (s) | Graph full run (s) | Full-run speed-up |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 18.729 | 5.280 | 3.55x | 19.717 | 6.412 | 3.08x |
| 3 | 40.633 | 12.393 | 3.28x | 41.725 | 13.792 | 3.03x |

- Graph setup medians were 0.224 s and 0.283 s. Full-run time includes initialization,
  data generation, capture, validation and checkpoint/metrics saving. These are shared-GPU
  results, not a repeat of the earlier idle-GPU, step-only 5.5x benchmark.
- [Raw timings and environment](../results/performance/cuda-graph-shared.json). Medians and
  speed-up ratios were independently recomputed from all 12 recorded timings. Temporary
  checkpoints were deleted by the benchmark; no scientific results were overwritten.

## 2026-12-08: Experiment 8 confirmed the high-budget loop lead; review checkpoint

- [Experiment 8](experiment-8.md) selected 2x1 at 6e-3 and 2x3 at 1e-3 on validation
  seeds 1-5 after the registered one-time grid extension. The baseline rate is still at
  the top of its grid.
- On fresh seeds 11-15 at 96,000 block-steps, mean test accuracy on cascades 2-3 was
  **82.1% for 2x1 and 95.4% for 2x3**. H12 supported: **+13.3 points, 95% interval
  [+4.2, +22.4], 5/5 seeds > 0**. Both arms learned in every seed. Cascade-3 accuracy
  improved from 70.1% to 91.3%.
- Secondary, including cascade 4: +9.2 points, [-7.2, +25.7], 3/5 seeds. This noisier
  aggregate does not change the pre-registered primary verdict; it limits broader claims.
- Training ended at 16:59. Final scoring completed at 17:26 after recovery from a
  parent/worker config-schema mismatch caused by deploying the opt-in graph code while
  the pipeline was alive. Nine tests had already been scored. A fresh process skipped
  all finished work and scored only the tenth. No run used graph mode. Hashes verified
  that all 20 training files and all nine prior evaluations remained unchanged.
  This operational deviation is recorded in [protocol-8.md](protocol-8.md); keep future
  pipelines on a fixed code version through final scoring.
- Independently checked configs, final budgets, outcome counts, rate selections,
  paired gaps and intervals against saved metrics and evaluations. Exported the
  [per-seed test CSV](../results/experiment-8/test.csv) and
  [figure](../results/experiment-8/test.png). All 42 tests passed again.
- Prepared a [project-wide research review](research-summary.md), including the early
  results that did not survive controls, the onset hypothesis, output-format findings,
  speed measurements and remaining limitations. No new experiments launched; paused
  for review before choosing the next pre-registered question.

## 2026-12-09: registering controlled width/loop/compute/data scaling

- The user authorized continued scaling after the research review.
- [Experiment 9](protocol-9.md) moves to eight-digit addition: widths 128/256
  (400,141 / 1,586,701 parameters), loops 1/3 and two matched estimated-FLOP
  targets, followed by a fixed-pool comparison at identical updates.
- The eight main cells spend 203.397 or 406.795 estimated TFLOPs; integer
  rounding loses less than one update and less than 0.023% of the target.
  Raw block-steps are not treated as equal compute across widths.
- Two additional cells compare 32,768 / 262,144 unique training pairs at width
  256, three loops and 8,165 updates. The online baseline is reused from the
  grid. Pool hashes, visited-unique counts and cascade coverage are recorded.
- Three selection seeds per rate, one bounded edge extension, five new
  confirmation seeds per cell: 140-170 runs. Test cascades 2-7 are primary;
  the degenerate cascade-8 bucket is not used for decisions.
- Added dimension-safe run identities, separated reporting/dashboard groups,
  full cascade columns, strict restart checks and a frozen source/runtime plan.
  Research execution will use an immutable pinned worktree with outputs in the
  ordinary checkout, avoiding Experiment 8's live-code interruption.
- No new scientific outcomes at registration. This grid can reveal an allocation
  trade-off; two widths/two budgets cannot establish a scaling exponent.
- Validation: **50 tests passed**. Separate comparisons against the previous main
  reproduced weights, losses and per-example validation outcomes exactly for
  CPU eager (60 updates), CUDA eager (300) and CUDA graph (300) online training.
- A disposable **60-run CUDA-graph pipeline** exercised both widths, both loop
  counts, both budgets, both pools, rate selection, 20 test evaluations and all
  CSV/figure/report outputs. After deleting one test evaluation, restart regenerated
  only that file; all 140 checkpoint/metrics/evaluation hashes matched the originals.
  A report-only rebuild was byte-identical. Temporary checkpoints were deleted.
- The browser check kept different widths/pools separate and rendered all nine
  cascade columns, with aligned headers/rows. Legacy runs still loaded correctly.
- Repeated production-shape graph runs exposed 16.25 MiB of persistent GPU
  allocation growth per new training stream. Reusing the stream per device
  removed that accumulation: after collection, eight consecutive width-256 /
  three-loop runs each held 24.375 MiB. The numerical regression remained exact.
- Six timing-only probes used eight digits, 600 updates, batch 64, ten validation
  checkpoints of 200 per bucket and seed 9001. Online update rates were 297.58 /
  133.99 per second at width 128 (one/three loops), and 170.49 / 67.54 at width 256.
  The two pools at width 256 / three loops measured 67.51 / 67.21 updates per second.
  No accuracy was inspected. Extrapolating training plus measured nontraining
  overhead gives **5.9-7.2 hours** for 140-170 runs before final test scoring;
  allow roughly **6-8 hours**, depending on grid extensions and machine load.

### Launch

- Published registration commit `f8dd103781853d614f8dd9da1b82d5c39c49d6eb`
  before research training. The pipeline started at **13:38:18 local time** on
  2026-12-09, from the detached `looped-compute-budget-exp9` worktree pinned to
  that commit. It writes outputs into the ordinary checkout for the dashboard.
- The [frozen design/runtime manifest](../results/experiment-9/plan.json) and
  [exact compute allocations](../results/experiment-9/plan.csv) are published.
  The source tree was clean; Python 3.11.4, PyTorch 2.7.1+cu126, CUDA 12.6 and
  the RTX 2070 were recorded.
- Verified real progress, not just process startup: the first 400,141-parameter,
  eight-digit CUDA-graph run reached 28,800/48,000 updates by 13:39:44.
  This is selection-stage validation, not a new research finding or test result.
- Restarted and checked the updated dashboard at http://127.0.0.1:8050.
  Both it and the study run as persistent background processes. Development
  and report commits in the ordinary checkout do not alter the pinned trainer.

## 2026-12-09: Experiment 9 completed; no pre-registered advantage established

- The pinned run finished test scoring and wrote
  [the analysis](../results/experiment-9/analysis.md), confirmation CSV,
  validation-selection CSV, ripple breakdown and figure. It ran from 13:38:18
  to 20:31:40 local time. The test file contains all 50 expected completed
  evaluations: 10 cells × 5 fresh confirmation seeds; no confirmation diverged.
- **H13 not supported:** at width 256 and the high estimated-compute target,
  three loops minus one was +6.2 percentage points on cascades 2–7, with a
  95% interval [-39.0, +51.5] and 2/5 positive paired seeds. The comparison is
  learning-limited: the one-loop arm reached the cascade-0 learning threshold
  in only 3/5 seeds. Do not interpret this as a reasoning-specific effect.
- **H14 not supported:** at fixed model and updates, the 262,144-pair pool
  minus the 32,768-pair pool was +0.5 points, [-6.8, +7.9], with 4/5 positive
  seeds. The small mean does not support a benefit from the larger pool here.
- Width-128/256 and the two compute targets show mixed descriptive loop gaps.
  The larger width received fewer optimizer updates and data draws under the
  matched-FLOP budget and often failed to learn the easy bucket. This is a
  compute-allocation/optimization limitation, not evidence that larger models
  are intrinsically worse. The two widths and budgets do not establish a
  scaling law or optimal model size.
- Independently recomputed H13 and H14 from `test.csv`; paired seed gaps,
  means and t intervals agree with the generated analysis. All 111
  validation-selection records and all 50 test records have status `done`.
- **Next:** use this negative/learning-limited result to design a separately
  registered study that ensures larger models receive enough optimizer updates
  to learn before testing model-size or loop effects. Keep this study's
  settings and results unchanged.

## 2026-12-11: Experiment 10 pre-registered

- Experiment 9's matched-FLOP comparison gave width 256 substantially fewer
  optimizer updates; the one-loop width-256 arm reached the easy-task learning
  threshold in only 3/5 confirmation seeds. That makes its wider-model result
  learning-limited, not evidence that extra parameters hurt.
- Registered [Experiment 10](protocol-10.md) to isolate the complementary
  question: compare widths 128 and 256 on eight-digit addition with the same
  one-loop architecture, **48,000 optimizer updates and 3,072,000 example
  draws** in each arm. Width 256 intentionally uses about 3.9x the estimated
  matmul FLOPs; this is equal exposure, not equal compute.
- H15 is fixed before training: width 256 minus width 128 on cascades 2-7,
  with width-specific validation-tuned learning rates and five new paired
  confirmation seeds. Support requires at least +5 points and a positive gap
  in at least 4/5 seeds. A comparison is learning-limited if either arm learns
  the easy bucket in fewer than 4/5 seeds.
- The frozen design uses selection seeds 301-303, confirmation seeds 401-405,
  test seed 20261211, and a four-rate grid with at most one validation-only
  edge extension. Expected workload: 34-40 training runs, roughly 2.5-3.5
  hours on the RTX 2070 based on prior timing probes.
- The dedicated runner passed compilation and a full disposable CPU smoke
  pipeline, including rate selection, fresh-seed training, test scoring and
  report/figure generation. Smoke outputs are not research results.
- Published the registered runner and protocol at commit `e4f7b81`. Froze
  `results/experiment-10/plan.json` and `plan.csv` from the clean pinned
  worktree; the plan records 0.203 and 0.798 estimated PFLOPs per run.
- Launched at **12:18:56 local time** from the clean detached worktree pinned
  to `e4f7b81be0191037ca60f9e2fc4f8dca2a5c2455`; outputs go to the main
  checkout for the dashboard. The first 400,141-parameter CUDA-graph run
  initialized successfully and began its 48,000-update schedule.
- The pipeline is in learning-rate selection. It will freeze rates from
  validation, train five fresh paired seeds per width, then score the fixed
  test set once. Expected total: 34-40 training runs. Experiment 9 remains
  unchanged as the matched-compute reference.

## 2026-12-11: Experiment 10 completed; wider model did not win

- The pinned study completed at **15:04:16 local time**. Rate selection used
  24 validation runs (four rates × three seeds × two widths); no boundary
  extension was needed. All ten fresh-seed confirmation runs completed and
  were scored on the fixed test set; no run diverged.
- Both widths got exactly **48,000 optimizer updates** and **3,072,000
  example draws**. Selected rates were 0.003 for width 128 and 0.001 for
  width 256. All five seeds in both arms reached at least 90% validation
  cascade-0 accuracy, so the preregistered learning check passed.
- **H15 was not supported; width 128 was better by the mirrored decision
  rule.** On test cascades 2-7, width 128 averaged **65.12%** and width 256
  **47.69%**. Width 256 minus width 128 was **-17.42 points**, 95% interval
  **[-40.63, +5.78]**, with width 128 ahead in **4/5 paired seeds**.
- The wider model used about **3.9× estimated training FLOPs** for the same
  update and data exposure. This is a result for one task, one loop count and
  one budget; it does not establish that smaller models are generally better
  or explain the gap mechanistically.
- Independently recomputed the paired gaps and interval from `test.csv`.
  All 24 selection rows and 10 test rows have status `done`; the saved source
  provenance matches the clean pinned commit. The generated report and plot
  are in `results/experiment-10/`.
- **Next:** pause before adding another scale. Inspect per-cascade and
  selection-validation results for the current model/learning-rate behavior,
  then decide whether a narrow replication or a different optimization
  hypothesis is warranted. Do not claim a scaling law from these two widths.

## 2026-12-12: cross-experiment synthesis (no new training)

- Added `loopbudget/scaling.py`, `loopbudget/scaling_plots.py` and
  `scripts/analyze_scaling.py`. They read every test-scored run from
  Experiments 1-4 and 6-10 into one table (`results/scaling/runs.csv`, 330
  runs) with a per-configuration summary (`cells.csv`, 63 cells), four
  figures and `analysis.md`. Experiment 0 (different codebase) and
  Experiment 5 (validation only) are excluded.
- **Pooling hazard found and handled.** The same configuration and seed gave
  different results in Experiments 1 and 4 (for example 12.88 against 39.62)
  because Experiment 4 uses a constant learning rate and every other
  experiment decays to 0.1x. The schedule is now part of the configuration
  key, so such runs are never merged. Rates, loops, stored blocks, task,
  answer format, training cascades, data pool and graph versus eager numerics
  are also part of the key. Identical configurations from different
  experiments are pooled as extra seeds and the seed count is shown.
- **Validation.** All 270 run-level accuracies were recomputed from the
  committed per-experiment CSVs and matched the table (largest difference
  7e-15). The published paired gaps were reproduced from the table:
  Experiment 6 +6.33 [-0.73, +13.38] (4/5), Experiment 8 +13.30
  [+4.18, +22.42] (5/5), Experiment 7 at 48,000 -0.25 [-21.38, +20.88] (2/5)
  and at 24,000 -45.88 [-82.54, -9.21] (0/5), Experiment 1 at 48,000 +11.20
  [-3.89, +26.29] (4/5), and Experiment 10 -17.43 (published -17.42, from
  rounding -17.425).
- **Descriptive findings, not laws.** (1) Accuracy is not one function of
  compute or of updates; at fixed updates it ranges from about 5% to 85%
  depending on loops and rate. (2) At matched block-steps the loop effect
  changes sign with budget: one loop is best or tied at 12,000-24,000, 2-3
  loops match or lead at 48,000 and 2-4 loops lead at 96,000; six loops are
  never best. (3) Four-digit learning is gated by update count: 80 of 80 runs
  with at least 8,000 updates learned, against 4 of 35 with fewer than 4,000
  (observational; rates and loops are mixed). (4) Written carries and
  reversed answers reached 100% at every compute level tested. (5) The
  untied-minus-shared gap at depth 6 shrinks with budget (+11.3, +31.1, +3.4,
  +2.0). (6) At eight digits width 256 trailed width 128 at every matched
  comparison, including equal updates; the cause is not isolated.
- **Limits.** Two widths, at most five loop counts, grid-edge rates,
  unlearned seeds and mixed protocols cannot identify an exponent, so none is
  fitted or claimed. One-loop width-128 eight-digit cells ended at the 0.006
  grid edge, and at that rate doubling the budget lowered accuracy
  (67.7% to 55.5%).
- Four unit tests cover the collector, primary metric and interval, cell
  keys, and the table round trip. The full suite of 47 tests passes.
- **Next (recommended, not started):** eight-digit width-128 loops at equal
  updates. Give three loops the 48,000 updates that Experiment 10's one-loop
  arm used (seeds 401-405), with the rate chosen on validation seeds;
  about 6 minutes per run, 1-2 hours in total. Pre-register the protocol and
  run it from a pinned clean worktree before launching anything.

## 2026-12-13: Experiment 11 pre-registered (compute-optimal loop counts)

- **Why:** every earlier comparison measured loops at one or two budgets, and
  the synthesis found the loop effect changes with budget but could not fit
  any law from mixed protocols. A Chinchilla-style IsoFLOP design measures the
  full loss-against-loops curve at each of several budgets under one protocol.
- **Design** ([protocol](protocol-11.md)): eight digits, width 128, two stored
  blocks; loops 1, 2, 4, 8; budgets 24,000-384,000 block-steps (doubling);
  rates 0.001, 0.003, 0.006 chosen per cell on validation loss, with one edge
  extension; seeds 501 and 502; test seed 20261213. 120 grid runs plus
  extensions. Updates per run form a lattice from 1,500 to 192,000, so cells
  on an anti-diagonal share their update count.
- **Hypotheses:** H16, the loss-minimizing loop count L* grows with compute as
  a power law (all slopes positive, at least a twofold change); H17, whether a
  run learns is better predicted by updates than by compute. E1 (exploratory)
  fits loss = E + A (U/u0)^-alpha + B L^-beta and predicts the largest budget
  from the smaller four.
- **Primary metric:** test output-token cross-entropy on cascades 2-7 (loss
  keeps moving when accuracy saturates at 0% or 100%). Accuracy is secondary.
- **Code:** `loopbudget/isoflop.py` (decision rules and law fit),
  `evaluate_losses` in `loopbudget/train.py` (new, opt-in) and
  `scripts/run_experiment_11.py`. Six new unit tests; a CPU smoke run of the
  whole pipeline, including resume, reproduced identical outputs.
- **Throughput:** with CUDA graphs the GPU is the bottleneck: 1, 3 and 4
  workers took 35.8, 36.3 and 33.1 s per benchmark run. The study uses two
  workers; the worker count changes only wall time. Estimated 7-10 hours,
  including evaluation and edge extensions.
- **Next:** launch from a pinned clean worktree; interim reports appear after
  each budget in `results/experiment-11/`.
- **Launched** 2026-12-13 01:25 from the detached worktree
  `looped-compute-budget-exp11` pinned at `29c3791` (clean), outputs in this
  checkout, two workers. A game was using the GPU at launch, so wall time is
  about 2.5 times the benchmark; this affects timing only.
- **Interrupted and resumed (infrastructure, not a run outcome).** At
  01:48:14 the NVIDIA driver logged an error (`nvlddmkm` event 153, the only
  one on record) while a game and both workers shared the GPU; the training
  processes stopped without a Python error and the machine was later
  rebooted. 21 of the 24 first-budget runs had finished; two 8-loop runs
  (seed 502, rates 0.001 and 0.003) had started and left empty directories.
  No rate had been selected and nothing had been scored.
- Before resuming, re-trained one finished run (8 loops, rate 0.001, seed
  501) from the pinned code into a temporary directory with one worker after
  the reboot: the checkpoint SHA-256 (`3c78a9a6...58e1`) and final training
  loss were identical to the original two-worker run. Redoing an interrupted
  run therefore repeats the same computation rather than re-drawing it.
- Resumed at 22:49 from the same pinned worktree and environment (the runner
  checks both), after removing the stale lock whose process no longer
  existed. The runner skipped the 21 finished runs and restarted the partial
  ones from scratch, as `sweep` does by design. To lower the risk of another
  driver reset, it now uses **one worker** instead of two; the worker count
  changes wall time only (benchmark: under 8% throughput difference).

## 2026-12-14: Experiment 11 results (compute-optimal loop counts)

- **Finished** 2026-12-14 06:36 (runner exit code 0) with one worker after the
  resume: 120 grid runs plus 22 edge-extension runs, all scored. Interim
  reports after each budget were read but changed nothing; the design, rates
  and rules stayed as registered. The final report is
  [results/experiment-11/analysis.md](../results/experiment-11/analysis.md).
- **H16 supported.** L* (registered quadratic-in-log2 rule, selected rates)
  was 1 (edge), 1 (edge), 1.50, 2.34 and 3.49 at 24k-384k block-steps:
  exponent +0.483, seed exponents +0.700 and +0.459, ratio 3.49. Hard
  accuracy agreed (+0.504, ratio 3.78).
- **H17 not supported, narrowly.** The best update threshold (12,000 at every
  rate) misclassified 13 of 120 grid runs against 27 for block-steps, but
  89.2% accuracy is below the 90% bar.
- **Independent check.** A separate script that reads only the CSVs and run
  outputs (no `loopbudget` import) reproduced every selected rate, cell value,
  optimum, exponent and H17 threshold at every budget.
- **Post hoc robustness** (`scripts/exp11_robustness.py`,
  [robustness.md](../results/experiment-11/robustness.md); exploratory).
  - Fixed rates give +0.409 to +0.720. Interior budgets only give +0.610.
    Leave-one-budget-out gives +0.426 to +0.605.
  - The best measured loop count was 1, 1, 2, 2, 2 (+0.300), and a local
    three-point parabola gives +0.390. The direction holds in every variant;
    the size depends on interpolation between powers of two.
  - At 384k, seed 501's best is 8 loops and seed 502's is 4.
  - Updates at the fitted optimum grow as compute^0.517.
- **One-loop dip at 384k inspected.** At 96k and above, 19 of 22 one-loop runs
  scored 29-56%, and 3 (all seed 501) broke through to 84-93%. The 192k cell
  contains one breakthrough (92.7%), making the comparison sensitive to seed
  variation. Two seeds do not establish whether the decline is noise or a
  genuine budget or optimization effect.
- **Update gate across all 142 runs:** 0/20 learned with 3,000 updates or
  fewer, 4/20 at 6,000, 18/28 at 12,000, and 71/74 at 24,000 or more.
- **Synthesis updated.** Experiment 11 test-scores every rate, so the
  cross-experiment table includes only the frozen selected rate per cell
  (new test). It now holds 370 runs and 81 configurations. Experiment 11
  is excluded from the Experiment 9-style eight-digit panels, whose FLOP
  targets coincide with its budgets, and 8 loops gets its own colour.
  `loops.png` and `parameters.png` are unchanged.
- **Next:** replicate before generalizing. Fresh seeds plus 3 and 6 loops at
  96k-384k, a 768k budget with 16 loops, and a second width or task.
- **Final evidence check:** all 54 package tests pass and an independent
  recomputation reproduces the selected rates, cell values, optima and H17
  thresholds. Clarified the showcase wording: H16 supports increasing
  optimal loops under its registered rule; it does not select a power law
  over stepwise or other increasing relationships. The exponent is a
  candidate fit, not a separately replicated law.

## 2026-12-14: Experiment 12 broader scaling registered

- The user requested increasing size across the research axes. Registered
  [Experiment 12](protocol-12.md): 17 cells in four fixed stages, not an
  uncontrolled Cartesian product.
- Capacity: widths 128/256/512 (up to 6,319,117 parameters), and 2/4/8 stored
  blocks at width 128. Task length: 8/12/16 digits. Data: nested fixed pools
  of 262,144 and 1,048,576 unique pairs, plus an online reference.
- Compute: a two-loop bridge at 384,000 block-steps, then 1/2/3/4/6/8/16
  loops at 768,000. The largest one-loop run has 384,000 updates and
  24,576,000 draws. Width, stored depth, length and pools instead match
  48,000 updates / 3,072,000 draws; those are not FLOP-matched comparisons.
- Two selection seeds (601/602), five fresh confirmation seeds (701-705),
  test sampling seed 20261214. Stage-specific rates are frozen before fresh
  confirmation training. Five pre-specified descriptive contrasts have
  paired intervals; no pass/fail law search or new exponent is fitted.
- Timing-only probes used seed 9002 and 600 updates per configuration.
  Accuracy was not inspected for design/selection; temporary checkpoints
  were removed. All configurations and full test scoring fit in memory.
  Peak PyTorch allocation was 472.2 MiB, excluding driver/system overhead.
  Projections total 35.4-41.9 hours; allow 40-50 hours with additional
  validation and process overhead, longer if the GPU is shared.
- **Validation:** all 56 package tests pass. Disposable CPU and CUDA
  pipelines each completed all 13 reduced-size cells / four stages, then
  resumed without changing any of their 130 training artifacts. Mixed
  task-length exports, frozen selection evidence and changed-record
  rejection are covered. Smoke results are not research.
- **Next:** publish registration, pin a clean worktree and launch one worker.
  The finite pipeline stops after all 187-221 runs, or on an infrastructure
  error; it never automatically launches another study.
- **Launched at 12:44 local time** from clean detached worktree
  `looped-compute-budget-exp12`, pinned to published registration `9c86663`.
  The live frozen design matches the published design; source provenance
  records a clean tree. One worker began capacity-stage rate selection.
- The dashboard initially omitted the stage name because it accepted only
  numbered `Stage` labels. Its reader now accepts the new named stages too,
  with regression coverage; this changes monitoring only, not pinned training.

## 2026-12-14: fast validation screen

The registered Experiment 12 is unchanged. Its 17 configurations each cost
six to eight rate-selection runs and five confirmation runs. From the
[calibration](../results/experiment-12/timing.json), a single pass costs
3.22 hours; 11-13 passes cost 35.4-41.9 hours before extra overhead. The
high-budget compute stage alone accounts for 21.2-25.0 hours. The training loop
(including data generation) accounts for 98.7% of the projected time. During
capacity selection, width 128 averaged 3.9 training minutes over six runs and
the first width-512 run took 29.6 minutes. Both use 48,000 updates. The RTX 2070
was at 99% utilization when sampled. Additional parallel CUDA-graph workers
did not improve throughput in the earlier benchmark.

[screen_scaling.py](../scripts/screen_scaling.py) gives a cheaper first look.
One full-budget run at rate 0.001 with the first selection seed for every cell
uses 1,464,000 updates vs 16,104,000-19,032,000 allocated by the full design.
The default command reads matching local records only; `--train` explicitly runs
a separate screen. No test scoring, automated pruning or rate selection.
The estimated savings are from fewer runs, not an optimization of training.

Retrospective check using the first selection seed and rate 0.001 in each older
cell. Screen times sum logged intervals from each matching run start to the
next run start. Full times include the entire pipeline through scoring. These
are replays of existing logs, not fresh standalone wall-clock benchmarks.

| Study | Screen / full runs | Screen / full minutes | Mean absolute gap (points) |
| --- | ---: | ---: | ---: |
| 9 | 10 / 161 | 25.4 / 413.4 | 19.8 |
| 10 | 2 / 34 | 10.0 / 165.3 | 21.3 |

Gap = absolute difference between that run's validation accuracy and the
tuned five-seed mean test accuracy on cascades 2-7, averaged over cells.
It includes rate, seed and sample differences. For instance, the low-budget
width-128 screen in Experiment 9 favored three loops over one; confirmation
reversed the ranking. Use the screen for diagnostics, not research claims.

Four targeted tests passed. A separate 13-cell CPU smoke run covered all
reduced configurations, wrote no test scores, and preserved all 27 checkpoint,
metric and validation CSV hashes on resume. The full-size screen was not
launched alongside the registered study.

## 2026-12-15: enrollment and local efficiency cycle

- [Software factory order 177](https://github.com/sidagarwal-labs/portfolio/issues/177)
  is scoped to this repository. The factory's reviewed dashboard adapter
  publishes an enrollment signal, not local job telemetry or remote commands.
  No new hosted inference workflow or self-hosted Actions runner was added.
- Experiment 12 is still running from `9c86663`. Recomputed the 45 available
  test rows from its evidence without changing its code or outputs. These
  are **interim** results. Capacity-stage mean training time was 244 seconds
  for the baseline versus 1,632 for width 512 at equal updates, without a
  hard-accuracy improvement for the wider model. High activity by itself
  is not a useful throughput measure.
- **Efficiency improvement for future runs:** the weighted evaluation
  sampler now builds cumulative weights once per length and reuses up to
  four immutable problem sets. Callers still receive independent lists.
  Training sampling, score computation and held-out splits are unchanged.
  Three alternating CPU comparisons against pinned Experiment 12 used test
  seed 20261214 and 400 problems per cascade. Median cold preparation:

  | Digits | Before | After |
  | ---: | ---: | ---: |
  | 8 | 2.73 s | 2.83 s |
  | 12 | 6.35 s | 5.48 s |
  | 16 | 24.69 s | 10.64 s |

  No cold improvement at eight digits. Reusing each set took less than
  2 ms (median); full ordered sample hashes matched at all three lengths.
  Also checked identical cascade probabilities, problems and RNG state at
  4, 8, 12 and 16 digits. **This is preprocessing, not a training speedup.**
- Registered [Experiment 13](protocol-13.md) to measure batch efficiency
  at 3,072,000 draws and equal estimated training FLOPs. Each pair of
  validation pilots decides whether to promote, increase again or stop.
  Only a promoted alternative earns fresh-seed confirmation. Faster but
  unreliable models do not qualify. A CPU rehearsal verified the eight-run
  smoke path, no pilot test scoring and identical replay of all 40 files.
- **Handoff armed at 19:08 ET.** The local controller runs from the clean
  detached [registration](https://github.com/sidagarwal-labs/looped-compute-budget/commit/c953291bdf796a090c70e53704419b7ae5d171d2).
  The deployed factory showed the enabled order; the local dashboard showed
  one active Experiment 12 job and Experiment 13 waiting, with no second GPU
  job. This is not an Experiment 13 result. The CPU package run passed 61
  tests; four CUDA tests were skipped to avoid sharing the active worker's GPU.
- **Review pilot:** a local desktop automation checks at 09:15 and 17:15
  Eastern, December 16-22. It requires the host to be available and may use
  Copilot credits outside the hosted workflow ledger. It does not replace the
  experiment controller or restart incomplete jobs. When idle, verify the
  results, publish compact evidence and record the next hypothesis. Only one
  new registered comparison per review, at most 20 runs / four GPU-hours.
  Stop new work at a resource limit, after two unproductive studies, or
  without a useful next question. No automatic renewal. A pause on order
  177 holds new research; disabling the desktop automation stops the reviews.

## 2026-12-15: multi-week outcome-driven architecture campaign

- Registered the [adaptive policy](scaling-campaign.md) before the final
  Experiment 12 loop results or Experiment 13 training. Their original
  worktrees remain pinned at `9c86663` and `c953291`.
- The question is which allocation between updates, shared passes,
  independent layers and width transfers to new budgets and task lengths.
  A qualified batch gain first requires a longer-task transfer check.
- The local runner replays evidence, freezes the next question before
  training, and checks its measurements again before writing the outcome,
  lesson and successor. Each slot has a unique plan, trial groups, seeds
  and test sample. Prior leaders are not pooled into fresh confirmation.
- CPU rehearsals covered different starting outcomes, a lost efficiency
  advantage, a change of budget after failed learning, and a stop after
  two non-decisions. Checked all 494 potential design combinations for
  exposure and compute accounting; maximum estimated within-comparison
  FLOP difference was 2.42%. These checks are not research findings.
- **Armed December 15 at 20:27 ET** from clean detached registration
  [`78e9214`](https://github.com/sidagarwal-labs/looped-compute-budget/commit/78e92143e7639870e0ec9bab2b95b1d82a367316).
  The live dashboard reported one active Experiment 12 worker, Experiment
  13 waiting, and the campaign supervisor waiting. No campaign trial was
  launched. The CPU run passed 70 tests; four CUDA tests were skipped to
  leave the active study alone.
- The original desktop review schedule was extended in place through
  **January 5, 2027**, still at 09:15 and 17:15 Eastern. It now reviews
  and publishes verified outcomes rather than independently launching work.
  Local research can proceed without waiting for review or GitHub writes.
  The GPU supervisor has its own cutoff and pause controls; desktop reviews
  can require tool approval and can use Copilot credits. Neither self-renews.

## 2026-12-15: cost versus scale, before the final loop test scores

- [Screening replay](../results/performance/scouting/analysis.md) and
  [figure](../results/performance/scouting/tradeoff.png): computed costs
  from training logs and verified checkpoint histories for 401 tuning runs
  across 49 configurations in Experiments 9-12. The 10% two-seed grid
  preview cost **92.12% less summed job time** than full tuning with its
  rate extensions, **90.14% less** than the original initial grids alone.
  Only 32/49 cells individually cleared 90%. These are replays, not
  measured end-to-end speedups of new GPU jobs.
- The control plus six individual extremes (parameters, stored layers,
  loops, task length, pool and training draws) cost about 59 minutes to
  preview versus 750 minutes to tune. At 10%, 12 of the 17 Experiment 12
  configurations learned the easy bucket on both seeds at the preview rate;
  at 20%, 15 did. Sixteen digits and sixteen loops still lacked that signal.
- A two-model shortlist at 10% retained the exact best in four of the five
  groups with more than two choices. The missed capacity winner was only
  1.28 points ahead of a retained model. The 20% preview retained all five
  winners, but costs more and these alternatives were examined post hoc.
- If the goal is **scale**, preserve endpoints. In the five-model capacity
  study, holding on to the baseline, widest and deepest models and using
  the score-preserving rate bound would have cost 9.73 vs 15.38 job-hours
  including confirmations. Keeping the baseline and the two near-1.59M
  models instead would have cost 6.42 hours. These narrower retrospective
  designs are not permission to change a registered sweep or exceed the
  four-hour campaign deadline.
- Independent checks: 5,000 randomized grids matched exhaustive selection
  including tie and extension handling. Four CPU controls matched the
  pinned full-run checkpoint hashes, validation outcomes and non-timing
  histories. Prefixes match the corresponding checkpoints and do not save
  a model. The GPU jobs and their registrations were left alone.
- **Follow-up after scoring:** before reading any matched 768k test result,
  the 10% screen shortlisted **2 and 6 loops**. Compare those two against
  the highest five-seed mean hard test accuracy among all seven loop counts
  once the full evidence is verified. Report the miss in points, even if
  large. This is a diagnostic prediction, not a new hypothesis test or a
  selection rule for the live campaign.

## 2026-12-16: verified handoff, first campaign round and preview failure

- [Evidence-linked review](../results/campaign/review-2026-12-16.md) records
  the questions, prior predictions, per-arm accuracy/loss/uncertainty,
  architecture, compute, local time costs, falsifiers and exact successor.
  CPU-only audit reproduced all **85 Experiment 12 confirmation rows**,
  Experiment 13 decisions and the complete ordered campaign round. All 17
  Experiment 12 rate choices were independently recomputed. Source pins
  and saved evidence digests matched; no smoke/selection score is reported
  as confirmation.
- **Experiment 12:** eight loops won the measured 768k grid at **95.25%**
  hard test accuracy / 0.0191 loss. Four minus two loops was only +4.03
  points [-27.88, +35.95], 3/5 positive: an inconclusive handoff.
  Width 512 was worse despite more compute; sixteen digits remained
  learning-limited. The 209 runs used **41.79 recorded training GPU-hours**,
  excluding saving/scoring. These are recipe-conditional results, not a law.
- **Experiment 13:** batch 256 was 1.279x faster than 64 (5/5 pairs), but
  its +0.83-point accuracy interval [-27.20, +28.85] failed H18's -3-point
  quality floor. Loss was worse, 0.1681 versus 0.1485. **No confirmed
  efficiency gain**; retain batch 64 and skip the conditional length transfer.
  Pilot plus confirmation wall cost: 1.036 local job-hours, excluding scoring.
- **Round 1:** at eight digits / 288k, four loops versus two gave **84.05%
  versus 72.31%**, loss 0.0528 versus 0.1383, gap +11.74 points
  [-8.26, +31.74], 4/5 positive. Total pilot/confirmation wall cost:
  1.585 hours. The frozen five-point/4-of-5 rule chose four loops despite
  the interval crossing zero. Its exact successor is shared two blocks x
  four loops versus eight independent blocks x one loop, width 128,
  36,000 updates each, eight digits / 288k / batch 64. This isolates sharing
  at equal applied depth; only the pinned supervisor can admit it.
- **One-time `dccb0ff` forecast check: failed.** The higher five-seed mean
  of shortlisted two/six loops was **82.88%** (two loops), missing the
  seven-arm winner, eight loops, by **12.37 points**. Eight loops was a
  slow starter (15.08% preview accuracy; only 1/2 learned preview seeds)
  that the shortlist would wrongly exclude, not an actual registered prune.
  No retuning or policy change follows.
- Future proposals, **not deployed**: preserve slow starters and required
  large-model/dataset controls in any new preview design; charge the preview,
  full restarts, tuning and fresh confirmations separately. A 92.12% preview
  job-time saving is not a 92.12% saving on full confirmation. Review
  update-loss/input-preparation controls without asserting an unmeasured cause.
- Fresh enabled factory order and no local pause were verified. The live
  supervisor was waiting after its completed slot, not training. No GPU
  context was requested by this review; workers, locks, guards and protocols
  were left alone. No campaign renewal or additional scheduler was created.

## 2026-12-16: round 2, independent layers remain inconclusive

- [Evidence-linked review](../results/campaign/review-round-02.md) verifies
  the new completed round once. CPU-only audit again reproduced all 85
  Experiment 12 confirmations, Experiment 13 decisions and both ordered
  campaign rounds, with matching source pins and predecessor digests.
  Fresh enabled order 177, no pause, a live waiting supervisor and no
  training worker were observed. No launch, retry or protocol change.
- **Question / prior:** does storing rather than sharing eight applied
  blocks improve accuracy at matched compute? No directional prediction.
  Width 128, eight digits, batch 64: two stored blocks x four loops
  (400,141 parameters) versus eight x one (1,589,773). Each received
  36,000 updates, 2,304,000 draws and 608.329 TFLOPs; both independently
  selected rate 0.001 from the registered validation grids.
- **Fresh five-seed confirmation:** shared/untied accuracy was
  **78.61% / 79.475%**, sample SD 18.70 / 12.15 points, loss
  **0.09419 / 0.07507**. Untied-minus-shared gap +0.87 points,
  paired 95% interval [-31.69, +33.43], only 2/5 positive; both learned
  5/5. **Inconclusive**, not equivalence or a confirmed loss improvement.
  New paired evidence could reverse it; small rate grids and wide seed
  uncertainty preclude a general parameter-count law.
- **Cost:** mean shared/untied wall 358.30 / 384.37 seconds; median paired
  speed ratio 0.939x, untied slower in all five pairs. Five-run arm wall
  costs 0.498 / 0.534 hours; pilots plus confirmations **2.242 local
  job-hours**, excluding scoring/admission. Training-only confirmation
  costs 0.493 / 0.529 GPU-hours. No measured energy or dollar cost.
- **Exact successor / why:** no demonstrated untying benefit, so retain
  shared layers and compare width 128 / two blocks x four loops against
  width 256 / two x one, eight digits / 288k / batch 64 / 36,000 updates.
  Parameters 400,141 / 1,586,701; compute 608.329 / 598.630 TFLOPs.
  Only the frozen supervisor may launch; another non-decision stops the
  policy after two consecutive non-decisions.
- **Proposal only:** investigate the 356-755-second shared-pilot timing
  spread and untied slowdown with separately registered timing controls,
  without assuming a cause. No test deployed. The already-logged preview
  forecast failure is not repeated; any future preview design must charge
  full confirmations separately and retain required large-model/dataset
  and slow-starter controls.

## 2026-12-16: continuous admission after Round 2

- The noon slot finished at 14:21 ET. Even with no workload or resource
  hold, the original supervisor would not admit the width comparison
  until midnight. The owner requested back-to-back useful work.
- [Cadence amendment](scaling-campaign.md#december-16-amendment-continuous-admission)
  and [handoff receipt](../results/campaign/cadence.json): `5f0e956` is
  a direct child of `78e9214`. The new controller checks admission every
  30 seconds between rounds instead of waiting half a day. Rounds 1 and 2
  retain the original pin and slots, and the verified second receipt
  anchors the transition. No trial, learning rule or original data changed.
- Round 3 is still the predetermined width comparison. Keep one local GPU
  worker, factory and machine holds, checks before trials and at validation,
  the four-hour round window, 42-start maximum including prior rounds,
  stop after two consecutive non-decisions and January 5 cutoff.
- Published the handoff at `209c5c1` before replacing the idle supervisor.
  Round 3 began at **23:25 ET** with the expected parent hash and CUDA
  device, before the old midnight slot. The first pilot finished at 23:31;
  after a GPU-busy check, the next pilot started at 23:32. This records
  execution only, not a verdict.
- The local overview now identifies the round and both model configurations,
  separates pilots from confirmation, shows the previous decision and any
  hold, and keeps historical pipelines collapsed. The review automation
  recognizes the new pin; its schedule and end date are unchanged.

## 2026-12-17: round 3, faster width loses useful accuracy

- [Verified review and costs](../results/campaign/review-2026-12-17.md):
  CPU audit reproduced 85 Experiment 12 confirmations, Experiment 13
  decisions and all five campaign rounds, including the continuous
  handoff and source/digest chain. No GPU trial was launched by the review.
- **Question / prior:** can width replace shared depth at matched compute?
  No directional prediction. Eight digits, batch 64, 36,000 updates and
  2,304,000 draws each: width 128 / 2 blocks x 4 loops / 400,141 parameters
  versus width 256 / 2 x 1 / 1,586,701 parameters; 608.329 / 598.630
  TFLOPs. Validation selected rates 0.001 / 0.0003.
- **Fresh confirmation:** accuracy 76.17% / 38.16% (sample SD 12.24 /
  6.60 points), loss 0.09199 / 0.26280. Wide-minus-shared gap -38.01
  points [-57.49, -18.53], 0/5 positive; both learned 5/5.
  **Reference wins.** Median 1.668x speedup is not useful efficiency
  when accuracy collapses. Mean wall 304.36 / 179.36 seconds;
  five-seed training cost 0.419 / 0.246 GPU-hours. Including pilots:
  1.270 training GPU-hours / 1.284 job-wall hours, excluding scoring/waits.
- **Successor / why:** loops at eight digits / 240k / batch 64, 2 x 2
  versus 2 x 4, 60k / 30k updates. The previous loop win directs the
  policy to the nearest lower unused budget; width did not win transfer
  priority. Small rate grids and coupled width/depth limit interpretation;
  a separately registered optimization-controlled replication could reverse
  this recipe-specific result. No general parameter-count law.

## 2026-12-17: round 4, lower-budget loop prediction contradicted

- [Evidence, per-seed gaps and successor](../results/campaign/review-2026-12-17.md#round-4-does-the-four-loop-prediction-survive-less-compute).
  **Question / prior:** does four-loop advantage transfer from 288k to
  240k? Prior prediction favored four loops. Width 128, two stored blocks,
  400,141 parameters, eight digits, batch 64: two/four loops get 60k/30k
  updates, 3.84M/1.92M draws and 507.458/506.940 TFLOPs. Both select 0.001.
- **Fresh confirmation:** accuracy 69.41% / 59.85% (SD 20.51 / 10.88),
  loss 0.10896 / 0.19847; four-minus-two -9.56 points [-28.25, +9.13],
  2/5 positive, both learned 5/5. **Inconclusive**, with mean accuracy
  and loss opposite the prediction, not proof that two loops wins.
  High pilot accuracy did not transfer to fresh seeds.
- Mean wall 271.07 / 249.94 seconds, median ratio 1.084x; five-seed
  training costs 0.374 / 0.344 GPU-hours. Pilots plus confirmation:
  1.291 training GPU-hours / 1.302 job-wall hours. No energy/dollar claim.
- **Successor / why:** retain two loops only as the control, then layers
  at eight digits / 240k / batch 64: shared 2 x 2 versus untied 4 x 1,
  width 128, 60k updates each. First consecutive non-decision allowed
  that registered contrast. Wide intervals and rate/seed instability
  permit reversal by new paired evidence; no positive budget law follows.

## 2026-12-17: round 5, untying inconclusive; required terminal stop

- [Evidence and operator proposals](../results/campaign/review-2026-12-17.md#round-5-does-untying-four-applied-blocks-help).
  **Question / prior:** does storing four applied blocks help? No
  directional prediction. Width 128, eight digits, batch 64, shared
  2 x 2 / untied 4 x 1: 400,141 / 796,685 parameters, 60k updates,
  3.84M draws and 507.458 TFLOPs each. Selected rates 0.003 / 0.001;
  the changed shared rate precludes pooling with Round 4.
- **Fresh confirmation:** accuracy 78.77% / 77.61% (SD 24.65 / 21.69),
  loss 0.08460 / 0.12217; untied-minus-shared -1.16 points
  [-52.53, +50.22], 2/5 positive, both learned 5/5. **Inconclusive**,
  not equivalence. Mean wall 271.89 / 282.45 seconds; median ratio
  0.963x, untied slower 5/5. Five-seed training costs 0.375 / 0.389
  GPU-hours; including pilots 1.372 GPU-hours / 1.383 job-wall hours.
  New paired evidence could reverse either accuracy interpretation.
- **Exact successor: none.** Two consecutive non-decisions trigger the
  frozen stop before any further width/budget test. Supervisor exited
  normally at 05:11 ET; no stale lock, interrupted round or unexpected
  worker source was found. Enabled factory order and no local pause
  do not override the stop. No workers/guards/protocols were changed.
- Rounds 3-5 used 3.933 recorded training GPU-hours / 3.970 job-wall
  hours. Propose timing decomposition and seed/rate stability controls
  for operator review only; elapsed time and summed job time differ,
  and equal FLOPs did not mean equal speed. No new test deployed.
  The prior preview forecast is not repeated: preview savings are not
  full-confirmation savings; retain large-model/dataset/slow-starter
  controls and charge all stages separately.

## 2026-12-18: factory handoff after the reviewed stop

- The [original chain](../results/campaign/analysis.md) ended normally
  December 17 at 05:11 ET. No eligible work remained. The next 19h40
  through the 00:51 ET check were **after exit**, not a GPU or approval
  wait. Continuous handoffs between Rounds 3-5 took 57 and 42 seconds.
  Their 3.933 training hours in 5h45 elapsed included neither a roughly
  81-minute gap after a failed heartbeat lookup nor 23 minutes between
  GPU-busy checks and the next trial. These are time intervals, not
  measurements of GPU kernel occupancy or proof of a continuous outage.
- The twice-daily editor reviewer had no launch authority. Retired that
  schedule in favor of CPU evidence replay and publication by the local
  worker for [factory order 177](https://github.com/sidagarwal-labs/portfolio/issues/177).
  That issue is the operator feedback thread. No issue text is executed.
- [New registration](scaling-campaign.md#factory-queue): test the Round 3
  depth advantage with lower rate options before drawing a conclusion
  about width. Two non-decisions retire only that contrast and length;
  global limits and the historical stop are unchanged. At most 37 new
  starts, not a fresh allocation of 42. Follow [the evidence](../results/campaign)
  for automated reviews; no new outcome is claimed here.

## 2026-12-20: Round 34 recovery and time-aware admission

- Round 34 stopped on a four-hour deadline, not a model failure. The
  original window included about 81 minutes of logged holds. The last
  trial started with 75 seconds left. The operator approved [one recovery](../results/campaign/round-34/recovery.json)
  after replay of the earlier chain and verification of all 17 completed
  trials. The original empty directory and failure log were retained.
  The eight-layer confirmation at seed 10346 ran from initialization on
  the original revision, at the original rate and test seed. No scores
  were used to change the design. All 69 pre-existing files still match.
- [Full result](../results/campaign/round-34/complete.json): on 12 digits
  at 336k, eight distinct layers scored 50.25% vs 41.96% for two shared
  blocks applied four times. Untied minus shared was +8.30 points, 4/5
  positive, unadjusted paired 95% interval [-18.63, +35.22]. The registered
  direction favors untied, not a precise advantage. One shared seed did
  not learn; the descriptive gap on just the other four pairs is -0.47
  points. That post-hoc check is not a substitute for the original result.
  The 18 measured jobs took 2.864 wall hours, plus 8,400 discarded updates
  and admission, evaluation and recovery overhead.
- [Prospective scheduling policy](scaling-campaign.md#reserved-windows-for-subsequent-rounds).
  Replaying 522 observed launches from Rounds 6-34, the reserve would
  first defer before trial 16 of Round 34. It exceeded all 521 completed
  job durations in this calibration sample; this is not an out-of-sample
  guarantee. Recovery used start 35 of 42. The next question is still
  tied vs untied at 384k, followed by the registered budget policy and
  12-digit loop/update allocation if eligible. A matched placement test
  (early, middle, late and full-stack reuse) needs separate registration.

## 2026-12-27: scaling after the completed architecture queue

- [Round 38](../results/campaign/round-38/complete.json) ended the old
  queue on December 21 after 38 comparisons, 40 starts and 684 completed
  trials. Its full CPU replay passed, including the verified continuation
  after the first 15 trials of Round 35. The old `next: null` is final.
- With the lower rate options and sufficient learning, the four-loop
  reference beat the wider two-layer model on 24/25 eight-digit and
  15/15 twelve-digit accuracy pairs. Against eight distinct layers it
  won only 18/35 and 8/20 respectively. This motivates a placement test,
  not a conclusion that sharing always helps. The 12-digit loop-count
  comparisons were inconclusive. No data from new training is used here.
- [New policy](scaling-campaign.md#placement-and-scale): the first
  prediction is lower hard loss for middle vs late reuse. Then complete
  the matched panel and scale the data, model and task separately. A
  ceiling promotes a harder task; a learning floor redirects to training
  controls. The policy keeps the local safety checks and the January 5
  cutoff. Its 42 admissions are a new budget, not additions to old results.

## 2026-12-30: coverage and transfer after resource review

- Through [Round 72](../results/campaign/scale.md#next-decision) the factory recorded
  1,228 trials (548 pilots and 680 confirmations) and 114.57 summed training hours.
  No pilot-only comparison counts as a held-out finding. The last two projected
  3.104 and 3.192 hours, so the controller skipped confirmation and stopped normally.
  Full CPU replay verified the terminal receipt. Neither comparison will be retried.
- [Round 70](../results/campaign/round-70/complete.json) extended the training-mix result
  to 16 digits at equal parameters, updates, rate and estimated compute. The change
  in hard accuracy was +58.95 points, paired 95% interval [+38.81, +79.09].
  [The coverage study](coverage-transfer.md) asks whether more examples of rare
  cases reduce the marginal benefit of repeated computation.
- The owner requested a new phase. Preserve the prior stop, use at most the
  eight remaining starts and retain the existing deadline and resource checks.
  Use smaller compute targets and fixed rates instead of eight tuning pilots.
  Compare a written intermediate path, recurrent depth and equally deep independent
  layers on a new task before testing transfer to larger parameter counts.

## 2026-12-30: loop law after the start limit

- [Round 80](../results/campaign/coverage.md) used the last of the 42 admissions;
  the controller stopped with "Registered campaign limit reached" and that stop is
  final. H21 was inconclusive. In Round 77's pilots, direct pointer prediction stayed
  at 2.9–5.0% while the written path reached 100%.
- Unregistered development runs with a single-cycle pointer task (2 blocks, 1–4 loops,
  0.41M parameters) learned one hop at best but stayed at chance for 2–16 hops through 60,000
  updates under three different curricula. A loop law needs a task every model learns,
  so the new phase stays on addition and varies its length.
- GPU benchmarks: about 1,650, 610 and 317 seconds per training petaFLOP at widths
  64, 128 and 256 (8 digits); peak memory under 0.5 GiB at eight loops.
- The owner asked for more starts and scaling across data, parameters and loops.
  [The loop-law study](loop-law.md) (H22) has its own 60 admissions, an 8-hour window
  and a January 31 end. It measures 26 IsoFLOP slices over compute, 8–16 digits and
  widths 64–256, and freezes forecasts before two held-out length/width lines.

## 2026-12-31: round 90 interrupted and resumed

- At 23:38 local on December 30, an NVIDIA driver error (`nvlddmkm` event 153, also
  logged at 12:41 and 12:48 that day with no factory training) coincided with an editor
  restart. The controller, README watcher and dashboard stopped with no Python error.
  Their shared console closed, and the Intel Fortran runtime loaded with PyTorch aborts
  on a console close (`forrtl: error (200)`); a controlled test reproduced this.
- Round 90 had 19 of 24 trials verified. The 20th (one loop, seed 11003) was training
  and had written no files. The round was deferred at that boundary with the
  controller's own window receipt and resumes as a continuation (start 11). The
  interrupted trial reruns from the start; its partial updates are not counted.
- Factory services now run in their own hidden consoles.

## 2026-12-31: Experiment 14 registered (stacked training)

- One small model at a time leaves most of the GPU idle: H22's 0.1 PFLOP slices took
  21–67 minutes each, and larger slices take hours.
- Added an opt-in [stacked trainer](../loopbudget/ensemble.py) that trains same-shaped
  runs together. Each member keeps its own initial weights, batches, clipping, AdamW
  state and schedule, and writes the record `train()` writes. Also added an opt-in
  warmup-stable-decay schedule. Defaults, run names and records are unchanged.
- CPU checks before registration:
  - in float64, stacked AdamW with clipping matches separate runs to 1e-10;
  - stacked members match `train()` in loss to 4 decimal places;
  - a diverged member fails alone.
- [Experiment 14](protocol-14.md) runs in three stages:
  - **Stage 1:** measures throughput.
  - **Stage 2 (H23):** replays H22's five 0.1 PFLOP slices with stacked groups in `fp32`
    and `fp16`. It adopts the fastest faithful mode, if at least 1.5× faster end to end,
    for the next registered study.
  - **Stage 3 (H24):** checks whether WSD keeps each slice's answer.
- It is queued behind H22 without holding a lock, so H22 is unaffected.
- **Next:** H22 continues. Experiment 14 starts when H22 reports done, and its results
  are reviewed before publication.

## 2026-12-31: Experiment 14 moved between H22 rounds (before any data)

- Waiting for H22 would leave Experiment 14 idle for about 38 hours, and its answer decides
  how fast the next study can train. It now runs at H22's next round boundary instead.
- `run_experiment_14.py --watch --between-rounds` takes `exp14.lock` at once. H22 checks
  study locks only before starting a round, so the running round finishes and publishes.
  H22 then logs that it is waiting for the study. The study starts only after that line,
  with no other lock held, then releases both locks when it ends.
- A `research.pause` file was rejected: H22 checks it before every trial, so it would stop
  the round partway instead of at its end.
- The design, hypotheses and budget are unchanged. H22's code, slices and admissions are
  untouched; it ends about 5 hours later.
- The original after-H22 queue stays in place as a fallback and reuses any finished groups.

## 2027-01-01: H25 registered, the update gate (during Round 98)

- In H22's first 15 slices, one loop won at the grid edge in 9, mostly because the deeper
  arms never learned: at fixed FLOPs, L loops get 1/L of the updates. Across lengths and
  widths, learning tracked optimizer updates, not compute (leave-one-slice-out log loss
  0.290 against 0.438 for a compute-only fit, 88.9% against 77.2% correct).
- [H25](update-gate.md) says a run learns above U\* ≈ 8,870 · (digits / 8)^0.88 ·
  (N / N128)^0.22 updates. It freezes learning probabilities for every arm of slices
  17–26 and calls each slice open, closed or partial.
- The forecast was first frozen locally at 23:17 UTC on December 31, before Round 97
  started, but was committed only during Round 98. Scoring therefore starts at Round 99
  (slice 19). It covers eight slices, including all six held-out slices.
- H22 is untouched: the script reads published results only, and the study keeps its
  slices, admissions and rules.
- **Next:** score H25 with `scripts/update_gate.py score` after Round 106. If it holds,
  the next study measures loops against compute relative to the gate.

## 2027-01-01: Round 99 interrupted and resumed

- At 02:15:43 local the PC was powered off from the Start menu (System event 1074, a
  clean shutdown). Round 99 (slice 19, D at 0.8 PF) had 15 of 24 trials verified: all 12
  pilots and the seed-11002 confirmations at one, two and four loops. The 16th trial
  (eight loops, seed 11002) had written no files.
- After the 12:46 boot, the stale locks were cleared once their owners were confirmed
  gone, and the round was deferred at that boundary with the controller's own window
  receipt (start 21). The interrupted trial reruns from the start; no partial updates
  count. Services restarted in their own hidden consoles at 13:42.
- H25 eligibility is unchanged: it depends on the round's original slot, which follows
  the registration.

## 2027-01-02: H22 and H25 reviewed; transfer tests H26/H27

- Round 106 closed H22. CPU replay verified the 106-round chain, including
  624 H22 jobs. [Joint prediction failed](../results/campaign/loop-law.md):
  3/6 held-out wins. Flooring the estimate at one changes that to 4/6
  retrospectively, but changes no rounded choice. Do not rescore H22.
- Verified all 15 H25 input digests, three fits and 150 frozen probabilities.
  [Final score](../results/update-gate/score.json): learning prediction passed
  (82/96), predicting a lower-edge optimum failed (4/6). Batch size was fixed,
  so updates and draws cannot be separated.
- [Review, primary sources and registration](transfer-law.md): a fourfold
  update reserve picked the best measured loop count 19/26 times in historical
  data, with width a serious alternative explanation. Test both actual loss
  and fitted-depth forecasts on eight fresh length/width pairs at two budgets.
  Keep the production trainer and cosine schedule; the local Experiment 14
  fidelity criterion failed. No WSD result.
- Use only the remaining 32 admissions and original deadline. The separate
  handoff binds the Round 106 terminal record, controller and 16 predictions.
  First: ten digits, width 64, 0.1 PF per run. No automatic renewal.