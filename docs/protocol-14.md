# Experiment 14: train several runs as one stacked model. Faster, and still faithful?

Registered before any Experiment 14 run. It changes nothing in the [loop-law study](loop-law.md)
(H22) or earlier results. Amended before any data (2026-12-31): it runs **between two H22
rounds** instead of after H22 ends; see [Admission and stops](#admission-and-stops). The design
and hypotheses are unchanged.

## Why

Each loop-law slice trains 24 small models (0.10M–1.59M parameters) one after another.
A single model of this size leaves most of the RTX 2070 idle, so the 0.1 PFLOP slices took
21–67 minutes each and larger slices take hours. Training several same-shaped runs together
as one stacked model should multiply throughput. Half precision may add more. A faster
trainer is useful only if it reaches the **same scientific answers**, so this study measures
speed and agreement together before any later study may use it.

A warmup-stable-decay (WSD) schedule ([Hägele et al. 2024](https://arxiv.org/abs/2405.18392))
could later let one run serve several compute budgets. Before relying on that, this study
checks whether replacing cosine decay with WSD changes a slice's answer.

Visible before registration: CPU equivalence checks, short GPU development checks
(half-precision CUDA graph capture, `torch.compile` with short cache paths) and the H22
results already published. No stacked replica of an H22 slice had been run.

## Stacked trainer

[`loopbudget/ensemble.py`](../loopbudget/ensemble.py) trains K runs at once. Members may
differ only in learning rate and seeds. Each member keeps:

- the initial weights and batch stream `train()` gives it;
- its own gradient clipping, AdamW moments, step count and learning-rate schedule;
- a record (`metrics.json`, `checkpoint.pt`, or `failed.json` on divergence) in the format
  `train()` writes, plus an `ensemble` block. Existing scoring and record checks apply unchanged.

So, in exact arithmetic, each member follows the trajectory `train()` would give it. On CPU in
float64, stacked AdamW with clipping matches separate `torch.optim.AdamW` runs to 1e-10.
A diverged member stops alone; the others continue.

- Both precisions replay one CUDA graph per update for the whole group.
- `fp32` keeps the arithmetic of the production trainer.
- `fp16` runs matrix products and attention under autocast, with float32 master weights,
  norms, logits and loss. Each member has its own dynamic loss scale, and a member whose
  gradients overflow skips that update.
- Training seconds are the group's divided by K: the cost of one member.

`TrainConfig(schedule="wsd")` keeps the same warmup, holds the peak rate, and then decays
linearly over the last 20% of updates to the same final rate (10% of peak). The default
stays `cosine`, and existing configs, run names and records are unchanged.

## Stage 1: throughput (descriptive)

- **Cells:** lines A–E of H22 at 1 and 4 loops; 1,024 updates; seed 14000; the middle
  registered rate; one validation pass of 8 problems per cascade.
- **Production trainer:** the H22 FP32 CUDA-graph trainer, run once first and once last
  in each cell to expose drift in machine speed.
- **Stacked groups:** 1, 3, 6 and 12 members at `fp32` and `fp16`. After an out-of-memory
  error, the result is recorded and larger groups in that cell are skipped.
- **Metric:** training milliseconds per member update, which excludes setup and validation.
- **Compile probe:** compiled `fp16` groups (lines A and D, 1 and 4 loops, K = 1 and 6)
  run in a separate Python 3.11 environment with `triton-windows`, limited to 30 minutes.
  Any failure is recorded as "unavailable". Compilation is reported, never adopted here.

## Stage 2: replay H22 slices (H23)

The references are the five frozen first IsoFLOP slices of H22: rounds 81–85, lines A–E at
0.1 PFLOPs per run, 177.5 minutes of training in total. Their plan, selection and completion
hashes are fixed in the runner.

Each slice is rerun end to end with stacked groups at `fp32` and at `fp16`, alternating
which precision goes first. The registered design, rates, pilot and confirmation seeds and
held-out test draw are unchanged:

1. Pilots of each arm run as one group (three rates).
2. Rates are selected with H22's own rule; a diverged pilot loses its rate.
3. Confirmations of each arm run as one group (three seeds).
4. Held-out scoring and the loop-law outcome follow, as in H22.

A diverged confirmation, which would stop H22, here sets the slice's verdict to "diverged",
which counts as a disagreement.

Per precision, over the five slices:

- **shift**: median |Δ log2 L\*| between replica and reference. A missing optimum counts
  as infinite.
- **verdicts kept** and **rates kept**.
- **bias**: the mean log ratio of held-out loss over the 60 matched (arm, seed) pairs.
- **speed**: summed reference training wall time divided by summed replica wall time.
  Both include setup and validation; both exclude waiting and held-out scoring.

Hypotheses:

- **H23a**: `fp32` stacking is faithful if its median shift ≤ **0.5** log2 units (H22's
  smallest shift of interest) and its |bias| ≤ **0.05**.
- **H23b**: `fp16` adds little error if H23a holds and, relative to `fp32`:
  - its median shift is at most **0.25** larger;
  - it keeps at most **one** fewer verdict;
  - its bias is at most **0.05** higher.
- **Adoption** for the next registered study:
  - `fp16` if H23b holds and it is at least **1.5×** faster end to end;
  - otherwise `fp32` if H23a holds and it is at least **1.5×** faster;
  - otherwise the production trainer.

## Stage 3: WSD (H24)

If H23a fails, Stage 3 does not run. Otherwise the five slices run again with WSD, at the
adopted precision, or at `fp32` when neither stacked mode is fast enough. Each WSD replica is
compared with the cosine replica of the same precision.

- **H24**: WSD is supported if its median shift ≤ that precision's Stage 2 median shift (the
  noise floor) **+ 0.25**, and its bias ≤ **+0.05**. A lower loss is allowed.
  Without a measured floor, H24 is not supported.

## Limits of the evidence

A replica shares seeds and data streams with its reference. Disagreement therefore measures
the implementation and its arithmetic, not seed noise. Stacking, half precision and fused
kernels change the order of floating-point reductions, so exact equality is not expected.
The study covers five slices at the smallest H22 compute, on one GPU. Agreement here
supports these conclusions at these scales only. Never retune on these results.

## Admission and stops

**Between rounds (amendment, 2026-12-31, before any data).** Waiting for H22 to finish would
idle this study for about 38 hours. `run_experiment_14.py --watch --between-rounds` instead
runs it at H22's next round boundary:

1. It takes `exp14.lock` at once. H22 checks study locks only before it starts a round,
   never between trials, so the running round trains and publishes undisturbed.
2. At the boundary, H22 logs `Waiting: existing study or controller owns the GPU queue`
   and does not start the next round.
3. The study waits, up to 12 hours, for these conditions:
   - that deferral line, or `Done:`, is the last line of `runs/campaign-pipeline.log`;
   - no other study or controller lock remains;
   - the factory snapshot and local checks pass.
4. It then takes `research-factory.lock` and runs as described below.
5. When it ends or stops, both locks are released. H22 resumes within 30 seconds, with
   unchanged code, slices and admissions.

A `runs/research.pause` file is **not** used: H22 checks it before every trial, so it
would stall the running round instead of waiting for its end.

The original queue remains as a fallback. If the between-rounds attempt stops, the study
resumes after H22 reports done, reusing every finished group.

**After H22 (original route).**
[`scripts/after_campaign.py`](../scripts/after_campaign.py) queues the study without importing
PyTorch and **without holding any lock**, so H22 never defers to it.

- **Start:** it starts the runner once, after two conditions hold:
  - the last line of `runs/campaign-pipeline.log` reports `Done:`;
  - no controller or study lock remains (the README publisher's lock is ignored).
- **H22 errors:** if H22 stops with an error, Experiment 14 does not start.
- **Expiry:** the queue gives up at 2027-02-02 22:00 UTC.

The [runner](../scripts/run_experiment_14.py) then works in this order (in between-rounds mode,
steps 1–2 are replaced by the boundary wait above):

1. It waits up to 36 hours for the [factory snapshot and local checks](../loopbudget/factory.py).
2. It takes `research-factory.lock` and `exp14.lock`; the factory and campaign wait while
   they are held.
3. It verifies a clean detached source checkout and the frozen reference evidence.
4. It runs within a **16-hour** deadline. About 4–9 GPU-hours are expected.

**Local limits (unchanged):**

- **Before every group:** RTX 2070, at least 10 GiB free disk and 3 GiB free GPU memory,
  below 78 °C and at most 30% GPU activity.
- **At validation checkpoints**, stop on any of:
  - missing telemetry;
  - less than 1 GiB free GPU memory;
  - 86 °C or more;
  - low disk.

**Recovery:**

- An interrupted group is discarded whole and retrained when the study is next started.
  No member of a partial group is counted.
- Finished groups and Stage 1 cells are kept and not repeated.
- Nothing restarts on a timer, and no lock is cleared automatically.

## Operation

```powershell
.\.venv\Scripts\python.exe scripts\run_experiment_14.py           # holds and status, no training
.\.venv\Scripts\python.exe scripts\run_experiment_14.py --plan    # the frozen design
.\.venv\Scripts\python.exe scripts\run_experiment_14.py --smoke   # isolated CPU pipeline, not research
```

Queue it once, from a clean detached checkout of the registration commit:

```powershell
.\.venv\Scripts\python.exe -B -u scripts\after_campaign.py --root C:\path\to\research-checkout `
    --log runs/exp14-pipeline.log --until 2027-02-02T22:00:00+00:00 `
    -- -B -u scripts\run_experiment_14.py --watch --root C:\path\to\research-checkout
```

Or run it at H22's next round boundary, from the same kind of checkout:

```powershell
.\.venv\Scripts\python.exe -B -u scripts\run_experiment_14.py --watch --between-rounds `
    --root C:\path\to\research-checkout
```

- **Log:** `runs/exp14-pipeline.log`.
- **Evidence:** `results/experiment-14/`, containing the plan, `throughput.csv`,
  `compile.json`, `replicas/`, `analysis.md` and `complete.json` with hashes.
- **Publication:** results are not published automatically. A person reviews them and
  commits only the compact evidence.
