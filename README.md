# Looped Compute Budget

Experiments on looped (weight-shared) Transformers trained from scratch on one RTX 2070.

## Goal

At fixed parameters and fixed training compute, find out whether a small Transformer
should spend compute on **more loops** through the same blocks or on **more optimizer
steps**, and whether the answer depends on how long a dependency chain the problem has.
Then measure how that trade-off changes with parameter count and available training data.

## Objectives

1. Measure loops versus steps at matched training compute on fixed-width addition.
2. Measure how the result changes with carry-cascade length, model size and data exposure.
3. Publish code, raw results and negative results.
4. Rent GPUs to test a larger scale only if a stable effect appears locally.

## Main result: the compute-optimal loop count grows with compute

[Experiment 11](docs/protocol-11.md) is a Chinchilla-style IsoFLOP study, pre-registered before training. At each budget from 24,000 to 384,000 block-steps, the same 0.40M-parameter model (eight-digit addition, width 128, 2 stored blocks) was trained with 1, 2, 4 and 8 loops. Each cell used its own learning rate, selected on validation loss, and 2 seeds.

**The loss-minimizing loop count grew with compute.** Under the registered rule (the vertex of a quadratic in log2 loops), it went from 1 loop at the two smallest budgets to 3.5 at the largest, **L\* ∝ compute^0.48**. The registered test passed:

- The pooled exponent was positive (+0.483).
- It was positive for each seed alone (+0.700 and +0.459).
- L\* changed 3.49×.
- Hard accuracy gave the same answer (+0.504).

How large the exponent is depends on how the optimum is read off the grid of 1, 2, 4 and 8 loops ([robustness.md](results/experiment-11/robustness.md)):

- **Best measured loop count, no fitting:** 1, 1, 2, 2, 2 across the five budgets (exponent +0.30).
- **A local three-point parabola:** 1 → 2.71 (+0.39).
- **Each seed alone:** both seeds' best measured loop count grew by the largest budget (seed 501: 1 → 8; seed 502: 1 → 4), but they disagreed there.

The direction is consistent across these checks. The exact exponent is not yet pinned down.
H16 tests an increasing fitted optimum, not whether a power law fits better than a
stepwise or other increasing relationship. This is a **candidate scaling relationship**,
not an established law or an independently replicated exponent.

![IsoFLOP curves: hard loss and accuracy against loop count at five budgets, and the optimal loop count against compute](results/experiment-11/isoflop.png)

| Block-steps | 24,000 | 48,000 | 96,000 | 192,000 | 384,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fitted best loop count L\* (hard loss) | 1 (edge) | 1 (edge) | 1.50 | 2.34 | 3.49 |
| Best measured loop count (hard loss) | 1 | 1 | 2 | 2 | 2 |
| 1 loop, hard accuracy | 47.1% | 57.1% | 67.1% | 70.6% | 48.6% |
| Best looped cell, hard accuracy | 16.4% (2) | 27.0% (2) | 58.3% (2) | **97.6% (2)** | 97.3% (2) |

What it means, in plain terms:

- **Small budgets: don't loop. Large budgets: loop.** At 24,000 and 48,000 block-steps, 1 loop was best. Each extra loop costs optimizer updates the model needs before it learns at all. From 96,000 the loss optimum moves past 1 loop; by measured accuracy, 2 loops beat 1 from 192,000. At 192,000 block-steps, 2 loops reached 97.6% on carry cascades 2–7, against 70.6% for 1 loop.
- **Under the registered fit, compute splits roughly evenly between depth and updates.** Block-steps = 2 × loops × updates, so updates at the fitted optimum grow as compute^0.52 (12,000 to 55,000). This resembles Chinchilla's even split between parameters and tokens (both ∝ compute^0.5), with loops in the role of parameters. It is an analogy, not a test.
- **Learning first needs enough updates; then loops help.**
  - Across all 142 runs at every rate, runs with 3,000 updates or fewer never learned (0/20), and runs with at least 24,000 almost always did (71/74).
  - At 24,000, 48,000 and 96,000 updates, every looped cell had lower loss than 1 loop. At 24,000 updates, hard accuracy was 57.1%, 58.3%, 74.8% and 86.5% for 1, 2, 4 and 8 loops ([lattice figure](results/experiment-11/lattice.png)).
  - The registered test of this gate (H17) narrowly failed. An update threshold classified 89.2% of grid runs, against a 90% bar, though it made 13 errors against 27 for a compute threshold.
- **One loop usually stalls.** At 96,000 block-steps and above, across all rates, 19 of 22 one-loop runs scored 29–56% hard accuracy. Three runs, all with seed 501, broke through to 84–93%. Two blocks applied once can solve the task, but rarely do. At 192,000 and 384,000 block-steps, across all rates, 9 of 16 two-loop runs reached 80% or more, against 2 of 16 one-loop runs.

Limits:

- One task, one width and 2 seeds.
- The first two budgets sit at the grid edge (L\* = 1).
- The seeds disagree on the best loop count at 384,000.
- The exponent describes a 16× compute range and is not an extrapolation.
- Post hoc variants all give a positive exponent, from +0.30 to +0.72, depending on the optimum rule, rate, seed and budget subset ([robustness.md](results/experiment-11/robustness.md)).
- An exploratory separable loss model fits the cells poorly (RMS log error 1.18).

[Full registered report](results/experiment-11/analysis.md).

## Hypotheses

Experiment 1:

- **H1:** at matched compute, 2 blocks × 3 loops beats 2 blocks × 1 loop by more on hard problems (cascade 2–4) than on easy ones (cascade 0).
- **H2:** the best loop count grows with cascade length.
- **H0:** one loop is never beaten. Schwethelm et al. 2026 predict this.

Experiment 2:

- **H3:** with cascades 2–4 removed from training, the H1 gap appears on those unseen cascades.

Experiment 3 (explicit versus latent, same parameters and training compute):

- **H4:** writing the carries before the sum (2 blocks × 1 loop) beats looping (2 blocks × 3 loops) on cascades 2–4.
- **H5:** the same holds when cascades 2–4 never appear in training.

Experiment 4 (learning onset, equal optimizer steps):

- **H6:** more loops do not substantially cut the optimizer steps needed before the model learns (cascade-0 accuracy >= 90%). If so, at matched compute, loops delay learning.

Experiment 5 (learning onset, best rate per arm):

- **H7:** H6 still holds when each loop count gets its own best learning rate.

Experiment 6 (matched compute, budget doubled to 96,000 block-steps):

- **H8:** 2 blocks × 3 loops still beats 1 loop on cascades 2–3.
- **H9:** the best loop count does not fall below 3.

Experiment 7 (each arm's rate tuned per budget on seeds 1–5, decided on fresh seeds 6–10):

- **H10:** at 48,000 block-steps, 2 blocks × 3 loops beats 1 loop on cascades 2–3.
- **H11:** the same at 24,000.

Experiment 8 (96,000 block-steps, wider grid and fresh seeds 11–15):

- **H12:** after tuning each arm on validation seeds 1–5, 2x3 beats 2x1 on fresh seeds.

Experiment 9 (eight digits; width, loops, compute and a separate data-diversity ablation):

- **H13:** three loops beat one at width 256 and the high matched-FLOP target.
- **H14:** a 262,144-pair training pool beats a 32,768-pair pool at the same updates.

Experiment 10 (eight digits; equal optimizer updates):

- **H15:** width 256 beats width 128 on cascades 2-7 when both get 48,000 updates and one loop.

Experiment 11 (eight digits; IsoFLOP study of 1, 2, 4 and 8 loops at five budgets from 24,000 to 384,000 block-steps):

- **H16:** the loss-minimizing loop count grows with compute as a power law (positive exponent for the pooled data and for each seed alone, and at least a twofold change across the range).
- **H17:** whether a run learns at all is better predicted by its number of optimizer updates than by its compute.

Design, thresholds and commands are fixed in the protocols for [Experiment 1](docs/protocol.md), [Experiment 2](docs/protocol-2.md), [Experiment 3](docs/protocol-3.md), [Experiment 4](docs/protocol-4.md), [Experiment 5](docs/protocol-5.md), [Experiment 6](docs/protocol-6.md), [Experiment 7](docs/protocol-7.md), [Experiment 8](docs/protocol-8.md), [Experiment 9](docs/protocol-9.md), [Experiment 10](docs/protocol-10.md) and [Experiment 11](docs/protocol-11.md).

## Status

| Experiment | Question | Status |
| --- | --- | --- |
| [0. Pilot](docs/experiment-0.md) | 2-digit addition, equal steps: does looping 2 blocks 3 times beat 1 pass? | Done |
| [1. Matched compute](docs/experiment-1.md) | Loops versus steps, by cascade length | Done: 3 loops beat 1 at 48,000 block-steps (H0 rejected); not at 12,000–24,000 |
| [2. Unseen cascades](docs/experiment-2.md) | The same, when long cascades never appear in training | Done: H3 not supported (loops did not help on unseen cascades) |
| [3. Written vs latent carries](docs/experiment-3.md) | Write carries as tokens, or loop, at the same compute? | Done: H4 and H5 supported (written carries or reversed output reached 100% on every cascade, including unseen ones) |
| [4. Learning onset](docs/experiment-4.md) | Do loops change how many optimizer steps it takes to start learning? | Done: H6 supported at rate 1e-3; inconclusive at 3e-3 |
| [5. Onset at best rates](docs/experiment-5.md) | Does that hold when each loop count gets its own best learning rate? | Done: H7 supported |
| [6. More compute](docs/experiment-6.md) | Does the 48,000 loop advantage survive at 96,000 block-steps? | Done: H8 narrowly supported (3 loops beat 1 by +6.3 points, 4/5 seeds); H9 not supported (2 loops best) |
| [7. Tuned rates, fresh seeds](docs/experiment-7.md) | Does it survive when each arm's rate is tuned at each budget? | Done: H10 not supported (no supported gap at 48,000); H11: 1 loop better at 24,000 |
| [8. Fresh 96k confirmation](docs/experiment-8.md) | Does the 96,000 loop lead survive a wider rate grid and fresh seeds? | Done: H12 supported (+13.3 points, interval [+4.2, +22.4], 5/5 seeds) |
| [9. Controlled scaling](docs/protocol-9.md) | Eight digits: 0.40M/1.59M parameters, 1/3 loops, two compute targets; then fixed data pools | Done: H13/H14 not supported; H13 learning-limited ([results](results/experiment-9/analysis.md)) |
| [10. Width at equal updates](docs/protocol-10.md) | Does width 256 help when both models get the same 48,000 updates? | Done: width 128 better by 17.4 points (4/5 seeds); both learned ([results](results/experiment-10/analysis.md)) |
| [11. Compute-optimal loops](docs/protocol-11.md) | IsoFLOP curves: does the best loop count grow with compute, and do updates gate learning? | Done: H16 supported (fitted L* ∝ compute^0.48, 1 → 3.5 loops over 16× compute; best measured 1 → 2); H17 narrowly not supported (89.2% against a 90% bar) ([results](results/experiment-11/analysis.md)) |
| [12. Broader scaling](docs/protocol-12.md) | Increase width, stored depth, task length, data diversity and recurrent compute with separate controls | Done: 209 runs. Eight loops led the largest matched grid at 95.25% hard test accuracy ([results](results/experiment-12/analysis.md)) |
| [13. Batch efficiency](docs/protocol-13.md) | Can we finish the same training draws faster without losing hard-case accuracy? | Done: 20 runs. Batch 256 was 1.28x faster but did not pass the accuracy safeguard. Retained 64 ([results](results/experiment-13/analysis.md)) |
| [Scaling campaign](docs/scaling-campaign.md) | When does width beat shared or separate layers at similar compute? | [Rounds 1-5](results/campaign/analysis.md) and [6-38](results/campaign/factory.md) complete. The 12-digit loop advantage was not resolved. |
| [Placement and scale](docs/scaling-campaign.md#placement-and-scale) | Where should we reuse weights, and does the answer change as data or model size grows? | Separate registration from Round 39. [Evidence](results/campaign) and [local monitor](http://127.0.0.1:8050/) |
| [Synthesis](results/scaling/analysis.md) | What do all finished runs show together across loops, parameters, compute and updates? | Done (descriptive, no curve fitted). Experiment 11 separately supports increasing optimal loops, with a candidate power-law fit |

Start with the [research review: what we built, tested and learned](docs/research-summary.md).
Progress is recorded in the [research log](docs/log.md). Experiment 10 is a
focused follow-up to the controlled scaling study. Experiment 11 is the only experiment
designed to fit a scaling law.

## Across all experiments

Every finished test-scored run from Experiments 1–4 and 6–11 (370 runs, 81 distinct configurations) is in one tidy table, [runs.csv](results/scaling/runs.csv), with a per-configuration summary in [cells.csv](results/scaling/cells.csv) and the tables behind the figures in [analysis.md](results/scaling/analysis.md). Experiment 0 (a different codebase) and Experiment 5 (validation only) are excluded. Experiment 11 test-scored every grid rate, and only its frozen selected rate per cell is included. Reproduce with `python scripts/analyze_scaling.py collect` (needs the local `runs/` directory) and `python scripts/analyze_scaling.py plot`.

![Accuracy against loop count at matched block-steps, one panel per budget](results/scaling/loops.png)

![Accuracy against estimated FLOPs and against optimizer updates](results/scaling/compute.png)

More views: [parameters and weight sharing](results/scaling/parameters.png) and [answer format](results/scaling/representation.png).

What the figures do and do not show:

- **Pooling experiments does not establish a scaling law.** Across experiments, accuracy is not a single function of compute or of updates. At the same number of updates it ranges from about 5% to 85% depending on loops and learning rate. These pooled data have two widths, mixed loop counts, grid-edge learning rates, unlearned seeds and different protocols, so no exponent is fitted to them. Experiment 11's controlled grid supports increasing optimal loops and a candidate fit (compute^0.48), not a uniquely established power-law form ([above](#main-result-the-compute-optimal-loop-count-grows-with-compute)). Configurations that differ in schedule, rate, task, format or numerics are never pooled; the same configuration and seed gave different results under Experiment 1's cosine schedule and Experiment 4's constant rate.
- **The effect of loops at matched block-steps depends on the budget.** At 12,000–24,000 block-steps one loop is best or tied; at 48,000, 2–3 loops match or slightly beat it (84.1% for 3 loops against 81.8% for 1 loop, rate 0.001); at 96,000, 2–4 loops lead (97.6% for 2 loops at rate 0.003). Six loops are never the best configuration and are far behind at 12,000–48,000 block-steps (at most 36.1%). Rates and seeds differ across budgets, so this is a pattern across separate experiments, not one controlled curve.
- **Learning looks gated by the number of optimizer updates.** On the four-digit task, runs with at least 8,000 updates learned in 80 of 80 cases, whatever the loop count, while runs with fewer than 4,000 updates learned in 4 of 35. This is observational because rates and loops are mixed. It is consistent with looped models losing at small matched budgets because they get fewer updates.
- **Representation dominates.** Written carries and reversed answers scored 100% at every compute level tested, including cascades never seen in training. The plain format ranged from 30% to 89% on seen cascades and was 55.5% on unseen cascades.
- **Shared and untied blocks converge with budget.** At depth 6, six untied blocks beat two blocks shared across three loops by +11.3, +31.1, +3.4 and +2.0 points at 12,000, 24,000, 48,000 and 96,000 block-steps (unpaired means).
- **At eight digits, width 256 lagged width 128 at every comparison, including equal updates.** The cause is not isolated; the width-256 cells include unlearned seeds and untuned corners of the rate grid.

## Findings so far

- **The compute-optimal loop count grows with compute** ([Experiment 11](results/experiment-11/analysis.md); pre-registered H16 supported).
  - Under the registered fit, L\* is 1 at 24,000 and 48,000 block-steps, then 1.50, 2.34 and 3.49 at 96,000, 192,000 and 384,000 (L\* ∝ compute^0.48; eight digits, width 128, 2 seeds). The best measured loop count was 1, 1, 2, 2, 2 (+0.30).
  - At 192,000 block-steps, 2 loops scored 97.6% on cascades 2–7, against 70.6% for 1 loop. At 96,000 block-steps and above, 19 of 22 one-loop runs stalled at 29–56%.
  - Learning was gated by updates. Runs with 3,000 or fewer never learned, and every cell with at least 24,000 learned in both seeds. Beyond the gate, every looped cell beat 1 loop at equal updates. The registered update-gate test (H17) missed its 90% bar by 0.8 points.
- **Changing the output format beat looping by a wide margin** ([Experiment 3](docs/experiment-3.md)).
  - At the same parameters and training compute, 2x1 models that write the carries as tokens, or write the sum least significant digit first, scored 100% on every cascade, including cascades never seen in training.
  - Written carries minus 2 blocks × 3 loops on cascades 2–4 at 48,000 block-steps: +17.0 points, 95% interval [+3.8, +30.2], 4/5 seeds (seen cascades); +52.8, [+46.1, +59.5], 5/5 (unseen).
  - Exploratory: the models use the carries they write. After flipping one written carry bit, a post hoc local rule predicts the whole written sum in 98.0% of flips.
- **A loop advantage survives tuning and fresh seeds at 96,000, but not at 48,000** ([Experiment 7](docs/experiment-7.md), [Experiment 8](docs/experiment-8.md)).
  - Experiment 1 (rates tuned on one seed at 24,000): at 48,000 block-steps, 2 blocks × 3 loops beat 1 loop on cascades 2–4 by 21 points (5/5 seeds). At 12,000 and 24,000, 1 loop was as good or better.
  - Experiment 7 tuned each arm's rate at each budget (both picked 1e-3) and decided on fresh seeds: at 48,000, 3 loops minus 1 loop on cascades 2–3 was -0.2 points, 95% interval [-21.4, +20.9], 2/5 seeds. At 24,000, 1 loop was better: -45.9, [-82.5, -9.2], 0/5; 3 loops learned in only 2/5 seeds.
  - Experiment 8 extended 2x1's rate grid and selected 6e-3 for 2x1 and 1e-3 for 2x3. On fresh seeds 11–15 at 96,000, 3 loops scored **95.4% against 82.1%** on cascades 2–3: **+13.3 points, [+4.2, +22.4], 5/5 seeds**. Both arms learned in all seeds. The baseline rate remains a grid edge.
  - Experiment 6's earlier 96,000 comparison was +6.3, [-0.7, +13.4], 4/5 seeds; 2 loops ranked highest under those rates. Experiment 8 confirms 3 versus 1, not the optimal loop count. Different seeds and rates across budgets prevent treating these comparisons as a controlled scaling curve.
- **Loops do not cut the optimizer steps needed to start learning** ([Experiment 4](docs/experiment-4.md), [Experiment 5](docs/experiment-5.md)).
  - Slope of log(onset steps) on log(loops) = +0.14, 95% interval [-0.19, +0.47], at rate 1e-3.
  - The same holds with each loop count at its best rate: +0.14, [-0.19, +0.47] (different per-seed slopes).
  - So the compute needed to start learning grows with loops: median 4,600 block-steps for 1 loop, 36,000 for 6 at the best rates.
  - This onset predicted which Experiment 1 arms had learned in 16 of 18 cases (exploratory). In Experiment 7, the three fresh seeds where 3 loops never learned at 24,000 were the three slowest to start at 48,000 (exploratory).
- **Experiment 9 did not establish a wider-model or larger-data advantage** ([full results](results/experiment-9/analysis.md)).
  - At width 256 and the high estimated-FLOP target, 3 loops minus 1 was +6.2 points, 95% interval [-39.0, +51.5], 2/5 seeds positive. The comparison was learning-limited, so it is not evidence of a reasoning-specific effect.
  - With the same width, loops, updates and compute, the 262,144-pair pool beat the 32,768-pair pool by only +0.5 points, [-6.8, +7.9], 4/5 seeds. Neither pre-registered decision threshold was met.
  - The study used two widths and two compute budgets; these results do not establish a scaling law or optimal model size.
- **At equal updates, width 128 beat width 256 in this eight-digit task** ([Experiment 10](results/experiment-10/analysis.md)).
  - Both models trained for 48,000 updates on 3.07M example draws. Width 256 used about 3.9x the estimated FLOPs.
  - On cascades 2-7, width 128 scored 65.1% and width 256 47.7%. Width 256 minus 128 was -17.4 points, 95% interval [-40.6, +5.8], with width 128 ahead in 4/5 paired seeds.
  - Both widths learned cascade 0 in all five seeds, so this comparison passed the preregistered easy-task learning check. It is one task, one loop count and one update budget—not a general claim that smaller models are better.
- **At equal optimizer steps (so L times the compute), 2–4 loops raised cascade 2–4 accuracy by 5 to 14 points over 1 loop** (Experiment 4, rate 1e-3).
- **Loops did not help on carry cascades never seen in training** ([Experiment 2](docs/experiment-2.md)).
  - At 48,000 block-steps with cascades 2–4 held out, 2x3 and 2x1 were about equal on them (D = -2.2, 3/5 seeds).
  - Holding them out cost 2x3 more than 2x1 (cascade 3: -37.7 against -18.5 points).
- **Running more loops at test time than in training lowered cascade-0 accuracy for every arm that had learned** (exploratory, Experiments 1–2).
- Untied blocks (6 × 1, 3× the parameters) learn fastest at rate 1e-3 but are the most sensitive to the learning rate.

## Experiment 0 result

Held-out test accuracy, mean of 3 seeds:

| Model | Parameters | Block applications | Accuracy |
| --- | ---: | ---: | ---: |
| 2 blocks × 1 loop | 400,398 | 2 | 44.3% |
| 2 blocks × 3 loops | 400,398 | 6 | 61.5% |
| 6 blocks × 1 loop | 1,193,486 | 6 | 77.6% |

- Looping beat one pass in all 3 seeds. However, it also used 3× the compute, which is why Experiment 1 matches compute.
- Unique blocks beat shared blocks at equal depth.

## Quick start

Windows, Python 3.11 and an NVIDIA GPU are assumed. Add `--device cpu` to run on the CPU instead.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m loopbudget train --loops 3 --budget 24000 --output runs\example --device cuda
```

`python -m loopbudget --help` lists the `train`, `sweep`, `evaluate`, `summarize`, `select-lr`,
`analyze`, `explore` and `dashboard` commands. Scripts in `scripts\run_experiment_*.py` run
experiments end to end.

`sweep --workers 3 --log runs\<name>-pipeline.log` trains three runs at once, one process each,
and logs them for the dashboard. Results do not depend on the worker count (same weights, checked
tensor by tensor). On an 8-core CPU with an RTX 2070 the CPU is the limit: about 3-4 training
processes at once; a 6-run sweep took 244 s with 3 workers against 582 s with 1 ([log](docs/log.md)).

### Faster CUDA training (opt-in)

Add `--cuda-graph` to `train` or `sweep` to capture and replay the FP32 training step
(forward, backward, clipping and AdamW). Start with **one worker per GPU**:

```powershell
.\.venv\Scripts\python.exe -m loopbudget sweep --cuda-graph --workers 1 --loops 1 3 --budgets 24000 --seeds 1 2 3 --output runs\graph-example --log runs\graph-example-pipeline.log --device cuda
```

Default training is unchanged. Graph mode requires CUDA and uses **capturable AdamW**:
it matches eager training with that optimizer, not the old optimizer bit for bit. Use it for
**new experiments only**, with every compared arm trained in the same mode. Sweeps reject
mixing graph and eager runs in one output directory; graph run names end in `-graph`.
The flag is saved in checkpoints and metrics; evaluation also works on the CPU.
Keep a pipeline's code version fixed through final scoring; use a separate worktree for development.

Warm-up and capture do not consume training batches or updates. Their cost is saved as
`cuda_graph_setup_seconds`, separately from `train_seconds` (which still excludes validation).
Within each worker, graph runs reuse one CUDA stream per device so a long sweep does
not accumulate per-stream GPU workspaces.
Benchmark actual training, including data generation, and total wall time including setup,
all ten validation checkpoints and saving:

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_cuda_graph.py --steps 1200 --rounds 3 --loops 1 3 --output results\performance\cuda-graph.json
```

The benchmark alternates mode order and deletes its temporary checkpoints. Very short runs
may not amortize capture setup; do not assume the earlier 5.5x step-only benchmark is the
end-to-end speed-up.

On the RTX 2070 **while Experiment 8 shared the GPU**, three 1,200-step rounds measured
**3.08x full-run speed-up with 1 loop and 3.03x with 3 loops**, including data generation,
setup, validation and saving ([raw timings](results/performance/cuda-graph-shared.json)).
Training alone improved 3.55x and 3.28x respectively.

`.\.venv\Scripts\python.exe -m loopbudget dashboard` serves a read-only live view at
http://127.0.0.1:8050: every job running now (parallel workers included) with its progress and
end time, pipeline ETAs, every run's accuracy by cascade and its curves, and the reports and
figures. The campaign panel separates the last decision from the current comparison,
counts validation pilots and held-out tests separately and shows the reason for a wait
or stop. **Round runs** filters to that comparison; past pipelines are collapsed.
The browser waits for each refresh to finish before scheduling the next one.
The factory reporter reads `GET /api/activity` on the same local port, independently
of the full `/api/state` refresh. It reads at most the last 64 KiB of each registered
pipeline log, preserves actual checkpoint times, and checks the campaign state
when idle. It does not scan trial directories, query the GPU or return run names,
scores or local paths. An incomplete or unreadable observation returns HTTP 503.

### Model and data scaling

#### Fast feedback, not confirmation

For broad exploration, start with **two seeds per initial learning rate at 10%
of the planned updates**. This preserves the original learning-rate schedule,
unlike training a model with a 10x smaller budget. No weights or test scores
are produced by a prefix. Compare the [time and accuracy trade-off](results/performance/scouting/analysis.md)
and [graph](results/performance/scouting/tradeoff.png).

Across 401 historical tuning trials (49 configurations), replaying those
checkpoints cost 3.27 vs 41.44 summed job-hours (**92.1% less for screening**).
This is not 10x faster training or confirmation. With a shortlist of two,
the 10% screen retained the best observed test model in 5/6 comparison
groups; the 20% screen did so in 6/6. This is a small, retrospective check
with overlapping groups and one trivial two-model group. A high loop count
or long task may not have learned yet: **unresolved is not a rejection**.

```powershell
# Cached results only: control + individual scale extremes, or a longer look at one model
.\.venv\Scripts\python.exe scripts\screen_scaling.py --quick 10 --frontier
.\.venv\Scripts\python.exe scripts\screen_scaling.py --quick 20 --cell blocks-8

# Price a new point: width, stored blocks, loops, digits, pool (0 = online), full updates
.\.venv\Scripts\python.exe scripts\screen_scaling.py --quick 10 --point 256 2 4 12 1048576 24000
```

Without `--train` these commands never launch a GPU job. `--point` reports
draws and estimated FLOPs for six short trials, not a promise of runtime.
Individual dimensions, parameters, estimated FLOPs and a rough activation-size
proxy are capped by Experiment 12's measured range; that is not a guarantee
that every combination fits. Use `--train` **only for one cell or point**
from a clean checkout when the factory and device are available. It reuses
complete archives or isolated prefixes, refuses to mix partial archives, and
uses the shared locks and local admission checks for new GPU work. The 10%
and 20% runs start separately. A full confirmation starts from scratch.

Keep controls and the scale endpoints needed to answer the actual question.
For two-arm research, skip shortlisting. When all arms require tuning but
losing-rate curves are not needed, [bounded rate selection](loopbudget/scout.py)
can skip remaining seeds only when even perfect scores cannot tie the leader.
This separate, opt-in rule preserved all 49 selected rates and scores in the
replay. Neither shortcut changes the pinned studies.

**Original one-rate diagnostic:** preview [Experiment 12](docs/protocol-12.md)
without starting any training:

```powershell
.\.venv\Scripts\python.exe scripts\screen_scaling.py
```

This reads only completed local selection records for the first seed (601) and
one common learning rate (0.001). It verifies the saved configuration, source,
budget and checkpoint. Missing runs stay pending. `Hard %` averages validation
cascades 2 through digits-1; `Common %` uses 2-7 for every length. Neither is a test score.

For a **standalone screen** on an idle RTX 2070, add `--train` from a clean checkout.
It keeps all 17 configurations and their full update budgets, but runs each once
instead of 11-13 times. That is **91-92% fewer optimizer updates**, about **3.2 hours**
using the [timing probes](results/experiment-12/timing.json), not faster individual
updates. The screen shares the study lock in the same output checkout, stores its
own checkpoints and `validation.csv` under `runs/exp12-screen/`, and resumes there.
It does not modify the study, tune rates, choose winners or score the test split.

Use this to catch training problems, **not** to rank models. In a [retrospective
check](docs/log.md#2026-12-14-fast-validation-screen), single-run validation
accuracies differed from the confirmed means by about 20 percentage points on average.

#### Matched compute and data pools

Experiment 9 matches **estimated FLOPs**, not raw block-steps, across model widths.
Its [protocol](docs/protocol-9.md) fixes the grid, tuning, fresh seeds and decision
rules before training. Run it from a pinned worktree so live development cannot
change the code underneath training or scoring.
The current study started on 2026-12-09 from registration commit
[`f8dd103`](https://github.com/sidagarwal-labs/looped-compute-budget/commit/f8dd103781853d614f8dd9da1b82d5c39c49d6eb).
The [frozen plan](results/experiment-9/plan.json) and
[compute table](results/experiment-9/plan.csv) record the exact settings and provenance.

For independent new runs, `--train-pool-size N` samples with replacement from
`N` deterministic, unique unordered training pairs. The default `0` keeps the
existing online sampler unchanged. Pools exclude both held-out splits and are
nested across sizes for a fixed data seed. Metrics record the pool hash, cascade
counts, number of unique entries visited, example draws and pool setup time.

Non-default width/head/digit settings and finite pools are included in run names.
Reports and the dashboard keep those settings separate; the dashboard shows all
observed cascade columns, including eight-digit tasks. Legacy hypothesis analysis
rejects mixed settings rather than averaging incompatible models together.
The dashboard's macro column averages all cascade buckets; Experiment 9's
selection and primary metrics deliberately exclude cascade 8, as the protocol specifies.

## Layout

| Path | Contents |
| --- | --- |
| [loopbudget/](loopbudget/) | Data, model, training, sweeps, reports and decision rules for Experiment 1 onward; `scaling.py` and `scaling_plots.py` build the cross-experiment synthesis; `isoflop.py` holds the Experiment 11 rules and law fit |
| [scripts/](scripts/) | End-to-end experiment runners and `analyze_scaling.py` |
| [pilot/](pilot/) | Frozen Experiment 0 code |
| [docs/](docs/) | Protocol, reports and [related work](docs/related-work.md) |
| [results/](results/) | Committed result tables, including the [cross-experiment synthesis](results/scaling/analysis.md) |
| [tests/](tests/) | Unit tests |

## Local research factory

[Work order 177](https://github.com/sidagarwal-labs/portfolio/issues/177) on the
[factory floor](https://agarwal-labs.com/factory) tracks a recurring question:
**which experiment gives the most reliable information per local GPU-hour?**
The public room separates eligibility from the last reported phase. The
[local dashboard](http://127.0.0.1:8050/) shows individual runs.

Each cycle starts with the previous evidence and a question, freezes a bounded
comparison, screens on validation, checks promising changes on fresh seeds,
and records the lesson and next question with the [results](results/campaign).
An inconclusive result is not a reason to keep searching the test set.
The [first queue](results/campaign/factory.md) closed after 38 comparisons
and 40 starts. Its two unused starts are not pending experiments. The
[next queue](docs/scaling-campaign.md#placement-and-scale) has its own
42-start ceiling through January 5, 2027, not an automatic renewal. The
local factory runs one GPU worker and independently replays evidence on
CPU before publishing each comparison, not via scheduled editor chats.
After [Round 34's reviewed timeout](results/campaign/round-34/recovery.json),
the [scheduler](docs/scaling-campaign.md#reserved-windows-for-subsequent-rounds)
reserves time before each trial. If a resource wait consumes the window,
one additional budgeted admission can continue at a verified boundary.
It never automatically reruns a partially trained model.

The next question is **where** to loop. With four stored blocks, middle
reuse (`ABCBCBCD`), late reuse (`ABCDCDCD`), early reuse (`ABABABCD`) and
two full passes (`ABCDABCD`) all apply eight layers. The `train` and
`sweep` commands accept `--placement early|middle|late|whole`. For a
partial layout, `--loops` counts passes through the chosen half, including
the first pass. `--hard-mix` replaces a quarter of each online batch with
training-only problems balanced across hard carry cascades.

When both models saturate, prioritize longer dependencies. When learning
is unstable, test more updates and better coverage before attributing
failure to the architecture. Scale the training pool, exposure, sampling
distribution, width, stored depth and core passes in separate comparisons.
The next contrast and why it was chosen are saved with each result.

**Leave feedback or discuss a stop on [the factory issue](https://github.com/sidagarwal-labs/portfolio/issues/177).**
Replies are not commands. Close or lock the order, or create
`runs/research.pause` locally, to hold new admissions.

## Next

- Review the [consolidated findings and limitations](docs/research-summary.md).
- **Use Experiment 12's four completed stages as context** ([results](results/experiment-12/analysis.md)):
  - Width 128/256/512, up to **6.32M parameters**, and 2/4/8 stored blocks.
  - Eight-, twelve- and sixteen-digit tasks, trained separately.
  - **262,144 versus 1,048,576 unique training pairs**, plus online sampling.
  - Training exposure up to **384,000 updates / 24.576M draws**; **1/2/3/4/6/8/16 loops**
    at **768,000 block-steps**, twice Experiment 11's ceiling.
  - Capacity/data/length comparisons match updates; the loop sweep matches block-steps.
    This is not an exhaustive combination of all settings.
  - Two validation-selection seeds and five separate confirmation seeds per cell;
    **209 runs**, one GPU worker on the local RTX 2070. No cloud compute.
- **Replicate the candidate loop relationship before trusting it more widely.** Later candidates:
  - The same IsoFLOP grid at width 256, or on the four-digit task.
  - More seeds at 96,000–384,000 block-steps, and 3 and 6 loops, so the optimum is measured rather than interpolated between powers of two.
  - One or two larger budgets (768,000 and above), with 16 loops added so the optimum is not at the grid edge.
- **Explain why one loop usually stalls.** Most one-loop runs stall near 40–55% while a few break through. Compare untied depth (4 × 1) against 2 × 2 at a high budget.
- Pre-registered input-injection and adaptive-halting follow-ups: can the model choose its own loop count?
- Rent GPUs only if the exponent replicates.

## License

[MIT](LICENSE)
