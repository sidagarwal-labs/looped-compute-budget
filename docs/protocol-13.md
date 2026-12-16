# Experiment 13: find a faster batch size without losing accuracy

This is the first adaptive comparison for [factory work order 177](https://github.com/sidagarwal-labs/portfolio/issues/177).
Register before training. Experiment 12 remains unchanged; its capacity, length and data
reports and some loop **validation** results were visible before this design. No
Experiment 13 pilot or confirmation results were used to pick these rules.

## Question

Can a larger batch shorten training at fixed examples and estimated training FLOPs
without a material loss of hard-case accuracy? A busy GPU is not the objective:
multiple graph workers previously reduced throughput, and too few optimizer
updates can prevent learning.

## Controls

- Eight-digit online addition, plain output, width 128, four heads, two stored
  blocks reused twice (400,141 parameters). One local FP32 CUDA-graph worker.
- Same ordered training stream within each seed and the same **3,072,000 draws**.
  Batch 64/128/256/512/1024 gives 48,000/24,000/12,000/6,000/3,000 updates
  respectively. Each costs an estimated 405.966 TFLOPs of training matmuls.
  Larger batches change gradient averaging, updates and optimizer overhead.
- Peak rate 0.003 (Experiment 12 baseline's frozen validation selection), 5%
  warmup, cosine decay to 10%, capturable AdamW, weight decay 0.01 and clip 1.
  This compares one fixed recipe, not the best rate possible at each batch.
- Validation: 10 checkpoints, 200 problems per cascade, seed 20261208.
  Hard accuracy averages exact match on cascades 2-7 equally. A run learns if
  its final validation cascade-0 accuracy is at least 90%.
- Wall time starts at the sweep call and includes setup, training, ten
  validation checks and saving, not time waiting for admission or held-out
  scoring. Also record training seconds, examples per wall second, peak
  allocated GPU memory, updates and estimated FLOPs. This is a shared computer;
  clock speed, background load and startup costs can affect individual timings.

## Explore, measure, evaluate, adapt

1. Start at batch 64. Use pilot seeds 801 and 802 at each attempted batch.
   No pilot test scoring. Record each decision before moving on.
2. Try the next doubling. Promote it only if both pilots learned, their
   average hard validation accuracy is no more than **3 points** below batch 64,
   and mean wall time gives **at least 1.10x** speedup over the retained batch.
   Otherwise keep the prior batch. Speed alone cannot win.
3. Stop increasing after any unlearned pilot pair (either seed below the
   threshold), two consecutive non-promotions, or batch 1024. This is a
   bounded search for useful throughput, not a claim that memory is exhausted.
4. Freeze selection before confirmation. If the baseline is retained, stop
   and report **no qualifying alternative** rather than buying redundant runs.
5. Otherwise compare exactly one selected batch with 64 on fresh paired seeds
   901-905, alternating which arm goes first. Test seed 20261216, 400 problems
   per cascade. Record hard accuracy and output-token loss. As before, a new
   draw from the reserved test partition need not be disjoint from older tests.
6. H18 qualifies a gain only if the median paired speed ratio is at least
   **1.10x**, the candidate is faster in at least **4/5 pairs**, each arm learned
   in at least **4/5 seeds**, and the lower endpoint of the paired 95% t interval
   on candidate-minus-baseline hard accuracy is at least **-3 points**.
   Only five seeds: missing this bar does not prove equivalence or a slowdown.
7. Record the measured limit, negative findings and next question. On a
   confirmed win, test transfer to a longer task before changing defaults.
   Otherwise isolate an input/optimizer bottleneck or the lost updates. Never
   retune on these test results or extend this grid after looking.

## Admission and provenance

The [runner](../scripts/run_experiment_13.py) waits without reserving the GPU.
Experiment 12 must release its lock and log final scoring. Reproduce all 85
confirmation rows from the registered design, source, selection evidence,
checkpoints and evaluations before training. Bind the prior test digest and
the new clean detached Git revision to the new plan.

The [local guard](../loopbudget/factory.py) accepts only a recent (at most
30 minutes old) [factory snapshot](https://raw.githubusercontent.com/sidagarwal-labs/portfolio/factory-status/status.json)
with recurring work enabled and the exact owned order enabled. No remote text,
commands, patches or jobs are executed. A missing receipt, local pause marker,
other study lock, or missing telemetry is not permission to start. The factory
controller and the existing standalone screen are mutually exclusive during
GPU work. A second watcher cannot take the controller lock.

Before each run require the RTX 2070, at least 10 GiB free disk and 3 GiB
free GPU memory, temperature below 78 C and at most 30% GPU activity. At
validation checkpoints stop on missing telemetry, less than 1 GiB free GPU
memory, temperature at or above 86 C, or low disk. These are conservative
application limits, not hardware specifications or continuous thermal controls.
No fan, power, clock, sleep-policy or other process changes.

Stop after at most 10 pilots and 10 confirmation runs. Allow at most 36 hours
to acquire the initial slot; after handoff check a four-hour execution deadline
before jobs and at validation checkpoints. A failed, interrupted or divergent
run is retained and stops the campaign for inspection. Never replace a seed,
clear a lock automatically or restart a partial run on a timer.

## Operation

`--plan` prints the design; `--smoke` runs an isolated CPU pipeline including
forced confirmation of a tiny comparison. Neither is a research run. With no
flags, the command reports holds and controller status, without training.

```powershell
.\.venv\Scripts\python.exe scripts\run_experiment_13.py
```

Run `--watch` only once, from the detached registration checkout with `--root`
pointing to the ordinary research checkout. Local logs: `runs/exp13-pipeline.log`;
reports, selection decisions and hashes: `results/experiment-13/`. Only compact
verified evidence belongs in Git, not checkpoints or raw device logs.

To hold new admissions, close or lock the Portfolio order, add a hold label,
or create `runs/research.pause` in the output checkout. A remote hold applies
after the next refresh. A running comparison is not killed. The local dashboard
reports worker progress; the public room only reports enrollment.
