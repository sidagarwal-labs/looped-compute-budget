# Round 2 review: storing layers did not establish a benefit

CPU-only review on December 16, 2026 Eastern. No training, retuning or policy
change. The [registered campaign](../../docs/scaling-campaign.md) remains frozen.

## Authorization and replay

The fresh factory snapshot generated at 04:04:40 UTC December 17 enabled
recurring work and the exact owned order 177; the issue was open. No local
pause existed. Both required no-flag status commands passed. Experiment 13
was complete, with no predecessor hold; the campaign was waiting because
the current slot had already run. Supervisor lock PID 19296 was alive,
with no training child or study lock. Waiting is not active training.

With CUDA hidden, `scripts/run_campaign.py --audit` reproduced all 85
Experiment 12 confirmations, Experiment 13 timing and accuracy decisions,
and both ordered campaign rounds. Predecessor digests remain those in the
[earlier review](review-2026-12-16.md#admission-and-evidence). Round 2 source
receipts identify clean pin `78e92143e7639870e0ec9bab2b95b1d82a367316`;
the earlier studies identify `9c86663` and `c953291`. The review checkout
started at `996e472`, not the worker pin. Its existing preview-training
helper differs from the pin; it was not used for training or scoring.
Runner, policy and guard sources match the pin. No unexpected worker source,
partial round, stale lock or changed predecessor evidence was found.

Round 2 completion SHA256:
`cbe13e5b67ca52123d409e08508a8958654e508334f1b2046900c2cefbeccf7d`.
Its saved plan and selection digests replayed, as did checkpoint-linked
metrics and test evaluations. Raw seed 10022 metrics, wall receipts and
evaluation hashes were additionally spot-checked against the completion.

## Question, prediction and controls

Does storing eight independent blocks improve on two blocks reused four
times at equal applied depth, updates and compute? Round 1's directional
rule chose four loops, but did not predict a benefit from untying:
the [frozen plan](round-02/plan.json) has **no directional prediction**.

Both arms use eight-digit online addition, width 128, four heads, batch 64,
36,000 updates, 2,304,000 draws and **608.329 TFLOPs per run**.
Both have eight block applications. FP32 CUDA graphs, optimizer schedule
and hashed data partitions are unchanged.

[Validation-only selection](round-02/selection.json), seeds 10020-10021:
shared rates 0.001/0.003 averaged 71.29/55.29%; untied rates
0.0003/0.001 averaged 78.67/81.42%. Both selected **0.001**.
These are not confirmation scores or independently optimal rates.
The shared rate differs from Round 1's 0.003; do not pool those rounds.

## Fresh confirmation and local cost

[Complete per-seed evidence](round-02/complete.json), seeds 10022-10026,
alternating arm order; test seed 30000002, 400 problems per cascade.
Hard metrics average cascades 2-7. Uncertainty below is sample SD, not CI.

| Arm | Stored blocks x loops | Parameters | Accuracy % +/- SD | Hard loss | Mean wall s | Five-run wall h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared reference | 2 x 4 | 400,141 | 78.61 +/- 18.70 | 0.09419 | 358.30 | 0.498 |
| Untied candidate | 8 x 1 | 1,589,773 | 79.475 +/- 12.15 | 0.07507 | 384.37 | 0.534 |

Untied-minus-shared gaps: -11.33, +32.71, +23.21, -9.92, -30.33 points.
Mean **+0.87**, paired unadjusted 95% t interval **[-31.69, +33.43]**;
only **2/5** favor untied. Both arms learned in 5/5 seeds; neither
learning-limit nor ceiling overrides apply. The five-point/4-of-5
directional rule therefore yields **inconclusive**, not equivalence.
Lower mean loss does not establish a useful accuracy advantage.

Shared/untied wall ratios: 0.939, 0.930, 0.939, 0.878, 0.978;
median **0.939x**. Untied was slower in all five pairs despite equal
estimated matmul FLOPs. Confirmation training-only costs were 0.493/0.529
GPU-hours; wall receipts include setup, validation and saving, not scoring.
Eight pilots cost 1.211 wall hours and ten confirmations 1.031:
**2.242 local job-hours total**, versus a 2.666-hour admission projection,
within the four-hour cap. This measures accuracy/loss at local GPU-job cost,
not energy, dollars or a transferable hardware speed law.

## Lesson, falsifier and exact successor

Roughly four times the stored parameters did not establish better hard
accuracy here. The interval permits large effects in either direction;
new registered paired evidence could reverse this result. Two pilot seeds,
small rate grids, shared-host timing and sequential exploratory comparisons
limit generalization. No positive law or general preference for sharing follows.

The frozen policy retains sharing because untying did not clearly win.
Its exact successor is **width, eight digits, 288k, batch 64**:
two width-128 blocks x four loops (400,141 parameters; 608.329 TFLOPs)
versus two width-256 blocks x one loop (1,586,701; 598.630 TFLOPs).
Both receive 36,000 updates and 2,304,000 draws; FLOPs differ by 1.59%.
Rate grids remain 0.001/0.003 versus 0.0003/0.001; pilots 10030-10031,
fresh confirmations 10032-10036 and test seed 30000003.
This tests depth/reuse versus width, **not matched parameter count**.
Only the existing pinned supervisor may admit it. A further non-decision
would be the second consecutive one and stop the policy for review.

For operator review only: shared pilot wall times ranged from 356 to
755 seconds at the same architecture and compute. Separate timing components
under registered shared-host controls before attributing variation or the
untied slowdown to input preparation or optimizer overhead. No profiling,
new test or scheduler is deployed.

The one-time `dccb0ff` forecast failure is already recorded in the
[earlier review](review-2026-12-16.md#one-time-forecast-follow-up-failed);
its original preview report is unchanged. Do not log or retune it again.
Preview job time saved is not full-confirmation cost saved: charge previews,
restarts, tuning and fresh confirmations, retaining required large-model,
slow-starter, task-length and finite-pool/online dataset controls.

Pre-publication recheck at 23:09 Eastern: fresh authorization and both
status commands still passed; CPU audit reproduced exactly two complete
rounds with the same final digest. No new round, pause, study lock or
training child appeared. The same supervisor remained waiting.
