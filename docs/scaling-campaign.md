# Adaptive campaign: width, stored layers and recurrent depth

Factory [work order 177](https://github.com/sidagarwal-labs/portfolio/issues/177).
Registered **before** the end of Experiment 12 and before any Experiment 13
training. The capacity, length and data results and some loop validation
scores from Experiment 12 were already visible. This is a forward research
policy, not a new decision rule for the original experiments.

**Research question:** At a given amount of training compute, should we buy
more optimizer updates, reuse the same parameters more often, store more
distinct layers, or make the layers wider? Check whether the direction of
an observed effect predicts the next comparison before proposing a law.

## How one result sets up the next experiment

The [decision rules](../loopbudget/campaign.py) and [local runner](../scripts/run_campaign.py)
are pinned together. The possible comparisons and branching rules are
published in advance. Each realized question, reason, direction predicted
from the last decisive comparison on that axis (if any), exact configurations,
seeds, runtime and predecessor digest are frozen before its first pilot.

1. **Recover the starting evidence.** Rebuild all 85 confirmation rows from
   [Experiment 12](protocol-12.md), then reproduce [Experiment 13](protocol-13.md)
   from its frozen plan, checkpoint metrics, actual timings, pilot decisions,
   scores and file hashes. No interim report or missing result can advance.
2. **Transfer efficiency before adopting it.** If a larger batch passed H18,
   compare it with 64 on 12 digits at the same draws and FLOPs, rate 0.003.
   Require the same speed and accuracy safeguards, with fresh seeds. Otherwise
   stay at 64. Fix the resulting batch across the architecture comparisons.
3. **Loops or updates?** Compare two stored blocks applied twice or four
   times. More passes cost half the updates but no extra parameters. Start
   on eight digits: if four loops beat two at 768k in Experiment 12, probe
   240k; if two beat four, probe 336k; otherwise probe 288k. These are
   intermediate budgets, not a repeat of the selected 768k runs.
4. **Share or store?** Keep the winning number of block applications
   (four or eight). Compare the shared model to that many independent
   blocks applied once. An inconclusive loop result retains two loops as
   a control, **not** a proven winner. Both arms get the same updates.
5. **Depth or width?** Compare the winning depth arrangement against
   two wider blocks applied once, at the same updates. Retain shared
   weights if untying did not clearly win. At four applications the wide
   model is width 180 (787,333 parameters); at eight it is width 256
   (1,586,701). The untied models have 796,685 and 1,589,773 parameters;
   the shared model has 400,141. Parameter counts are close only in the
   untied comparison. The widest FLOP mismatch is under 2.5%.
6. **Learn and explore again.** If four loops won, seek the nearest lower
   untested budget; otherwise seek the nearest higher one. A width win
   prioritizes transfer to the other digit length. An underlearned round
   skips the remaining contrasts at that point and seeks more compute.
   Saturation favors twelve digits and a lower budget. If the preferred
   direction has no unused point, use the closest remaining one (lower on
   ties), then the other length. Never launch an already tested task/budget
   loop comparison again.

The available contexts are 8 or 12 digits and 96k, 144k, 192k, 240k, 288k,
336k or 384k reference block-steps. Budget labels refer to width 128 at
batch 64; scale updates inversely with batch. Compute is matched **within**
a comparison, not across task lengths. The same hashed train/validation/test
partition, four heads, online data, plain answers, FP32 CUDA graphs and
optimizer schedule apply as in Experiment 13. No changes to global defaults.

## Measurements and decisions

- Two separate validation seeds per rate and arm. Use 0.001 and 0.003 for
  shared width-128 models, 0.0003 and 0.001 for wider or untied models;
  the batch transfer has one rate. Choose each arm's best mean hard validation
  accuracy, breaking ties toward the lower rate, and freeze the decision.
  These small grids do not establish independently optimal rates.
- Skip confirmation if either selected arm failed to learn on both pilots
  or all four selected pilots scored at least 99%. Stop for resource review
  if pilot wall time plus five times the sum of the two selected mean times
  projects more than four hours. A screen is **not** a test result.
- Otherwise confirm on five new paired seeds, alternating run order.
  Round `n` uses seeds `10000 + 10n` and the next integer for pilots, then
  the next five for confirmation. The test sampling seed is `30000000 + n`,
  400 problems per cascade. Fresh samples need not be disjoint across rounds.
  No previous test predictions are used for learning-rate selection.
- Primary metric: mean exact match over cascades 2 through digits-1.
  Report loss, wall time, speed ratio, per-seed evidence and the paired
  95% t interval. Architecture direction requires at least five points
  and four of five pairs favoring the same arm, mirrored for the reference.
  The transfer comparison uses H18. Override a verdict if either arm has
  fewer than four learned seeds (final validation cascade-0 below 90% for
  at least two seeds), or if all ten hard test scores are at least 99%.
- After each round, re-read the original records and reproduce the decision.
  Save the lesson **and the next question** before releasing the worker.
  Before admitting any later round, replay the chain, including choices,
  digests, timings and outcomes. An altered or interrupted round stops
  work; never clear locks, replace a seed or retry a partial trial automatically.

The experiments are sequential and exploratory. Their unadjusted intervals
are not family-wise significance tests. A directional prediction can be
wrong. No forced winner, fitted exponent or novelty claim follows from
this search alone.

## Local operation and stopping

- Window: **December 16, 2026 through January 5, 2027** Eastern. The
  original schedule admitted one comparison per midnight/noon slot.
  The prospective cadence change below removes that wait after handoff.
  Require a full four-hour window before the January 5, 17:00 cutoff.
  No automatic renewal. At most 42 starts, 18 trials per comparison, one
  GPU worker and a four-hour deadline checked before trials and at training
  checkpoints. Earlier hardware or evidence holds take priority.
- Stop after two consecutive non-decisions, exhaustion of the registered
  comparisons, a projected time overrun, or expiry. Decisive negative
  results count as information. Failures and interrupted trials require
  inspection. A recommendation is not permission to bypass a stop.
- The CPU supervisor waits for the current controller and all study locks.
  It starts a short-lived process from the clean detached registration
  worktree when eligible; the process releases CUDA memory when finished.
  The [factory heartbeat, GPU and disk guards](protocol-13.md#admission-and-provenance)
  still apply. Close or lock the work order, or create `runs/research.pause`,
  to hold new admissions. No changes to drivers, power or sleep settings.
- The desktop reviewer is separate from GPU scheduling. It can check the
  evidence, explain surprises and publish compact results. Disabling reviews
  alone does not pause GPU work. A reboot or terminated host can interrupt
  the local supervisor; inspect the state before resuming.

### December 16 amendment: continuous admission

At the owner's request, after Round 2 the local supervisor may start the
next registered comparison as soon as the last receipt verifies and the
machine is available. It rechecks the queue every 30 seconds between
rounds. The separate desktop review schedule is not a training schedule.
This can concentrate the **same capped workload** into fewer days. It
does not manufacture work after a stop or use concurrent GPU workers.

The activation receipt `results/campaign/cadence.json` binds the exact
last completed round, its SHA-256, the original revision and a new detached
controller revision based directly on it. Before the boundary the original
slot and source checks still apply; after it `slot` is the actual UTC
admission timestamp and the plan carries `cadence: continuous`. The new
revision must match the receipt and all other runtime fields must match the
original run. No re-dating, rewriting or repeating earlier trials. Training,
selection, evaluation, resource gates and evidence requirements are unchanged.
The original 42-start maximum is now explicit, including previous rounds.
Without an activation receipt the original 12-hour schedule still applies.

```powershell
# Read-only status; CPU replay after both predecessor receipts exist
.\.venv\Scripts\python.exe scripts\run_campaign.py
.\.venv\Scripts\python.exe scripts\run_campaign.py --audit

# Disposable two-round CPU software check; no research outputs
.\.venv\Scripts\python.exe scripts\run_campaign.py --smoke
```

### Factory queue

**Separate registration, December 18, 2026.** The [review of Rounds 3-5](../results/campaign/review-2026-12-17.md)
closed the original campaign. Round 5's `next: null` is final. Only a
`results/campaign/factory.json` handoff identifying order 177, policy
`rate-controls-v1`, the exact reviewed Round 5 digest, the continuous
controller and a new detached code revision can admit Round 6. Earlier
plans, results and the stop are replayed under their original rules.
The **same total** 42-start allowance, four hours per round, 18 trials per
round, January 5 cutoff, pause controls and single local GPU still apply.

**Prediction and design.** At 288k reference block-steps the shared model
beat the wider model by 38.01 points in Round 3, but both selected the
smallest rate offered. Predict the shared model still wins when each grid
includes one lower rate. This is a robustness test, not a rerun at identical
rates. Use 0.0003/0.001 for shared width 128 and 0.0001/0.0003 for wider
or untied models. The first comparison uses 36,000 updates per arm,
validation seeds 10060-10061, confirmation seeds 10062-10066 and test
seed 30000006. The same seed formula, validation-only selection, learning
and ceiling screens, paired decision rule and FLOP tolerance apply throughout.
The most recent decisive result on the same axis supplies the prediction;
no decision is not evidence of equivalence.

**Six independent research lines.** On eight digits, then twelve digits,
ask these questions in order. Every line starts at 288k, batch 64:

1. Width: shared 2 blocks x 4 passes vs width 256, 2 x 1 at equal updates.
2. Sharing: shared 2 x 4 vs untied 8 x 1 at equal depth and updates.
3. Updates: shared 2 x 2 vs 2 x 4 at the same compute, twice the updates
   for two passes.

Within each line, a four-pass shared win or saturation seeks the nearest
lower unused budget. Otherwise seek the nearest higher one. Use the same
seven budgets above. If that direction is exhausted, use the closest
remaining budget unless it would worsen a ceiling or learning floor.
Retire the **line** on that floor/ceiling boundary, budget exhaustion or
two consecutive non-decisions within the line. Never repeat a grid cell.
If another line is registered, start it after verification and admission
checks. Exhausting the queue, exceeding the pilot time projection, hitting
the overall start limit or running out of time still stops **all** work.
An error or partial trial still requires inspection. No automatic retries
of training, changes to earlier verdicts or extension of the window.

**Reviews and feedback.** The factory's existing `localResearch` order is
the admission signal. After a GPU child exits, the pinned CPU supervisor
replays the complete chain from disk before generating `results/campaign/factory.md`.
It publishes only that report and the new plan, selection and completion
receipts to the owned research `main`. No paid inference, scheduled chat,
new credentials, remote commands or cloud GPU. Git must be noninteractive,
on synchronized `main` with no staged changes. A publication failure is
reported separately; verified local work can proceed. A later successful
publication includes missed receipts. The report is a deterministic
comparison against the prediction, not a separate model or peer review.

The supervisor uses the existing signed-in `gh` client to request input
on [the factory issue](https://github.com/sidagarwal-labs/portfolio/issues/177)
on a terminal stop, worker failure or blocked publication. Only fixed
messages are posted, never local logs. Reply there with suggestions;
comments cannot execute code, change the protocol or renew the budget.
If GitHub is unreachable, the local pipeline records the undelivered
notice. The PC and supervisor must be running: a powered-off host cannot
send alerts or train. Inspect state before any restart. Status and
`--audit` remain read-only; only the pinned `--watch` supervisor publishes
reports and receipts. The earlier twice-daily desktop review is retired.

The operator starts `--watch` once from the pinned worktree with `--root`
pointing at the research checkout. Progress: [local dashboard](http://127.0.0.1:8050/),
`runs/campaign-pipeline.log`. The local notebook `results/campaign/analysis.md`
links each round's `plan.json`, `selection.json` and `complete.json`. Only
verified compact evidence is eligible for publication; checkpoints remain local.

### Reviewed timeout recovery: Round 34

December 20, 2026, before any recovery training. The first window expired
at a validation checkpoint during the final confirmation. It is not a
scientific verdict. The [explicit one-time authorization](../results/campaign/round-34/recovery.json)
binds the prior completion, original plan and rate selection, original log
prefix and the 69 files from eight pilots and nine confirmations. The file
digest is SHA-256 of the compact, sorted JSON map from each path relative
to `runs/` (POSIX separators) to its SHA-256. The interrupted directory
was empty: no saved model, metrics, timing or test score.

After verifying the chain, preserve that empty directory outside the
trial inventory. Only the missing eight-layer confirmation may be run
once from initialization with **the original worker**, seed 10346, rate
0.0003, 42,000 updates and test seed 30000034. Require the same source,
runtime, exclusive locks and admission/validation checks. Allow at most
30 minutes with at least 20 minutes still available at launch. Charge
one additional start against 42; no new question, retuning or renewal.
Recheck every retained file and independently reproduce the full decision
before publishing. The interrupted 8,400 updates (93 seconds to the last
checkpoint) are extra work, not one of the 18 scientific measurements.

### Reserved windows for subsequent rounds

The prospective `results/campaign/timing.json` handoff pins the new
controller to the completed Round 34 and its recovery authorization. It
does not rewrite any earlier registration. Only scheduling and accounting
change. The same questions, pilot choices, seeds, selection, confirmation
order, quality thresholds and four-hour pilot projection rule apply.

- **Count admissions, not just completed questions.** The recovery was
  start 35 of 42. A new question consumes one start. An authorized
  continuation consumes another. The January 5 cutoff is unchanged;
  each admission requires a full four-hour window still available.
- **Reserve time for the next trial.** Before waiting for hardware or
  factory eligibility, reserve twice the slowest completed job time for
  that arm in this comparison plus 30 seconds for overhead, rounded up.
  For its first pilot use 800 seconds per estimated training PFLOP before
  the multiplier (rounded up from about 774 observed on 12 digits).
  No scores enter that estimate. Recheck the time after admission and
  source verification. A busy GPU gets one early recheck after three
  seconds; subsequent holds are reported and rechecked every 30 seconds.
  Availability thresholds do not change.
- **Defer only before training.** Resource waits consume wall time.
  If the next job no longer fits, freeze a local pending receipt for
  the completed prefix, next trial and time allowance. Exit the child,
  releasing CUDA and the study locks. The supervisor stays up and checks
  eligibility. Do not publish a partial comparison or infer a winner.
- **At most one clean continuation per question.** Under the study locks,
  claim the pending receipt once. Rebuild the plan, verify the same
  source, replay the completed trials without training or rescoring,
  verify the selection if already made and reject any extra or partial
  trial directory. The second window gets only **four hours minus all
  prior measured job-wall seconds**, rounded down, including its own
  waits. Thus a long hold can span two admissions, not double the
  training allowance. The completion includes the continuation receipt.
  The normal CPU review and publication run only after completion.
- **Do not retry actual failures.** In-flight timeouts, thermal or
  memory safety failures, corruption, an exhausted reserve or an
  interruption after consuming the receipt still stop for inspection.
  A missing marker never authorizes resumption. The estimate is a
  conservative guard, not a guarantee of future performance. A stop
  still goes to [the operator thread](https://github.com/sidagarwal-labs/portfolio/issues/177).

### Placement and scale

**New registration, December 27, 2026, before research training.** The
[previous campaign](../results/campaign/factory.md) ended normally at
[Round 38](../results/campaign/round-38/complete.json) with `next: null`.
The owner requested continued, evidence-guided scaling. The two unused
starts expire with that campaign. A separate `results/campaign/scale.json`
must bind the exact Round 38 digest, original controller, new code pin,
order 177, policy `placement-scale-v1`, cutoff and start limit. Replay the
old choices and training evidence unchanged before admitting anything.
Round numbers continue at 39; the new start counter begins at one.

**Limits.** Up to 42 fresh admissions, including continuations, through
January 5, 2027 at 17:00 Eastern. No automatic extension. One local RTX
2070, the [same safety checks](protocol-13.md#admission-and-provenance),
four-hour windows, at most 18 trials per comparison, the same
[reserved-window rules](#reserved-windows-for-subsequent-rounds) and
no retries of incomplete trials. A factory or local pause blocks new
work. The CPU supervisor, not issue text, chooses from the finite
[designs](../loopbudget/frontier.py). It must be running on the desktop.
The dashboard and separate phase reporter do not launch experiments.

#### First test: loop location

The earlier comparison favored depth over width, but not consistently
over equally deep untied layers. Inspired by the [Inkling 2 Mini
placement comparison](https://thinkingmachines.ai/news/inkling-2-mini/),
test whether **middle reuse lowers hard held-out token loss relative
to late reuse** in small dense models trained from scratch. This is not
a reproduction of that model, its data or its attention residuals.

Each letter is a distinct set of learned weights. Match initialization
by stored index, minibatch order, training draws, width, updates, test
examples and applied depth across all four layouts:

| Layout | Execution | Passes through repeated region |
| --- | --- | ---: |
| Late (Round 39 reference) | `ABCDCDCD` | 3 |
| Middle (Round 39 candidate) | `ABCBCBCD` | 3 |
| Whole (Round 40 reference) | `ABCDABCD` | 2 |
| Early (Round 40 candidate) | `ABABABCD` | 3 |

Use eight digits, width 128, four heads, 796,685 parameters, batch 64,
24,000 updates / 1,536,000 draws and 192,000 block-steps per trial.
One pass is included in the loop count. For a partial layout with B
stored blocks, applied depth is `B/2 + (B/2) * passes`. FLOPs and
updates use applied depth, not `B * passes`. The whole-stack comparator
changes the fraction reused as well as position. It is not untied.

Freeze both pair designs in advance: the second pair always completes
the panel before branching, subject to resource limits. At each new
length use the same two-pair design, starting with the late/middle pair.
Round n uses training seeds `10000 + 10n` and the next integer for pilots,
then the next five for confirmation. Its test seed is `30000000 + n`.
The second pair uses the first pair's seeds **only for this matched
panel**, not as an independent replication. Compare middle with early
and whole descriptively if all four arms reach confirmation. Never call
the lowest of four observed losses an independently confirmed optimum.

#### Decision and measurement

- Train FP32 CUDA graphs, the original schedule, plain sums and the same
  unordered-pair hash split. Each arm independently minimizes mean
  validation hard loss on two pilot seeds at 0.0003 and 0.001, or 0.0001
  and 0.0003 above width 128. Tie: lower rate. The fixed-rate check uses
  0.0003 only. No rate extension or test-scored pilots. The small grids
  do not establish fully tuned optima.
- Use 200 validation problems and 400 test problems per cascade. Hard
  means equally weight cascades 2 through digits minus one. Report exact
  accuracy, teacher-forced loss, common cascades 2-7, easy-bucket learning,
  cost, speed and unadjusted paired 95% t intervals. The approval rule for
  subsequent exploration is **at least 5% lower mean hard loss relative to
  the higher mean and lower loss in at least four of five pairs**.
  Neither direction meeting the rule means inconclusive, not equivalence.
- Keep the previous pilot floor and ceiling screens. If the projected
  jobs exceed three hours, skip confirmation to leave a one-hour allowance
  for contention and other overhead. Two consecutive such screens stop
  for resource review. A skip is not a held-out finding. In confirmation,
  fewer than four seeds learning on either arm overrides direction. If
  both arms reach at least 95% hard accuracy on at least four seeds each,
  classify the comparison as saturated rather than chasing marginal gains.
- Each axis predicts its previous decisive direction, defaulting to the
  candidate except for the secondary early/whole control with no prior.
  Future data and capacity comparisons use middle reuse unless late
  reuse won the primary comparison at that length. No changes to an
  in-flight design. Every new contrast uses fresh seeds outside its panel.

#### What scales next

At 8, 12 and 16 digits use 24k, 30k and 36k baseline updates respectively.
These are separately trained tasks, not zero-shot length transfer.
After the placement pairs, cover these distinct controls at each length:

| Question | Single change and control |
| --- | --- |
| Dataset diversity | 262,144 vs 1,048,576 nested unique unordered training pairs at equal draws. A larger-pool win triggers 1,048,576 vs 2,097,152. Record actual distinct pairs visited, not just pool size. |
| Capacity | Width 128 vs 192 at 24k updates. A win advances to 192 vs 256 at 24k / 20k / 16k updates by length. On eight digits a width-256 win enables 256 vs 384 at 16k (up to 7,108,621 parameters). Four heads throughout; head width changes. |
| Exposure | Baseline vs 48k / 42k / 39k updates by length, holding model and online sampling fixed. Changing updates also changes FLOPs and the schedule duration. |
| Training distribution | Uniform vs replacing the last 16 of 64 examples with a uniformly chosen hard cascade per replacement. Draw only from the training split, preserving the other 48 examples and the unmodified evaluation sets. |
| Stored depth | Four stored blocks with partial reuse vs eight distinct blocks at equal applications and updates. |
| Recurrent depth | Three vs five passes through the same two-block core, eight vs twelve applied layers. Match block-steps, so five passes get two-thirds as many updates. |

Width and exposure deliberately change compute; **do not pool them into
an equal-FLOP claim**. The other contrasts match estimated training
matmul FLOPs within 2.5%. Never combine all maxima in a single model.

After saturation prioritize the next longer untested panel. If learning
is unstable, prioritize unused exposure, distribution and common-rate
controls at the same length. Positive pool, width, exposure and mixture
results prioritize their registered follow-ups. Otherwise move to the next
unused control. After core coverage, examine late vs middle with one common
rate after an unresolved primary, 1M vs online diversity, further width,
and placement under larger width, enriched data, eight stored blocks,
finite data or longer training. Skip costly or redundant follow-ups at
learning floors, time limits and ceilings per the deterministic policy.
No axis/length pair repeats. Inconclusive outcomes alone do not close
the campaign. Stop at exhaustion, the remaining admission or time limit,
or a safety or evidence failure. Verified new results go to
`results/campaign/scale.md` and their own round folders; the prior
`factory.md` remains unchanged.

#### Publishing the README

The pinned supervisor still owns training, replay and the result push.
Run this CPU-only companion once from the **output checkout** while the
supervisor is running, and restart it with the supervisor after a reboot:

```powershell
.\.venv\Scripts\python.exe scripts\run_campaign.py --watch-readme
```

It follows the last factory commit to [the scale report](../results/campaign/scale.md)
on `origin/main`, not working files or the dashboard. It checks that commit's
plan, validation selection and paired verdict before filling the marked
comparison in the [README](../README.md). Pilot-only decisions carry no
test claim. Only registered titles, numbers and fixed labels are rendered;
the findings, limits and interpretation stay hand-written.

An identical section needs no commit. A change requires a clean README,
an empty staging area and synchronized `main` at the report commit.
The companion builds a README-only commit in a temporary Git index and
fast-forwards locally only after a successful push. It does not pull remote
work, launch training or change the study budget. Errors go to
`runs/factory-readme-console.log` and a fixed notice on the
[work order](https://github.com/sidagarwal-labs/portfolio/issues/177).
It checks once more when the supervisor exits or the campaign window ends.

## Discovery priority

**Predict when recurrent depth is worth more than extra optimizer updates.**
Judge progress by predictions that distinguish competing explanations on
unseen comparisons, not by runs, GPU hours or positive results. A clear
miss rules out a prediction; an inconclusive test does not. Keep both.

[Parcae](https://arxiv.org/html/2604.12946v1#S5.SS2) already studies how
optimal recurrence grows with compute. Our candidate contribution is to
predict how that trade-off changes with dependency length **at fixed input
and answer length**. Check [related work](related-work.md) again before
claiming novelty. An effect at one budget is not a scaling law.

### H19: long-carry prediction

**Prospective secondary test, December 27, 2026.** Registered during the
unrelated Round 41 pool comparison, before either eligible experiment.
This uses only the existing `passes` comparison at each of 12 and 16
digits, if reached after Round 41. It changes no primary verdict, training
choice, deadline or allowance. The [README publisher](#publishing-the-readme)
scores the two lengths separately from verified receipts.

**Prediction:** at the same training compute, five passes through the
two-block core instead of three will reduce loss on longer cascades and
reduce it proportionally more than on shorter ones. A uniform improvement
does not count. Unlike [Experiment 1](experiment-1.md), the comparison
excludes the easy and all-nines extremes, and both arms must learn.

- Within each length, keep the registered layout, four stored blocks,
  796,685 parameters and batch 64. Eight vs. twelve block applications
  buy 30k vs. 20k updates at 12 digits and 36k vs. 24k at 16. This tests
  the allocation of compute, not recurrence in isolation from data exposure.
- For each paired seed use the unrounded held-out token losses. `S` is
  `common_loss` (cascades 2-7). For `d` digits, `L` is the mean on cascades
  8 through `d-1`: `((d-2) * test_loss - 6 * S) / (d-8)`. A cascade
  measures possible propagation, not the number of actual carries.
- For each band define gain as `100 * (loss3 - loss5) / max(loss3, loss5)`,
  rounded to six decimal places. Positive favors five passes. A pair
  supports H19 only if **long gain is at least 5% and exceeds short gain
  by at least 5 percentage points**. This rules out a spurious win caused
  solely by getting worse on short cascades.
- Require both conditions in the same **4 of 5** fresh pairs or more.
  Four pairs showing long gain at most -5%, or four showing long minus
  short gain at most -5 points, oppose H19. Otherwise inconclusive.
  A pair with either easy validation accuracy below 90% does not vote;
  never replace it or shrink the denominator. Fewer than four learned
  pairs, a zero denominator, saturation or a pilot-only stop leave the
  length unscored. An unreached comparison stays untested.

Both lengths must support the prediction to advance it to an independent
replication. Do not pool lengths or call this directional screen a
significance test. A reversal challenges the proposed benefit; mixed or
missing evidence does not establish transfer.

### H20: compute to 95%

**Designed December 27, registered December 28, 2026.** The hard-example mix in
[Round 44](../results/campaign/round-44/complete.json) solved every hard test
problem, and both layouts in Round 45 reached the pilot ceiling. Instead of
ranking ties, measure the training cost of reaching 95% exact-answer accuracy
at each carry length. Round 46 was already running when this was designed.
No C95 trial, pilot or checkpoint was used to choose these rules.

#### Frozen design

Finish the 12-digit placement panel first. The `compute95-v1` handoff
binds the existing Round 46 plan, its verified completion and the old and
new controller commits. Round 47 keeps the original paired design. The six
following comparisons spend **existing** starts, not a new allocation.
Then resume the previous queue using its original evidence, not C95 verdicts.

| Digits | Role | Block-step cap | Optimizer updates for 1 / 2 / 3 / 5 passes | Checks |
| ---: | --- | ---: | --- | ---: |
| 8 | Control | 192,000 | 48,000 / 32,000 / 24,000 / 16,000 | 40 |
| 12 | Longer | 240,000 | 60,000 / 40,000 / 30,000 / 20,000 | 50 |
| 16 | Transfer | 288,000 | 72,000 / 48,000 / 36,000 / 24,000 | 60 |

- At each length compare **3 vs. 5** passes, then **1 vs. 2**. All four
  models run `A (BC)^L D`: four stored blocks, 796,685 parameters, width 128,
  four heads and 4, 6, 8 or 12 applications. One pass is the untied baseline.
  Each length is trained separately. Compare within a length, not by pooling.
- Same paired initializations, training streams and test examples across
  the four arms at a length. Use the first round's seed formula for both
  pairs, with fresh seeds at the next length. Every batch has 48 uniform
  pairs and 16 training-only pairs balanced in expectation over possible
  cascades 2 through digits minus one. This fixes the mix, not the number
  of draws: more passes buy fewer updates. Keep FP32 graph AdamW, peak
  rate **0.001** for every arm and the original 5% warm-up/cosine schedule.
- Two validation pilots per arm for learning and timing only, then five
  separate paired confirmation seeds. Do not skip because of the accuracy
  ceiling or stop at a crossing. Keep the learning floor, three-hour
  projection gate, one worker, four-hour windows, limited continuation,
  safety checks, two-overrun stop, 42-start cap and January 5 cutoff.
  A skipped pair is not a measured failure to reach 95%.

#### What counts as reaching 95%

At every **4,800 block-steps**, score the same 200 validation problems per
cascade. For each `k` from 2 through digits minus one, report the full bucket
and, primarily, the subset where a carry **actually traverses** all `k`
columns (`ripple == cascade == k`). The latter contains 48-99 examples per
bucket. Exclude the all-nines bucket. Keep the checkpoint correctness bits
locally so the factory can reproduce the counts without evaluating weights again.

**C95** is the first observed checkpoint with `20 * correct >= 19 * n`.
Also report the first of two consecutive qualifying checkpoints (repeat
C95), so a transient spike need not decide the result. Do not interpolate.
The unit in the receipts is block-steps. For a hit at `b`, updates are
`b / (2 + 2L)` and estimated training FLOPs are `arm.flops * b / arm.budget`,
excluding validation, pilot and setup cost. End-of-run test scores are
descriptive checks only; C95 is **not** repeated test-set measurement.

Missing hits are right-censored at the cap, never scored as if they hit at
the last check. Report hits out of five and the third observed hit as the
five-seed median; fewer than three hits means the median was not reached.
The [factory report](../results/campaign/scale.md) will show these tables
for completed comparisons. Each `complete.json` contains per-seed values.

**Prediction:** five passes lower repeat C95 more on long active chains
(`digits - 2`) than on short ones (`2`). Per seed compute savings as
`100 * (FLOPs3 - FLOPs5) / max(FLOPs3, FLOPs5)` separately for each chain.
Require at least 10% long-chain savings and at least 5 points more savings
than on short chains, together in at least 4/5 pairs. The reverse rule
favors three; otherwise inconclusive. Require all four repeat hits and
both models to have learned for a pair to vote. Never shrink the denominator.
Use the same rule descriptively for one vs. two. Require support separately
at 12 and 16 digits before claiming transfer; eight is the control.
This is a directional test, not a fitted law. [H19](#h19-long-carry-prediction)
continues to use only the original uniform-data comparisons.

#### Historical calibration, not confirmation

[55 archived runs](../results/scaling/compute95.csv) have ten validation
checkpoints each, but no per-problem history. These are **possible** cascades,
not measured carry traversals. Below are first-hit medians in thousands of
block-steps (number of seeds reaching / 5) in the uniform eight-digit
[Experiment 12 grid](../results/experiment-12/analysis.md). Same 768k budget,
two stored blocks and 76.8k checkpoint spacing; rates were tuned separately.

| Whole-stack passes | Cascade 2 | Cascade 3 | Cascade 5 |
| ---: | ---: | ---: | ---: |
| 1 | 307.2 (5/5) | 691.2 (4/5) | >768 (0/5) |
| 2 | 230.4 (5/5) | 460.8 (4/5) | >768 (2/5) |
| 3 | 153.6 (5/5) | 614.4 (4/5) | >768 (1/5) |
| 4 | 153.6 (5/5) | 307.2 (5/5) | 768 (3/5) |
| 6 | 230.4 (5/5) | 537.6 (5/5) | >768 (2/5) |
| 8 | 230.4 (5/5) | 307.2 (5/5) | 307.2 (5/5) |
| 16 | >768 (1/5) | >768 (0/5) | >768 (0/5) |

For cascade 5 the eight-pass median rises to 460.8k with the repeat rule;
four passes no longer reach a median. No arm reached a median for cascades
6 or 7. Separately, the three-pass **middle**, 25% hard-mix arm in Round 44
reached all six cascade targets in all seeds, with first-hit medians of
57.6k-76.8k at 19.2k spacing. Do not pool these studies. To replay all
lengths and counts, run `python scripts\analyze_compute95.py` from the
repository root. `--collect` rebuilds the CSV from verified local histories.

### Separate whole-stack forecasts

Try to break the [Experiment 11 fit](../results/experiment-11/analysis.md)
before broadening it. With the original eight-digit, two-block, width-128
model, choose the nearest tested pass count in log space to the frozen fit:

| Block-steps | Whole-stack passes to compare | Predicted lowest geometric-mean hard loss |
| ---: | --- | ---: |
| 216,000 | 2, 4 | 2 |
| 300,000 | 2, 3, 4 | 3 |
| 360,000 | 2, 4 | 4 |

The outer comparisons test a reversal against a fixed pass count. The
middle one distinguishes a smooth optimum from a direct switch between
two and four. Earlier comparisons informed these predictions and are
not confirmation. Freeze the rate grid, fresh paired seeds, uncertainty
rule, controls and resource limits before training. Require better
held-out predictions than the simpler alternatives and replication at
another width or task before proposing a law. These forecasts are **not
queued or authorized as additional starts** by this document.
