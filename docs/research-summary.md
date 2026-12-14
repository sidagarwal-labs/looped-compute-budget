# Research review: what we built, tested, and learned

**As of 2026-12-14. Experiments 0-11 and a cross-experiment synthesis are complete. Experiment 11 gave the project's first supported scaling result.**

**Next study registered:** [Experiment 12](protocol-12.md) broadens width to 512
(6.32M parameters), stored blocks to 8, tasks to 16 digits, finite pools to
1,048,576 pairs, and the recurrent-compute grid to 768,000 block-steps / 16 loops.
It uses 17 controlled cells and five fresh confirmation seeds per cell. These are
planned experiments, not additional findings; the stages do not combine every maximum.

## The short version

We built a small Transformer research system from scratch and used it to ask:
**with limited compute, is it better to reuse the same layers more times, or train
with more updates?**

Four main lessons:

1. **The best amount of looping grows with the compute budget.** In a pre-registered
   IsoFLOP study (Experiment 11), the loss-minimizing loop count went from 1 at small
   budgets to about 2-3.5 at a 16x larger budget. The registered fit gives
   L* ~ compute^0.48, and every robustness variant gives a positive exponent (+0.30 to +0.72).
   At 192,000 block-steps, two loops scored 97.6% on hard eight-digit cases against
   70.6% for one loop.
2. **Loops can help, but need enough training budget.** Below a threshold of optimizer
   updates nothing learns, so at small budgets extra loops waste updates. The fresh-seed
   four-digit test gives three loops 95.4% versus 82.1% for one loop at 96,000 block-steps.
3. **How the answer is represented matters even more on this task.** Writing carry bits
   or writing the sum backwards reached 100% in the main comparison, including carry
   patterns withheld from training.
4. **Good controls changed our conclusions.** An early loop win at a smaller budget did
   not survive better learning-rate tuning and fresh seeds. We kept that negative result.

This is a working research portfolio with reproducible experiments, not yet a ChatGPT-like
assistant or evidence of a universal reasoning law.

## What we built

| Component | What it does |
| --- | --- |
| Small causal Transformer | Embeddings, positional encoding, attention, MLPs, residual connections and next-token training in PyTorch; trained from random initialization |
| Ordinary and looped models | Apply two stored blocks once or reuse them 2, 3, 4, 6 or 8 times; 400,141 parameters at every loop count |
| Untied-depth control | Six separate blocks, about 1.19 million parameters, to distinguish reusing weights from adding capacity |
| Synthetic addition data | Generate four-digit operand pairs on demand, with controlled difficulty and train/validation/test separation |
| Output-format controls | Plain sums, reversed sums, and carry bits followed by the sum |
| Experiment harness | Fixed budgets, learning-rate searches, paired seeds, checkpointing, restartable sweeps, exact-answer evaluation and recorded environments |
| Research record | Pre-registered protocols, per-seed results, uncertainty intervals, figures, negative results and a research log |
| Dashboard | Live jobs, parallel workers, progress, metrics, GPU state and result reports |
| Faster execution | Parallel eager sweeps and opt-in CUDA graphs, benchmarked and checked for correctness |

The later research system has **793 recorded completed runs**, including tuning and
calibration, plus **9 earlier pilot runs**. The dashboard records about **47.8 summed
training-job hours** for the later system. That is not elapsed project time or GPU-active
hours: parallel jobs overlap, and validation is excluded.

## What the models actually learn

The main task is character-level addition, not internet text. For example:

| Format | Prompt | Target |
| --- | --- | --- |
| Plain | `4999+5001=` | `10000~` |
| Reversed | `4999+5001=` | `00001~` |
| Written carries | `4999+5001=` | `1111=10000~` |

`~` ends the answer. Accuracy requires the entire output to be correct, including written
carry bits where applicable. These are structured intermediate steps, not natural-language
chain-of-thought.

- Training samples fresh operand pairs from a fixed hash-partitioned training split.
  Swapping the operands cannot move a problem between train and test.
- Difficulty is the longest run of adjacent digit columns whose two digits sum to 9:
  a carry may need to propagate through those columns. This is a dependency proxy,
  **not a count of carries that actually occurred**.
- The primary metric in recent experiments averages cascades 2 and 3 equally. Cascade 4
  has only one possible answer, so we report it separately rather than use it to decide.
- The "unseen" experiments withhold longer cascades, but still use four-digit numbers.
  They do not demonstrate generalization to arbitrarily longer numbers.

For plain output, the compute budget is:

`block-steps = optimizer updates x stored blocks x loops`

At 96,000 block-steps, one loop gets 48,000 updates and three loops gets 16,000.
This controls nominal training compute rather than wall time. Longer written outputs
receive fewer updates to account for their extra tokens; inference cost is not matched.

## What we tested

| Experiment | Question | Main takeaway |
| --- | --- | --- |
| [0: pilot](experiment-0.md) | Does looping work at all? | 61.5% versus 44.3%, but with 3x the compute; motivation, not a fair compute comparison |
| [1: matched compute](experiment-1.md) | More loops or more updates? | An apparent 48k loop win; later rate controls weakened it |
| [2: unseen cascades](experiment-2.md) | Do loops extrapolate to harder patterns absent from training? | No supported aggregate advantage at 48k |
| [3: output format](experiment-3.md) | Hidden loops versus written carries or reversed output? | Both new formats reached 100% on all test buckets at 48k, including withheld cascades |
| [4: learning onset](experiment-4.md) | Do loops reduce the updates needed to start learning? | Not substantially at the primary rate; loops consume more compute per update |
| [5: tuned onset](experiment-5.md) | Is that just a bad learning-rate choice? | The onset pattern survives selecting a rate for each loop count |
| [6: larger budget](experiment-6.md) | Does a loop lead remain at 96k? | A tentative +6.3-point lead; two loops ranked highest under the tested rates |
| [7: tuned, fresh seeds](experiment-7.md) | Does the smaller-budget lead survive stronger controls? | No supported gap at 48k; one loop better at 24k |
| [8: fresh 96k confirmation](experiment-8.md) | Does the high-budget lead survive a wider rate grid and new seeds? | Yes: +13.3 points, positive in all five seeds |
| [9: controlled scaling](protocol-9.md) | At eight digits, do width, loops, compute or data pools help? | No pre-registered advantage; the width-256 comparison was learning-limited ([results](../results/experiment-9/analysis.md)) |
| [10: width at equal updates](protocol-10.md) | Does width 256 help when both widths get 48,000 updates? | No: width 128 scored 65.1% against 47.7%, a -17.4 point gap for width 256 ([results](../results/experiment-10/analysis.md)) |
| [11: compute-optimal loops](protocol-11.md) | Does the best loop count grow with compute (IsoFLOP curves, 1-8 loops, 24k-384k block-steps)? | Yes: H16 supported, fitted L* ~ compute^0.48; the update-gate test H17 narrowly missed ([results](../results/experiment-11/analysis.md)) |
| [Synthesis](../results/scaling/analysis.md) | What do all runs show together? | Descriptive regularities only when pooled (below); the candidate scaling relationship comes from Experiment 11 |

### Latest result: our strongest controlled loop comparison

Experiment 8 tuned rates on seeds 1-5 and then tested fresh training seeds 11-15.
Both models have the same size and training-compute budget.

| Test result at 96,000 block-steps | One loop | Three loops |
| --- | ---: | ---: |
| Mean accuracy on cascades 2-3 | 82.1% | **95.4%** |
| Seeds that learned the easy cases | 5/5 | 5/5 |

**Gain: +13.3 percentage points; 95% paired-seed interval [+4.2, +22.4]; 5/5 seed wins.**
It passes the pre-registered rule of at least +5 points and a positive gap in at least
four seeds. The largest gain is on cascade 3: 70.1% to 91.3%.

For context, the freshly checked comparisons are:

| Budget | Three loops minus one loop | 95% interval | Positive seeds | Reading |
| ---: | ---: | --- | ---: | --- |
| 24,000 | -45.9 points | [-82.5, -9.2] | 0/5 | One loop better |
| 48,000 | -0.2 points | [-21.4, +20.9] | 2/5 | No supported difference; not proof of equivalence |
| 96,000 | +13.3 points | [+4.2, +22.4] | 5/5 | Three loops better under the registered rule |

The first two rows use seeds 6-10; the last uses 11-15 and different selected rates.
This suggests budget dependence, but is **not a controlled scaling curve** or a precise
estimate of where the advantage begins.

### Experiments 9-10 and the cross-experiment view

Experiment 9 moved to eight digits with widths 128 and 256 (0.40M and 1.59M parameters),
matched estimated FLOPs, and fixed data pools. At width 256 and the higher FLOP target,
three loops minus one loop was +6.2 points, interval [-39.0, +51.5], 2/5 positive seeds,
and learning-limited; a 262,144-pair pool beat a 32,768-pair pool by +0.5 points,
[-6.8, +7.9]. Neither registered threshold was met. Experiment 10 then gave both widths the
same 48,000 updates: width 128 scored 65.1% and width 256 47.7% on cascades 2-7
(-17.4 points for width 256, [-40.6, +5.8], 4/5 seeds favoring width 128).

The [cross-experiment synthesis](../results/scaling/analysis.md) puts 370 test-scored runs
from Experiments 1-4 and 6-11 in one [table](../results/scaling/runs.csv) and plots them
by [loops](../results/scaling/loops.png), [compute and updates](../results/scaling/compute.png),
[parameters](../results/scaling/parameters.png) and [answer format](../results/scaling/representation.png).
Experiment 11 scored every grid rate on the test split. Only its frozen, validation-selected
rate per cell is included, so the table keeps one final configuration per cell.
It is descriptive only: configurations that differ in schedule, rate, task, format or
numerics are never pooled, and no curve is fitted. A recomputation from the committed CSVs
reproduced the published paired gaps for Experiments 1, 6, 7 and 8.

What holds across the data:

- **Pooling does not establish a law.** At a fixed number of updates,
  pooled accuracy runs from about 5% to 85% depending on loops and rate. Two widths, mixed
  loop counts, rate-edge cells, unlearned seeds and mixed protocols cannot identify an
  exponent. Experiment 11 (below) separately estimates one on a controlled grid; its
  decision rule does not distinguish a power law from other increasing relationships.
- **Loops at matched block-steps depend on the budget.** One loop is best or tied at
  12,000-24,000 block-steps, 2-3 loops match or slightly lead at 48,000, and 2-4 loops lead
  at 96,000; six loops are never best.
- **Update count gates learning.** On the four-digit task, 80 of 80 runs with at least 8,000
  updates learned the easy cases, against 4 of 35 with fewer than 4,000 (observational:
  rates and loops are mixed). Looped models at small matched budgets get fewer updates.
- **Representation dominates.** Written carries and reversed answers scored 100% at every
  compute level tested, including cascades never seen in training.
- **Weight sharing costs less as the budget grows.** Six untied blocks beat two shared
  blocks looped three times by +11.3, +31.1, +3.4 and +2.0 points at 12,000, 24,000, 48,000
  and 96,000 block-steps (unpaired means).
- **Width 256 lagged width 128 at eight digits** at every comparison, including equal
  updates. The cause is not isolated.

### Experiment 11: the compute-optimal loop count

Experiment 11 asked Chinchilla's question with loops in place of parameters.

- **Design.** At five budgets from 24,000 to 384,000 block-steps (doubling), the same
  0.40M-parameter eight-digit model was trained with 1, 2, 4 and 8 loops. Each cell ran
  three learning rates with 2 seeds. A validation-selected rate per cell was frozen
  before its test scores were read.
- **Optimum rule.** The loss-minimizing loop count L* is the vertex of a quadratic in
  log2(loops), or the grid edge if the vertex falls outside it. The protocol fixed this
  rule, and the pass criteria, before training ([protocol](protocol-11.md)).

| Block-steps | 24k | 48k | 96k | 192k | 384k |
| --- | ---: | ---: | ---: | ---: | ---: |
| L* (registered fit, hard loss) | 1 (edge) | 1 (edge) | 1.50 | 2.34 | 3.49 |
| Best measured loop count | 1 | 1 | 2 | 2 | 2 |
| 1 loop, hard accuracy | 47.1% | 57.1% | 67.1% | 70.6% | 48.6% |
| 2 loops, hard accuracy | 16.4% | 27.0% | 58.3% | **97.6%** | 97.3% |

- **H16 supported.** The pooled exponent was +0.483 (L* ~ compute^0.48). It was positive
  for each seed alone (+0.700 and +0.459), and L* rose 3.49x. Hard accuracy agreed (+0.504).
  An independent script that does not import the project code reproduced every selected
  rate, cell, optimum and exponent. This verifies the calculation, not independent
  replication: H16 tests the direction and size of the change, not the power-law form.
- **The direction is consistent across checks; the size is not pinned down** ([robustness](../results/experiment-11/robustness.md),
  post hoc). Each fixed rate gives +0.41 to +0.72. Dropping any one budget gives +0.43 to
  +0.61. The best measured grid point alone gives +0.30, and a local three-point parabola
  gives +0.39. At 384k the seeds disagree on the best loop count (8 against 4), and the
  pooled best measured cell is 2.
- **An update gate remains a hypothesis** (H17 narrowly not supported).
  - Across all 142 runs, those with 3,000 updates or fewer never learned (0/20), and 71/74
    with at least 24,000 did.
  - The registered test asked whether an update threshold classifies learning better than
    a compute threshold, with at least 90% accuracy. Updates made 13 errors against 27
    for compute, but scored 89.2%.
  - At equal updates beyond the gate, every looped cell had lower loss than 1 loop. At
    24,000 updates, hard accuracy was 57.1%, 58.3%, 74.8% and 86.5% for 1, 2, 4 and 8 loops.
- **One loop usually stalls.** At 96k and above, 19 of 22 one-loop runs (all rates) scored
  29-56% hard accuracy. Three, all with seed 501, broke through to 84-93%. The 384k cell's dip
  is sensitive to seed variation: the 192k cell includes one of the breakthroughs (92.7%).
  Two seeds do not isolate noise from a genuine budget or optimization effect. One loop
  can solve the task but rarely does. At 192k and 384k, across all rates, 9 of 16 two-loop
  runs reached 80% or more, against 2 of 16 one-loop runs.
- **Chinchilla-like split.** Under the registered fit, updates at the optimum grow as
  compute^0.52. This is close to an even split of compute between depth and updates,
  an analogy to Chinchilla's N, D ~ C^0.5 rather than a test of it.
- **Limits.** One task, one width and two seeds. The two smallest budgets sit at the grid
  edge. The range is 16x, so the exponent is not an extrapolation. An exploratory separable
  loss model fits poorly (RMS log error 1.18).
- **Interruption.** A GPU driver crash stopped the run once. A determinism check gave a
  bit-identical checkpoint, and training resumed with one worker.

## What we learned

### 1. Extra depth is not free training progress

More loops make each update more expensive. If learning still needs roughly the same
number of updates, a small budget runs out before a heavily looped model learns.

At each loop count's onset-best rate, median compute to reach 90% on the easy bucket
rose from **4,600 block-steps with one loop to 36,000 with six**. The fitted slope of
log(onset updates) against log(loops) was +0.14, interval [-0.19, +0.47].

A useful working hypothesis is `onset budget approximately 2 x loops x onset updates`.
This is an empirical pattern in this setting, not a universal law. The onset experiments
use a different learning-rate schedule, and some runs are reused between them.

### 2. Representation can matter more than extra hidden computation

At 48k, written carries beat the plain three-loop model by **17.0 points** on seen
cascades 2-4 and **52.8 points** when those cascades were withheld from training.
Reversed output also reached 100%, so the result is not "written explanations are uniquely
necessary." Making the arithmetic easier to express sequentially is sufficient here.

Across 40 new-format runs there were only **2 wrong outputs in 80,000 test predictions**.
Those are repeated evaluations of a shared test sample, not 80,000 distinct problems.

An exploratory intervention flipped written carry bits. The predicted sums changed, and
a rule inferred afterward explained 98.0% of those changed outputs. That supports the
claim that the carries affect computation, but is not a pre-registered mechanistic proof.

### 3. More loops do not automatically mean better generalization

The plain looped models did not show a supported aggregate advantage on withheld
cascades at 48k. Adding extra loops only at inference also hurt easy-case accuracy for
the learned models tested. Fixed-depth training did not teach them to use arbitrary
extra thinking time.

### 4. Tuning and independent confirmation are part of the finding

The early 48k win did not survive better tuning and fresh seeds. The 96k win did.
Reporting that distinction is more useful than selecting only the successful experiment.
It also prevents treating five noisy seeds or a lucky learning rate as a general law.

## Engineering and validation

- **56 automated tests pass**, including data splits, causal attention, weight sharing,
  exact-match scoring, budget accounting, checkpoint/restart behavior, analysis rules,
  IsoFLOP optimum and exponent rules, parallel-worker behavior, dashboard parsing/serving
  and CUDA-graph parity.
- CUDA graphs measured **3.08x full-run speed-up for one loop and 3.03x for three loops**,
  over three 1,200-update rounds per mode while another experiment shared the GPU.
  This includes setup, data generation, validation and saving, not just GPU steps.
- Graph replay matches eager execution with capturable AdamW exactly in the tested
  configuration. Capturable AdamW differs slightly from the old optimizer, so graph mode
  is opt-in for new experiments with all comparison arms in the same mode.
- Experiment 8 stayed eager. Its final scoring initially failed because a live runner
  and a newly spawned worker had different config schemas after a code update.
  Restarting recovered the missing evaluation; hashes verified no checkpoint, training
  metric or prior test evaluation changed. Keep code versions fixed through scoring.
- The headline results, rate choices and speed-up ratios were independently recomputed
  from saved outputs. See the [latest report](experiment-8.md) and [research log](log.md).

## What we can honestly claim

> In small Transformers trained from scratch on fixed-width addition, recurrence can
> improve difficult-case accuracy at a sufficiently large training budget after
> learning-rate tuning and fresh-seed confirmation. At smaller budgets it can waste
> scarce optimizer updates. In a pre-registered IsoFLOP study, the compute-optimal
> number of loops grew with the training budget (fitted exponent about 0.5 over a 16x
> range). Output representation has an even larger effect in the tested arithmetic setting.

That is a defensible, bounded research result and a strong portfolio story. We have
**not established that it is novel in the literature or a universal scaling law**: the
candidate relationship is one task, one width and two seeds.

Important limits:

- Addition only (four and eight digits), two widths, five confirmation seeds, no
  large-language-model experiments.
- The candidate exponent depends on how the optimum is read off a grid of powers of two
  (+0.30 to +0.72 across post hoc variants). Its two smallest budgets sit at the 1-loop edge.
- The latest baseline's selected rate is still at the grid edge.
- The new test sample has 18/800 primary problems in common with the old one; the test
  partition has been inspected before, although it remains excluded from training.
- The latest secondary average including cascade 4 is less consistent: +9.2 points,
  interval [-7.2, +25.7], only 3/5 positive seeds.
- No learned halting, variable-depth training, language-model RL or chat fine-tuning yet.

## Next study and later replication

Experiment 11 included the equal-update comparison previously recommended here.
Experiment 12 now registers four fixed scaling stages (capacity, length, data and
compute), separate validation-selection and confirmation seeds, and descriptive
comparisons without claiming another fitted law. CPU and CUDA smoke tests cover
all stages and verify that resuming leaves training artifacts unchanged.
After that bounded study, possible follow-ups remain:

1. **Replicate the candidate relationship (recommended).** The cheapest strong test is the same IsoFLOP
   grid with fresh seeds plus 3 and 6 loops at 96k-384k, so the optimum is measured rather
   than interpolated. Then transfer it to width 256 or the four-digit task.
2. **Extend the range.** Add 768k (and 16 loops) to check that L* keeps rising and to move
   seed 501's 384k optimum off the 8-loop edge. Each 768k run should take roughly 15 minutes, twice a 384k run.
3. **Explain why one loop stalls.** Most one-loop runs stall near 40-55% while a few break
   through. Compare untied depth (4 x 1) with 2 x 2 at a high budget, and track when the
   breakthroughs happen.
4. **Then explore mechanisms:** input injection, training with variable loop counts,
   loop curricula or adaptive halting, one controlled change at a time.

As before, choose one question and pre-register it before starting more runs.
