# Research review: what we built, tested, and learned

**As of 2026-12-12. Experiments 0-10 and a cross-experiment synthesis are complete; new experiments are paused pending a pre-registered choice.**

## The short version

We built a small Transformer research system from scratch and used it to ask:
**with limited compute, is it better to reuse the same layers more times, or train
with more updates?**

Three main lessons:

1. **Loops can help, but need enough training budget.** The newest fresh-seed test gives
   three loops 95.4% accuracy versus 82.1% for one loop on the harder addition cases.
2. **How the answer is represented matters even more on this task.** Writing carry bits
   or writing the sum backwards reached 100% in the main comparison, including carry
   patterns withheld from training.
3. **Good controls changed our conclusions.** An early loop win at a smaller budget did
   not survive better learning-rate tuning and fresh seeds. We kept that negative result.

This is a working research portfolio with reproducible experiments, not yet a ChatGPT-like
assistant or evidence of a universal reasoning law.

## What we built

| Component | What it does |
| --- | --- |
| Small causal Transformer | Embeddings, positional encoding, attention, MLPs, residual connections and next-token training in PyTorch; trained from random initialization |
| Ordinary and looped models | Apply two stored blocks once or reuse them 2, 3, 4 or 6 times; 400,141 parameters at every loop count |
| Untied-depth control | Six separate blocks, about 1.19 million parameters, to distinguish reusing weights from adding capacity |
| Synthetic addition data | Generate four-digit operand pairs on demand, with controlled difficulty and train/validation/test separation |
| Output-format controls | Plain sums, reversed sums, and carry bits followed by the sum |
| Experiment harness | Fixed budgets, learning-rate searches, paired seeds, checkpointing, restartable sweeps, exact-answer evaluation and recorded environments |
| Research record | Pre-registered protocols, per-seed results, uncertainty intervals, figures, negative results and a research log |
| Dashboard | Live jobs, parallel workers, progress, metrics, GPU state and result reports |
| Faster execution | Parallel eager sweeps and opt-in CUDA graphs, benchmarked and checked for correctness |

The later research system has **456 recorded completed runs**, including tuning and
calibration, plus **9 earlier pilot runs**. The dashboard records about **30.2 summed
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
| [Synthesis](../results/scaling/analysis.md) | What do all runs show together? | No scaling law is supported; descriptive regularities only (below) |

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

The [cross-experiment synthesis](../results/scaling/analysis.md) puts 330 test-scored runs
from Experiments 1-4 and 6-10 in one [table](../results/scaling/runs.csv) and plots them
by [loops](../results/scaling/loops.png), [compute and updates](../results/scaling/compute.png),
[parameters](../results/scaling/parameters.png) and [answer format](../results/scaling/representation.png).
It is descriptive only: configurations that differ in schedule, rate, task, format or
numerics are never pooled, and no curve is fitted. A recomputation from the committed CSVs
reproduced the published paired gaps for Experiments 1, 6, 7 and 8.

What holds across the data:

- **No scaling or accuracy law is supported.** At a fixed number of updates, accuracy runs
  from about 5% to 85% depending on loops and rate. Two widths, at most five loop counts,
  rate-edge cells, unlearned seeds and mixed protocols cannot identify an exponent.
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

- **47 automated tests pass**, including data splits, causal attention, weight sharing,
  exact-match scoring, budget accounting, checkpoint/restart behavior, analysis rules,
  parallel-worker behavior, dashboard parsing/serving and CUDA-graph parity.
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
> scarce optimizer updates. Output representation has an even larger effect in the
> tested arithmetic setting.

That is a defensible, bounded research result and a strong portfolio story. We have
**not established that it is novel in the literature or a universal scaling law**.

Important limits:

- Addition only (four and eight digits), two widths, five confirmation seeds, no
  large-language-model experiments.
- The latest baseline's selected rate is still at the grid edge.
- The new test sample has 18/800 primary problems in common with the old one; the test
  partition has been inspected before, although it remains excluded from training.
- The latest secondary average including cascade 4 is less consistent: +9.2 points,
  interval [-7.2, +25.7], only 3/5 positive seeds.
- No learned halting, variable-depth training, language-model RL or chat fine-tuning yet.

## Review checkpoint: proposed next steps, not started

1. **Eight-digit loops at equal updates (recommended).** Give width-128, three-loop models
   the 48,000 updates that Experiment 10's one-loop arm used (seeds 401-405), with the
   three-loop rate chosen on validation seeds. This is the cleanest open test of whether
   loops help once learning is not the bottleneck; the looped arm spends 3x the FLOPs.
   Estimated cost: about 6 minutes per run, 1-2 hours in total.
2. **Explain the width-256 lag** with a narrow optimization diagnostic (rate, warmup,
   longer training), and extend the rate grid above 0.006 for the one-loop width-128 cells
   that ended on the grid edge.
3. **Test transfer:** repeat one well-defined comparison on another algorithmic task
   before proposing a law or renting larger GPUs.
4. **Then explore mechanisms:** input injection, training with variable loop counts,
   loop curricula or adaptive halting, one controlled change at a time.

The recommendation is to review this evidence first, choose one next question, and
pre-register it before starting more runs.
