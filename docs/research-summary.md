# Research review: what we built, tested, and learned

**As of 2026-12-08. Experiments 0-8 are complete; new experiments are paused for review.**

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

- **42 automated tests pass**, including data splits, causal attention, weight sharing,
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

- One main task and width, five confirmation seeds, no large-language-model experiments.
- The latest baseline's selected rate is still at the grid edge.
- The new test sample has 18/800 primary problems in common with the old one; the test
  partition has been inspected before, although it remains excluded from training.
- The latest secondary average including cascade 4 is less consistent: +9.2 points,
  interval [-7.2, +25.7], only 3/5 positive seeds.
- No learned halting, variable-depth training, language-model RL or chat fine-tuning yet.

## Review checkpoint: proposed next steps, not started

1. **Stress-test the main finding locally:** resolve the baseline's remaining rate-grid
   edge and fairly compare two versus three loops with fresh confirmation seeds.
2. **Test transfer:** repeat one well-defined comparison at another width or on another
   algorithmic task before proposing a law or renting larger GPUs.
3. **Then explore mechanisms:** input injection, training with variable loop counts,
   loop curricula or adaptive halting, one controlled change at a time.

The recommendation is to review this evidence first, choose one next question, and
pre-register it before starting more runs.
