# Experiment 3: writing the carries beat looping by a wide margin

Protocol: [protocol-3.md](protocol-3.md). Results: [analysis](../results/experiment-3/analysis.md),
[exploratory](../results/experiment-3/exploratory.md),
[carry rule](../results/experiment-3/carry-rule.md) (post hoc).

**Status:** done (12,000-48,000 block-steps, seeds 1-5, test split scored once).

## Setup

Same parameters (400,141) and training compute for every arm. Two new output formats on
2 blocks × 1 loop, compared with Experiment 1's plain runs (seen cascades) and Experiment 2's
(unseen cascades, trained on cascades 0-1 only):

| Arm | Output for 4999+5001= | Steps at 48,000 | Rate |
| --- | --- | ---: | ---: |
| plain 2x1 | `10000~` | 24,000 | 3e-3 |
| plain 2x3 (latent: loops) | `10000~` | 8,000 | 1e-3 |
| reversed 2x1 | `00001~` (least significant digit first) | 24,000 | 3e-4 |
| carries 2x1 (explicit: written carries) | `1111=10000~` | 18,000 | 3e-4 |

The written carries make each example 20 tokens instead of 15, so the carries arm gets fewer
steps. Both new formats chose 3e-4 at seed 0 (24,000). The carries format scored 100% at all
three rates; reversed collapsed at 3e-3. Scoring is strict: a wrong carry bit is a wrong answer.

## Result

**H4 supported (seen cascades).** Carries 2x1 minus plain 2x3 on cascades 2-4 at 48,000:
+17.0 points, 95% interval [+3.8, +30.2], 4/5 seeds > 0. Per seed: 0.0, +22.0, +13.9, +27.5,
+21.4. In seed 1 both arms scored 100%.

**H5 supported (unseen cascades).** The same gap with cascades 2-4 never in training: +52.8
points, [+46.1, +59.5], 5/5 seeds.

Mean test accuracy at 48,000 block-steps (%):

| Arm | Regime | Cascade 0 | 1 | 2 | 3 | 4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| plain 2x1 | seen | 100.0 | 99.5 | 91.0 | 59.8 | 34.5 |
| plain 2x3 | seen | 100.0 | 100.0 | 96.5 | 76.6 | 76.0 |
| reversed 2x1 | seen | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| carries 2x1 | seen | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| plain 2x1 | unseen | 100.0 | 99.8 | 69.6 | 41.3 | 37.4 |
| plain 2x3 | unseen | 100.0 | 99.8 | 74.6 | 38.9 | 28.1 |
| reversed 2x1 | unseen | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| carries 2x1 | unseen | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |

- Across all 40 new-format runs (both formats, all budgets and regimes), the test split had
  2 errors in 80,000 problems, both on cascade 0 in reversed runs at 12,000.
- Every secondary comparison of a new format against a plain arm is supported, at every budget
  and in both regimes. Carries against reversed is uninformative: both are at 100%.
- At 12,000 the plain arms had mostly not learned (cascade 0: 43.8% for 2x1, 18.1% for 2x3), so
  those gaps (+71 to +84) partly reflect their rates. Both new formats learned in every seed.
- **Rate caveat.** Plain 2x1 used Experiment 1's 3e-3. Against plain 2x1 at 1e-3 (its best
  rate in the exploratory [rate check](rate-check.md)), carries still lead on cascades 2-4 at
  48,000 by +23.9, [+9.1, +38.7], 5/5 seeds. Plain 2x3's 1e-3 was already its best rate there.

## Do the models use the carries they write? (exploratory)

From the prompt alone, every carries model wrote the right carries and the right sum on every
test problem. Then, for each test problem, one carry bit was flipped and the model wrote the
sum (8,000 flips per run):

- The sum stayed at the true sum in 0.1-0.7% of flips per run, so the models almost never
  ignore their written carries.
- The sum matched the column-by-column reading of the flipped bits (digit i =
  (a_i + b_i + carry into i) mod 10) in only 0.1-0.3%. The rest (99.5-99.6% per budget and
  regime) were "other".

**Post hoc rule.** Examples from one run (48,000, seed 1) suggested that each digit uses
both carry bits next to it: digit i = clamp(a_i + b_i + carry into i - 10 × carry out of i,
0, 9), and the leading digit is the last carry bit. For example, in 3049+2427 the carries are
`1000` (least significant first). Flipping them to `0000` makes the model write `05469~`, not the
column-by-column `05466~`: the units digit (9 + 7 = 16 with no carry out) is clipped to 9, and
the tens digit drops by 1. Scored on every flip of all
20 carries runs, this rule predicts the whole written sum in **98.0%** of flips on average
(9 of 20 runs at 100.0% to one decimal, minimum 89.3%).

So in this setting the written carries are load-bearing. The model computes each digit from its
written carries with a local identity, instead of recomputing the carries internally.

## Interpretation

At the same parameters and training compute, changing the output format beat looping by a
wide margin, and it generalized perfectly to carry chains never seen in training. Looping did
neither ([Experiment 2](experiment-2.md)).

Both winning formats put the state each step needs into the context. With written carries,
each digit needs only its column and two written bits. With reversed output, each digit
needs its column and the previous output digit. Either way the chain becomes a sequence of
local steps of fixed difficulty, so its length stops mattering. Looped depth asks the model to
resolve the whole chain inside one forward pass, and at this scale it did not. This agrees with
Lee et al. (2023) on reversed-order arithmetic.

## Limitations

- The new formats saturate, so the experiment cannot rank carries against reversed, and the
  size of the gaps is set by how far the plain arms fall short.
- Learning rates were searched for 2x1 only. A looped arm on top of the new formats was not tested.
- Inference cost is not matched: block applications per problem are 30 (plain and reversed
  2x1), 40 (carries 2x1) and 90 (plain 2x3).
- The written carries include the answer's leading digit.
- The carry rule was found after looking at one run and is exploratory.
- One task, one width, tiny models.
