# Predicting useful recurrent depth on unseen addition tasks

January 2, 2027. Review of [H22](../results/campaign/loop-law.md) and
[H25](../results/update-gate/score.json), then a prospective registration for
H26 and H27. The 26 original comparisons are closed. Neither the old forecasts
nor the old verdicts change. The new tests use the same training implementation.

## What survived the first prediction test?

The factory reproduced all 106 rounds from saved records. Rounds 81-106 used
312 rate pilots and 312 confirmations, 40.55 summed job-hours excluding queue
waits and separate scoring. Each comparison (a slice) holds estimated training
FLOPs approximately constant while varying whole-stack loops.

- A higher budget favored more fitted loops on eight digits at width 128, but
  the exponent changed from +0.483 to +1.114. At equal FLOPs the fitted optimum
  shifted **down** for longer inputs and for wider models. These comparisons
  say nothing about what inference depth a fully trained model would need.
- H22's joint power law lost to compute alone: 3/6 wins, mean absolute log2
  error 0.798 vs. 0.696. It extrapolated below one loop on all three wide
  16-digit slices. Flooring predictions at one gives 4/6 and 0.473 **after
  seeing the data**. This improves the numerical score but changes **no**
  nearest available loop choice. It cannot count as confirmation.
- The frozen H25 update model predicted basic learning on 82/96 prospective
  runs. Its log loss was 0.355 vs. 0.450 for the FLOP model (7/8 slice wins).
  The less constrained model with separate FLOP and loop terms scored 0.343.
  The update model beats its registered comparator, not every alternative.
  It called the optimum's boundary correctly only 4/6 times, missing Rounds
  100 and 105. Learning a task and choosing the best depth are distinct.
- At 16 digits and width 256 only **3/36** confirmations learned across
  Rounds 101, 103 and 105. At 12 digits and width 64, all 12 learned at the
  highest budget. In [Round 106](../results/campaign/round-106/complete.json)
  eight loops beat one by 44.52 accuracy points on average; the three paired
  gains were 51.27, 62.60 and 19.68 points. These are separate tasks and
  budgets, not an isolated width effect.
- All three seeds chose the same measured loss winner in only 9/26 slices.
  Dropping each seed in turn preserved the full-sample measured winner in
  18/26 slices; the fitted optimum moved at least twofold in at least one
  deletion in Rounds 91, 100 and 105. At width 256, 9 of the 16 selected
  pilots that learned were followed by fewer than two learned confirmations.
  This motivates two pilot seeds and five fresh confirmations, not discarding
  bad seeds or changing the learning target.

### Exploratory finding: how much training is left after adding depth?

Let `U50` be the H25 update count associated with a 50% chance of reaching
90% final validation accuracy on the easiest bucket. It is **not** an update
requirement or a promise of hard-case accuracy. For each arm compute
`r = updates / U50` using the frozen gate. Compare each adjacent doubling
within the same slice using the **deeper** arm's r.

| r | Basic learning, all confirmations | Basic learning, prospective R99-106 | Deeper arm had lower hard loss | Median change in hard accuracy |
| --- | ---: | ---: | ---: | ---: |
| below 0.5 | 0/75 | 0/27 | 4/24 | -0.07 points |
| 0.5 to below 1 | 10/48 | 2/12 | 3/13 | -8.94 |
| 1 to below 2 | 38/57 | 8/15 | 7/15 | -4.32 |
| 2 to below 4 | 44/51 | 12/15 | 3/13 | -4.22 |
| 4 or more | 78/81 | 25/27 | 10/13 | +20.99 |

These are descriptive bins. The prospective column overlaps the first; only
the original H25 metrics were registered. Adjacent pairs share models. The
13 high-reserve comparisons span only nine slices, nine comparisons at width
64 alone. Within that width the split was 7/9 wins above the cutoff against
3/9 below it. With batch 64, updates and training draws are proportional.
These data cannot distinguish optimizer steps from example exposure, prove a
causal threshold, or establish that recurrence beats equally deep untied layers.

Choosing the deepest tested count with at least `4 * U50` updates, otherwise
the lowest count, picked the measured winner 19/26 times. Multipliers
1, 2, 3, 4, 5, 6 and 8 gave 10, 13, 18, 19, 20, 17 and 14 hits. Four was the
boundary suggested by the doubling bins, **not** a fitted constant of nature.
We keep four, not the best retrospective multiplier. The test below compares
actual loss costs, not just hits. On the 25 original 1/2/4/8 grids the rule's
mean log loss ratio was 0.136 vs. 0.389 for always picking two. Restricting
to the 17 grids with two or more arms learning on at least two seeds gave
0.195 vs. 0.386. The new data alone decide whether the rule transfers.

To reproduce these diagnostics from the compact receipts, use
[round_runs](../scripts/update_gate.py) for Rounds 81-106 and the `gate`
coefficients in [forecast.json](../results/update-gate/forecast.json).
For each group of three rows with the same `arm`, use the count of
`validation_c0 >= 90`, the arithmetic mean of `test_hard`, and the geometric
mean of `test_loss`. For deletion checks rerun [outcome](../loopbudget/looplaw.py)
on the same two retained seeds across all arms, without reselecting rates.
For pilot checks join `selection.rates` to `pilots` by arm and rate.

## What other work changes about this design

Primary sources checked January 2, 2027. These papers address related but
different estimands; none of their numerical exponents is a target here.

| Evidence | Design consequence |
| --- | --- |
| [Prairie et al., Parcae](https://arxiv.org/abs/2604.12946) scale recurrence and data together at fixed parameter count using a stabilized looped LM. | Joint scaling is not a novelty claim. Test the cost of picking a depth before training, including cases where learning fails. |
| [Schwethelm et al.](https://arxiv.org/abs/2604.21106) estimate a recurrence-equivalence exponent of 0.46 at matched effective depth. [Saunshi et al.](https://arxiv.org/abs/2502.17416) find near-equivalence to deeper untied models on some reasoning tasks. | Capacity equivalence is not the exponent of optimal loops vs. compute. Keep stored blocks fixed and report both token loss and exact answers. |
| [Zhang et al.](https://arxiv.org/abs/2607.20594) track solved prefixes across loops; [Sesodia et al.](https://arxiv.org/abs/2610.24135) find a traversal failure can depend on learning rate and intermediate supervision. | Don't read a failed run as a depth limit. Confirm across seeds, then investigate intermediate progress in a separate study. |
| [Quirke, Neo and Barez](https://arxiv.org/abs/2402.02619) correct long-cascade failures by enriching training data. | Our coverage effect is consistent with prior work. Keep online uniform training fixed; do not rescue the proposed law by adding targeted data mid-test. |
| [Fu et al.](https://arxiv.org/abs/2605.18797) change the recurrent architecture to stabilize deep training. [Haegele et al.](https://arxiv.org/abs/2405.18392) study cooldown schedules vs. cosine. | Stabilization and schedules are live rival explanations, not changes to slip into a transfer test. Keep production FP32 CUDA graphs and cosine throughout. |

## Frozen experiment queue

The [registration](../results/campaign/transferlaw.json) binds the exact Round
106 stop, a detached controller revision and all 16 forecasts before the first
pilot. [Schedule and scorer](../loopbudget/transferlaw.py). No fitting on the
new lengths. Each row has a lower and higher training budget, in PFLOPs per
run. Run the first column of budgets in order H through O, then the second.
Numbers assume no retirements. Forecasts are tied to the slice, not its eventual
round number.

| Line | Digits | Width | Planned rounds | PFLOPs | H26 bounded L* | H27 choice |
| --- | ---: | ---: | --- | --- | --- | --- |
| H | 10 | 64 | 107, 115 | 0.1, 0.2 | 2.23, 2.89 | 2, 4 |
| I | 14 | 64 | 108, 116 | 0.1, 0.3 | 1.62, 2.45 | 1, 2 |
| J | 18 | 64 | 109, 117 | 0.2, 0.3 | 1.66, 1.94 | 1, 2 |
| K | 10 | 128 | 110, 118 | 0.2, 0.6 | 1.49, 2.25 | 1, 2 |
| L | 14 | 128 | 111, 119 | 0.2, 0.6 | 1.09, 1.64 | 1, 1 |
| M | 18 | 128 | 112, 120 | 0.2, 0.4 | 1.00, 1.11 | 1, 1 |
| N | 10 | 256 | 113, 121 | 0.4, 0.8 | 1.00, 1.28 | 1, 1 |
| O | 14 | 256 | 114, 122 | 0.4, 0.8 | 1.00, 1.00 | 1, 1 |

10 and 14 digits interpolate task length; 18 extrapolates. These are separately
trained models, **not** zero-shot length generalization. Budgets vary by width
for cost and learnability, not to estimate an independent causal width effect.
Width 256 at 18 digits is omitted to avoid another likely floor. No new task or
natural-language claim follows. This ladder tests choices up to four loops
against alternatives up to eight; it cannot establish unbounded depth scaling.

Each slice trains 1/2/4/8 loops, two stored blocks, four heads, plain output,
batch 64. Use [H22](loop-law.md) FLOP rounding and rates. Select the rate with
lowest mean validation hard loss over **two** pilots per rate (tie: lower rate),
then **five** new paired confirmation seeds per loop count. Panel `p=200+i`
for zero-based ladder position `i`; seeds `10000+10p` and next for pilots,
offsets 2-6 for confirmations, `30000000+p` for 400 test draws per cascade.
Score hard buckets 2 through digits minus one equally. No test-driven choices.
Extra pilots and confirmations change the precision and tuning protocol; the
test concerns the new recipe, not a pure length intervention.

### H26: can the bounded power law predict fitted depth?

Use H22's original 20 core fits, **not** the six prior holdouts. With `c`,
`d`, `n` the base-two logs of one-loop estimated PFLOPs, digits/8 and
parameters/400141, respectively, compare:

- `max(1, 2^(1.74628 + 0.37529 c - 0.93856 d - 0.48513 n))`
- `2^(1.13702 + 0.25440 c)` (compute alone).

The code uses full precision. Compare absolute log2 errors against H22's fitted
optimum (quadratic in log2 loops through mean log hard loss, best observation
if no interior minimum). Keep lower-edge and all-failure results. Require
at least 12 scored slices covering all eight lines, smaller mean error **and**
strict wins on at least two thirds (11/16 if complete). Report raw joint error
as a diagnostic. This is prediction of an estimator, not proof of a mechanism.

### H27: does reserving updates make better training decisions?

For each possible `L`, `U(L) = block_steps / (2L)`. Freeze H25's
`U50 ~ 8870 * (digits/8)^0.88 * (parameters/400141)^0.22` using the exact
logistic coefficients. Choose the largest tested L with `U(L) >= 4 * U50`,
or one if none qualifies. No pilot or test result enters this choice.

For each rule report mean **log loss ratio** across slices:
`ln(geometric_mean_hard_loss(chosen) / min_L geometric_mean_hard_loss(L))`.
Floor token loss at `1e-12` as in H22. Zero means the rule picked a winner;
0.10 costs about 11% more loss. Compare against compute-only rounded to the
nearest tested log2 count, **every fixed count**, and a historical width-only
rule (two for width 64, one otherwise: best mean log loss ratio by width on
H22's 25 comparable grids). Report rounded H26 as a diagnostic, not an extra
success condition. Ties in rounding favor fewer loops.

Require H26's sample size and coverage, at least three scored choices different
from width alone, and at least six **learnable** slices: at least two arms each
reach 90% easy validation accuracy on at least three of five seeds. Require
strictly lower mean log loss ratio than each comparator both overall **and**
on the learnable subset. In that subset retain every seed and arm, even failed
ones. This is a selection sensitivity check, not an independent replication.
Only four planned choices differ from width alone, so even success merits a
new replication. Neither decision is a significance test. Insufficient evidence
means inconclusive; missing a criterion with enough evidence means not supported.

### Cost, stopping and decision after the run

At most 704 jobs (384 pilots and 320 confirmations), about 255 estimated
PFLOPs and 45 job-hours using prior median confirmation seconds/PF by width
(1346, 555, 340). Scoring, CPU replay and resource waits add elapsed time.
One GPU worker; unchanged factory admission, checks, deadline and locks.
28 of 60 starts already used; the remaining 32 cover 16 rounds and at most
one verified continuation each. No extension past January 31, 17:00 Eastern.
The 8-hour window, 6-hour projection, higher-budget retirement on cost skip,
two consecutive cost stops, diverged-pilot exclusions and confirmation failure
stop are unchanged. No replacing missing outcomes. Publish verified receipts
and a separate report, then stop. Do not tune thresholds between rounds.

If only H26 passes, claim a better fitted-depth forecast, not better decisions.
If only H27 passes, report a practical allocation rule, not a power law.
If neither passes, retire both versions rather than retune on these holdouts.
If both pass, replicate outside this particular task and recipe before claiming
generalization. The next mechanism test would vary batch size at fixed draws
and compare schedules at fixed updates, separating exposure from optimization.
It is not part of this allocation.
