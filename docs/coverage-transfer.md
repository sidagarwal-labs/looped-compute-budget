# Does training coverage change the value of looping?

Registered December 30, 2026, before Round 73. The [previous campaign](../results/campaign/scale.md#next-decision)
ended at Round 72. Its final two comparisons projected 3.104 and 3.192 job-hours;
neither reached held-out testing. Their stop and results remain final.

**H21.** At fixed training compute, five middle passes have a larger advantage over
three when rare carry patterns are scarce than when a quarter of the training
draws target those patterns. A one-pass model controls for spending the budget
on more updates. This tests allocation, not recurrence independent of exposure.

## Registered sequence

| Rounds | Task | Controlled change | Per-run budget |
| --- | --- | --- | ---: |
| 73–74 | 8-digit addition | 0% then 25% targeted draws, width 128 | 192,000 block-steps |
| 75–76 | 8-digit addition | Held-out mixtures: 1% then 5%, same model | 192,000 |
| 77 | Pointer chasing | Looped, untied and written paths; 1, 2, 4, 8 and 16 hops | 196,000 |
| 78–80 | 12-digit addition | 1% targeted, widths 128, 180 and 256 | 134,400 |

The [factory](https://github.com/sidagarwal-labs/portfolio/issues/177) uses at most
the **eight remaining admissions**, including continuations, not eight guaranteed
results. No new allowance or automatic renewal. The [question generator](../loopbudget/coverage.py)
fixes each design now. Each actual plan freezes the source, parent digest,
training streams, test seed, timing and predictions before its first pilot.

## Addition: change the training distribution

Use four stored blocks and apply `A (BC)^L D`, with **L = 1, 3, 5** (4, 8, 12
applications). For 8 digits, that buys 48k, 24k or 16k updates at width 128
(796,685 parameters). For 12 digits it buys 33,600, 16,800 or 11,200 updates
at each width (796,685, 1,569,613 or 3,166,221 parameters). Training FLOPs
match within 0.14% **within** each round. Widening at equal updates costs more:
about 0.42, 0.81 and 1.62 PFLOPs per 12-digit run. These are separate models,
not zero-shot length transfer. Peak rates are fixed at 0.001 for the eight-digit
panel and 0.0003 across the twelve-digit panel. This is a transfer stress test,
not a claim to have optimized each model's rate.

Draw an ordinary random training batch, then replace its last examples so
that after `N` draws exactly `floor(N * p / 100)` were targeted. Here `p`
is an integer percentage, not the observed percentage of difficult examples.
For each replacement sample a cascade uniformly from 2 through digits minus
one, then a problem in that bucket from the training split only. Keep
the same uniform stream and separate targeted stream per paired seed.
Log the reserved count, actual counts by cascade and the subset where a carry
traversed the full cascade, including naturally drawn cases.

Measure whole-answer accuracy and teacher-forced token loss averaged equally
over hard buckets 2 through digits minus one. Retain [C95](scaling-campaign.md#what-counts-as-reaching-95)
for the first and repeated 95% validation crossings every 4,800 block-steps,
by actual carry length and by possible cascade. Missing crossings are
right-censored. Keep the denominator of five; do not discard slow starters.

### Decision and frozen predictions

For each seed, `D(p) = loss(3 passes, p) - loss(5 passes, p)` in nats per token.
Positive favors five. A within-round direction needs an absolute mean gap of
at least 0.01 and the same sign in at least four learned pairs. Report the
paired 95% t interval over all five. A pair is learned when both models reach
at least 90% final validation accuracy on the easy bucket. Fewer than four
learned pairs means learning-limited. The one-pass arm is descriptive.

Support H21 only if both mean `D(0)` and mean `D(0) - D(25)` are at least
0.01 and at least four of five matched seeds have **both** positive, with all
four models learned. A decrease of at least 0.01 in the opposite direction
with four agreeing pairs opposes the prediction. Otherwise report inconclusive,
or unscored if the endpoint panels were skipped or learning-limited. No seed
replacement or exclusion from the mean. A ceiling alone is not evidence.

Before seeing the intermediate mixtures, use only the endpoint means to predict
`D(p) = D(0) + (D(25) - D(0)) * log(1+p) / log(26)`. Compare absolute prediction
errors against the constant `(D(0) + D(25)) / 2`. Apply the same prediction at
1% to the three twelve-digit models without refitting. The 1% and 5% conditions
are held out from fitting, not independent seed replications. Require lower error
at **both** intermediate mixtures and **all three** new widths before claiming
predictive transfer. A missing comparison cannot count as success. No general
scaling law follows from a successful panel alone.

## Second task: pointer chasing

Each example contains a fresh permutation forming one cycle on 32 nodes.
The 34-token prompt lists the successor of each node in index order, then
the starting node and a hop-count token. Follow the map for the requested
number of hops; return the final node. The same 34-token input length covers
1, 2, 4, 8 and 16 steps. The graph alone determines its train, validation or
test split, so changing the start or hop count cannot leak an evaluation map
into training. Hop counts are sampled uniformly. Record actual frequencies.

| Model | Stored / applied blocks | Parameters | Output | Updates |
| --- | --- | ---: | --- | ---: |
| Untied reference | 8 / 8 | 1,595,941 | Final node | 24,500 |
| Looped candidate | 4 / 8 | 802,853 | Final node | 24,500 |
| Written control | 4 / 4 | 802,853 | Every node visited | 34,000 |

The written arm trains on the correct path, masks padding, and pays for the
full 49-token training sequence vs. 34 for direct prediction. All use width
128, peak rate 0.001 and 20 validation checkpoints. Estimated training FLOPs
are within 2.2%; inference costs and training draws differ. The trace decoder
feeds back **its own predictions** for the specified number of steps. The
score is endpoint accuracy, not teacher-forced accuracy. Report by hop count
and average 2, 4, 8 and 16 equally. One hop is the learning check. The paired
direction threshold for looped minus untied is five accuracy points with
four of five learned pairs agreeing. The written control is descriptive.
Token losses across output formats are not comparable.

## Execution and cost review

One local GPU worker; FP32 CUDA graphs, batch 64, four heads, AdamW and the
same warm-up and cosine schedule. One separate **validation-only pilot per
arm** at the fixed rate, then five fresh confirmation seeds per arm, rotating
order. There is no rate search. This replaces eight tuning pilots for two arms
with three fixed-rate pilots for three arms, keeping the 18-job maximum.
Pilot failure on easy validation (below 90% in any arm) or projected time
above three hours skips confirmation. Do not skip simply for high accuracy.
Two consecutive cost skips in this new phase stop the worker for review.

Seed panels are 73 for all four mixtures, 77 for traversal and 78 for all
three widths. For panel `n`, pilot seed `10000 + 10n`, confirmation offsets
2–6 and test seed `30000000 + n`. Validation uses the original validation
seed, 200 examples per bucket, and the final test uses 400 per bucket.
Every arm uses fresh weights per seed, with paired starts where shapes match.
No tuning on test scores. The 12-digit panel has fresh seeds and a new
sampling seed, not a new underlying partition.

Only a handoff bound to the exact Round 72 completion and the new detached
code pin enables the phase. Keep the [original guardrails](scaling-campaign.md#placement-and-scale):
42 total admissions since Round 38, four-hour windows, at most one
verified continuation per comparison, no partial retries and no extension
past January 5, 2027 at 17:00 Eastern. The factory replays the complete
chain on CPU before publishing each report and its three receipts in
[the campaign archive](../results/campaign/). No checkpoints are published.
The README follows verified GitHub releases only.

## Historical check

The README's extra breakdown uses the [Round 70 test sample](../results/campaign/round-70/plan.json)
and [record hashes](../results/campaign/round-70/complete.json). At each possible
cascade length 8–15, retain examples whose actual ripple equals that length:
153, 160, 156, 168, 138, 135, 130 and 106 examples respectively. Average
accuracy equally over those eight lengths and then over seeds. The same
1,146 problems were used for every seed. This was not a registered endpoint.

| Seed | Random training | 25% targeted |
| ---: | ---: | ---: |
| 10702 | 41.60% | 100% |
| 10703 | 1.05% | 100% |
| 10704 | 10.64% | 100% |
| 10705 | 30.50% | 100% |
| 10706 | 17.36% | 85.28% |

Weighting all buckets by their probability under uniform operands instead
gives 99.69% vs. 99.75%. The two metrics answer different questions.
[Training on rare cases](https://arxiv.org/abs/2402.02619),
[joint scaling of loops and data](https://arxiv.org/abs/2604.12946) and
[permutation traversal](https://arxiv.org/abs/2610.24135) all have prior
work. The proposed contribution is a testable prediction about their interaction.
