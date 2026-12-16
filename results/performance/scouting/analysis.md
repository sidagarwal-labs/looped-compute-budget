# Cost of exploring larger models

Retrospective replay, not a new training-speed record. A quick screen runs the first two seeds at every initial learning rate through the first scheduled validation (about 10% of updates). It keeps the original warmup and decay horizon. It does not tune to completion, try rate extensions, or give a test score.

## A practical scale check

- 7 separate cells: baseline, width-512, blocks-8, digits-16, pool-1048576, high-loops-1, high-loops-16. These cover the control and largest observed width, stored depth, loop count, task length, training pool and draws. They do not combine every maximum in one model.
- **59.0 minutes** for that first look versus **750.0 minutes** tuning those same cells (92.1% less). A 20% screen instead costs 115.0 minutes. Independent prefix runs restart, not resume, if you request both.
- Both screens still leave these extremes unresolved: digits-16, high-loops-16. Give them a longer pilot or reserve them as explicit controls, not automatic rejects.
- Screen broad grids. For two arms, go straight to a controlled comparison: a top-two screen discards nothing. For a scaling law, measure every required point, including failures.

## Cost of the first look

| Study | Cells | Full tuning (h) | Quick (h) | Time saved | vs initial grid only | FLOPs saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 9 | 10 | 4.73 | 0.27 | 94.33% | 92.89% | 94.66% |
| 10 | 2 | 2.02 | 0.14 | 92.83% | 92.83% | 93.33% |
| 11 | 20 | 8.28 | 0.72 | 91.27% | 89.20% | 92.02% |
| 12 | 17 | 26.40 | 2.13 | 91.93% | 89.67% | 92.15% |
| All | 49 | 41.44 | 3.27 | 92.12% | 90.14% | 92.50% |

Across 401 original trials, 32/49 cells individually met the 90% time reduction. Savings vary with the grid and setup costs.

Time sums logged job-start to checkpoint intervals (seconds resolution), including setup and validation, excluding saving and later scoring. Overlapping jobs in Experiment 11 count separately. Full tuning includes the rates actually extended, not five-seed confirmation. FLOPs count training matmuls only. Neither measure is a forecast of elapsed time on new hardware.

## How often did the screen miss?

Rank each model by its highest mean hard validation accuracy across the initial rates (ties: lower rate, then cell ID). Only afterward compare to five fresh test seeds at the original fully tuned rates. A miss is the gap to the best observed test mean, in percentage points. These methods were examined post hoc. The six groups overlap; one has only two choices so its top-two check is trivial. Experiment 11 has no fresh seeds; lengths are different tasks. Neither is used to inflate this score.

| Preview | All-study job h | Mean top-1 miss | Exact best in top 2 | Worst top-2 miss |
| --- | ---: | ---: | ---: | ---: |
| One rate, 1 seed, 100% | 5.27 | 14.55 | 4/6 | 7.45 |
| Grid, 1 seed, 20% | 3.19 | 9.93 | 4/6 | 7.45 |
| Grid, 2 seeds, 10% | 3.27 | 6.44 | 5/6 | 1.28 |
| Grid, 2 seeds, 20% | 6.36 | 7.02 | 6/6 | 0.00 |
| Grid, 2 seeds, 50% | 15.69 | 9.07 | 4/6 | 7.45 |

These rankings use the raw signal even on cold starts, to expose the risk of automatic cuts. A winner in a two-model comparison is necessarily in the top two. Early accuracy is not an estimate of final accuracy.

## What if only the two finalists get full research runs?

Charge the screen plus a full restart, original tuning and all five confirmations for both shortlisted cells. This is a narrower question, not evidence on every model. A negative saving means the preview added work. Never drop required controls or call a slow starter a failure; retaining extra cells reduces savings.

| Comparison | Cells | Two chosen at 10% | Miss (points) | Saved with 10% | Saved with 20% |
| --- | ---: | --- | ---: | ---: | ---: |
| 9: lower compute | 4 | w128-l1-C96000-p0, w256-l3-C96000-p0 | 0.00 | 38.9% | 30.2% |
| 9: higher compute | 4 | w128-l1-C192000-p0, w128-l3-C192000-p0 | 0.00 | 32.6% | 29.0% |
| 9: data | 3 | w256-l3-C192000-p0, w256-l3-C192000-p32768 | 0.00 | 29.7% | 25.9% |
| 10: width | 2 | w128-l1-S48000, w256-l1-S48000 | 0.00 | -5.3% | -10.2% |
| 12: capacity | 5 | blocks-4, baseline | 1.28 | 77.1% | 49.9% |
| 12: data | 3 | pool-1048576, baseline | 0.00 | 25.0% | 19.7% |

In the five-model capacity group, screening can appear very cheap precisely because it leaves out the large models. If the research question is about scaling, keep the large endpoint even if it ranks poorly at 10%.

## Keep the large endpoints when scale is the question

The capacity study has five arms, all with 48,000 updates. Budgeted options below include the baseline and five fresh confirmations per retained arm. The exact bound uses forward seed order. Choosing endpoints up front needs no screen.

| Strategy | Full arms | Job hours | Saved |
| --- | --- | ---: | ---: |
| All five, full tuning | baseline, width-256, width-512, blocks-4, blocks-8 | 15.38 | 0.0% |
| All five, exact rate bound | baseline, width-256, width-512, blocks-4, blocks-8 | 13.86 | 9.9% |
| Control + widest + deepest, exact rate bound | baseline, width-512, blocks-8 | 9.73 | 36.7% |
| Control + two 1.59M models, exact rate bound | baseline, width-256, blocks-8 | 6.42 | 58.3% |
| 10% screen + top two and control, full tuning | baseline, blocks-4 | 3.52 | 77.1% |
| 20% screen + top two and control, full tuning | baseline, blocks-4, blocks-8 | 8.44 | 45.1% |
| Diagnostic only: 10% screen | None | 0.76 | 95.1% |

Dropping the middle levels changes the question: it cannot establish curvature or an exponent. If the question is depth vs width at similar parameter counts, keep width-256 and blocks-8 instead of comparing differently sized endpoints.

## Experiment 12: scale and cost

Minutes for all initial two-seed prefixes vs the complete rate search per configuration. Learned = seeds at 90% easy validation accuracy at the preview rate. Fewer than 2 means unresolved. The compute-stage test outcomes are not used.

| Cell | Parameters | Blocks x loops | Digits | Pool | Planned draws | 10% min | 20% min | Tuning min | Learned seeds at 10%, 20% |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| baseline | 400,141 | 2 x 2 | 8 | 0 | 3,072,000 | 2.5 | 4.9 | 23.7 | 2/2, 2/2 |
| width-256 | 1,586,701 | 2 x 2 | 8 | 0 | 3,072,000 | 5.7 | 11.5 | 79.1 | 1/2, 2/2 |
| width-512 | 6,319,117 | 2 x 2 | 8 | 0 | 3,072,000 | 17.3 | 34.5 | 244.0 | 2/2, 2/2 |
| blocks-4 | 796,685 | 4 x 2 | 8 | 0 | 3,072,000 | 6.9 | 13.6 | 85.5 | 2/2, 2/2 |
| blocks-8 | 1,589,773 | 8 x 2 | 8 | 0 | 3,072,000 | 13.1 | 25.7 | 180.8 | 2/2, 2/2 |
| digits-12 | 400,141 | 2 x 2 | 12 | 0 | 3,072,000 | 3.0 | 5.7 | 37.3 | 0/2, 2/2 |
| digits-16 | 400,141 | 2 x 2 | 16 | 0 | 3,072,000 | 4.0 | 7.3 | 34.7 | 0/2, 0/2 |
| pool-262144 | 400,141 | 2 x 2 | 8 | 262,144 | 3,072,000 | 2.6 | 4.8 | 22.0 | 2/2, 2/2 |
| pool-1048576 | 400,141 | 2 x 2 | 8 | 1,048,576 | 3,072,000 | 3.6 | 5.7 | 23.0 | 2/2, 2/2 |
| budget-bridge | 400,141 | 2 x 2 | 8 | 0 | 6,144,000 | 4.4 | 8.7 | 43.4 | 2/2, 2/2 |
| high-loops-1 | 400,141 | 2 x 1 | 8 | 0 | 24,576,000 | 10.1 | 20.1 | 133.2 | 2/2, 2/2 |
| high-loops-2 | 400,141 | 2 x 2 | 8 | 0 | 12,288,000 | 9.0 | 17.8 | 120.5 | 2/2, 2/2 |
| high-loops-3 | 400,141 | 2 x 3 | 8 | 0 | 8,192,000 | 8.7 | 17.4 | 85.9 | 2/2, 2/2 |
| high-loops-4 | 400,141 | 2 x 4 | 8 | 0 | 6,144,000 | 8.2 | 16.3 | 108.3 | 2/2, 2/2 |
| high-loops-6 | 400,141 | 2 x 6 | 8 | 0 | 4,096,000 | 8.4 | 16.5 | 111.2 | 2/2, 2/2 |
| high-loops-8 | 400,141 | 2 x 8 | 8 | 0 | 3,072,000 | 11.9 | 23.7 | 140.8 | 1/2, 2/2 |
| high-loops-16 | 400,141 | 2 x 16 | 8 | 0 | 1,536,000 | 8.4 | 16.8 | 110.6 | 0/2, 0/2 |

Exploratory prediction for the 768k loop grid: 2 and 6 loops in the shortlist. Selection data were already visible; this is not preregistered evidence or a change to the campaign.

## When every model must be tuned

Run one complete seed at each initial rate, then finish the leading rate first. For later candidates, assume every remaining seed achieves zero loss (or 100% accuracy). Only skip seeds when even this cannot tie the leader. Reproduce the original selection objective, lower-rate tie break and extension. Forward and reversed seed orders are sensitivity checks, not permission to pick a lucky order.

| Study | Rates reproduced | Trials skipped (forward / reverse) | Job h saved (forward / reverse) |
| --- | ---: | ---: | ---: |
| 9 | 10/10 | 13 / 12 | 0.62 / 0.58 |
| 10 | 2/2 | 5 / 8 | 0.49 / 0.76 |
| 11 | 20/20 | 26 / 15 | 1.68 / 1.32 |
| 12 | 17/17 | 16 / 23 | 3.74 / 4.89 |

This preserves the selected rate and its validation score, not the missing losing-rate curves, full-grid analyses, divergence observations or the timing of a new execution. Do not use it where the entire grid is required. It is an alternative to early screening, not an extra percentage to add to it.

![Cost and shortlist trade-off](tradeoff.png)

Rebuild from [the aggregate inputs](cells.csv) with `python scripts/benchmark_scout.py`. Use `--collect` only with the original logs and frozen run evidence. [Screening commands and limitations](../../../README.md#fast-feedback-not-confirmation).
