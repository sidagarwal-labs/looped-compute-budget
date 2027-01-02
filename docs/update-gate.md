# H25: does an update threshold decide when loops can learn?

Registered January 1, 2027 (04:18 UTC), during Round 98, as an addition to the
[loop-law study](loop-law.md). H22's code, slices, admissions and decision rules are
unchanged; this adds a forecast and a scoring script that only read published results.

## Why

In H22's first 15 slices (Rounds 81–95), the fitted optimum sat at one loop (the lower
edge) in 9 slices. In those slices, the deeper arms often never learned: at fixed FLOPs,
L loops get 1/L of the optimizer updates. Within a task length and width, runs with
about the same number of updates learned about equally often, whatever their loop count
or compute:

| Task, width | Updates | Loops | PFLOPs | Seeds that learned |
| --- | ---: | ---: | ---: | ---: |
| 16-digit, 128 | 12,160 | 1 / 2 / 4 | 0.1 / 0.2 / 0.4 | 0/3, 0/3, 0/3 |
| 16-digit, 128 | 24,320 | 1 / 2 | 0.2 / 0.4 | 3/3, 2/3 |
| 12-digit, 128 | 8,000–8,080 | 2 / 4 / 8 | 0.1 / 0.2 / 0.4 | 1/3, 1/3, 1/3 |
| 12-digit, 128 | 16,000–16,160 | 1 / 2 / 4 | 0.1 / 0.2 / 0.4 | 2/3, 3/3, 2/3 |

This is the update gate that [Experiment 11](protocol-11.md) tested as H17 at one length
and width (89.2% correct against a 90% bar). H25 tests it across lengths and widths, on
configurations that had not run when it was registered.

## Hypothesis

A confirmation run learns (final validation cascade-0 accuracy at least 90%, H22's
`learned` flag) when its optimizer updates U exceed a threshold U\* that grows with task
length and parameters:

> P(learn) = σ(a + b·log2 U + c·log2(digits / 8) + e·log2(N / N128))

The rival, **compute-only**, replaces log2 U with log2(C / 1 PFLOP). It can use length
and width but cannot tell the arms of one slice apart. Both are ridge-penalized
logistic fits (penalty 1, intercept free) to the 180 confirmation runs of Rounds 81–95.

| Model | Coefficients (1, x, digits, N) | In-sample log loss | Leave-one-slice-out log loss | Leave-one-slice-out accuracy |
| --- | --- | ---: | ---: | ---: |
| Update gate (x = log2 U) | −23.18, +1.767, −1.557, −0.382 | 0.268 | **0.290** | **88.9%** |
| Compute only (x = log2 PFLOPs) | +3.59, +1.119, −1.943, −1.312 | 0.420 | 0.438 | 77.2% |

The fitted threshold is **U\* ≈ 8,870 · (digits / 8)<sup>0.88</sup> · (N / N128)<sup>0.22</sup>**
updates: nearly proportional to task length, and weakly rising with parameters.

| Digits, width | 8, 64 | 8, 128 | 8, 256 | 12, 64 | 12, 128 | 16, 128 | 16, 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| U\* (50% chance of learning) | 6,595 | 8,865 | 11,940 | 9,427 | 12,673 | 16,329 | 21,992 |

## Frozen forecasts

[`results/update-gate/forecast.json`](../results/update-gate/forecast.json) holds every
arm's learning probability under both models for slices 17–26, with the SHA-256 of each
fitted round. Gate probabilities:

| Slice | Round | Digits, width | PFLOPs | 1 | 2 | 4 | 8 | 16 | Class (1–8 / 2–16 window) | Scored |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 17 | 97 | 12, 128 | 0.8 | 1.00 | 0.98 | 0.91 | 0.65 | 0.24 | open / partial | no |
| 18 | 98 | 16, 128 | 0.8 | 0.99 | 0.94 | 0.73 | 0.32 | 0.07 | partial / partial | no |
| 19 | 99 | 8, 256 | 0.8 | 0.97 | 0.86 | 0.50 | 0.15 | 0.03 | partial / partial | yes |
| 20 | 100 | 8, 256 | 1.6 | 1.00 | 0.97 | 0.86 | 0.51 | 0.15 | open / partial | yes |
| 21 | 101 | 16, 256 (held out) | 0.2 | 0.04 | 0.01 | 0.00 | 0.00 | 0.00 | closed / closed | yes |
| 22 | 102 | 12, 64 (held out) | 0.1 | 0.99 | 0.95 | 0.77 | 0.37 | 0.09 | partial / partial | yes |
| 23 | 103 | 16, 256 (held out) | 0.4 | 0.19 | 0.04 | 0.01 | 0.00 | 0.00 | closed / closed | yes |
| 24 | 104 | 12, 64 (held out) | 0.2 | 1.00 | 0.99 | 0.95 | 0.77 | 0.37 | open / partial | yes |
| 25 | 105 | 16, 256 (held out) | 0.8 | 0.58 | 0.19 | 0.04 | 0.01 | 0.00 | closed / closed | yes |
| 26 | 106 | 12, 64 (held out) | 0.4 | 1.00 | 1.00 | 0.99 | 0.95 | 0.77 | open / open | yes |

A slice is **closed** if its second loop count is predicted not to learn (P < 0.5),
**open** if every loop count is predicted to learn, and **partial** otherwise. H22 picks
the window (1–8, or 2–16 after a slice on that line chose at least 4 loops), so the
class is read from the window actually run. The D 1.6 PFLOP call rests on an 8-loop
probability of 0.51, close to chance.

**Scoring starts at Round 99.** The same forecast was first frozen locally at 23:17 UTC on
December 31, before Round 97 started, but it was not committed until Round 98 was
training. Rounds 97 and 98 are reported separately and do not count.

## Decision rules

Each scored round must also have started after the registration time. H22 rounds
that stop after pilots (`cost-limited` or `diverged`) have no confirmation runs or
measured optimum. The scorer lists them as unscored for both decisions.

- **H25.1 (the gate predicts learning):** over all scored confirmation runs (at least 48;
  probabilities clipped to [0.02, 0.98]), supported if the gate has lower mean log loss
  than compute-only, classifies at least 80% of runs correctly at P = 0.5, and has the
  lower log loss on more than half of the scored slices. Otherwise "not supported", or
  "inconclusive" with fewer than 48 runs.
- **H25.2 (the gate predicts where the optimum is pinned):** a closed slice predicts
  H22's "lower edge" verdict; an open slice predicts any other verdict. Partial slices
  make no call. Supported if every call is right, or all but one when there are at least
  five calls. It needs at least three calls including both classes; otherwise
  "inconclusive".
- A model that lets loops and compute enter separately
  (σ(a + b·log2 C + f·log2 L + c·log2 d + e·log2 N)) is scored and reported for
  comparison only.

Run `python scripts/update_gate.py score` after H22 finishes; it writes
`results/update-gate/score.json`. The forecast is never refitted.

## Exploratory, before registration

- In the separate model fitted to Rounds 81–95, the loop coefficient is −1.37 against
  +1.49 for compute; their ratio is 0.92 (95% interval 0.57–1.67 over 2,000 bootstraps
  that resample whole slices). A ratio of 1 means only C/L, that is updates, matters.
- In sample, every closed slice (5/5) had a lower-edge verdict and every open slice (4/4)
  an interior one. This is the fitted data, not evidence.

## What it would mean

If H25 holds, the IsoFLOP-optimal loop count has a ceiling. With B block-steps and two
stored blocks, a run with L loops gets B / (2L) updates, so only loop counts up to about
B / (2U\*) learn. Compute below that point pins L\* at one loop. Above it, the power law
in compute can apply. A loop law would then be written in compute relative to a
length- and width-dependent gate, not in raw compute. That is a candidate for the next
registered study, not a claim of this one.

## Final prospective results, January 2, 2027

[Score](../results/update-gate/score.json) on 96 confirmations from Rounds 99-106.
Rounds 97 and 98 were excluded. No refitting.

- **H25.1 supported:** 82/96 correct (85.4%), log loss 0.355 vs. 0.450 and
  lower loss on 7/8 slices. The unrestricted diagnostic scored 0.343.
- **H25.2 not supported:** 4/6 correct vs. five required. Round 100 was called
  open but one loop won. Round 105 was called closed but two loops won.
  Rounds 99 and 102 made no call.

The model predicts learning better than the registered comparator, not a hard
ceiling on depth. The [follow-up](transfer-law.md) tests a decision rule instead.
