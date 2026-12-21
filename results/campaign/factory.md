# Factory review: lower-rate controls

Each comparison was chosen from prior evidence. Results are conditional on the registered training recipes; no scaling law is assumed. Gaps are candidate minus reference.

[Prior stop](review-2026-12-17.md) / [Registration](factory.json) / [Policy](../../docs/scaling-campaign.md#factory-queue) / [Feedback](https://github.com/sidagarwal-labs/portfolio/issues/177)

Generated from replayed local evidence. Intervals are exploratory, not adjusted for multiple comparisons. Job time excludes admission waits and held-out scoring.

[Window policy](timing.json): 40 of 42 starts used for 38 comparisons, including recovery and continuations.

## Round 6: width at 8 digits, 288,000 reference block-steps

Round 3 favored shared depth, but both rates were at the bottom of their grids. Check the prediction with lower rate options and fresh seeds.

- Reference: 400,141 parameters, width 128, 2 blocks x 4 loops, 36,000 updates at batch 64.
- Candidate: 1,586,701 parameters, width 256, 2 blocks x 1 loops, 36,000 updates at batch 64.
- Prior direction: reference.

Decision: **reference**.
Hard test accuracy: 75.65% vs 34.45%. Gap -41.20 points, paired 95% interval [-79.58, -2.82], 1/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.0999 vs 0.2427; mean wall seconds 302.0 vs 193.8. Median speed ratio 1.58x.
The fresh comparison matched the predicted direction.

Selected validation rates: 0.001 vs 0.0001. Training 1.215 h (10.86 estimated PFLOPs); pilot / confirmation job time 0.539 / 0.689 h.

**Decision for the next trial:** Previous verdict: reference. Test whether four shared passes win at 240,000 block-steps, the next unused budget.

[Plan](round-06/plan.json) / [Selection](round-06/selection.json) / [Evidence](round-06/complete.json)

## Round 7: width at 8 digits, 240,000 reference block-steps

Previous verdict: reference. Test whether four shared passes win at 240,000 block-steps, the next unused budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 4 loops, 30,000 updates at batch 64.
- Candidate: 1,586,701 parameters, width 256, 2 blocks x 1 loops, 30,000 updates at batch 64.
- Prior direction: reference.

Decision: **reference**.
Hard test accuracy: 77.86% vs 35.49%. Gap -42.37 points, paired 95% interval [-63.38, -21.35], 0/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.0907 vs 0.2611; mean wall seconds 251.5 vs 157.3. Median speed ratio 1.61x.
The fresh comparison matched the predicted direction.

Selected validation rates: 0.001 vs 0.0003. Training 1.013 h (9.05 estimated PFLOPs); pilot / confirmation job time 0.457 / 0.568 h.

**Decision for the next trial:** Previous verdict: reference. Test whether four shared passes win at 192,000 block-steps, the next unused budget.

[Plan](round-07/plan.json) / [Selection](round-07/selection.json) / [Evidence](round-07/complete.json)

## Round 8: width at 8 digits, 192,000 reference block-steps

Previous verdict: reference. Test whether four shared passes win at 192,000 block-steps, the next unused budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 4 loops, 24,000 updates at batch 64.
- Candidate: 1,586,701 parameters, width 256, 2 blocks x 1 loops, 24,000 updates at batch 64.
- Prior direction: reference.

Decision: **reference**.
Hard test accuracy: 71.90% vs 33.41%. Gap -38.49 points, paired 95% interval [-66.16, -10.82], 0/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.1628 vs 0.2688; mean wall seconds 202.0 vs 129.6. Median speed ratio 1.55x.
The fresh comparison matched the predicted direction.

Selected validation rates: 0.0003 vs 0.0001. Training 0.812 h (7.24 estimated PFLOPs); pilot / confirmation job time 0.363 / 0.461 h.

**Decision for the next trial:** Previous verdict: reference. Test whether four shared passes win at 144,000 block-steps, the next unused budget.

[Plan](round-08/plan.json) / [Selection](round-08/selection.json) / [Evidence](round-08/complete.json)

## Round 9: width at 8 digits, 144,000 reference block-steps

Previous verdict: reference. Test whether four shared passes win at 144,000 block-steps, the next unused budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 4 loops, 18,000 updates at batch 64.
- Candidate: 1,586,701 parameters, width 256, 2 blocks x 1 loops, 18,000 updates at batch 64.
- Prior direction: reference.

Decision: **learning-limited**.
Hard test accuracy: 46.47% vs 28.87%. Gap -17.60 points, paired 95% interval [-76.58, +41.38], 1/5 positive. Learned: 4/5 vs 3/5. Hard loss 0.3665 vs 0.5709; mean wall seconds 151.6 vs 94.6. Median speed ratio 1.64x.

Selected validation rates: 0.0003 vs 0.0003. Training 0.603 h (5.43 estimated PFLOPs); pilot / confirmation job time 0.272 / 0.342 h.

**Decision for the next trial:** Previous verdict: learning-limited. Test whether four shared passes win at 336,000 block-steps, the next unused budget.

[Plan](round-09/plan.json) / [Selection](round-09/selection.json) / [Evidence](round-09/complete.json)

## Round 10: width at 8 digits, 336,000 reference block-steps

Previous verdict: learning-limited. Test whether four shared passes win at 336,000 block-steps, the next unused budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 4 loops, 42,000 updates at batch 64.
- Candidate: 1,586,701 parameters, width 256, 2 blocks x 1 loops, 42,000 updates at batch 64.
- Prior direction: reference.

Decision: **reference**.
Hard test accuracy: 90.62% vs 27.15%. Gap -63.48 points, paired 95% interval [-90.96, -35.99], 0/5 positive. Learned: 5/5 vs 4/5. Hard loss 0.0251 vs 0.4491; mean wall seconds 351.8 vs 226.4. Median speed ratio 1.56x.
The fresh comparison matched the predicted direction.

Selected validation rates: 0.001 vs 0.0003. Training 1.433 h (12.67 estimated PFLOPs); pilot / confirmation job time 0.642 / 0.803 h.

**Decision for the next trial:** Previous verdict: reference. Test whether four shared passes win at 96,000 block-steps, the next unused budget.

[Plan](round-10/plan.json) / [Selection](round-10/selection.json) / [Evidence](round-10/complete.json)

## Round 11: width at 8 digits, 96,000 reference block-steps

Previous verdict: reference. Test whether four shared passes win at 96,000 block-steps, the next unused budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 4 loops, 12,000 updates at batch 64.
- Candidate: 1,586,701 parameters, width 256, 2 blocks x 1 loops, 12,000 updates at batch 64.
- Prior direction: reference.

Decision: **learning-limited**.
Hard test accuracy: 32.65% vs 19.39%. Gap -13.26 points, paired 95% interval [-30.16, +3.64], 1/5 positive. Learned: 5/5 vs 3/5. Hard loss 0.3003 vs 0.6755; mean wall seconds 101.7 vs 61.5. Median speed ratio 1.66x.

Selected validation rates: 0.0003 vs 0.0003. Training 0.397 h (3.62 estimated PFLOPs); pilot / confirmation job time 0.182 / 0.227 h.

**Decision for the next trial:** Previous verdict: learning-limited. Test whether four shared passes win at 384,000 block-steps, the next unused budget.

[Plan](round-11/plan.json) / [Selection](round-11/selection.json) / [Evidence](round-11/complete.json)

## Round 12: width at 8 digits, 384,000 reference block-steps

Previous verdict: learning-limited. Test whether four shared passes win at 384,000 block-steps, the next unused budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 4 loops, 48,000 updates at batch 64.
- Candidate: 1,586,701 parameters, width 256, 2 blocks x 1 loops, 48,000 updates at batch 64.
- Prior direction: reference.

Decision: **reference**.
Hard test accuracy: 94.28% vs 42.69%. Gap -51.58 points, paired 95% interval [-63.52, -39.64], 0/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.0200 vs 0.2326; mean wall seconds 401.9 vs 267.2. Median speed ratio 1.48x.
The fresh comparison matched the predicted direction.

Selected validation rates: 0.001 vs 0.0003. Training 1.654 h (14.48 estimated PFLOPs); pilot / confirmation job time 0.736 / 0.929 h.

**Decision for the next trial:** Retire width at 8 digits: all registered budgets examined. Start the next independent comparison at 288,000 block-steps.

[Plan](round-12/plan.json) / [Selection](round-12/selection.json) / [Evidence](round-12/complete.json)

## Round 13: layers at 8 digits, 288,000 reference block-steps

Retire width at 8 digits: all registered budgets examined. Start the next independent comparison at 288,000 block-steps.

- Reference: 400,141 parameters, width 128, 2 blocks x 4 loops, 36,000 updates at batch 64.
- Candidate: 1,589,773 parameters, width 128, 8 blocks x 1 loops, 36,000 updates at batch 64.
- Prior direction: no directional prediction.

Decision: **inconclusive**.
Hard test accuracy: 80.83% vs 83.87%. Gap +3.04 points, paired 95% interval [-21.90, +27.98], 3/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.0689 vs 0.0551; mean wall seconds 307.9 vs 328.0. Median speed ratio 0.94x.

Selected validation rates: 0.001 vs 0.0003. Training 1.563 h (10.95 estimated PFLOPs); pilot / confirmation job time 0.693 / 0.883 h.

**Decision for the next trial:** Previous verdict: inconclusive. Test whether four shared passes win at 336,000 block-steps, the next unused budget.

[Plan](round-13/plan.json) / [Selection](round-13/selection.json) / [Evidence](round-13/complete.json)

## Round 14: layers at 8 digits, 336,000 reference block-steps

Previous verdict: inconclusive. Test whether four shared passes win at 336,000 block-steps, the next unused budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 4 loops, 42,000 updates at batch 64.
- Candidate: 1,589,773 parameters, width 128, 8 blocks x 1 loops, 42,000 updates at batch 64.
- Prior direction: no directional prediction.

Decision: **reference**.
Hard test accuracy: 87.28% vs 81.85%. Gap -5.42 points, paired 95% interval [-18.20, +7.35], 1/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.0532 vs 0.0519; mean wall seconds 495.8 vs 611.2. Median speed ratio 0.92x.

Selected validation rates: 0.0003 vs 0.0003. Training 2.336 h (12.77 estimated PFLOPs); pilot / confirmation job time 0.819 / 1.537 h.

**Decision for the next trial:** Previous verdict: reference. Test whether four shared passes win at 240,000 block-steps, the next unused budget.

[Plan](round-14/plan.json) / [Selection](round-14/selection.json) / [Evidence](round-14/complete.json)

## Round 15: layers at 8 digits, 240,000 reference block-steps

Previous verdict: reference. Test whether four shared passes win at 240,000 block-steps, the next unused budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 4 loops, 30,000 updates at batch 64.
- Candidate: 1,589,773 parameters, width 128, 8 blocks x 1 loops, 30,000 updates at batch 64.
- Prior direction: reference.

Decision: **reference**.
Hard test accuracy: 85.19% vs 69.35%. Gap -15.84 points, paired 95% interval [-32.33, +0.65], 0/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.0710 vs 0.1338; mean wall seconds 455.0 vs 454.3. Median speed ratio 0.96x.
The fresh comparison matched the predicted direction.

Selected validation rates: 0.0003 vs 0.0003. Training 2.159 h (9.12 estimated PFLOPs); pilot / confirmation job time 0.921 / 1.263 h.

**Decision for the next trial:** Previous verdict: reference. Test whether four shared passes win at 192,000 block-steps, the next unused budget.

[Plan](round-15/plan.json) / [Selection](round-15/selection.json) / [Evidence](round-15/complete.json)

## Round 16: layers at 8 digits, 192,000 reference block-steps

Previous verdict: reference. Test whether four shared passes win at 192,000 block-steps, the next unused budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 4 loops, 24,000 updates at batch 64.
- Candidate: 1,589,773 parameters, width 128, 8 blocks x 1 loops, 24,000 updates at batch 64.
- Prior direction: reference.

Decision: **inconclusive**.
Hard test accuracy: 67.23% vs 73.88%. Gap +6.64 points, paired 95% interval [-26.90, +40.18], 3/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.1476 vs 0.1585; mean wall seconds 205.5 vs 219.3. Median speed ratio 0.94x.

Selected validation rates: 0.0003 vs 0.0003. Training 1.187 h (7.30 estimated PFLOPs); pilot / confirmation job time 0.612 / 0.590 h.

**Decision for the next trial:** Previous verdict: inconclusive. Test whether four shared passes win at 384,000 block-steps, the next unused budget.

[Plan](round-16/plan.json) / [Selection](round-16/selection.json) / [Evidence](round-16/complete.json)

## Round 17: layers at 8 digits, 384,000 reference block-steps

Previous verdict: inconclusive. Test whether four shared passes win at 384,000 block-steps, the next unused budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 4 loops, 48,000 updates at batch 64.
- Candidate: 1,589,773 parameters, width 128, 8 blocks x 1 loops, 48,000 updates at batch 64.
- Prior direction: reference.

Decision: **candidate**.
Hard test accuracy: 76.38% vs 90.56%. Gap +14.17 points, paired 95% interval [-9.34, +37.69], 4/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.0839 vs 0.0510; mean wall seconds 551.8 vs 501.5. Median speed ratio 0.93x.
The fresh comparison contradicted the predicted direction.

Selected validation rates: 0.001 vs 0.0003. Training 2.389 h (14.60 estimated PFLOPs); pilot / confirmation job time 0.943 / 1.463 h.

**Decision for the next trial:** Previous verdict: candidate. Test whether four shared passes win at 144,000 block-steps, the next unused budget.

[Plan](round-17/plan.json) / [Selection](round-17/selection.json) / [Evidence](round-17/complete.json)

## Round 18: layers at 8 digits, 144,000 reference block-steps

Previous verdict: candidate. Test whether four shared passes win at 144,000 block-steps, the next unused budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 4 loops, 18,000 updates at batch 64.
- Candidate: 1,589,773 parameters, width 128, 8 blocks x 1 loops, 18,000 updates at batch 64.
- Prior direction: candidate.

Decision: **inconclusive**.
Hard test accuracy: 52.77% vs 56.60%. Gap +3.83 points, paired 95% interval [-17.58, +25.24], 3/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.2466 vs 0.1883; mean wall seconds 213.6 vs 194.3. Median speed ratio 0.96x.

Selected validation rates: 0.001 vs 0.0003. Training 0.934 h (5.47 estimated PFLOPs); pilot / confirmation job time 0.384 / 0.566 h.

**Decision for the next trial:** Previous verdict: inconclusive. Test whether four shared passes win at 96,000 block-steps, the next unused budget.

[Plan](round-18/plan.json) / [Selection](round-18/selection.json) / [Evidence](round-18/complete.json)

## Round 19: layers at 8 digits, 96,000 reference block-steps

Previous verdict: inconclusive. Test whether four shared passes win at 96,000 block-steps, the next unused budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 4 loops, 12,000 updates at batch 64.
- Candidate: 1,589,773 parameters, width 128, 8 blocks x 1 loops, 12,000 updates at batch 64.
- Prior direction: candidate.

Decision: **inconclusive**.
Hard test accuracy: 46.10% vs 56.08%. Gap +9.98 points, paired 95% interval [-37.03, +56.99], 3/5 positive. Learned: 4/5 vs 5/5. Hard loss 0.4060 vs 0.3207; mean wall seconds 117.0 vs 125.6. Median speed ratio 0.94x.

Selected validation rates: 0.001 vs 0.0003. Training 0.585 h (3.65 estimated PFLOPs); pilot / confirmation job time 0.264 / 0.337 h.

**Decision for the next trial:** Retire layers at 8 digits: two consecutive non-decisions. Start the next independent comparison at 288,000 block-steps.

[Plan](round-19/plan.json) / [Selection](round-19/selection.json) / [Evidence](round-19/complete.json)

## Round 20: loops at 8 digits, 288,000 reference block-steps

Retire layers at 8 digits: two consecutive non-decisions. Start the next independent comparison at 288,000 block-steps.

- Reference: 400,141 parameters, width 128, 2 blocks x 2 loops, 72,000 updates at batch 64.
- Candidate: 400,141 parameters, width 128, 2 blocks x 4 loops, 36,000 updates at batch 64.
- Prior direction: candidate.

Decision: **inconclusive**.
Hard test accuracy: 75.41% vs 78.98%. Gap +3.58 points, paired 95% interval [-43.97, +51.12], 2/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.1004 vs 0.0691; mean wall seconds 400.8 vs 338.1. Median speed ratio 1.09x.

Selected validation rates: 0.001 vs 0.0003. Training 1.838 h (10.96 estimated PFLOPs); pilot / confirmation job time 0.829 / 1.026 h.

**Decision for the next trial:** Previous verdict: inconclusive. Test whether four shared passes win at 336,000 block-steps, the next unused budget.

[Plan](round-20/plan.json) / [Selection](round-20/selection.json) / [Evidence](round-20/complete.json)

## Round 21: loops at 8 digits, 336,000 reference block-steps

Previous verdict: inconclusive. Test whether four shared passes win at 336,000 block-steps, the next unused budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 2 loops, 84,000 updates at batch 64.
- Candidate: 400,141 parameters, width 128, 2 blocks x 4 loops, 42,000 updates at batch 64.
- Prior direction: candidate.

Decision: **candidate**.
Hard test accuracy: 72.42% vs 82.08%. Gap +9.67 points, paired 95% interval [+2.95, +16.39], 5/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.1118 vs 0.0747; mean wall seconds 380.1 vs 350.5. Median speed ratio 1.08x.
The fresh comparison matched the predicted direction.

Selected validation rates: 0.0003 vs 0.0003. Training 1.813 h (12.78 estimated PFLOPs); pilot / confirmation job time 0.812 / 1.015 h.

**Decision for the next trial:** Previous verdict: candidate. Test whether four shared passes win at 240,000 block-steps, the next unused budget.

[Plan](round-21/plan.json) / [Selection](round-21/selection.json) / [Evidence](round-21/complete.json)

## Round 22: loops at 8 digits, 240,000 reference block-steps

Previous verdict: candidate. Test whether four shared passes win at 240,000 block-steps, the next unused budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 2 loops, 60,000 updates at batch 64.
- Candidate: 400,141 parameters, width 128, 2 blocks x 4 loops, 30,000 updates at batch 64.
- Prior direction: candidate.

Decision: **inconclusive**.
Hard test accuracy: 75.04% vs 66.79%. Gap -8.25 points, paired 95% interval [-22.51, +6.01], 2/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.1270 vs 0.1310; mean wall seconds 272.3 vs 251.5. Median speed ratio 1.08x.

Selected validation rates: 0.001 vs 0.001. Training 1.295 h (9.13 estimated PFLOPs); pilot / confirmation job time 0.580 / 0.727 h.

**Decision for the next trial:** Previous verdict: inconclusive. Test whether four shared passes win at 384,000 block-steps, the next unused budget.

[Plan](round-22/plan.json) / [Selection](round-22/selection.json) / [Evidence](round-22/complete.json)

## Round 23: loops at 8 digits, 384,000 reference block-steps

Previous verdict: inconclusive. Test whether four shared passes win at 384,000 block-steps, the next unused budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 2 loops, 96,000 updates at batch 64.
- Candidate: 400,141 parameters, width 128, 2 blocks x 4 loops, 48,000 updates at batch 64.
- Prior direction: candidate.

Decision: **candidate**.
Hard test accuracy: 72.22% vs 90.28%. Gap +18.06 points, paired 95% interval [-21.00, +57.12], 4/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.1540 vs 0.0430; mean wall seconds 436.1 vs 401.9. Median speed ratio 1.08x.
The fresh comparison matched the predicted direction.

Selected validation rates: 0.001 vs 0.0003. Training 2.080 h (14.61 estimated PFLOPs); pilot / confirmation job time 0.929 / 1.164 h.

**Decision for the next trial:** Previous verdict: candidate. Test whether four shared passes win at 192,000 block-steps, the next unused budget.

[Plan](round-23/plan.json) / [Selection](round-23/selection.json) / [Evidence](round-23/complete.json)

## Round 24: loops at 8 digits, 192,000 reference block-steps

Previous verdict: candidate. Test whether four shared passes win at 192,000 block-steps, the next unused budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 2 loops, 48,000 updates at batch 64.
- Candidate: 400,141 parameters, width 128, 2 blocks x 4 loops, 24,000 updates at batch 64.
- Prior direction: candidate.

Decision: **inconclusive**.
Hard test accuracy: 80.70% vs 71.03%. Gap -9.67 points, paired 95% interval [-35.96, +16.63], 2/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.0990 vs 0.1320; mean wall seconds 221.2 vs 203.7. Median speed ratio 1.09x.

Selected validation rates: 0.0003 vs 0.0003. Training 1.049 h (7.30 estimated PFLOPs); pilot / confirmation job time 0.472 / 0.590 h.

**Decision for the next trial:** Previous verdict: inconclusive. Test whether four shared passes win at 144,000 block-steps, the next unused budget.

[Plan](round-24/plan.json) / [Selection](round-24/selection.json) / [Evidence](round-24/complete.json)

## Round 25: loops at 8 digits, 144,000 reference block-steps

Previous verdict: inconclusive. Test whether four shared passes win at 144,000 block-steps, the next unused budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 2 loops, 36,000 updates at batch 64.
- Candidate: 400,141 parameters, width 128, 2 blocks x 4 loops, 18,000 updates at batch 64.
- Prior direction: candidate.

Decision: **reference**.
Hard test accuracy: 65.03% vs 56.42%. Gap -8.61 points, paired 95% interval [-17.00, -0.22], 0/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.1390 vs 0.2377; mean wall seconds 166.4 vs 155.6. Median speed ratio 1.08x.
The fresh comparison contradicted the predicted direction.

Selected validation rates: 0.0003 vs 0.0003. Training 0.790 h (5.48 estimated PFLOPs); pilot / confirmation job time 0.355 / 0.447 h.

**Decision for the next trial:** Previous verdict: reference. Test whether four shared passes win at 96,000 block-steps, the next unused budget.

[Plan](round-25/plan.json) / [Selection](round-25/selection.json) / [Evidence](round-25/complete.json)

## Round 26: loops at 8 digits, 96,000 reference block-steps

Previous verdict: reference. Test whether four shared passes win at 96,000 block-steps, the next unused budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 2 loops, 24,000 updates at batch 64.
- Candidate: 400,141 parameters, width 128, 2 blocks x 4 loops, 12,000 updates at batch 64.
- Prior direction: reference.

Decision: **learning-limited**.
Hard test accuracy: 40.70% vs 29.78%. Gap -10.92 points, paired 95% interval [-36.04, +14.19], 1/5 positive. Learned: 3/5 vs 3/5. Hard loss 0.3903 vs 0.6133; mean wall seconds 109.5 vs 101.2. Median speed ratio 1.08x.

Selected validation rates: 0.001 vs 0.001. Training 0.518 h (3.65 estimated PFLOPs); pilot / confirmation job time 0.237 / 0.293 h.

**Decision for the next trial:** Retire loops at 8 digits: all registered budgets examined. Start the next independent comparison at 288,000 block-steps.

[Plan](round-26/plan.json) / [Selection](round-26/selection.json) / [Evidence](round-26/complete.json)

## Round 27: width at 12 digits, 288,000 reference block-steps

Retire loops at 8 digits: all registered budgets examined. Start the next independent comparison at 288,000 block-steps.

- Reference: 400,141 parameters, width 128, 2 blocks x 4 loops, 36,000 updates at batch 64.
- Candidate: 1,586,701 parameters, width 256, 2 blocks x 1 loops, 36,000 updates at batch 64.
- Prior direction: reference.

Decision: **reference**.
Hard test accuracy: 57.74% vs 17.89%. Gap -39.86 points, paired 95% interval [-66.80, -12.91], 0/5 positive. Learned: 5/5 vs 4/5. Hard loss 0.2218 vs 0.4504; mean wall seconds 401.7 vs 272.8. Median speed ratio 1.42x.
The fresh comparison matched the predicted direction.

Selected validation rates: 0.0003 vs 0.0003. Training 1.608 h (15.87 estimated PFLOPs); pilot / confirmation job time 0.689 / 0.937 h.

**Decision for the next trial:** Previous verdict: reference. Test whether four shared passes win at 240,000 block-steps, the next unused budget.

[Plan](round-27/plan.json) / [Selection](round-27/selection.json) / [Evidence](round-27/complete.json)

## Round 28: width at 12 digits, 240,000 reference block-steps

Previous verdict: reference. Test whether four shared passes win at 240,000 block-steps, the next unused budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 4 loops, 30,000 updates at batch 64.
- Candidate: 1,586,701 parameters, width 256, 2 blocks x 1 loops, 30,000 updates at batch 64.
- Prior direction: reference.

Decision: **learning-limited**.
Hard test accuracy: 52.92% vs 10.29%. Gap -42.63 points, paired 95% interval [-76.83, -8.44], 0/5 positive. Learned: 5/5 vs 3/5. Hard loss 0.2209 vs 0.8688; mean wall seconds 402.3 vs 276.7. Median speed ratio 1.46x.

Selected validation rates: 0.001 vs 0.0001. Training 1.661 h (13.22 estimated PFLOPs); pilot / confirmation job time 0.740 / 0.943 h.

**Decision for the next trial:** Previous verdict: learning-limited. Test whether four shared passes win at 336,000 block-steps, the next unused budget.

[Plan](round-28/plan.json) / [Selection](round-28/selection.json) / [Evidence](round-28/complete.json)

## Round 29: width at 12 digits, 336,000 reference block-steps

Previous verdict: learning-limited. Test whether four shared passes win at 336,000 block-steps, the next unused budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 4 loops, 42,000 updates at batch 64.
- Candidate: 1,586,701 parameters, width 256, 2 blocks x 1 loops, 42,000 updates at batch 64.
- Prior direction: reference.

Decision: **reference**.
Hard test accuracy: 67.20% vs 20.97%. Gap -46.23 points, paired 95% interval [-60.94, -31.52], 0/5 positive. Learned: 5/5 vs 4/5. Hard loss 0.1582 vs 0.4883; mean wall seconds 562.9 vs 391.9. Median speed ratio 1.44x.
The fresh comparison matched the predicted direction.

Selected validation rates: 0.001 vs 0.0003. Training 2.363 h (18.51 estimated PFLOPs); pilot / confirmation job time 1.059 / 1.326 h.

**Decision for the next trial:** Previous verdict: reference. Test whether four shared passes win at 192,000 block-steps, the next unused budget.

[Plan](round-29/plan.json) / [Selection](round-29/selection.json) / [Evidence](round-29/complete.json)

## Round 30: width at 12 digits, 192,000 reference block-steps

Previous verdict: reference. Test whether four shared passes win at 192,000 block-steps, the next unused budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 4 loops, 24,000 updates at batch 64.
- Candidate: 1,586,701 parameters, width 256, 2 blocks x 1 loops, 24,000 updates at batch 64.
- Prior direction: reference.

Decision: **learning-limited**.
Hard test accuracy: 23.43% vs 21.47%. Gap -1.96 points, paired 95% interval [-18.71, +14.79], 1/5 positive. Learned: 3/5 vs 4/5. Hard loss 0.4114 vs 0.3468; mean wall seconds 289.6 vs 195.2. Median speed ratio 1.49x.

Selected validation rates: 0.001 vs 0.0003. Training 1.215 h (10.58 estimated PFLOPs); pilot / confirmation job time 0.559 / 0.673 h.

**Decision for the next trial:** Previous verdict: learning-limited. Test whether four shared passes win at 384,000 block-steps, the next unused budget.

[Plan](round-30/plan.json) / [Selection](round-30/selection.json) / [Evidence](round-30/complete.json)

## Round 31: width at 12 digits, 384,000 reference block-steps

Previous verdict: learning-limited. Test whether four shared passes win at 384,000 block-steps, the next unused budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 4 loops, 48,000 updates at batch 64.
- Candidate: 1,586,701 parameters, width 256, 2 blocks x 1 loops, 48,000 updates at batch 64.
- Prior direction: reference.

Decision: **reference**.
Hard test accuracy: 57.15% vs 23.86%. Gap -33.29 points, paired 95% interval [-46.93, -19.65], 0/5 positive. Learned: 5/5 vs 4/5. Hard loss 0.2126 vs 0.3080; mean wall seconds 577.1 vs 398.3. Median speed ratio 1.45x.
The fresh comparison matched the predicted direction.

Selected validation rates: 0.0003 vs 0.0003. Training 2.419 h (21.16 estimated PFLOPs); pilot / confirmation job time 1.082 / 1.355 h.

**Decision for the next trial:** Previous verdict: reference. Test whether four shared passes win at 144,000 block-steps, the next unused budget.

[Plan](round-31/plan.json) / [Selection](round-31/selection.json) / [Evidence](round-31/complete.json)

## Round 32: width at 12 digits, 144,000 reference block-steps

Previous verdict: reference. Test whether four shared passes win at 144,000 block-steps, the next unused budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 4 loops, 18,000 updates at batch 64.
- Candidate: 1,586,701 parameters, width 256, 2 blocks x 1 loops, 18,000 updates at batch 64.
- Prior direction: reference.

Decision: **learning-limited**.
Hard test accuracy: 18.31% vs 11.53%. Gap -6.79 points, paired 95% interval [-46.61, +33.04], 3/5 positive. Learned: 2/5 vs 3/5. Hard loss 0.7341 vs 0.8451; mean wall seconds 215.2 vs 140.2. Median speed ratio 1.54x.

Selected validation rates: 0.001 vs 0.0003. Training 0.860 h (7.93 estimated PFLOPs); pilot / confirmation job time 0.383 / 0.494 h.

**Decision for the next trial:** Retire width at 12 digits: no unused budget in the informative direction. Start the next independent comparison at 288,000 block-steps.

[Plan](round-32/plan.json) / [Selection](round-32/selection.json) / [Evidence](round-32/complete.json)

## Round 33: layers at 12 digits, 288,000 reference block-steps

Retire width at 12 digits: no unused budget in the informative direction. Start the next independent comparison at 288,000 block-steps.

- Reference: 400,141 parameters, width 128, 2 blocks x 4 loops, 36,000 updates at batch 64.
- Candidate: 1,589,773 parameters, width 128, 8 blocks x 1 loops, 36,000 updates at batch 64.
- Prior direction: candidate.

Decision: **inconclusive**.
Hard test accuracy: 57.79% vs 59.76%. Gap +1.96 points, paired 95% interval [-57.20, +61.13], 2/5 positive. Learned: 4/5 vs 5/5. Hard loss 0.3229 vs 0.1503; mean wall seconds 421.0 vs 468.9. Median speed ratio 0.92x.

Selected validation rates: 0.0003 vs 0.0003. Training 2.171 h (16.06 estimated PFLOPs); pilot / confirmation job time 0.956 / 1.236 h.

**Decision for the next trial:** Previous verdict: inconclusive. Test whether four shared passes win at 336,000 block-steps, the next unused budget.

[Plan](round-33/plan.json) / [Selection](round-33/selection.json) / [Evidence](round-33/complete.json)

## Round 34: layers at 12 digits, 336,000 reference block-steps

Previous verdict: inconclusive. Test whether four shared passes win at 336,000 block-steps, the next unused budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 4 loops, 42,000 updates at batch 64.
- Candidate: 1,589,773 parameters, width 128, 8 blocks x 1 loops, 42,000 updates at batch 64.
- Prior direction: candidate.

Decision: **candidate**.
Hard test accuracy: 41.96% vs 50.25%. Gap +8.29 points, paired 95% interval [-18.63, +35.22], 4/5 positive. Learned: 4/5 vs 5/5. Hard loss 0.3501 vs 0.2029; mean wall seconds 482.4 vs 576.9. Median speed ratio 0.96x.

[One-time recovery](round-34/recovery.json): 17 trials retained. The final seed restarted from initialization after a wall timeout. The original 8,400 interrupted updates are additional to the job totals below.
The fresh comparison matched the predicted direction.

Selected validation rates: 0.001 vs 0.0003. Training 2.836 h (18.73 estimated PFLOPs); pilot / confirmation job time 1.393 / 1.471 h.

**Decision for the next trial:** Previous verdict: candidate. Test whether four shared passes win at 384,000 block-steps, the next unused budget.

[Plan](round-34/plan.json) / [Selection](round-34/selection.json) / [Evidence](round-34/complete.json)

## Round 35: layers at 12 digits, 384,000 reference block-steps

Previous verdict: candidate. Test whether four shared passes win at 384,000 block-steps, the next unused budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 4 loops, 48,000 updates at batch 64.
- Candidate: 1,589,773 parameters, width 128, 8 blocks x 1 loops, 48,000 updates at batch 64.
- Prior direction: candidate.

Decision: **inconclusive**.
Hard test accuracy: 56.16% vs 67.89%. Gap +11.72 points, paired 95% interval [-21.35, +44.79], 3/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.2463 vs 0.1205; mean wall seconds 630.9 vs 716.4. Median speed ratio 0.93x.

Deferred after 15 completed trials. A second admission verified the prefix and ran only unstarted work.

Selected validation rates: 0.001 vs 0.0003. Training 3.223 h (21.41 estimated PFLOPs); pilot / confirmation job time 1.373 / 1.871 h.

**Decision for the next trial:** Previous verdict: inconclusive. Test whether four shared passes win at 240,000 block-steps, the next unused budget.

[Plan](round-35/plan.json) / [Selection](round-35/selection.json) / [Evidence](round-35/complete.json)

## Round 36: layers at 12 digits, 240,000 reference block-steps

Previous verdict: inconclusive. Test whether four shared passes win at 240,000 block-steps, the next unused budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 4 loops, 30,000 updates at batch 64.
- Candidate: 1,589,773 parameters, width 128, 8 blocks x 1 loops, 30,000 updates at batch 64.
- Prior direction: candidate.

Decision: **inconclusive**.
Hard test accuracy: 49.51% vs 45.38%. Gap -4.14 points, paired 95% interval [-28.34, +20.07], 3/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.2832 vs 0.3078; mean wall seconds 423.1 vs 431.6. Median speed ratio 0.97x.

Selected validation rates: 0.0003 vs 0.0003. Training 2.104 h (13.38 estimated PFLOPs); pilot / confirmation job time 0.942 / 1.187 h.

**Decision for the next trial:** Retire layers at 12 digits: two consecutive non-decisions. Start the next independent comparison at 288,000 block-steps.

[Plan](round-36/plan.json) / [Selection](round-36/selection.json) / [Evidence](round-36/complete.json)

## Round 37: loops at 12 digits, 288,000 reference block-steps

Retire layers at 12 digits: two consecutive non-decisions. Start the next independent comparison at 288,000 block-steps.

- Reference: 400,141 parameters, width 128, 2 blocks x 2 loops, 72,000 updates at batch 64.
- Candidate: 400,141 parameters, width 128, 2 blocks x 4 loops, 36,000 updates at batch 64.
- Prior direction: reference.

Decision: **inconclusive**.
Hard test accuracy: 45.90% vs 45.83%. Gap -0.06 points, paired 95% interval [-24.09, +23.96], 3/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.2209 vs 0.2416; mean wall seconds 444.6 vs 418.7. Median speed ratio 1.07x.

Selected validation rates: 0.001 vs 0.0003. Training 2.156 h (16.06 estimated PFLOPs); pilot / confirmation job time 0.971 / 1.199 h.

**Decision for the next trial:** Previous verdict: inconclusive. Test whether four shared passes win at 336,000 block-steps, the next unused budget.

[Plan](round-37/plan.json) / [Selection](round-37/selection.json) / [Evidence](round-37/complete.json)

## Round 38: loops at 12 digits, 336,000 reference block-steps

Previous verdict: inconclusive. Test whether four shared passes win at 336,000 block-steps, the next unused budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 2 loops, 84,000 updates at batch 64.
- Candidate: 400,141 parameters, width 128, 2 blocks x 4 loops, 42,000 updates at batch 64.
- Prior direction: reference.

Decision: **inconclusive**.
Hard test accuracy: 57.02% vs 60.73%. Gap +3.71 points, paired 95% interval [-18.24, +25.67], 3/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.2385 vs 0.1596; mean wall seconds 520.8 vs 488.9. Median speed ratio 1.06x.

Selected validation rates: 0.001 vs 0.0003. Training 2.503 h (18.74 estimated PFLOPs); pilot / confirmation job time 1.115 / 1.402 h.

**Decision for the next trial:** Retire loops at 12 digits: two consecutive non-decisions. No registered research lines remain. Stop for review.

[Plan](round-38/plan.json) / [Selection](round-38/selection.json) / [Evidence](round-38/complete.json)

## Next decision

Retire loops at 12 digits: two consecutive non-decisions. No registered research lines remain. Stop for review.
