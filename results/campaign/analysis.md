# Local scaling campaign

Each comparison was chosen from prior evidence. Results are conditional on the registered training recipes; no scaling law is assumed. Gaps are candidate minus reference.

Starting evidence: Experiment 12 four minus two loops at 768k: +4.03 points (inconclusive). Experiment 13 retained batch 64 for the transfer decision.

## Round 1: loops at 8 digits, 288,000 reference block-steps

No clear 768k winner; probe an untested intermediate budget.

- Reference: 400,141 parameters, width 128, 2 blocks x 2 loops, 72,000 updates at batch 64.
- Candidate: 400,141 parameters, width 128, 2 blocks x 4 loops, 36,000 updates at batch 64.
- Prior direction: no directional prediction.

Decision: **candidate**.
Hard test accuracy: 72.31% vs 84.05%. Gap +11.74 points, paired 95% interval [-8.26, +31.74], 4/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.1383 vs 0.0528; mean wall seconds 330.3 vs 305.4. Median speed ratio 1.09x.
[Plan](round-01/plan.json) / [Selection](round-01/selection.json) / [Evidence](round-01/complete.json)

## Round 2: layers at 8 digits, 288,000 reference block-steps

4 loops won. Compare tied and untied layers at the same applied depth and updates.

- Reference: 400,141 parameters, width 128, 2 blocks x 4 loops, 36,000 updates at batch 64.
- Candidate: 1,589,773 parameters, width 128, 8 blocks x 1 loops, 36,000 updates at batch 64.
- Prior direction: no directional prediction.

Decision: **inconclusive**.
Hard test accuracy: 78.61% vs 79.47%. Gap +0.87 points, paired 95% interval [-31.69, +33.43], 2/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.0942 vs 0.0751; mean wall seconds 358.3 vs 384.4. Median speed ratio 0.94x.
[Plan](round-02/plan.json) / [Selection](round-02/selection.json) / [Evidence](round-02/complete.json)

## Round 3: width at 8 digits, 288,000 reference block-steps

No demonstrated benefit from untying; retain shared layers. Compare this model with a wider two-layer model at similar compute.

- Reference: 400,141 parameters, width 128, 2 blocks x 4 loops, 36,000 updates at batch 64.
- Candidate: 1,586,701 parameters, width 256, 2 blocks x 1 loops, 36,000 updates at batch 64.
- Prior direction: no directional prediction.

Decision: **reference**.
Hard test accuracy: 76.17% vs 38.16%. Gap -38.01 points, paired 95% interval [-57.49, -18.53], 0/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.0920 vs 0.2628; mean wall seconds 304.4 vs 179.4. Median speed ratio 1.67x.
[Plan](round-03/plan.json) / [Selection](round-03/selection.json) / [Evidence](round-03/complete.json)

## Round 4: loops at 8 digits, 240,000 reference block-steps

Four loops won. Probe the next unused loop comparison at 8 digits and 240,000 block-steps.

- Reference: 400,141 parameters, width 128, 2 blocks x 2 loops, 60,000 updates at batch 64.
- Candidate: 400,141 parameters, width 128, 2 blocks x 4 loops, 30,000 updates at batch 64.
- Prior direction: candidate.

Decision: **inconclusive**.
Hard test accuracy: 69.41% vs 59.85%. Gap -9.56 points, paired 95% interval [-28.25, +9.13], 2/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.1090 vs 0.1985; mean wall seconds 271.1 vs 249.9. Median speed ratio 1.08x.
[Plan](round-04/plan.json) / [Selection](round-04/selection.json) / [Evidence](round-04/complete.json)

## Round 5: layers at 8 digits, 240,000 reference block-steps

No clear winner; retain the two-loop control. Compare tied and untied layers at the same applied depth and updates.

- Reference: 400,141 parameters, width 128, 2 blocks x 2 loops, 60,000 updates at batch 64.
- Candidate: 796,685 parameters, width 128, 4 blocks x 1 loops, 60,000 updates at batch 64.
- Prior direction: no directional prediction.

Decision: **inconclusive**.
Hard test accuracy: 78.77% vs 77.61%. Gap -1.16 points, paired 95% interval [-52.53, +50.22], 2/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.0846 vs 0.1222; mean wall seconds 271.9 vs 282.5. Median speed ratio 0.96x.
[Plan](round-05/plan.json) / [Selection](round-05/selection.json) / [Evidence](round-05/complete.json)

## Next decision

Two consecutive comparisons without a reliable decision. Stop for review.
