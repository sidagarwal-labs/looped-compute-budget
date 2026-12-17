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

## Next decision

No demonstrated benefit from untying; retain shared layers. Compare this model with a wider two-layer model at similar compute.

Next comparison: width, 8 digits, 288,000 reference block-steps.
