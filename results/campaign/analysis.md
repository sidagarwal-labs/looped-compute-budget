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

## Next decision

4 loops won. Compare tied and untied layers at the same applied depth and updates.

Next comparison: layers, 8 digits, 288,000 reference block-steps.
