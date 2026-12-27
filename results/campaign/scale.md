# Loop placement and scale

Each comparison was chosen from prior evidence. Results are conditional on the registered training recipes; no scaling law is assumed. Gaps are candidate minus reference.

[Prior results](factory.md) / [Registration](scale.json) / [Policy](../../docs/scaling-campaign.md#placement-and-scale) / [Feedback](https://github.com/sidagarwal-labs/portfolio/issues/177)

1 of 42 new starts used. Primary: lower held-out hard loss in nats per output token. Accuracy is secondary. Paired intervals are unadjusted. Wall time excludes resource waits and separate scoring.

## Round 39: Late vs. middle reuse at 8 digits, 192,000 reference block-steps

Depth helped against width, but sharing alone was mixed. Isolate location. Late vs. middle reuse on 8 digits.

- Reference: late `ABCDCDCD`, width 128, 796,685 parameters, 24,000 updates, 1,536,000 draws (online uniform), 0.406 PFLOPs.
- Candidate: middle `ABCBCBCD`, width 128, 796,685 parameters, 24,000 updates, 1,536,000 draws (online uniform), 0.406 PFLOPs.
- Prior direction: candidate.

Decision: **inconclusive**.
Loss gap +0.0709, paired 95% interval [-0.1262, +0.2680], candidate lower in 2/5 pairs.
Hard test accuracy: 92.12% vs 83.18%. Gap -8.93 points, paired 95% interval [-30.37, +12.50], 1/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.0307 vs 0.1016; mean wall seconds 223.8 vs 223.8. Median speed ratio 1.00x.
Reference, common cascades 2-7: 92.12% accuracy, 0.0307 loss.
Candidate, common cascades 2-7: 83.18% accuracy, 0.1016 loss.

Selected validation rates: 0.0003 vs 0.0003. Training 1.109 h (7.30 estimated PFLOPs); pilot / confirmation job time 0.500 / 0.622 h.

**Decision for the next trial:** Finish the four-layout panel on the same seeds before adapting. Whole-stack vs. early reuse on 8 digits.

[Plan](round-39/plan.json) / [Selection](round-39/selection.json) / [Evidence](round-39/complete.json)

## Next decision

Finish the four-layout panel on the same seeds before adapting. Whole-stack vs. early reuse on 8 digits.

Next comparison: edges, 8 digits, 192,000 reference block-steps.
