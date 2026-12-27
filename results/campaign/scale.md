# Loop placement and scale

Each comparison was chosen from prior evidence. Results are conditional on the registered training recipes; no scaling law is assumed. Gaps are candidate minus reference.

[Prior results](factory.md) / [Registration](scale.json) / [Policy](../../docs/scaling-campaign.md#placement-and-scale) / [Feedback](https://github.com/sidagarwal-labs/portfolio/issues/177)

3 of 42 new starts used. Primary: lower held-out hard loss in nats per output token. Accuracy is secondary. Paired intervals are unadjusted. Wall time excludes resource waits and separate scoring.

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

## Round 40: Whole-stack vs. early reuse at 8 digits, 192,000 reference block-steps

Finish the four-layout panel on the same seeds before adapting. Whole-stack vs. early reuse on 8 digits.

- Reference: whole `ABCDABCD`, width 128, 796,685 parameters, 24,000 updates, 1,536,000 draws (online uniform), 0.406 PFLOPs.
- Candidate: early `ABABABCD`, width 128, 796,685 parameters, 24,000 updates, 1,536,000 draws (online uniform), 0.406 PFLOPs.
- Prior direction: no directional prediction.

Decision: **inconclusive**.
Loss gap +0.0012, paired 95% interval [-0.1186, +0.1210], candidate lower in 3/5 pairs.
Hard test accuracy: 74.66% vs 66.67%. Gap -7.98 points, paired 95% interval [-34.76, +18.80], 2/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.1341 vs 0.1352; mean wall seconds 223.9 vs 224.6. Median speed ratio 1.00x.
Reference, common cascades 2-7: 74.66% accuracy, 0.1341 loss.
Candidate, common cascades 2-7: 66.67% accuracy, 0.1352 loss.

Selected validation rates: 0.001 vs 0.0003. Training 1.108 h (7.30 estimated PFLOPs); pilot / confirmation job time 0.498 / 0.623 h.

**Decision for the next trial:** Previous verdict: inconclusive. Move to an unused control. 262,144 vs. 1,048,576 unique training pairs on 8 digits.

Exploratory paired loss differences vs. Round 39 (same seeds and test sample):
- Middle minus whole: -0.0325 [-0.1479, +0.0830].
- Middle minus early: -0.0336 [-0.2234, +0.1561].

[Plan](round-40/plan.json) / [Selection](round-40/selection.json) / [Evidence](round-40/complete.json)

## Round 41: 262,144 vs. 1,048,576 unique training pairs at 8 digits, 192,000 reference block-steps

Previous verdict: inconclusive. Move to an unused control. 262,144 vs. 1,048,576 unique training pairs on 8 digits.

- Reference: middle `ABCBCBCD`, width 128, 796,685 parameters, 24,000 updates, 1,536,000 draws (pool of 262,144), 0.406 PFLOPs.
- Candidate: middle `ABCBCBCD`, width 128, 796,685 parameters, 24,000 updates, 1,536,000 draws (pool of 1,048,576), 0.406 PFLOPs.
- Prior direction: candidate.

Decision: **inconclusive**.
Loss gap +0.0114, paired 95% interval [-0.0447, +0.0676], candidate lower in 3/5 pairs.
Hard test accuracy: 77.74% vs 73.46%. Gap -4.28 points, paired 95% interval [-12.73, +4.16], 2/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.1025 vs 0.1139; mean wall seconds 228.6 vs 237.2. Median speed ratio 0.96x.
Reference, common cascades 2-7: 77.74% accuracy, 0.1025 loss; mean distinct pairs seen 261,408.
Candidate, common cascades 2-7: 73.46% accuracy, 0.1139 loss; mean distinct pairs seen 806,027.

Selected validation rates: 0.001 vs 0.0003. Training 1.110 h (7.30 estimated PFLOPs); pilot / confirmation job time 0.517 / 0.647 h.

**Decision for the next trial:** Previous verdict: inconclusive. Move to an unused control. Width 128 vs. 192 at equal updates on 8 digits.

[Plan](round-41/plan.json) / [Selection](round-41/selection.json) / [Evidence](round-41/complete.json)

## Next decision

Previous verdict: inconclusive. Move to an unused control. Width 128 vs. 192 at equal updates on 8 digits.

Next comparison: capacity, 8 digits, 192,000 reference block-steps.
