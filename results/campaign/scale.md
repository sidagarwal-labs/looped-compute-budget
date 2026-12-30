# Loop placement and scale

Each comparison was chosen from prior evidence. Results are conditional on the registered training recipes; no scaling law is assumed. Gaps are candidate minus reference.

[Prior results](factory.md) / [Registration](scale.json) / [Policy](../../docs/scaling-campaign.md#placement-and-scale) / [Feedback](https://github.com/sidagarwal-labs/portfolio/issues/177)

34 of 42 new starts used. Primary: lower held-out hard loss in nats per output token. Accuracy is secondary. Paired intervals are unadjusted. Wall time excludes resource waits and separate scoring.

[Compute to 95%](../../docs/scaling-campaign.md#h20-compute-to-95) ([handoff](c95.json)) uses repeated validation crossings for its decisions, not final test loss. All other comparisons retain the original rule.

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

## Round 42: Width 128 vs. 192 at equal updates at 8 digits, 192,000 reference block-steps

Previous verdict: inconclusive. Move to an unused control. Width 128 vs. 192 at equal updates on 8 digits.

- Reference: middle `ABCBCBCD`, width 128, 796,685 parameters, 24,000 updates, 1,536,000 draws (online uniform), 0.406 PFLOPs.
- Candidate: middle `ABCBCBCD`, width 192, 1,784,845 parameters, 24,000 updates, 1,536,000 draws (online uniform), 0.902 PFLOPs.
- Prior direction: candidate.

Decision: **inconclusive**.
Loss gap -0.0406, paired 95% interval [-0.1253, +0.0440], candidate lower in 3/5 pairs.
Hard test accuracy: 60.56% vs 71.98%. Gap +11.42 points, paired 95% interval [-12.38, +35.21], 3/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.1641 vs 0.1234; mean wall seconds 208.9 vs 349.0. Median speed ratio 0.60x.
Reference, common cascades 2-7: 60.56% accuracy, 0.1641 loss.
Candidate, common cascades 2-7: 71.98% accuracy, 0.1234 loss.

Selected validation rates: 0.0003 vs 0.0003. Training 1.383 h (11.77 estimated PFLOPs); pilot / confirmation job time 0.622 / 0.775 h.

**Decision for the next trial:** Previous verdict: inconclusive. Move to an unused control. More training draws at fixed model size on 8 digits.

[Plan](round-42/plan.json) / [Selection](round-42/selection.json) / [Evidence](round-42/complete.json)

## Round 43: More training draws at fixed model size at 8 digits, 192,000 reference block-steps

Previous verdict: inconclusive. Move to an unused control. More training draws at fixed model size on 8 digits.

- Reference: middle `ABCBCBCD`, width 128, 796,685 parameters, 24,000 updates, 1,536,000 draws (online uniform), 0.406 PFLOPs.
- Candidate: middle `ABCBCBCD`, width 128, 796,685 parameters, 48,000 updates, 3,072,000 draws (online uniform), 0.811 PFLOPs.
- Prior direction: candidate.

Decision: **inconclusive**.
Loss gap -0.0380, paired 95% interval [-0.2089, +0.1329], candidate lower in 2/5 pairs.
Hard test accuracy: 73.03% vs 80.69%. Gap +7.67 points, paired 95% interval [-20.41, +35.75], 2/5 positive. Learned: 4/5 vs 5/5. Hard loss 0.1261 vs 0.0882; mean wall seconds 209.8 vs 417.3. Median speed ratio 0.50x.
Reference, common cascades 2-7: 73.03% accuracy, 0.1261 loss.
Candidate, common cascades 2-7: 80.69% accuracy, 0.0882 loss.

Selected validation rates: 0.001 vs 0.001. Training 1.560 h (10.95 estimated PFLOPs); pilot / confirmation job time 0.701 / 0.871 h.

**Decision for the next trial:** Previous verdict: inconclusive. Move to an unused control. Uniform vs. 25% hard-cascade training on 8 digits.

[Plan](round-43/plan.json) / [Selection](round-43/selection.json) / [Evidence](round-43/complete.json)

## Round 44: Uniform vs. 25% hard-cascade training at 8 digits, 192,000 reference block-steps

Previous verdict: inconclusive. Move to an unused control. Uniform vs. 25% hard-cascade training on 8 digits.

- Reference: middle `ABCBCBCD`, width 128, 796,685 parameters, 24,000 updates, 1,536,000 draws (online uniform), 0.406 PFLOPs.
- Candidate: middle `ABCBCBCD`, width 128, 796,685 parameters, 24,000 updates, 1,536,000 draws (25% hard mix), 0.406 PFLOPs.
- Prior direction: candidate.

Decision: **candidate**.
Loss gap -0.3628, paired 95% interval [-0.9941, +0.2684], candidate lower in 5/5 pairs.
Hard test accuracy: 59.93% vs 100.00%. Gap +40.07 points, paired 95% interval [-1.49, +81.63], 5/5 positive. Learned: 4/5 vs 5/5. Hard loss 0.3628 vs 0.0000; mean wall seconds 209.0 vs 208.8. Median speed ratio 1.00x.
Reference, common cascades 2-7: 59.93% accuracy, 0.3628 loss.
Candidate, common cascades 2-7: 100.00% accuracy, 0.0000 loss.
The fresh comparison matched the predicted direction.

Selected validation rates: 0.0003 vs 0.001. Training 1.033 h (7.30 estimated PFLOPs); pilot / confirmation job time 0.464 / 0.580 h.

**Decision for the next trial:** The intervention reduced loss. Test its next scale or transfer. Late vs. middle with hard-cascade training on 8 digits.

[Plan](round-44/plan.json) / [Selection](round-44/selection.json) / [Evidence](round-44/complete.json)

## Round 45: Late vs. middle with hard-cascade training at 8 digits, 192,000 reference block-steps

The intervention reduced loss. Test its next scale or transfer. Late vs. middle with hard-cascade training on 8 digits.

- Reference: late `ABCDCDCD`, width 128, 796,685 parameters, 24,000 updates, 1,536,000 draws (25% hard mix), 0.406 PFLOPs.
- Candidate: middle `ABCBCBCD`, width 128, 796,685 parameters, 24,000 updates, 1,536,000 draws (25% hard mix), 0.406 PFLOPs.
- Prior direction: candidate.

Decision: **ceiling**.
Validation screen only; no held-out claim.

Selected validation rates: 0.0003 vs 0.001. Training 0.460 h (3.24 estimated PFLOPs); pilot / confirmation job time 0.465 / 0.000 h.

**Decision for the next trial:** Both arms saturated. Increase the dependency length. Late vs. middle reuse on 12 digits.

[Plan](round-45/plan.json) / [Selection](round-45/selection.json) / [Evidence](round-45/complete.json)

## Round 46: Late vs. middle reuse at 12 digits, 240,000 reference block-steps

Both arms saturated. Increase the dependency length. Late vs. middle reuse on 12 digits.

- Reference: late `ABCDCDCD`, width 128, 796,685 parameters, 30,000 updates, 1,920,000 draws (online uniform), 0.743 PFLOPs.
- Candidate: middle `ABCBCBCD`, width 128, 796,685 parameters, 30,000 updates, 1,920,000 draws (online uniform), 0.743 PFLOPs.
- Prior direction: candidate.

Decision: **reference**.
Loss gap +0.1017, paired 95% interval [+0.0023, +0.2011], candidate lower in 1/5 pairs.
Hard test accuracy: 65.89% vs 53.60%. Gap -12.29 points, paired 95% interval [-40.77, +16.19], 1/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.1352 vs 0.2369; mean wall seconds 337.1 vs 339.9. Median speed ratio 1.00x.
Reference, common cascades 2-7: 83.58% accuracy, 0.0437 loss.
Candidate, common cascades 2-7: 72.03% accuracy, 0.0965 loss.
The fresh comparison contradicted the predicted direction.

Selected validation rates: 0.001 vs 0.001. Training 1.667 h (13.38 estimated PFLOPs); pilot / confirmation job time 0.742 / 0.940 h.

**Decision for the next trial:** Finish the four-layout panel on the same seeds before adapting. Whole-stack vs. early reuse on 12 digits.

[Plan](round-46/plan.json) / [Selection](round-46/selection.json) / [Evidence](round-46/complete.json)

## Round 47: Whole-stack vs. early reuse at 12 digits, 240,000 reference block-steps

Finish the four-layout panel on the same seeds before adapting. Whole-stack vs. early reuse on 12 digits.

- Reference: whole `ABCDABCD`, width 128, 796,685 parameters, 30,000 updates, 1,920,000 draws (online uniform), 0.743 PFLOPs.
- Candidate: early `ABABABCD`, width 128, 796,685 parameters, 30,000 updates, 1,920,000 draws (online uniform), 0.743 PFLOPs.
- Prior direction: no directional prediction.

Decision: **inconclusive**.
Loss gap -0.0125, paired 95% interval [-0.2133, +0.1883], candidate lower in 3/5 pairs.
Hard test accuracy: 38.24% vs 41.12%. Gap +2.88 points, paired 95% interval [-32.93, +38.69], 3/5 positive. Learned: 5/5 vs 4/5. Hard loss 0.3231 vs 0.3106; mean wall seconds 342.4 vs 339.5. Median speed ratio 1.00x.
Reference, common cascades 2-7: 57.07% accuracy, 0.1414 loss.
Candidate, common cascades 2-7: 57.46% accuracy, 0.1409 loss.

Selected validation rates: 0.001 vs 0.001. Training 1.679 h (13.38 estimated PFLOPs); pilot / confirmation job time 0.748 / 0.947 h.

**Decision for the next trial:** Measure carry-chain efficiency at fixed 25% hard sampling. Compute to 95%: three vs. five middle passes on 8 digits.

Exploratory paired loss differences vs. Round 46 (same seeds and test sample):
- Middle minus whole: -0.0862 [-0.1682, -0.0043].
- Middle minus early: -0.0737 [-0.2987, +0.1512].

[Plan](round-47/plan.json) / [Selection](round-47/selection.json) / [Evidence](round-47/complete.json)

## Round 48: Compute to 95%: three vs. five middle passes at 8 digits, 192,000 reference block-steps

Measure carry-chain efficiency at fixed 25% hard sampling. Compute to 95%: three vs. five middle passes on 8 digits.

- Reference: middle `ABCBCBCD`, width 128, 796,685 parameters, 24,000 updates, 1,536,000 draws (25% hard mix), 0.406 PFLOPs.
- Candidate: middle `ABCBCBCBCBCD`, width 128, 796,685 parameters, 16,000 updates, 1,024,000 draws (25% hard mix), 0.405 PFLOPs.
- Prior direction: candidate.

Decision: **inconclusive**.
Loss gap +0.0001, paired 95% interval [+0.0000, +0.0001], candidate lower in 0/5 pairs.
Hard test accuracy: 99.99% vs 99.99%. Gap +0.00 points, paired 95% interval [+0.00, +0.00], 0/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.0000 vs 0.0001; mean wall seconds 217.7 vs 211.1. Median speed ratio 1.03x.

C95: median estimated training TFLOPs (seeds reaching / 5). Repeat requires two consecutive checks; `>` means the median was not reached.

| Carry length (active n) | Passes | Active C95 | Active repeat | All possible C95 |
| --- | --- | --- | --- | --- |
| 2 (93) | 3 | 111.5 (5/5) | 111.5 (5/5) | 111.5 (5/5) |
| 2 (93) | 5 | 152.0 (5/5) | 172.3 (5/5) | 152.0 (5/5) |
| 3 (79) | 3 | 101.4 (5/5) | 131.8 (5/5) | 141.9 (5/5) |
| 3 (79) | 5 | 141.9 (5/5) | 182.4 (5/5) | 152.0 (5/5) |
| 4 (92) | 3 | 111.5 (5/5) | 131.8 (5/5) | 131.8 (5/5) |
| 4 (92) | 5 | 152.0 (5/5) | 182.4 (5/5) | 172.3 (5/5) |
| 5 (74) | 3 | 111.5 (5/5) | 131.8 (5/5) | 111.5 (5/5) |
| 5 (74) | 5 | 141.9 (5/5) | 182.4 (5/5) | 152.0 (5/5) |
| 6 (71) | 3 | 101.4 (5/5) | 101.4 (5/5) | 91.2 (5/5) |
| 6 (71) | 5 | 141.9 (5/5) | 152.0 (5/5) | 131.8 (5/5) |
| 7 (63) | 3 | 81.1 (5/5) | 91.2 (5/5) | 91.2 (5/5) |
| 7 (63) | 5 | 91.2 (5/5) | 101.4 (5/5) | 111.5 (5/5) |

Paired C95 rule: 5/5 eligible; 1/5 favor fewer and 0/5 favor more passes.

Reference, common cascades 2-7: 99.99% accuracy, 0.0000 loss.
Candidate, common cascades 2-7: 99.99% accuracy, 0.0001 loss.

Selected validation rates: 0.001 vs 0.001. Training 0.797 h (5.68 estimated PFLOPs); pilot / confirmation job time 0.235 / 0.596 h.

**Decision for the next trial:** Measure carry-chain efficiency at fixed 25% hard sampling. Compute to 95%: one vs. two middle passes on 8 digits.

[Plan](round-48/plan.json) / [Selection](round-48/selection.json) / [Evidence](round-48/complete.json)

## Round 49: Compute to 95%: one vs. two middle passes at 8 digits, 192,000 reference block-steps

Measure carry-chain efficiency at fixed 25% hard sampling. Compute to 95%: one vs. two middle passes on 8 digits.

- Reference: middle `ABCD`, width 128, 796,685 parameters, 48,000 updates, 3,072,000 draws (25% hard mix), 0.406 PFLOPs.
- Candidate: middle `ABCBCD`, width 128, 796,685 parameters, 32,000 updates, 2,048,000 draws (25% hard mix), 0.406 PFLOPs.
- Prior direction: no directional prediction.

Decision: **inconclusive**.
Loss gap -0.0011, paired 95% interval [-0.0040, +0.0018], candidate lower in 4/5 pairs.
Hard test accuracy: 99.90% vs 100.00%. Gap +0.10 points, paired 95% interval [-0.15, +0.35], 2/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.0011 vs 0.0000; mean wall seconds 241.6 vs 229.3. Median speed ratio 1.07x.

C95: median estimated training TFLOPs (seeds reaching / 5). Repeat requires two consecutive checks; `>` means the median was not reached.

| Carry length (active n) | Passes | Active C95 | Active repeat | All possible C95 |
| --- | --- | --- | --- | --- |
| 2 (93) | 1 | 101.5 (5/5) | 101.5 (5/5) | 101.5 (5/5) |
| 2 (93) | 2 | 81.1 (5/5) | 101.4 (5/5) | 91.3 (5/5) |
| 3 (79) | 1 | 101.5 (5/5) | 131.9 (5/5) | 101.5 (5/5) |
| 3 (79) | 2 | 81.1 (5/5) | 91.3 (5/5) | 91.3 (5/5) |
| 4 (92) | 1 | 101.5 (5/5) | 131.9 (5/5) | 101.5 (5/5) |
| 4 (92) | 2 | 71.0 (5/5) | 71.0 (5/5) | 91.3 (5/5) |
| 5 (74) | 1 | 91.3 (5/5) | 91.3 (5/5) | 91.3 (5/5) |
| 5 (74) | 2 | 71.0 (5/5) | 91.3 (5/5) | 91.3 (5/5) |
| 6 (71) | 1 | 91.3 (5/5) | 91.3 (5/5) | 81.2 (5/5) |
| 6 (71) | 2 | 71.0 (5/5) | 91.3 (5/5) | 81.1 (5/5) |
| 7 (63) | 1 | 50.7 (5/5) | 50.7 (5/5) | 71.0 (5/5) |
| 7 (63) | 2 | 50.7 (5/5) | 60.9 (5/5) | 71.0 (5/5) |

Paired C95 rule: 5/5 eligible; 0/5 favor fewer and 0/5 favor more passes.

Reference, common cascades 2-7: 99.90% accuracy, 0.0011 loss.
Candidate, common cascades 2-7: 100.00% accuracy, 0.0000 loss.

Selected validation rates: 0.001 vs 0.001. Training 0.886 h (5.68 estimated PFLOPs); pilot / confirmation job time 0.264 / 0.654 h.

**Decision for the next trial:** Measure carry-chain efficiency at fixed 25% hard sampling. Compute to 95%: three vs. five middle passes on 12 digits.

[Plan](round-49/plan.json) / [Selection](round-49/selection.json) / [Evidence](round-49/complete.json)

## Round 50: Compute to 95%: three vs. five middle passes at 12 digits, 240,000 reference block-steps

Measure carry-chain efficiency at fixed 25% hard sampling. Compute to 95%: three vs. five middle passes on 12 digits.

- Reference: middle `ABCBCBCD`, width 128, 796,685 parameters, 30,000 updates, 1,920,000 draws (25% hard mix), 0.743 PFLOPs.
- Candidate: middle `ABCBCBCBCBCD`, width 128, 796,685 parameters, 20,000 updates, 1,280,000 draws (25% hard mix), 0.743 PFLOPs.
- Prior direction: candidate.

Decision: **inconclusive**.
Loss gap -0.0001, paired 95% interval [-0.0003, +0.0001], candidate lower in 2/5 pairs.
Hard test accuracy: 99.97% vs 100.00%. Gap +0.03 points, paired 95% interval [-0.06, +0.13], 1/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.0001 vs 0.0000; mean wall seconds 342.8 vs 341.1. Median speed ratio 1.00x.

C95: median estimated training TFLOPs (seeds reaching / 5). Repeat requires two consecutive checks; `>` means the median was not reached.

| Carry length (active n) | Passes | Active C95 | Active repeat | All possible C95 |
| --- | --- | --- | --- | --- |
| 2 (92) | 3 | 252.7 (5/5) | 252.7 (5/5) | 252.7 (5/5) |
| 2 (92) | 5 | 237.8 (5/5) | 267.5 (5/5) | 237.8 (5/5) |
| 3 (94) | 3 | 252.7 (5/5) | 282.4 (5/5) | 252.7 (5/5) |
| 3 (94) | 5 | 237.8 (5/5) | 237.8 (5/5) | 237.8 (5/5) |
| 4 (89) | 3 | 252.7 (5/5) | 297.3 (5/5) | 282.4 (5/5) |
| 4 (89) | 5 | 237.8 (5/5) | 267.5 (5/5) | 237.8 (5/5) |
| 5 (77) | 3 | 252.7 (5/5) | 252.7 (5/5) | 267.6 (5/5) |
| 5 (77) | 5 | 237.8 (5/5) | 237.8 (5/5) | 237.8 (5/5) |
| 6 (85) | 3 | 267.6 (5/5) | 267.6 (5/5) | 267.6 (5/5) |
| 6 (85) | 5 | 222.9 (5/5) | 237.8 (5/5) | 237.8 (5/5) |
| 7 (84) | 3 | 252.7 (5/5) | 252.7 (5/5) | 252.7 (5/5) |
| 7 (84) | 5 | 237.8 (5/5) | 252.6 (5/5) | 237.8 (5/5) |
| 8 (84) | 3 | 252.7 (5/5) | 252.7 (5/5) | 208.1 (5/5) |
| 8 (84) | 5 | 237.8 (5/5) | 237.8 (5/5) | 237.8 (5/5) |
| 9 (76) | 3 | 252.7 (5/5) | 252.7 (5/5) | 208.1 (5/5) |
| 9 (76) | 5 | 237.8 (5/5) | 237.8 (5/5) | 237.8 (5/5) |
| 10 (70) | 3 | 208.1 (5/5) | 252.7 (5/5) | 208.1 (5/5) |
| 10 (70) | 5 | 237.8 (5/5) | 237.8 (5/5) | 222.9 (5/5) |
| 11 (50) | 3 | 163.5 (5/5) | 163.5 (5/5) | 163.5 (5/5) |
| 11 (50) | 5 | 193.2 (5/5) | 193.2 (5/5) | 178.3 (5/5) |

Paired C95 rule: 5/5 eligible; 0/5 favor fewer and 1/5 favor more passes.

Reference, common cascades 2-7: 99.96% accuracy, 0.0001 loss.
Candidate, common cascades 2-7: 100.00% accuracy, 0.0000 loss.

Selected validation rates: 0.001 vs 0.001. Training 1.281 h (10.40 estimated PFLOPs); pilot / confirmation job time 0.387 / 0.950 h.

**Decision for the next trial:** Measure carry-chain efficiency at fixed 25% hard sampling. Compute to 95%: one vs. two middle passes on 12 digits.

[Plan](round-50/plan.json) / [Selection](round-50/selection.json) / [Evidence](round-50/complete.json)

## Round 51: Compute to 95%: one vs. two middle passes at 12 digits, 240,000 reference block-steps

Measure carry-chain efficiency at fixed 25% hard sampling. Compute to 95%: one vs. two middle passes on 12 digits.

- Reference: middle `ABCD`, width 128, 796,685 parameters, 60,000 updates, 3,840,000 draws (25% hard mix), 0.744 PFLOPs.
- Candidate: middle `ABCBCD`, width 128, 796,685 parameters, 40,000 updates, 2,560,000 draws (25% hard mix), 0.744 PFLOPs.
- Prior direction: no directional prediction.

Decision: **inconclusive**.
Loss gap +0.0005, paired 95% interval [-0.0008, +0.0019], candidate lower in 1/5 pairs.
Hard test accuracy: 100.00% vs 99.78%. Gap -0.22 points, paired 95% interval [-0.78, +0.34], 0/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.0000 vs 0.0005; mean wall seconds 362.5 vs 345.3. Median speed ratio 1.05x.

C95: median estimated training TFLOPs (seeds reaching / 5). Repeat requires two consecutive checks; `>` means the median was not reached.

| Carry length (active n) | Passes | Active C95 | Active repeat | All possible C95 |
| --- | --- | --- | --- | --- |
| 2 (92) | 1 | 133.9 (5/5) | 148.8 (5/5) | 148.8 (5/5) |
| 2 (92) | 2 | 208.2 (5/5) | 208.2 (5/5) | 223.1 (5/5) |
| 3 (94) | 1 | 148.8 (5/5) | 148.8 (5/5) | 148.8 (5/5) |
| 3 (94) | 2 | 223.1 (5/5) | 267.7 (5/5) | 223.1 (5/5) |
| 4 (89) | 1 | 133.9 (5/5) | 163.7 (5/5) | 148.8 (5/5) |
| 4 (89) | 2 | 237.9 (5/5) | 267.7 (5/5) | 252.8 (5/5) |
| 5 (77) | 1 | 148.8 (5/5) | 163.7 (5/5) | 148.8 (5/5) |
| 5 (77) | 2 | 208.2 (5/5) | 267.7 (5/5) | 208.2 (5/5) |
| 6 (85) | 1 | 133.9 (5/5) | 148.8 (5/5) | 148.8 (5/5) |
| 6 (85) | 2 | 208.2 (5/5) | 252.8 (5/5) | 223.1 (5/5) |
| 7 (84) | 1 | 133.9 (5/5) | 148.8 (5/5) | 148.8 (5/5) |
| 7 (84) | 2 | 193.3 (5/5) | 208.2 (5/5) | 208.2 (5/5) |
| 8 (84) | 1 | 148.8 (5/5) | 148.8 (5/5) | 148.8 (5/5) |
| 8 (84) | 2 | 208.2 (5/5) | 237.9 (5/5) | 208.2 (5/5) |
| 9 (76) | 1 | 148.8 (5/5) | 148.8 (5/5) | 148.8 (5/5) |
| 9 (76) | 2 | 208.2 (5/5) | 252.8 (5/5) | 208.2 (5/5) |
| 10 (70) | 1 | 148.8 (5/5) | 148.8 (5/5) | 104.2 (5/5) |
| 10 (70) | 2 | 193.3 (5/5) | 208.2 (5/5) | 193.3 (5/5) |
| 11 (50) | 1 | 119.0 (5/5) | 119.0 (5/5) | 104.2 (5/5) |
| 11 (50) | 2 | 104.1 (5/5) | 133.8 (5/5) | 133.8 (5/5) |

Paired C95 rule: 5/5 eligible; 1/5 favor fewer and 0/5 favor more passes.

Reference, common cascades 2-7: 100.00% accuracy, 0.0000 loss.
Candidate, common cascades 2-7: 99.70% accuracy, 0.0008 loss.

Selected validation rates: 0.001 vs 0.001. Training 1.336 h (10.41 estimated PFLOPs); pilot / confirmation job time 0.393 / 0.983 h.

**Decision for the next trial:** Measure carry-chain efficiency at fixed 25% hard sampling. Compute to 95%: three vs. five middle passes on 16 digits.

[Plan](round-51/plan.json) / [Selection](round-51/selection.json) / [Evidence](round-51/complete.json)

## Round 52: Compute to 95%: three vs. five middle passes at 16 digits, 288,000 reference block-steps

Measure carry-chain efficiency at fixed 25% hard sampling. Compute to 95%: three vs. five middle passes on 16 digits.

- Reference: middle `ABCBCBCD`, width 128, 796,685 parameters, 36,000 updates, 2,304,000 draws (25% hard mix), 1.184 PFLOPs.
- Candidate: middle `ABCBCBCBCBCD`, width 128, 796,685 parameters, 24,000 updates, 1,536,000 draws (25% hard mix), 1.183 PFLOPs.
- Prior direction: candidate.

Decision: **inconclusive**.
Loss gap +0.0071, paired 95% interval [-0.0062, +0.0203], candidate lower in 1/5 pairs.
Hard test accuracy: 95.27% vs 87.34%. Gap -7.93 points, paired 95% interval [-21.38, +5.51], 1/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.0058 vs 0.0128; mean wall seconds 506.0 vs 504.4. Median speed ratio 1.01x.

C95: median estimated training TFLOPs (seeds reaching / 5). Repeat requires two consecutive checks; `>` means the median was not reached.

| Carry length (active n) | Passes | Active C95 | Active repeat | All possible C95 |
| --- | --- | --- | --- | --- |
| 2 (95) | 3 | 572.1 (4/5) | 572.1 (4/5) | 572.1 (4/5) |
| 2 (95) | 5 | 552.2 (4/5) | 552.2 (4/5) | 571.9 (4/5) |
| 3 (97) | 3 | 591.9 (4/5) | 631.3 (4/5) | 591.9 (4/5) |
| 3 (97) | 5 | 631.1 (3/5) | 631.1 (3/5) | 631.1 (3/5) |
| 4 (92) | 3 | 631.3 (4/5) | 631.3 (4/5) | 631.3 (4/5) |
| 4 (92) | 5 | 631.1 (3/5) | 690.3 (3/5) | 591.7 (3/5) |
| 5 (83) | 3 | 572.1 (4/5) | 591.9 (4/5) | 631.3 (4/5) |
| 5 (83) | 5 | 631.1 (3/5) | 690.3 (3/5) | 631.1 (3/5) |
| 6 (99) | 3 | 631.3 (4/5) | 631.3 (4/5) | 631.3 (4/5) |
| 6 (99) | 5 | 591.7 (3/5) | 631.1 (3/5) | 631.1 (3/5) |
| 7 (85) | 3 | 631.3 (4/5) | 631.3 (4/5) | 631.3 (4/5) |
| 7 (85) | 5 | 591.7 (3/5) | 611.4 (3/5) | 591.7 (3/5) |
| 8 (75) | 3 | 572.1 (4/5) | 611.6 (4/5) | 591.9 (4/5) |
| 8 (75) | 5 | 611.4 (3/5) | 690.3 (3/5) | 591.7 (3/5) |
| 9 (89) | 3 | 572.1 (4/5) | 572.1 (4/5) | 591.9 (4/5) |
| 9 (89) | 5 | 591.7 (3/5) | 591.7 (3/5) | 591.7 (3/5) |
| 10 (90) | 3 | 591.9 (4/5) | 591.9 (4/5) | 591.9 (4/5) |
| 10 (90) | 5 | 571.9 (3/5) | 611.4 (3/5) | 571.9 (3/5) |
| 11 (97) | 3 | 572.1 (4/5) | 611.6 (4/5) | 591.9 (4/5) |
| 11 (97) | 5 | 571.9 (3/5) | 611.4 (3/5) | 591.7 (3/5) |
| 12 (73) | 3 | 552.4 (4/5) | 572.1 (4/5) | 572.1 (4/5) |
| 12 (73) | 5 | 591.7 (3/5) | 591.7 (3/5) | 571.9 (3/5) |
| 13 (82) | 3 | 552.4 (4/5) | 552.4 (4/5) | 591.9 (4/5) |
| 13 (82) | 5 | 552.2 (3/5) | 552.2 (3/5) | 571.9 (3/5) |
| 14 (48) | 3 | 532.7 (4/5) | 532.7 (4/5) | 532.7 (4/5) |
| 14 (48) | 5 | 571.9 (3/5) | 571.9 (3/5) | 552.2 (3/5) |
| 15 (54) | 3 | 315.7 (5/5) | 414.3 (5/5) | 473.5 (4/5) |
| 15 (54) | 5 | 433.9 (5/5) | 532.5 (4/5) | 512.8 (3/5) |

Paired C95 rule: 3/5 eligible; 1/5 favor fewer and 1/5 favor more passes.

Reference, common cascades 2-7: 94.85% accuracy, 0.0059 loss.
Candidate, common cascades 2-7: 87.03% accuracy, 0.0125 loss.

Selected validation rates: 0.001 vs 0.001. Training 1.861 h (16.57 estimated PFLOPs); pilot / confirmation job time 0.552 / 1.403 h.

**Decision for the next trial:** Measure carry-chain efficiency at fixed 25% hard sampling. Compute to 95%: one vs. two middle passes on 16 digits.

[Plan](round-52/plan.json) / [Selection](round-52/selection.json) / [Evidence](round-52/complete.json)

## Round 53: Compute to 95%: one vs. two middle passes at 16 digits, 288,000 reference block-steps

Measure carry-chain efficiency at fixed 25% hard sampling. Compute to 95%: one vs. two middle passes on 16 digits.

- Reference: middle `ABCD`, width 128, 796,685 parameters, 72,000 updates, 4,608,000 draws (25% hard mix), 1.185 PFLOPs.
- Candidate: middle `ABCBCD`, width 128, 796,685 parameters, 48,000 updates, 3,072,000 draws (25% hard mix), 1.184 PFLOPs.
- Prior direction: no directional prediction.

Decision: **inconclusive**.
Loss gap -0.0000, paired 95% interval [-0.0002, +0.0001], candidate lower in 2/5 pairs.
Hard test accuracy: 99.89% vs 99.97%. Gap +0.08 points, paired 95% interval [-0.13, +0.30], 2/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.0002 vs 0.0001; mean wall seconds 522.9 vs 511.1. Median speed ratio 1.02x.

C95: median estimated training TFLOPs (seeds reaching / 5). Repeat requires two consecutive checks; `>` means the median was not reached.

| Carry length (active n) | Passes | Active C95 | Active repeat | All possible C95 |
| --- | --- | --- | --- | --- |
| 2 (95) | 1 | 217.2 (5/5) | 217.2 (5/5) | 237.0 (5/5) |
| 2 (95) | 2 | 335.5 (5/5) | 355.2 (5/5) | 375.0 (5/5) |
| 3 (97) | 1 | 256.7 (5/5) | 256.7 (5/5) | 217.2 (5/5) |
| 3 (97) | 2 | 453.9 (5/5) | 493.4 (5/5) | 453.9 (5/5) |
| 4 (92) | 1 | 197.5 (5/5) | 237.0 (5/5) | 237.0 (5/5) |
| 4 (92) | 2 | 453.9 (5/5) | 453.9 (5/5) | 473.6 (5/5) |
| 5 (83) | 1 | 237.0 (5/5) | 237.0 (5/5) | 237.0 (5/5) |
| 5 (83) | 2 | 453.9 (5/5) | 493.4 (5/5) | 453.9 (5/5) |
| 6 (99) | 1 | 197.5 (5/5) | 256.7 (5/5) | 237.0 (5/5) |
| 6 (99) | 2 | 453.9 (5/5) | 493.4 (5/5) | 453.9 (5/5) |
| 7 (85) | 1 | 237.0 (5/5) | 237.0 (5/5) | 197.5 (5/5) |
| 7 (85) | 2 | 434.2 (5/5) | 493.4 (5/5) | 434.2 (5/5) |
| 8 (75) | 1 | 197.5 (5/5) | 237.0 (5/5) | 177.7 (5/5) |
| 8 (75) | 2 | 453.9 (5/5) | 493.4 (5/5) | 434.2 (5/5) |
| 9 (89) | 1 | 197.5 (5/5) | 197.5 (5/5) | 177.7 (5/5) |
| 9 (89) | 2 | 414.4 (5/5) | 453.9 (5/5) | 414.4 (5/5) |
| 10 (90) | 1 | 197.5 (5/5) | 197.5 (5/5) | 177.7 (5/5) |
| 10 (90) | 2 | 434.2 (5/5) | 434.2 (5/5) | 414.4 (5/5) |
| 11 (97) | 1 | 177.7 (5/5) | 177.7 (5/5) | 177.7 (5/5) |
| 11 (97) | 2 | 414.4 (5/5) | 414.4 (5/5) | 394.7 (5/5) |
| 12 (73) | 1 | 197.5 (5/5) | 237.0 (5/5) | 177.7 (5/5) |
| 12 (73) | 2 | 414.4 (5/5) | 434.2 (5/5) | 414.4 (5/5) |
| 13 (82) | 1 | 197.5 (5/5) | 237.0 (5/5) | 177.7 (5/5) |
| 13 (82) | 2 | 414.4 (5/5) | 414.4 (5/5) | 414.4 (5/5) |
| 14 (48) | 1 | 177.7 (5/5) | 177.7 (5/5) | 177.7 (5/5) |
| 14 (48) | 2 | 414.4 (5/5) | 414.4 (5/5) | 375.0 (5/5) |
| 15 (54) | 1 | 158.0 (5/5) | 177.7 (5/5) | 177.7 (5/5) |
| 15 (54) | 2 | 236.8 (5/5) | 355.2 (5/5) | 355.2 (5/5) |

Paired C95 rule: 5/5 eligible; 2/5 favor fewer and 0/5 favor more passes.

Reference, common cascades 2-7: 99.83% accuracy, 0.0002 loss.
Candidate, common cascades 2-7: 99.97% accuracy, 0.0001 loss.

Selected validation rates: 0.001 vs 0.001. Training 1.946 h (16.58 estimated PFLOPs); pilot / confirmation job time 0.574 / 1.436 h.

**Decision for the next trial:** Previous verdict: inconclusive. Move to an unused control. Four shared vs. eight distinct blocks on 8 digits.

[Plan](round-53/plan.json) / [Selection](round-53/selection.json) / [Evidence](round-53/complete.json)

## Round 54: Four shared vs. eight distinct blocks at 8 digits, 192,000 reference block-steps

Previous verdict: inconclusive. Move to an unused control. Four shared vs. eight distinct blocks on 8 digits.

- Reference: middle `ABCBCBCD`, width 128, 796,685 parameters, 24,000 updates, 1,536,000 draws (online uniform), 0.406 PFLOPs.
- Candidate: whole `ABCDEFGH`, width 128, 1,589,773 parameters, 24,000 updates, 1,536,000 draws (online uniform), 0.406 PFLOPs.
- Prior direction: candidate.

Decision: **learning-limited**.
Loss gap -0.3540, paired 95% interval [-1.0441, +0.3360], candidate lower in 3/5 pairs.
Hard test accuracy: 46.49% vs 79.30%. Gap +32.81 points, paired 95% interval [-35.08, +100.70], 3/5 positive. Learned: 3/5 vs 5/5. Hard loss 0.4282 vs 0.0742; mean wall seconds 208.7 vs 218.5. Median speed ratio 0.96x.
Reference, common cascades 2-7: 46.49% accuracy, 0.4282 loss.
Candidate, common cascades 2-7: 79.30% accuracy, 0.0742 loss.

Selected validation rates: 0.0003 vs 0.0003. Training 1.056 h (7.30 estimated PFLOPs); pilot / confirmation job time 0.474 / 0.593 h.

**Decision for the next trial:** Learning was unstable. Check data or optimization before scaling up. Late vs. middle at one common rate on 8 digits.

[Plan](round-54/plan.json) / [Selection](round-54/selection.json) / [Evidence](round-54/complete.json)

## Round 55: Late vs. middle at one common rate at 8 digits, 192,000 reference block-steps

Learning was unstable. Check data or optimization before scaling up. Late vs. middle at one common rate on 8 digits.

- Reference: late `ABCDCDCD`, width 128, 796,685 parameters, 24,000 updates, 1,536,000 draws (online uniform), 0.406 PFLOPs.
- Candidate: middle `ABCBCBCD`, width 128, 796,685 parameters, 24,000 updates, 1,536,000 draws (online uniform), 0.406 PFLOPs.
- Prior direction: candidate.

Decision: **inconclusive**.
Loss gap -0.0428, paired 95% interval [-0.2957, +0.2101], candidate lower in 3/5 pairs.
Hard test accuracy: 72.91% vs 73.34%. Gap +0.43 points, paired 95% interval [-31.18, +32.05], 3/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.1766 vs 0.1338; mean wall seconds 208.9 vs 208.9. Median speed ratio 1.00x.
Reference, common cascades 2-7: 72.91% accuracy, 0.1766 loss.
Candidate, common cascades 2-7: 73.34% accuracy, 0.1338 loss.

Selected validation rates: 0.0003 vs 0.0003. Training 0.803 h (5.68 estimated PFLOPs); pilot / confirmation job time 0.232 / 0.580 h.

**Decision for the next trial:** Previous verdict: inconclusive. Move to an unused control. Three vs. five core passes at matched compute on 8 digits.

[Plan](round-55/plan.json) / [Selection](round-55/selection.json) / [Evidence](round-55/complete.json)

## Round 56: Three vs. five core passes at matched compute at 8 digits, 192,000 reference block-steps

Previous verdict: inconclusive. Move to an unused control. Three vs. five core passes at matched compute on 8 digits.

- Reference: middle `ABCBCBCD`, width 128, 796,685 parameters, 24,000 updates, 1,536,000 draws (online uniform), 0.406 PFLOPs.
- Candidate: middle `ABCBCBCBCBCD`, width 128, 796,685 parameters, 16,000 updates, 1,024,000 draws (online uniform), 0.405 PFLOPs.
- Prior direction: candidate.

Decision: **candidate**.
Loss gap -0.0678, paired 95% interval [-0.1256, -0.0101], candidate lower in 5/5 pairs.
Hard test accuracy: 55.36% vs 76.24%. Gap +20.88 points, paired 95% interval [+4.05, +37.71], 5/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.1732 vs 0.1053; mean wall seconds 209.1 vs 202.0. Median speed ratio 1.04x.
Reference, common cascades 2-7: 55.36% accuracy, 0.1732 loss.
Candidate, common cascades 2-7: 76.24% accuracy, 0.1053 loss.
The fresh comparison matched the predicted direction.

Selected validation rates: 0.001 vs 0.001. Training 1.017 h (7.30 estimated PFLOPs); pilot / confirmation job time 0.459 / 0.571 h.

**Decision for the next trial:** Previous verdict: candidate. Move to an unused control. 262,144 vs. 1,048,576 unique training pairs on 12 digits.

[Plan](round-56/plan.json) / [Selection](round-56/selection.json) / [Evidence](round-56/complete.json)

## Round 57: 262,144 vs. 1,048,576 unique training pairs at 12 digits, 240,000 reference block-steps

Previous verdict: candidate. Move to an unused control. 262,144 vs. 1,048,576 unique training pairs on 12 digits.

- Reference: late `ABCDCDCD`, width 128, 796,685 parameters, 30,000 updates, 1,920,000 draws (pool of 262,144), 0.743 PFLOPs.
- Candidate: late `ABCDCDCD`, width 128, 796,685 parameters, 30,000 updates, 1,920,000 draws (pool of 1,048,576), 0.743 PFLOPs.
- Prior direction: candidate.

Decision: **inconclusive**.
Loss gap -0.0095, paired 95% interval [-0.2108, +0.1918], candidate lower in 3/5 pairs.
Hard test accuracy: 74.36% vs 73.47%. Gap -0.90 points, paired 95% interval [-24.68, +22.89], 3/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.1386 vs 0.1291; mean wall seconds 335.4 vs 344.3. Median speed ratio 0.97x.
Reference, common cascades 2-7: 86.59% accuracy, 0.0495 loss; mean distinct pairs seen 261,970.
Candidate, common cascades 2-7: 86.79% accuracy, 0.0469 loss; mean distinct pairs seen 880,482.

Selected validation rates: 0.001 vs 0.001. Training 1.634 h (13.38 estimated PFLOPs); pilot / confirmation job time 0.753 / 0.944 h.

**Decision for the next trial:** Previous verdict: inconclusive. Move to an unused control. Width 128 vs. 192 at equal updates on 12 digits.

[Plan](round-57/plan.json) / [Selection](round-57/selection.json) / [Evidence](round-57/complete.json)

## Round 58: Width 128 vs. 192 at equal updates at 12 digits, 192,000 reference block-steps

Previous verdict: inconclusive. Move to an unused control. Width 128 vs. 192 at equal updates on 12 digits.

- Reference: late `ABCDCDCD`, width 128, 796,685 parameters, 24,000 updates, 1,536,000 draws (online uniform), 0.595 PFLOPs.
- Candidate: late `ABCDCDCD`, width 192, 1,784,845 parameters, 24,000 updates, 1,536,000 draws (online uniform), 1.316 PFLOPs.
- Prior direction: candidate.

Decision: **learning-limited**.
Loss gap +0.2473, paired 95% interval [-0.6369, +1.1314], candidate lower in 3/5 pairs.
Hard test accuracy: 27.91% vs 26.71%. Gap -1.20 points, paired 95% interval [-40.72, +38.33], 2/5 positive. Learned: 3/5 vs 3/5. Hard loss 0.5623 vs 0.8095; mean wall seconds 287.3 vs 489.9. Median speed ratio 0.59x.
Reference, common cascades 2-7: 41.10% accuracy, 0.3798 loss.
Candidate, common cascades 2-7: 34.83% accuracy, 0.7195 loss.

Selected validation rates: 0.001 vs 0.0001. Training 1.975 h (17.20 estimated PFLOPs); pilot / confirmation job time 0.916 / 1.079 h.

**Decision for the next trial:** Learning was unstable. Check data or optimization before scaling up. More training draws at fixed model size on 12 digits.

[Plan](round-58/plan.json) / [Selection](round-58/selection.json) / [Evidence](round-58/complete.json)

## Round 59: More training draws at fixed model size at 12 digits, 240,000 reference block-steps

Learning was unstable. Check data or optimization before scaling up. More training draws at fixed model size on 12 digits.

- Reference: late `ABCDCDCD`, width 128, 796,685 parameters, 30,000 updates, 1,920,000 draws (online uniform), 0.743 PFLOPs.
- Candidate: late `ABCDCDCD`, width 128, 796,685 parameters, 42,000 updates, 2,688,000 draws (online uniform), 1.041 PFLOPs.
- Prior direction: candidate.

Decision: **inconclusive**.
Loss gap -0.1643, paired 95% interval [-0.5714, +0.2429], candidate lower in 2/5 pairs.
Hard test accuracy: 58.05% vs 76.20%. Gap +18.16 points, paired 95% interval [-23.57, +59.88], 3/5 positive. Learned: 4/5 vs 5/5. Hard loss 0.2952 vs 0.1309; mean wall seconds 359.5 vs 504.7. Median speed ratio 0.70x.
Reference, common cascades 2-7: 71.97% accuracy, 0.2000 loss.
Candidate, common cascades 2-7: 90.42% accuracy, 0.0411 loss.

Selected validation rates: 0.001 vs 0.001. Training 2.125 h (16.06 estimated PFLOPs); pilot / confirmation job time 0.944 / 1.200 h.

**Decision for the next trial:** Previous verdict: inconclusive. Move to an unused control. Uniform vs. 25% hard-cascade training on 12 digits.

[Plan](round-59/plan.json) / [Selection](round-59/selection.json) / [Evidence](round-59/complete.json)

## Round 60: Uniform vs. 25% hard-cascade training at 12 digits, 240,000 reference block-steps

Previous verdict: inconclusive. Move to an unused control. Uniform vs. 25% hard-cascade training on 12 digits.

- Reference: late `ABCDCDCD`, width 128, 796,685 parameters, 30,000 updates, 1,920,000 draws (online uniform), 0.743 PFLOPs.
- Candidate: late `ABCDCDCD`, width 128, 796,685 parameters, 30,000 updates, 1,920,000 draws (25% hard mix), 0.743 PFLOPs.
- Prior direction: candidate.

Decision: **candidate**.
Loss gap -0.1712, paired 95% interval [-0.3474, +0.0051], candidate lower in 5/5 pairs.
Hard test accuracy: 62.16% vs 100.00%. Gap +37.84 points, paired 95% interval [+4.56, +71.11], 5/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.1712 vs 0.0000; mean wall seconds 349.6 vs 343.1. Median speed ratio 1.02x.
Reference, common cascades 2-7: 77.84% accuracy, 0.0673 loss.
Candidate, common cascades 2-7: 100.00% accuracy, 0.0000 loss.
The fresh comparison matched the predicted direction.

Selected validation rates: 0.001 vs 0.001. Training 1.724 h (13.38 estimated PFLOPs); pilot / confirmation job time 0.779 / 0.962 h.

**Decision for the next trial:** The intervention reduced loss. Test its next scale or transfer. Late vs. middle with hard-cascade training on 12 digits.

[Plan](round-60/plan.json) / [Selection](round-60/selection.json) / [Evidence](round-60/complete.json)

## Round 61: Late vs. middle with hard-cascade training at 12 digits, 240,000 reference block-steps

The intervention reduced loss. Test its next scale or transfer. Late vs. middle with hard-cascade training on 12 digits.

- Reference: late `ABCDCDCD`, width 128, 796,685 parameters, 30,000 updates, 1,920,000 draws (25% hard mix), 0.743 PFLOPs.
- Candidate: middle `ABCBCBCD`, width 128, 796,685 parameters, 30,000 updates, 1,920,000 draws (25% hard mix), 0.743 PFLOPs.
- Prior direction: candidate.

Decision: **ceiling**.
Validation screen only; no held-out claim.

Selected validation rates: 0.001 vs 0.001. Training 0.771 h (5.95 estimated PFLOPs); pilot / confirmation job time 0.779 / 0.000 h.

**Decision for the next trial:** Both arms saturated. Increase the dependency length. Late vs. middle reuse on 16 digits.

[Plan](round-61/plan.json) / [Selection](round-61/selection.json) / [Evidence](round-61/complete.json)

## Round 62: Late vs. middle reuse at 16 digits, 288,000 reference block-steps

Both arms saturated. Increase the dependency length. Late vs. middle reuse on 16 digits.

- Reference: late `ABCDCDCD`, width 128, 796,685 parameters, 36,000 updates, 2,304,000 draws (online uniform), 1.184 PFLOPs.
- Candidate: middle `ABCBCBCD`, width 128, 796,685 parameters, 36,000 updates, 2,304,000 draws (online uniform), 1.184 PFLOPs.
- Prior direction: reference.

Decision: **learning-limited**.
Loss gap -0.2812, paired 95% interval [-0.9822, +0.4197], candidate lower in 4/5 pairs.
Hard test accuracy: 27.16% vs 43.09%. Gap +15.93 points, paired 95% interval [-17.09, +48.94], 4/5 positive. Learned: 3/5 vs 5/5. Hard loss 0.6234 vs 0.3422; mean wall seconds 495.2 vs 495.8. Median speed ratio 1.00x.
Reference, common cascades 2-7: 42.01% accuracy, 0.4164 loss.
Candidate, common cascades 2-7: 72.07% accuracy, 0.0700 loss.

Selected validation rates: 0.0003 vs 0.0003. Training 2.555 h (21.31 estimated PFLOPs); pilot / confirmation job time 1.210 / 1.376 h.

**Decision for the next trial:** Finish the four-layout panel on the same seeds before adapting. Whole-stack vs. early reuse on 16 digits.

[Plan](round-62/plan.json) / [Selection](round-62/selection.json) / [Evidence](round-62/complete.json)

## Round 63: Whole-stack vs. early reuse at 16 digits, 288,000 reference block-steps

Finish the four-layout panel on the same seeds before adapting. Whole-stack vs. early reuse on 16 digits.

- Reference: whole `ABCDABCD`, width 128, 796,685 parameters, 36,000 updates, 2,304,000 draws (online uniform), 1.184 PFLOPs.
- Candidate: early `ABABABCD`, width 128, 796,685 parameters, 36,000 updates, 2,304,000 draws (online uniform), 1.184 PFLOPs.
- Prior direction: no directional prediction.

Decision: **candidate**.
Loss gap -0.0237, paired 95% interval [-0.1490, +0.1016], candidate lower in 4/5 pairs.
Hard test accuracy: 33.65% vs 35.91%. Gap +2.26 points, paired 95% interval [-15.28, +19.81], 4/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.3157 vs 0.2920; mean wall seconds 491.8 vs 492.2. Median speed ratio 1.00x.
Reference, common cascades 2-7: 64.58% accuracy, 0.0811 loss.
Candidate, common cascades 2-7: 66.08% accuracy, 0.0819 loss.

Selected validation rates: 0.001 vs 0.001. Training 2.403 h (21.31 estimated PFLOPs); pilot / confirmation job time 1.056 / 1.367 h.

**Decision for the next trial:** Learning was unstable. Check data or optimization before scaling up. More training draws at fixed model size on 16 digits.

Exploratory paired loss differences vs. Round 62 (same seeds and test sample):
- Middle minus whole: +0.0265 [-0.0331, +0.0861].
- Middle minus early: +0.0502 [-0.1066, +0.2070].

[Plan](round-63/plan.json) / [Selection](round-63/selection.json) / [Evidence](round-63/complete.json)

## Round 64: More training draws at fixed model size at 16 digits, 288,000 reference block-steps

Learning was unstable. Check data or optimization before scaling up. More training draws at fixed model size on 16 digits.

- Reference: middle `ABCBCBCD`, width 128, 796,685 parameters, 36,000 updates, 2,304,000 draws (online uniform), 1.184 PFLOPs.
- Candidate: middle `ABCBCBCD`, width 128, 796,685 parameters, 39,000 updates, 2,496,000 draws (online uniform), 1.282 PFLOPs.
- Prior direction: candidate.

Decision: **inconclusive**.
Loss gap -0.0690, paired 95% interval [-0.4313, +0.2933], candidate lower in 3/5 pairs.
Hard test accuracy: 36.35% vs 28.48%. Gap -7.86 points, paired 95% interval [-29.94, +14.21], 1/5 positive. Learned: 4/5 vs 4/5. Hard loss 0.5269 vs 0.4579; mean wall seconds 494.4 vs 529.9. Median speed ratio 0.94x.
Reference, common cascades 2-7: 60.07% accuracy, 0.3398 loss.
Candidate, common cascades 2-7: 54.18% accuracy, 0.2120 loss.

Selected validation rates: 0.0003 vs 0.001. Training 2.541 h (22.19 estimated PFLOPs); pilot / confirmation job time 1.138 / 1.423 h.

**Decision for the next trial:** Previous verdict: inconclusive. Move to an unused control. Four shared vs. eight distinct blocks on 12 digits.

[Plan](round-64/plan.json) / [Selection](round-64/selection.json) / [Evidence](round-64/complete.json)

## Round 65: Four shared vs. eight distinct blocks at 12 digits, 240,000 reference block-steps

Previous verdict: inconclusive. Move to an unused control. Four shared vs. eight distinct blocks on 12 digits.

- Reference: late `ABCDCDCD`, width 128, 796,685 parameters, 30,000 updates, 1,920,000 draws (online uniform), 0.743 PFLOPs.
- Candidate: whole `ABCDEFGH`, width 128, 1,589,773 parameters, 30,000 updates, 1,920,000 draws (online uniform), 0.743 PFLOPs.
- Prior direction: candidate.

Decision: **inconclusive**.
Loss gap +0.0258, paired 95% interval [-0.2549, +0.3066], candidate lower in 2/5 pairs.
Hard test accuracy: 69.34% vs 47.85%. Gap -21.49 points, paired 95% interval [-48.32, +5.34], 0/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.1793 vs 0.2051; mean wall seconds 334.5 vs 341.9. Median speed ratio 0.98x.
Reference, common cascades 2-7: 84.42% accuracy, 0.0557 loss.
Candidate, common cascades 2-7: 68.51% accuracy, 0.0838 loss.

Selected validation rates: 0.0003 vs 0.0003. Training 1.673 h (13.38 estimated PFLOPs); pilot / confirmation job time 0.748 / 0.939 h.

**Decision for the next trial:** Previous verdict: inconclusive. Move to an unused control. Three vs. five core passes at matched compute on 12 digits.

[Plan](round-65/plan.json) / [Selection](round-65/selection.json) / [Evidence](round-65/complete.json)

## Round 66: Three vs. five core passes at matched compute at 12 digits, 240,000 reference block-steps

Previous verdict: inconclusive. Move to an unused control. Three vs. five core passes at matched compute on 12 digits.

- Reference: late `ABCDCDCD`, width 128, 796,685 parameters, 30,000 updates, 1,920,000 draws (online uniform), 0.743 PFLOPs.
- Candidate: late `ABCDCDCDCDCD`, width 128, 796,685 parameters, 20,000 updates, 1,280,000 draws (online uniform), 0.743 PFLOPs.
- Prior direction: candidate.

Decision: **inconclusive**.
Loss gap -0.0069, paired 95% interval [-0.2663, +0.2526], candidate lower in 3/5 pairs.
Hard test accuracy: 53.84% vs 57.85%. Gap +4.01 points, paired 95% interval [-29.17, +37.20], 3/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.2296 vs 0.2227; mean wall seconds 335.6 vs 329.9. Median speed ratio 1.02x.
Reference, common cascades 2-7: 73.12% accuracy, 0.0876 loss.
Candidate, common cascades 2-7: 73.48% accuracy, 0.0914 loss.

Selected validation rates: 0.0003 vs 0.001. Training 1.641 h (13.38 estimated PFLOPs); pilot / confirmation job time 0.734 / 0.924 h.

**Decision for the next trial:** Previous verdict: inconclusive. Move to an unused control. 262,144 vs. 1,048,576 unique training pairs on 16 digits.

[Plan](round-66/plan.json) / [Selection](round-66/selection.json) / [Evidence](round-66/complete.json)

## Round 67: 262,144 vs. 1,048,576 unique training pairs at 16 digits, 288,000 reference block-steps

Previous verdict: inconclusive. Move to an unused control. 262,144 vs. 1,048,576 unique training pairs on 16 digits.

- Reference: middle `ABCBCBCD`, width 128, 796,685 parameters, 36,000 updates, 2,304,000 draws (pool of 262,144), 1.184 PFLOPs.
- Candidate: middle `ABCBCBCD`, width 128, 796,685 parameters, 36,000 updates, 2,304,000 draws (pool of 1,048,576), 1.184 PFLOPs.
- Prior direction: candidate.

Decision: **inconclusive**.
Loss gap -0.0019, paired 95% interval [-0.1005, +0.0966], candidate lower in 3/5 pairs.
Hard test accuracy: 34.06% vs 33.08%. Gap -0.98 points, paired 95% interval [-30.38, +28.41], 2/5 positive. Learned: 4/5 vs 5/5. Hard loss 0.2997 vs 0.2978; mean wall seconds 490.0 vs 501.1. Median speed ratio 0.98x.
Reference, common cascades 2-7: 66.11% accuracy, 0.0797 loss; mean distinct pairs seen 262,105.
Candidate, common cascades 2-7: 62.04% accuracy, 0.0823 loss; mean distinct pairs seen 932,037.

Selected validation rates: 0.001 vs 0.001. Training 2.392 h (21.31 estimated PFLOPs); pilot / confirmation job time 1.093 / 1.377 h.

**Decision for the next trial:** Previous verdict: inconclusive. Move to an unused control. Width 128 vs. 192 at equal updates on 16 digits.

[Plan](round-67/plan.json) / [Selection](round-67/selection.json) / [Evidence](round-67/complete.json)

## Round 68: Width 128 vs. 192 at equal updates at 16 digits, 192,000 reference block-steps

Previous verdict: inconclusive. Move to an unused control. Width 128 vs. 192 at equal updates on 16 digits.

- Reference: middle `ABCBCBCD`, width 128, 796,685 parameters, 24,000 updates, 1,536,000 draws (online uniform), 0.789 PFLOPs.
- Candidate: middle `ABCBCBCD`, width 192, 1,784,845 parameters, 24,000 updates, 1,536,000 draws (online uniform), 1.738 PFLOPs.
- Prior direction: candidate.

Decision: **candidate**.
Loss gap -0.2943, paired 95% interval [-0.8849, +0.2964], candidate lower in 4/5 pairs.
Hard test accuracy: 24.70% vs 37.39%. Gap +12.69 points, paired 95% interval [-11.68, +37.05], 4/5 positive. Learned: 4/5 vs 5/5. Hard loss 0.5979 vs 0.3037; mean wall seconds 328.2 vs 575.0. Median speed ratio 0.57x.
Reference, common cascades 2-7: 48.22% accuracy, 0.3578 loss.
Candidate, common cascades 2-7: 67.55% accuracy, 0.0737 loss.
The fresh comparison matched the predicted direction.

Selected validation rates: 0.001 vs 0.0003. Training 2.228 h (22.75 estimated PFLOPs); pilot / confirmation job time 0.998 / 1.255 h.

**Decision for the next trial:** The intervention reduced loss. Test its next scale or transfer. Width 192 vs. 256 at equal updates on 16 digits.

[Plan](round-68/plan.json) / [Selection](round-68/selection.json) / [Evidence](round-68/complete.json)

## Round 69: Width 192 vs. 256 at equal updates at 16 digits, 128,000 reference block-steps

The intervention reduced loss. Test its next scale or transfer. Width 192 vs. 256 at equal updates on 16 digits.

- Reference: middle `ABCBCBCD`, width 192, 1,784,845 parameters, 16,000 updates, 1,024,000 draws (online uniform), 1.159 PFLOPs.
- Candidate: middle `ABCBCBCD`, width 256, 3,166,221 parameters, 16,000 updates, 1,024,000 draws (online uniform), 2.038 PFLOPs.
- Prior direction: candidate.

Decision: **learning-limited**.
Loss gap +0.5965, paired 95% interval [-0.0871, +1.2802], candidate lower in 1/5 pairs.
Hard test accuracy: 25.52% vs 9.84%. Gap -15.69 points, paired 95% interval [-30.12, -1.25], 0/5 positive. Learned: 5/5 vs 2/5. Hard loss 0.3492 vs 0.9458; mean wall seconds 386.6 vs 557.1. Median speed ratio 0.69x.
Reference, common cascades 2-7: 51.03% accuracy, 0.1159 loss.
Candidate, common cascades 2-7: 19.77% accuracy, 0.7728 loss.

Selected validation rates: 0.0003 vs 0.0003. Training 2.317 h (28.77 estimated PFLOPs); pilot / confirmation job time 1.040 / 1.311 h.

**Decision for the next trial:** Learning was unstable. Check data or optimization before scaling up. Uniform vs. 25% hard-cascade training on 16 digits.

[Plan](round-69/plan.json) / [Selection](round-69/selection.json) / [Evidence](round-69/complete.json)

## Round 70: Uniform vs. 25% hard-cascade training at 16 digits, 288,000 reference block-steps

Learning was unstable. Check data or optimization before scaling up. Uniform vs. 25% hard-cascade training on 16 digits.

- Reference: middle `ABCBCBCD`, width 128, 796,685 parameters, 36,000 updates, 2,304,000 draws (online uniform), 1.184 PFLOPs.
- Candidate: middle `ABCBCBCD`, width 128, 796,685 parameters, 36,000 updates, 2,304,000 draws (25% hard mix), 1.184 PFLOPs.
- Prior direction: candidate.

Decision: **candidate**.
Loss gap -0.2768, paired 95% interval [-0.4000, -0.1537], candidate lower in 5/5 pairs.
Hard test accuracy: 38.75% vs 97.70%. Gap +58.95 points, paired 95% interval [+38.81, +79.09], 5/5 positive. Learned: 5/5 vs 5/5. Hard loss 0.2802 vs 0.0034; mean wall seconds 743.4 vs 776.5. Median speed ratio 0.93x.
Reference, common cascades 2-7: 70.85% accuracy, 0.0643 loss.
Candidate, common cascades 2-7: 96.98% accuracy, 0.0040 loss.
The fresh comparison matched the predicted direction.

Selected validation rates: 0.001 vs 0.001. Training 3.204 h (21.31 estimated PFLOPs); pilot / confirmation job time 1.122 / 2.111 h.

**Decision for the next trial:** The intervention reduced loss. Test its next scale or transfer. Late vs. middle with hard-cascade training on 16 digits.

[Plan](round-70/plan.json) / [Selection](round-70/selection.json) / [Evidence](round-70/complete.json)

## Round 71: Late vs. middle with hard-cascade training at 16 digits, 288,000 reference block-steps

The intervention reduced loss. Test its next scale or transfer. Late vs. middle with hard-cascade training on 16 digits.

- Reference: late `ABCDCDCD`, width 128, 796,685 parameters, 36,000 updates, 2,304,000 draws (25% hard mix), 1.184 PFLOPs.
- Candidate: middle `ABCBCBCD`, width 128, 796,685 parameters, 36,000 updates, 2,304,000 draws (25% hard mix), 1.184 PFLOPs.
- Prior direction: candidate.

Decision: **cost-limited**.
Validation screen only; no held-out claim.

Selected validation rates: 0.0003 vs 0.001. Training 1.389 h (9.47 estimated PFLOPs); pilot / confirmation job time 1.404 / 0.000 h.

**Decision for the next trial:** Previous verdict: cost-limited. Move to an unused control. Four shared vs. eight distinct blocks on 16 digits.

[Plan](round-71/plan.json) / [Selection](round-71/selection.json) / [Evidence](round-71/complete.json)

## Round 72: Four shared vs. eight distinct blocks at 16 digits, 288,000 reference block-steps

Previous verdict: cost-limited. Move to an unused control. Four shared vs. eight distinct blocks on 16 digits.

- Reference: middle `ABCBCBCD`, width 128, 796,685 parameters, 36,000 updates, 2,304,000 draws (online uniform), 1.184 PFLOPs.
- Candidate: whole `ABCDEFGH`, width 128, 1,589,773 parameters, 36,000 updates, 2,304,000 draws (online uniform), 1.184 PFLOPs.
- Prior direction: candidate.

Decision: **cost-limited**.
Validation screen only; no held-out claim.

Selected validation rates: 0.001 vs 0.001. Training 1.413 h (9.47 estimated PFLOPs); pilot / confirmation job time 1.427 / 0.000 h.

**Decision for the next trial:** Two projected time overruns. Stop for resource review.

[Plan](round-72/plan.json) / [Selection](round-72/selection.json) / [Evidence](round-72/complete.json)

## Next decision

Two projected time overruns. Stop for resource review.
