# Related work

The initial entries were checked against their arXiv abstract pages on 2026-12-08.
Later checks are dated below. A venue is listed only if it could be verified.

## Closest work and how this project differs

| Paper | Overlap | Difference |
| --- | --- | --- |
| Zhang et al. 2026, *When Does Recurrence Become an Algorithm? Convergence Selection in Weight-Tied Looped Transformers* ([2607.20594](https://arxiv.org/abs/2607.20594)) | Ties the number of loops needed to the length of a serial dependency; includes an increment-with-carry task. | Varies the loop budget, not loops against optimizer steps at matched training compute; dependency grows with sequence length. |
| Quirke, Neo & Barez 2024, *Understanding Addition and Subtraction in Transformers* ([2402.02619](https://arxiv.org/abs/2402.02619)) | Finds that small 2–3 layer models fail on long carry cascades; adding cascades to the training data fixes this. | Studies fixed-depth models and data enrichment; no looping. |
| McLeish et al. 2024, *Transformers Can Do Arithmetic with the Right Embeddings* ([2405.17399](https://arxiv.org/abs/2405.17399)), NeurIPS 2024 | Looped/recurrent models on addition; Abacus embeddings and input injection. | Goal is length generalization; no carry-cascade axis and no matched-compute trade-off. |
| Schwethelm et al. 2026, *How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models* ([2604.21106](https://arxiv.org/abs/2604.21106)) | Measures looping at matched training compute: shared recurrences raise validation loss compared with unique blocks (recurrence exponent φ = 0.46). | Language-model loss at scale; no per-difficulty analysis. |
| Saunshi et al. 2025, *Reasoning with Latent Thoughts: On the Power of Looped Transformers* ([2502.17416](https://arxiv.org/abs/2502.17416)), ICLR 2025 | A k-layer model looped L times nearly matches a kL-layer model on addition and multi-hop tasks. | Compares effective depth, not training compute. |

**Novelty boundary.** No paper found asks how the best loop count, at fixed
parameters and fixed training compute, changes with carry-cascade length at fixed
operand and answer length. That claim depends on this search; recheck it before
publishing results.

**Loop-law phase (H22).** Parcae and Schwethelm et al. fit looped language models
at scale; Experiment 11 borrowed the IsoFLOP-slice method of Hoffmann et al. 2022,
*Training Compute-Optimal Large Language Models* ([2203.15556](https://arxiv.org/abs/2203.15556)),
checked 2026-12-30. The [registered study](loop-law.md) asks something narrower: does the
IsoFLOP-optimal loop count follow one power law across compute, task length and
width, and does that law predict held-out length/width pairs better than compute
alone? We found no prior test of that held-out prediction on a controlled task.

**Transfer tests (H26/H27), checked 2027-01-02.** The [original forecast](../results/campaign/loop-law.md)
did not beat compute alone. The [follow-up review](transfer-law.md) separates
predicting a fitted optimum from choosing a low-loss depth before training.
Parcae already links loops and data; the iso-depth exponent of Schwethelm et al.
measures a different trade-off. We test whether a reserve of optimizer updates
beats even a width-only choice on new lengths. Fu et al. 2026, *Simply Stabilizing
the Loop via Fully Looped Transformer* ([2605.18797](https://arxiv.org/abs/2605.18797v6)),
report stable training through 12 loops in their configurations by exposing
recurrent state to every layer and injecting it through attention. This gives
an alternative explanation for failed deep runs: our estimates may depend on
the architecture and training recipe, not only on the task.

**Faster measurement (Experiment 14).** Hägele et al. 2024, *Scaling Laws and
Compute-Optimal Training Beyond Fixed Training Durations* ([2405.18392](https://arxiv.org/abs/2405.18392)),
NeurIPS 2024 spotlight per the abstract page, checked 2026-12-31: a constant learning rate with a short
cooldown scales like cosine and lets fewer, reusable runs measure scaling. The
[registered check](protocol-14.md) first asks whether this schedule, and training
several runs as one stacked model, leave our loop-law answers unchanged.

## Looped and recurrent-depth models

- Dehghani et al. 2018, *Universal Transformers* ([1807.03819](https://arxiv.org/abs/1807.03819)), ICLR 2019: weight-shared depth recurrence with per-position halting.
- Graves 2016, *Adaptive Computation Time for Recurrent Neural Networks* ([1603.08983](https://arxiv.org/abs/1603.08983)): learned number of compute steps, including on integer addition.
- Giannou et al. 2023, *Looped Transformers as Programmable Computers* ([2301.13196](https://arxiv.org/abs/2301.13196)), ICML 2023: hand-set looped Transformers can run iterative programs.
- Fan et al. 2024, *Looped Transformers for Length Generalization* ([2409.15647](https://arxiv.org/abs/2409.15647)), ICLR 2025: an adaptive number of loop steps generalizes to longer inputs, including addition.
- Geiping et al. 2025, *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* ([2502.05171](https://arxiv.org/abs/2502.05171)), NeurIPS 2025: a 3.5B model that scales test-time compute by iterating a recurrent block.
- Jolicoeur-Martineau 2025, *Less is More: Recursive Reasoning with Tiny Networks* ([2510.04871](https://arxiv.org/abs/2510.04871)): a 2-layer, 7M-parameter recursive model on ARC-AGI.
- Kohli et al. 2026, *Loop, Think, & Generalize: Implicit Reasoning in Recurrent-Depth Transformers* ([2604.07822](https://arxiv.org/abs/2604.07822)), COLM 2026: more test-time recurrence extrapolates to deeper compositions; too many loops "overthink".
- Prairie et al. 2026, *Parcae: Scaling Laws For Stable Looped Language Models* ([2604.12946](https://arxiv.org/abs/2604.12946)): at a fixed FLOP budget, looping and data should be scaled together.
- Shaowen Wang et al. 2026, *SMELT: Scaling Laws for Compute-Matched MoE Looped Transformers* ([2609.01343](https://arxiv.org/abs/2609.01343)): looping the middle MoE layers saves 6.8–18.0% of training FLOPs.
- Sesodia et al. 2026, *Inside the Loop: A Mechanistic Study of Looped Transformers on Permutation Traversal* ([2610.24135](https://arxiv.org/abs/2610.24135)): weight tying succeeds where an equally deep untied model fails.
- Wenjun Feng et al. 2026, *Recurloop Transformer: Superposition Across Depth and Tokens* ([2612.03907](https://arxiv.org/abs/2612.03907)): combines depth loops with cross-token loops.
- Le et al. 2026, *Looped Transformers: Architecture, Training, and Inference* ([2611.35712](https://arxiv.org/abs/2611.35712)): survey.

## Explicit versus latent reasoning

- Nye et al. 2021, *Show Your Work: Scratchpads for Intermediate Computation with Language Models* ([2112.00114](https://arxiv.org/abs/2112.00114)): writing intermediate steps lets Transformers do multi-step computations such as long addition.
- Wei et al. 2022, *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models* ([2201.11903](https://arxiv.org/abs/2201.11903)), NeurIPS 2022: written intermediate reasoning improves multi-step problems.
- Lee et al. 2023, *Teaching Arithmetic to Small Transformers* ([2307.03381](https://arxiv.org/abs/2307.03381)), ICLR 2024: output format (including reversed digits) and scratchpads change arithmetic accuracy and sample efficiency.
- Hao et al. 2024, *Training Large Language Models to Reason in a Continuous Latent Space* ([2412.06769](https://arxiv.org/abs/2412.06769)), COLM 2025: Coconut reasons through continuous hidden states instead of written chain-of-thought.
