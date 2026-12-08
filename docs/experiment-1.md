# Experiment 1: loops versus steps at matched compute

Protocol: [protocol.md](protocol.md). Results: [analysis](../results/experiment-1/analysis.md),
[test table](../results/experiment-1/test.md), [figure](../results/experiment-1/test.png),
[learning-rate stage](../results/experiment-1/lr-validation.md).

**Status:** done. 90 confirmatory runs (6 arms × 3 budgets × seeds 1-5), test split scored
once, no diverged runs.

## Setup

- Budgets of 12,000, 24,000 and 48,000 block-steps, so a 2xL arm gets B / (2L) optimizer steps.
- Cosine schedule. Each arm uses the rate chosen at seed 0: 3e-3 for 2x1, 2x2 and 2x4; 1e-3 for 2x3, 2x6 and 6x1.
- Test accuracy uses 400 problems per cascade length. "Hard" is the mean over cascades 2-4.

## Pre-registered verdicts

| Budget | H1: mean D | Seeds D > 0 | H1 | Best loops by cascade 0-4 | H2 | H0 |
| ---: | ---: | ---: | --- | --- | --- | --- |
| 12,000 | +12.7 | 4/5 | supported | 1, 1, 1, 1, 3 | supported | holds |
| 24,000 | -5.1 | 1/5 | not supported | 3, 1, 1, 1, 3 | not supported | holds |
| 48,000 | +21.2 | 5/5 | supported | 3, 3, 3, 3, 3 | not supported | rejected |

D = [hard(2x3) - hard(2x1)] - [acc(2x3, 0) - acc(2x1, 0)].

**At 48,000, loops win at matched compute.** 2x3 beats 2x1 on cascades 2, 3 and 4. For example, it is 16.9 points
ahead on cascade 3, in 5 of 5 seeds. Both arms average at least 99.9% on cascade 0. This rejects H0 (one loop is never beaten).

**The 12,000 verdicts are artifacts of the rules.** They are reported as the protocol requires, but they do
not show loops helping:

- 2x3 scored at most 0.25% on cascade 0 in 4 of 5 seeds; it had not learned. D is a difference of gaps, so it is
  positive whenever 2x3 loses by less on hard cascades than on easy ones. In seed 3, for example, 2x1
  learned (100% on cascade 0) and 2x3 did not, giving D = +58.7.
- 2x1 has the higher mean accuracy at every cascade from 0 to 3.
- H2 passes only because 3 loops are best at cascade 4, the bucket whose single answer `09999~` a
  model can score on without learning.

**At 24,000, one loop is as good or better.** 2x1 leads 2x3 on hard cascades (62.4% against 57.6%),
and 2x4 and 2x6 have mostly not learned.

## Exploratory

**The best loop count grows with the budget.** Mean hard accuracy (%) for the 2-block arms:

| Budget | 2x1 | 2x2 | 2x3 | 2x4 | 2x6 | 6x1 (untied) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12,000 | **29.1** | 11.2 | 16.1 | 5.5 | 8.0 | 24.1 |
| 24,000 | **62.4** | 51.4 | 57.6 | 16.5 | 13.3 | 71.8 |
| 48,000 | 61.8 | 73.6 | **83.0** | 44.8 | 31.6 | 84.2 |

**Learning onset predicts which arms are still at zero.** [Experiment 4](experiment-4.md) found that
loops do not cut the optimizer steps needed to start learning. Each Exp 1 arm was predicted to
learn if its step count was at least Experiment 4's median onset at the same rate. That
prediction matches the majority outcome (final validation cascade-0 accuracy >= 90%) in 16 of
18 arm-budget cells ([table](../results/experiment-4/analysis.md#exploratory-experiment-1-runs-predicted-from-onset-steps)).
Both misses were predicted to learn by thin margins (6,000 steps against an onset of 5,900;
2,000 against 1,800), and Experiment 1 decays its rate where Experiment 4 does not.

**Robustness to the cascade-4 caveat.** Without cascade 4, D at 48,000 is +11.2 (4/5 seeds > 0)
and still meets the H1 rule. At 12,000 it is +5.0 (4/5); at 24,000 it is -8.9 (1/5).

**Untied blocks.** 6x1, with 3x the parameters of 2x3, leads 2x3 on hard cascades at 12,000 and 24,000
(+14.8 points at cascades 2 and 3 at 24,000, 5/5 seeds). The two are level at 48,000.

## Interpretation

Loops help at matched compute only after the budget covers their delayed start. Each extra loop
divides the optimizer steps, and a looped model needs about as many steps to start learning as an
unlooped one. Below that point the extra loops are wasted; above it, loops buy accuracy on long
carry chains. Here 3 loops overtook 1 loop between 24,000 and 48,000 block-steps. 4 and 6 loops
had not caught up by 48,000.

## Limitations

- One learning rate per arm, chosen at 24,000 on seed 0. The rate changes onset a lot (Experiment 4).
  An exploratory check after the fact ([rate check](rate-check.md)) filled the rate grid at 48,000
  for both arms and selected on validation over seeds 1-5. Both arms then take 1e-3, and 2x3 leads
  2x1 on cascades 2-3 by only +3.1 points (3/5 seeds), below the rule. So the 48,000 win depends on
  the rate choice. [Experiment 7](experiment-7.md) retested it on fresh seeds with each arm's
  rate tuned at each budget: -0.2 points (2/5 seeds) at 48,000, not supported.
- Three budgets, so the crossover is located only to within a factor of 2.
- H1's D can be positive when the looped arm has not learned. The uninformative rule covers only
  both arms at floor or ceiling.
- The cascade-4 bucket has one answer. Seed spread is large at 12,000 and for 2x4 and 2x6.
- One task, one width, tiny models.
