# Experiment 2 protocol: unseen carry cascades

Pre-registered. Written on 2026-12-08 while Experiment 1's learning-rate stage was
running. The seed-0 validation logs of that stage were visible. No Experiment 1
confirmatory or test results had been seen. Changes after this commit go under
Deviations, with reasons.

## Question

If carry cascades of length 2 or more never appear in training, does spending a fixed
training budget on loops, rather than on more optimizer steps, raise accuracy on those
unseen cascades?

Experiment 1 asks this for cascades the model has seen. Here they are absent, which
tests whether looping helps a model *extrapolate* a serial dependency it was never
shown (compare Quirke et al. 2024, who fixed cascades by adding them to the data, and
Kohli et al. 2026; see [related-work.md](related-work.md)).

## Design

Identical to [Experiment 1](protocol.md) except:

| Setting | Experiment 2 |
| --- | --- |
| Training data | `--train-max-cascade 1`: any problem with cascade >= 2 is rejected and redrawn. That is 2.80% of uniform pairs. The answer `09999~` (cascade 4) never appears in training. |
| Arms | 2x1, 2x3, 2x6 (400,141 parameters); 6x1 (1,193,229) |
| Budget | 48,000 block-steps |
| Learning rate | Each arm's choice from Experiment 1's learning-rate stage (`results/experiment-1/learning-rates.json`). No new search. |
| Seeds | 1-5 for initialization and data. Initialization matches Experiment 1's runs at the same budget; the data stream differs because of the rejected problems. |
| Test | Test split, 400 problems per cascade bucket (0-4), final checkpoint, scored once. |

Run name suffix: `-c1`. Runs go to `runs/exp2`, results to `results/experiment-2/`.

## Decision rules

Computed by the same code as Experiment 1 (`loopbudget/analysis.py`) on the
Experiment 2 test scores. Cascades 2-4 are now unseen in training. Because the code is
shared, `results/experiment-2/analysis.md` labels these rules H1, H2 and H0.

- **H3 (primary): looping helps on unseen cascades.**
  D = [hard(2x3) - hard(2x1)] - [acc(2x3, 0) - acc(2x1, 0)], where hard = mean accuracy
  over cascades 2-4. Supported if mean D >= 5 points and D > 0 in at least 4 of 5 seeds.
  Uninformative if every seed-mean accuracy for 2x1 and 2x3 at every cascade is
  >= 98% or <= 2%.
- **Secondary, same rules as Experiment 1's H2 and H0:**
  - Does the best number of loops (among 1, 3, 6) rise with cascade length?
  - Does any looped two-block arm beat 2x1 at any cascade (mean >= 5 points, at least
    4 of 5 seeds)?

Diverged runs score 0 at every cascade, as in Experiment 1.

## Exploratory (not decision rules)

1. **Cost of the holdout:** per arm and cascade, Experiment 1 accuracy at 48,000
   block-steps minus Experiment 2 accuracy, paired by seed.
2. **Test-time loops:** run every model with 1, 2, 3, 4, 6, 8 and 12 loops on the test
   split (Experiment 1 and Experiment 2 runs).
3. **Ripple breakdown:** split each cascade bucket by *ripple*, the longest run of
   sum-9 columns that a carry actually passes through (`Problem.ripple`). Cascade counts
   sum-9 runs whether or not a carry enters them. Natural frequencies at 4 digits
   (cascade, ripple):

   | (0,0) | (1,0) | (1,1) | (2,0) | (2,1) | (2,2) | (3,0) | (3,3) | (4,0) |
   | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
   | 65.61% | 19.24% | 12.35% | 1.71% | 0.045% | 0.855% | 0.135% | 0.045% | 0.010% |

   So about two-thirds of cascade-2 and three-quarters of cascade-3 test problems
   need the model to rule out a carry rather than pass one along.

## Limitations

- Cascade 4 has the single answer `09999~`, which training never shows.
- One task, one width, tiny models: a result here is evidence about this setting only.

## Commands

```powershell
.\.venv\Scripts\python.exe scripts\run_experiment_2.py   # waits for Experiment 1, then runs
```

## Deviations

None yet.
