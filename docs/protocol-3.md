# Experiment 3 protocol: written versus latent carries

Pre-registered. Written on 2026-12-08 while Experiment 1's learning-rate stage was
running. The seed-0 validation logs of that stage were visible. No Experiment 1
confirmatory results, no Experiment 2 results and no test results had been seen.
Changes after this commit go under Deviations, with reasons.

## Question

At a fixed training budget and a fixed parameter count, is it better to compute carries
**explicitly** (write them as tokens before the answer) or **latently** (loop the same
blocks more times per token)? Does the answer change when long carry cascades are never
seen in training?

The explicit arm turns a serial dependency into one local step per written token. The
latent arm must resolve the whole chain inside its forward pass. Related work: scratchpads
and chain of thought (Nye et al. 2021, Wei et al. 2022), reversed-order arithmetic (Lee et
al. 2023), and looped Transformers (see [related-work.md](related-work.md)).

## Arms

All arms have 2 distinct blocks and 400,141 parameters. The vocabulary already contains
every symbol used, so parameter counts are equal.

| Arm | Output for 4999+5001= | Tokens per example | Steps at 48,000 | Source |
| --- | --- | ---: | ---: | --- |
| plain 2x1 | `10000~` | 15 | 24,000 | Experiment 1 / 2 runs |
| plain 2x3 (latent) | `10000~` | 15 | 8,000 | Experiment 1 / 2 runs |
| reversed 2x1 | `00001~` (least significant digit first) | 15 | 24,000 | new |
| carries 2x1 (explicit) | `1111=10000~` (carry out of each column, least significant first, then the sum) | 20 | 18,000 | new |

**Compute matching.** The budget counts block-steps at the plain length of 15 tokens. A
format with L tokens per example gets steps = budget x 15 / (blocks x loops x L), so
training FLOPs match to within 1% (`training_flops`). Inference cost is not matched. Block
applications per problem (prompt plus output): plain 2x1 30, reversed 2x1 30,
carries 2x1 40, plain 2x3 90.

**Pairing.** At a given seed, a new 2x1 run has the same initial weights and sees the same
sequence of training problems as the plain 2x1 run. Only the output text and the step
count differ. `initial_state` depends on `init_seed` and the data stream on `data_seed`,
not on the format.

## Design

| Setting | Value |
| --- | --- |
| Regimes | **seen**: all cascades in training, as in Experiment 1. **unseen**: `--train-max-cascade 1`, as in Experiment 2 (run suffix `-c1`). |
| Learning rate | Per new format: 2x1, seed 0, 24,000 block-steps, rates {3e-4, 1e-3, 3e-3}, validation split, all cascades. Highest macro accuracy wins; ties go to the lower rate (same code as Experiment 1). Plain arms keep Experiment 1's choices. |
| Primary budget | 48,000 block-steps, seeds 1-5, both regimes |
| Other budgets | 24,000 and 12,000 block-steps, seeds 1-5, seen regime only |
| Test | Test split, 400 problems per cascade bucket (0-4), final checkpoint, scored once |
| Scoring | **Strict**: the whole output must equal the reference, written carries included. One teacher-forced pass then equals greedy decoding (tested). This is conservative for the carries arm. |

Runs go to `runs/exp3/{format}` and `runs/exp3/{format}-c1`; results go to
`results/experiment-3/`.

## Decision rules

Gap G = hard(candidate) - hard(baseline), paired by seed, where hard = mean test accuracy
over cascades 2-4. A rule is **supported** if mean G >= 5 points and G > 0 in at least
4 of 5 seeds. It is **baseline better** under the mirrored rule (mean G <= -5 and G < 0
in at least 4 seeds). It is **uninformative** if both arms' seed-mean accuracy is >= 98%
or <= 2% at every cascade. Diverged runs score 0 everywhere.

- **H4 (primary, seen):** at 48,000 block-steps, carries 2x1 beats plain 2x3.
- **H5 (primary, unseen):** at 48,000 block-steps with cascades >= 2 never trained,
  carries 2x1 beats plain 2x3 (Experiment 2's runs).
- **Secondary**, same rule: carries 2x1 vs plain 2x1 (the scratchpad on the same model),
  reversed 2x1 vs plain 2x3 and vs plain 2x1 (output order alone, no extra tokens), and
  carries 2x1 vs reversed 2x1. Reported at 48,000 in both regimes; all five comparisons are
  also reported at 24,000 and 12,000 in the seen regime.

`analysis.md` also reports the cascade-0 gap, so a hard-cascade gain that comes with an
easy-cascade loss is visible.

## Exploratory (not decision rules)

1. **Ripple breakdown** of every new arm, as in Experiment 2.
2. **Faithfulness of written carries** (`loopbudget.explore.faithfulness`). From the
   prompt alone: how often the carries and the sum are each right. Then, for every test
   problem a model solves, flip one carry bit at a time and let it write the sum. We count
   how often the sum follows the flipped bits (the sum they imply column by column) and how
   often it stays at the true sum. High "follows" means the model uses what it wrote.

## Limitations

- Strict scoring counts a wrong carry bit as a wrong answer even when the sum is right.
  Exploratory 2 reports how often that happens.
- The written carries contain the answer's leading digit (the last carry bit).
- Learning rates were searched for 2x1 only. A looped arm on top of written carries is
  not tested.
- One task, one width, tiny models: a result here is evidence about this setting only.

## Commands

```powershell
.\.venv\Scripts\python.exe scripts\run_experiment_3.py   # waits for Experiment 2, then runs
```

## Deviations

None yet.
