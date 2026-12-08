# Experiment 1 protocol: loops versus optimizer steps at matched compute

Fixed on 2026-12-08, before any confirmatory run. Any later change goes under
[Deviations](#deviations), with its date and reason.

## Question

At fixed stored parameters and fixed training compute, should a small Transformer
spend compute on loops (applying the same blocks more times) or on more optimizer
steps? Does the answer depend on carry-cascade length?

## Task

- **Problems:** 4-digit addition with zero-padded operands. The prompt looks like `0123+4567=`.
- **Answers:** a fixed 5 digits, most significant first, then a stop token: `04690~`.
  - Every problem therefore has the same token length.
- **Difficulty:** the *cascade length* (0–4) is the longest run of adjacent columns whose digits sum to exactly 9.
  - A carry entering the run passes through all of it, so the leading answer digits depend on every column in the run.
- **Training data:** fresh, uniformly random pairs at every step.
  - 10% of unordered pairs are reserved for validation and 10% for test, chosen by hash. They are never trained on.
- **Scoring:** exact match of the full answer, reported for each cascade length.
  - Validation uses 200 problems per cascade length; test uses 400. Every run sees the same problems.

## Arms

Each arm has width 128 and 4 heads. The budget B counts block-steps: optimizer steps × blocks × loops.

| Arm | Block applications | Parameters | Optimizer steps | Training FLOPs at B = 24,000 |
| --- | ---: | ---: | ---: | ---: |
| 2 blocks × 1 loop | 2 | 400,141 | B / 2 | 2.782e13 |
| 2 blocks × 2 loops | 4 | 400,141 | B / 4 | 2.777e13 |
| 2 blocks × 3 loops | 6 | 400,141 | B / 6 | 2.775e13 |
| 2 blocks × 4 loops | 8 | 400,141 | B / 8 | 2.774e13 |
| 2 blocks × 6 loops | 12 | 400,141 | B / 12 | 2.773e13 |
| 6 blocks × 1 loop (reference) | 6 | 1,193,229 | B / 6 | 2.775e13 |

- **Budgets:** B = 12,000, 24,000 and 48,000 block-steps. Training FLOPs match within 0.3% across arms at each budget.
- **Training:**
  - AdamW with weight decay 0.01 and batch 64, gradient clipping at 1.0, FP32.
  - Learning rate: linear warmup over the first 5% of steps, then cosine decay to 10% of the peak by the final step.

## Procedure

1. **Learning rate (seed 0).**
   - Train every arm at B = 24,000 with peak rates 3e-4, 1e-3 and 3e-3.
   - Each arm keeps the rate with the highest final validation macro accuracy (the mean over cascade lengths, shown in the `macro` column of `summarize`). Ties go to the lower rate.
   - That rate is used at every budget. Seed 0 is excluded from the analysis.
2. **Confirmatory runs.**
   - Seeds 1–5 × 6 arms × 3 budgets, 90 runs.
   - A seed sets both the initialization and the data order.
3. **Test.**
   - After all 90 runs finish, score the final checkpoint of each run on the test split once.
   - Test results are not used to change anything above.
4. **Divergence.**
   - A run whose training loss becomes NaN or infinite is stopped and recorded as diverged.
   - In both stages it scores 0% at every cascade length.

## Hypotheses and decision rule

Notation:

- acc(arm, k) is test accuracy at cascade length k, in percentage points.
- hard(arm) is the mean of acc over k = 2, 3 and 4.
- All of the following are evaluated separately at each budget.

Hypotheses:

- **H1 (primary):** looping helps hard problems more than easy ones.
  - Define D = [hard(2×3) − hard(2×1)] − [acc(2×3, 0) − acc(2×1, 0)].
  - H1 is supported if the mean D over seeds is at least 5 points and D > 0 in at least 4 of 5 seeds.
- **H2:** the best loop count grows with difficulty.
  - L\*(k) is the loop count among the 2-block arms with the highest mean acc at cascade k. Ties go to the smaller loop count.
  - H2 is supported if L\*(k) never decreases as k grows and L\*(4) > L\*(0).
- **H0 (expected from Schwethelm et al. 2026):** one loop is never beaten.
  - H0 holds if no looped 2-block arm beats 2×1 at any cascade length by a mean of at least 5 points with the same sign in at least 4 of 5 seeds.

Reporting:

- Every per-seed value is published. There are no p-values.
- If both 2×1 and 2×3 are at or above 98%, or at or below 2%, at every cascade length for a budget, then H1 at that budget is reported as uninformative, not as unsupported.
- These rules are implemented in [analysis.py](../loopbudget/analysis.py) and tested in [test_loopbudget.py](../tests/test_loopbudget.py).

## Exploratory analyses

These are reported separately from the hypotheses:

- How each result changes with the budget.
- Unique versus shared blocks at equal depth and compute: 6×1 versus 2×3.
- Test-time loop counts that differ from training, via `evaluate --loops`.
- Natural accuracy, which weights cascade lengths by how often they occur.
  - At 4 digits the frequencies are 65.6%, 31.6%, 2.6%, 0.18% and 0.01% for cascade lengths 0–4.

## Known limitations

- Each arm uses one learning rate, tuned only at the middle budget.
- Every cascade-4 problem has the same answer, `09999~`. That bucket may partly reward recognizing a pattern rather than computing a carry.
- The width and the 4-digit task are fixed. Results may not transfer to other sizes or tasks.

## Calibration (completed; validation only)

These two runs were used only to choose the budgets:

- 2×1 and 2×3, seed 0, learning rate 1e-3, one 96,000 block-step cosine schedule each.
- Values in the table are validation accuracy (%) at intermediate checkpoints.
- Data: [curves.csv](../results/calibration/curves.csv).

| Block-steps | 2×1 natural | 2×1 cascade 2–4 | 2×3 natural | 2×3 cascade 2–4 |
| ---: | ---: | ---: | ---: | ---: |
| 8,000 | 1.9 | 2.5 | 0.3 | 0.0 |
| 16,000 | 95.5 | 34.2 | 90.7 | 30.3 |
| 24,000 | 94.3 | 71.3 | 97.7 | 64.3 |
| 32,000 | 97.6 | 41.8 | 99.5 | 86.7 |
| 48,000 | 99.3 | 80.8 | 99.8 | 94.7 |
| 64,000 | 100.0 | 100.0 | 100.0 | 100.0 |

Takeaways:

- Both arms learn the task completely by 64,000 block-steps.
  - Below that, hard-problem accuracy swings widely between checkpoints. For 2×3 at cascade 4 it went from 99.0% at 32,000 to 20.0% at 40,000.
  - This is why the protocol uses 5 seeds and scores only the final, annealed checkpoint.
- The chosen budgets span the transition.
- Measured speed on an RTX 2070 was 7.0 ms per block-step for 2×1 and 5.3 ms for 2×3.
  - Estimated total: about 40 minutes for the learning-rate stage and about 4 hours for the confirmatory runs.

## Commands

Run all three stages in order. The script can be restarted and skips finished work:

```powershell
.\.venv\Scripts\python.exe scripts\run_experiment_1.py
```

The same stages, run step by step:

```powershell
# 1. Learning rate (18 runs), then apply the selection rule
.\.venv\Scripts\python.exe -m loopbudget sweep --loops 1 2 3 4 6 --budgets 24000 --lrs 0.0003 0.001 0.003 --seeds 0 --output runs\exp1-lr --device cuda
.\.venv\Scripts\python.exe -m loopbudget sweep --blocks 6 --loops 1 --budgets 24000 --lrs 0.0003 0.001 0.003 --seeds 0 --output runs\exp1-lr --device cuda
.\.venv\Scripts\python.exe -m loopbudget select-lr --runs runs\exp1-lr --output results\experiment-1\learning-rates.json

# 2. Confirmatory runs: one command per arm, using its chosen rate in place of <lr>
.\.venv\Scripts\python.exe -m loopbudget sweep --blocks 2 --loops 1 --budgets 12000 24000 48000 --lrs <lr> --seeds 1 2 3 4 5 --output runs\exp1 --device cuda

# 3. Test once, after all 90 runs, then apply the decision rules
.\.venv\Scripts\python.exe -m loopbudget evaluate --runs runs\exp1 --split test
.\.venv\Scripts\python.exe -m loopbudget summarize --runs runs\exp1 --split test --csv results\experiment-1\test.csv --plot results\experiment-1\test.png
.\.venv\Scripts\python.exe -m loopbudget analyze --runs runs\exp1 --split test --output results\experiment-1\analysis.md
```

Re-running a sweep skips finished runs, so an interrupted sweep can simply be restarted.

## Deviations

None yet.
