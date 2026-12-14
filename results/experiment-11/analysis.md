# Experiment 11: compute-optimal loop counts

Source commit: `29c3791dcc734bcd709fff7da1eb56e56508e455`. Test seed 20261213, 400 problems per cascade. Seeds [501, 502]. Finished budgets: 24,000, 48,000, 96,000, 192,000, 384,000 block-steps.

Each cell is one loop count at one compute budget, trained at every grid rate; the rate with the lowest mean validation loss is selected per cell and only its test results enter the IsoFLOP analysis. Hard loss is the mean teacher-forced output-token cross-entropy on test cascades [2, 3, 4, 5, 6, 7]; hard accuracy is exact match on the same cascades.

## H16: does the compute-optimal loop count grow with compute?

| Block-steps | Est. FLOPs | L* (loss) | L* seed 501 | L* seed 502 | L* (accuracy) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 24,000 | 5.08e+13 | 1.00 (edge) | 1.00 (edge) | 1.00 (edge) | 1.00 (edge) |
| 48,000 | 1.02e+14 | 1.00 (edge) | 1.00 (edge) | 1.00 (edge) | 1.00 (edge) |
| 96,000 | 2.03e+14 | 1.50 | 1.00 (edge) | 2.17 | 1.34 |
| 192,000 | 4.07e+14 | 2.34 | 2.00 (edge) | 2.60 | 2.30 |
| 384,000 | 8.14e+14 | 3.49 | 8.00 (edge) | 3.05 | 3.78 |

- primary, hard loss: exponent +0.483 (L* ~ compute^exponent); single-seed exponents +0.700, +0.459; L* ratio largest/smallest budget 3.49. Verdict: **supported**.
- secondary, hard accuracy: exponent +0.504 (L* ~ compute^exponent); single-seed exponents +0.646, +0.493; L* ratio largest/smallest budget 3.78. Verdict: **supported**.

## H17: are learning failures gated by updates rather than compute?

Across 120 grid-rate runs, the best per-rate threshold on optimizer updates misclassifies 13 runs and the best threshold on block-steps misclassifies 27. Verdict: **not supported**.

| Rate | Runs | Update threshold | Errors | Block-step threshold | Errors |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.001 | 40 | 12,000 | 5 | 48,000 | 9 |
| 0.003 | 40 | 12,000 | 4 | 48,000 | 10 |
| 0.006 | 40 | 12,000 | 4 | 96,000 | 8 |

## Cells at the selected rate

Geometric-mean hard loss / mean hard accuracy (%) / learned seeds / selected rate.

| Loops | 24,000 | 48,000 | 96,000 | 192,000 | 384,000 |
| ---: | --- | --- | --- | --- | --- |
| 1 | 0.169 / 47.1 / 2/2 / 0.003 | 0.132 / 57.1 / 2/2 / 0.006 | 0.121 / 67.1 / 2/2 / 0.003 | 0.072 / 70.6 / 2/2 / 0.006 | 0.200 / 48.6 / 2/2 / 0.006 |
| 2 | 0.682 / 16.4 / 1/2 / 0.001 | 0.418 / 27.0 / 1/2 / 0.001 | 0.106 / 58.3 / 2/2 / 0.003 | 0.004 / 97.6 / 2/2 / 0.006 | 0.008 / 97.3 / 2/2 / 0.006 |
| 4 | 1.496 / 0.1 / 0/2 / 0.003 | 0.692 / 14.2 / 1/2 / 0.003 | 0.266 / 48.1 / 2/2 / 0.003 | 0.052 / 74.8 / 2/2 / 0.003 | 0.010 / 87.7 / 2/2 / 0.006 |
| 8 | 1.663 / 0.7 / 0/2 / 0.001 | 1.585 / 0.0 / 0/2 / 0.003 | 1.430 / 0.0 / 0/2 / 0.003 | 0.226 / 55.1 / 2/2 / 0.001 | 0.023 / 86.5 / 2/2 / 0.001 |

`*` = the selected rate is still at the edge of the rates tried.

## Exploratory: separable fit

Loss = E + A (U/u0)^-alpha + B L^-beta, U = updates, L = loops, fitted to the cells above. Under fixed block-steps this implies L* ~ compute^(alpha/(alpha+beta)).

- All finished budgets: E=0.0000, A=0.0329, B=0.0260, alpha=1.85, beta=3.00, u0=16,971; RMS log error 1.182; implied exponent 0.381.
- Fitted without the 384,000 budget, the model predicts its optimal loop count 2.49 (observed 3.49) and these losses:

| Loops | Observed | Predicted | Ratio |
| ---: | ---: | ---: | ---: |
| 1 | 0.1997 | 0.0189 | 0.09 |
| 2 | 0.0080 | 0.0036 | 0.45 |
| 4 | 0.0100 | 0.0050 | 0.50 |
| 8 | 0.0235 | 0.0169 | 0.72 |

## Interpretation limits

- One task (eight-digit addition), one width and two stored blocks; loop counts and budgets are powers of two, so optima between grid points come from a quadratic fit in log2(loops).
- Two seeds per rate; the selected rate and its test result come from the same seeds (different splits), which can slightly favour every cell equally.
- An exponent from five budgets is a description of this range, not an extrapolation guarantee.

![IsoFLOP curves](isoflop.png)

![Loss and learning on the loop-update lattice](lattice.png)

![Learning curves against updates and block-steps](onset.png)

![IsoFLOP curves at each fixed rate](rates.png)
