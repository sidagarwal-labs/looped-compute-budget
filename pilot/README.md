# Pilot code (Experiment 0)

A frozen copy of the code that produced [Experiment 0](../docs/experiment-0.md).
New experiments use [`loopbudget`](../loopbudget/). Keep this file unchanged so the
pilot stays reproducible.

## Reproduce one seed

```powershell
.\.venv\Scripts\python.exe pilot\looped_addition.py train --architecture dense --blocks 2 --loops 1 --steps 1000 --device cuda --output runs\exp0-dense-2
.\.venv\Scripts\python.exe pilot\looped_addition.py train --architecture looped --blocks 2 --loops 3 --steps 1000 --device cuda --output runs\exp0-loop-2x3
.\.venv\Scripts\python.exe pilot\looped_addition.py train --architecture dense --blocks 6 --loops 1 --steps 1000 --device cuda --output runs\exp0-dense-6
.\.venv\Scripts\python.exe pilot\looped_addition.py evaluate --run runs\exp0-dense-2 --device cuda --output runs\exp0-dense-2\test.json
```

For the other seeds, add `--seed 43` or `--seed 44` to the training commands.

## Design

- **Task:** 2-digit operands, zero-padded prompts (`03+09=`), and unpadded answers ending in a stop token (`12~`).
- **Splits:**
  - 2,048 training, 128 validation and 128 test pairs, assigned by hashing the unordered pair so `a+b` and `b+a` share a split.
  - `longer` holds 128 three-digit pairs.
- **Model:** a pre-LayerNorm causal Transformer with width 128, 4 heads and fixed sinusoidal positions. `looped` reuses the same blocks `--loops` times.
- **Training:** answer-only cross-entropy, AdamW at a constant 3e-4, batch 64, gradient clipping at 1.0, FP32.
- **Scoring:** greedy decoding from the prompt; the answer must match exactly, including the stop token.
- **Seeds:** `--seed` sets initialization and batch order; `--data-seed` (2026) sets the dataset.
- **Other commands:** `resume`, `--amp`, test-time `--loops` sweeps in `evaluate`, and `plot`.
