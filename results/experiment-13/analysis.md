# Experiment 13: batch efficiency

Source `c953291bdf796a090c70e53704419b7ae5d171d2`. Fixed 3,072,000 training draws per run. Wall time includes setup, training, validation and saving, not held-out scoring.

| Batch | Mean wall s | Examples/s | Speed vs prior best | Validation gap (points) | Retained batch |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 222.66 | 13,797 | 1.00x | +0.00 | 64 |
| 128 | 183.30 | 16,760 | 1.21x | +24.42 | 128 |
| 256 | 165.77 | 18,532 | 1.11x | +32.54 | 256 |
| 512 | 157.76 | 19,473 | 1.05x | +29.83 | 256 |
| 1024 | 153.07 | 20,070 | 1.08x | -7.79 | 256 |

Exploration stopped: two misses. Pilot scores are validation only.

Batch 256 vs 64: median 1.28x (5/5 faster), test accuracy gap +0.83 points, paired 95% interval [-27.20, +28.85].

No confirmed efficiency gain. Retain the baseline; investigate update loss or data preparation.

One task, fixed rate, shared machine. Larger batches change the number of updates. No historical results or default training settings were changed.
