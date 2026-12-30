# Running the experiments

Start with the [CPU check](../README.md#quick-start). The example spends 600 block-steps on
two blocks applied three times per update: 100 optimizer updates. It checks the training
pipeline, not the research claim. Use a new output directory for each independent run.

## Training and evaluation

For the tested Windows / Python 3.11 / CUDA 12.6 setup, create the virtual environment as
in the quick start, then install the CUDA wheel **before** the other requirements:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m loopbudget train --loops 3 --budget 24000 --output runs\example-gpu --device cuda
.\.venv\Scripts\python.exe -m loopbudget summarize --runs runs\example-gpu
```

Use `python -m loopbudget --help` in the activated environment for the CLI. The
[runners](../scripts/) implement individual studies. For a replication, start with the
corresponding [protocol](./), including its code revision, learning-rate selection,
fresh seeds and evaluation split. Keep the same source through final scoring.
Tune on validation only. The test split is for the registered comparison.

For the [coverage and transfer study](coverage-transfer.md), these standalone
CPU checks use small budgets, not the research settings. From the repository root:

```powershell
.\.venv\Scripts\python.exe -m loopbudget train --digits 8 --blocks 4 --placement middle --loops 3 --hard-percent 1 --budget 480 --output runs\mix-example --device cpu
.\.venv\Scripts\python.exe -m loopbudget train --digits 0 --answer-format pointer --blocks 4 --placement middle --loops 3 --budget 392 --output runs\pointer-example --device cpu
.\.venv\Scripts\python.exe -m loopbudget train --digits 0 --answer-format trace --blocks 4 --loops 1 --budget 392 --output runs\trace-example --device cpu
```

`--digits 0` selects non-arithmetic inputs with `pointer` or `trace`. Use
`summarize` on pointer runs separately from addition. The `--hard-percent`
option accepts 0, 1, 5 or 25 for online addition and records actual exposure;
it cannot be combined with `--hard-mix`, finite pools or filtered cascades.

- **Depth:** `--blocks 4 --placement middle --loops 3` applies `ABCBCBCD`.
  For `early`, `middle` and `late`, loops count passes through the chosen half,
  including the first. For `whole` they count passes through the full stack.
- **Compute:** for plain answers, block-steps = updates × applied depth. The
  [trainer](../loopbudget/train.py) adjusts updates for longer answers. Across widths,
  match estimated FLOPs instead of raw block-steps; see the [compute table](../results/experiment-9/plan.csv).
- **Data:** `--train-pool-size N` samples with replacement from a deterministic pool
  of unique unordered training pairs. Pools are nested at a fixed data seed and exclude
  both held-out splits. Check distinct pairs seen as well as draws. The default `0`
  samples online. With unrestricted online data, `--hard-mix` replaces one quarter of
  each batch with examples balanced across hard carry cascades.
- **Metrics:** hard accuracy and hard loss average equally over the specified cascade
  lengths, normally 2 through digits minus one. A cascade measures how far a carry
  *could* propagate, not how many carries occurred. The dashboard macro includes
  all buckets; it is not the primary hard metric.

## CUDA graphs

Use one worker on an idle GPU. Do not start another sweep alongside a factory experiment.

```powershell
.\.venv\Scripts\python.exe -m loopbudget sweep --cuda-graph --workers 1 --loops 1 3 --budgets 24000 --seeds 1 2 3 --output runs\graph-example --log runs\graph-example-pipeline.log --device cuda
```

`--cuda-graph` captures the FP32 step with capturable AdamW, not the original optimizer
bit for bit. Use it for new studies only and keep all arms in the same mode. Graph names
end in `-graph`; sweeps reject mixed modes. Warm-up and capture consume no training
batches or optimizer updates. `cuda_graph_setup_seconds` is separate from `train_seconds`,
which also excludes validation.

The [RTX 2070 benchmark](../results/performance/cuda-graph-shared.json) measured about
3× end-to-end speed-up for 1,200 updates, including setup, validation and saving.
Short jobs may not recover setup time. To repeat on an idle GPU:

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_cuda_graph.py --steps 1200 --rounds 3 --loops 1 3 --output runs\cuda-graph.json
```

## Screening

These commands read local evidence or estimate the cost of a new point. They do not
start GPU work. A public checkout does not include local checkpoints.

```powershell
.\.venv\Scripts\python.exe scripts\screen_scaling.py --quick 10 --frontier
.\.venv\Scripts\python.exe scripts\screen_scaling.py --quick 20 --cell blocks-8
# Width, stored blocks, loops, digits, pool (0 = online), full updates
.\.venv\Scripts\python.exe scripts\screen_scaling.py --quick 10 --point 256 2 4 12 1048576 24000
```

The quick screen uses two seeds per initial rate and 10% or 20% of the original
schedule. Prefixes start separately and produce no test scores. A [retrospective
replay](../results/performance/scouting/analysis.md) of 401 tuning trials cut summed
screening time from 41.44 to 3.27 job-hours at 10%, **not** confirmation time.
The shortlist [missed a slow-starting winner](../results/campaign/review-2026-12-16.md#one-time-forecast-follow-up-failed).
Keep required controls and scale endpoints. For two arms, skip shortlisting.
[Bounded rate selection](../loopbudget/scout.py) is a separate option that skips seeds
only if perfect scores cannot tie the leader.

Without `--quick`, the [original diagnostic](log.md#2026-12-14-fast-validation-screen)
looks for one seed and one rate per Experiment 12 configuration. `--train` opts into
real GPU work under the study locks and admission checks. Use it only on an idle,
eligible machine from a clean checkout. For a quick screen it requires one cell or point.
Estimated costs do not guarantee that a combination fits in memory.

## Monitoring

`.\.venv\Scripts\python.exe -m loopbudget dashboard` serves the [read-only dashboard](http://127.0.0.1:8050/).
Pass a `runs\<name>-pipeline.log` path to `sweep --log` for live progress. The campaign
panel separates pilots from confirmations and previous decisions from active trials.
The factory reporter uses `GET /api/activity`, which reads bounded log tails and checks
idle state instead of scanning all trials. An incomplete observation returns HTTP 503.

The [local factory](scaling-campaign.md#placement-and-scale) admits one GPU worker.
Create `runs\research.pause` locally or close or lock the
[work order](https://github.com/sidagarwal-labs/portfolio/issues/177) to hold new admissions.
Comments are feedback, not commands. See the [operator protocol](scaling-campaign.md#factory-queue)
for evidence replay, resource checks and publication.
