# CS336 Assignment 3 Scaling Report

This repository implementation targets the official handout `cs336_assignment3_scaling.pdf`.
I did not find a local or public `cs336_assignment3_systems` handout; the public
CS336 repository list contains `assignment3-scaling`, while systems is assignment 2.

## Implemented Artifacts

- `cs336_scaling/analysis/`: reusable analysis code for IsoFLOPs fitting, power-law
  fitting, completed experiment import, and final `TrainingConfig` generation.
- `scripts/chinchilla_isoflops.py`: solves the synthetic IsoFLOPs problem from
  `data/isoflops_curves.json`.
- `scripts/estimate_final_config.py`: fits a final scaling law from completed API
  experiments or offline JSON and emits a candidate final submission payload.
- `tests/test_analysis.py`: focused tests for the math, experiment filtering, and
  final config generation.
- `docs/figures/isoflops_model_size.svg` and
  `docs/figures/isoflops_dataset_size.svg`: required IsoFLOPs plots.

The code deliberately does not submit to `/final_submission` unless
`scripts/estimate_final_config.py --submit` is explicitly passed.

## Environment

The project declares Python `>=3.12`. Install `uv`, then create the environment with:

```sh
uv sync --extra server
```

`uv` creates `.venv` with a compatible Python runtime and installs the project dependencies.

## Part 2.1: Synthetic IsoFLOPs

The handout recommends the Chinchilla IsoFLOPs workflow:

1. Group runs by fixed compute budget `C`.
2. For each budget, choose the run with the minimum final loss.
3. Convert selected model size `N` into dataset size with `D = C / (6N)`.
4. Fit `N_opt(C) = a C^b` and `D_opt(C) = a C^b` in log-log space.
5. Extrapolate to requested compute budgets.

The script uses ordinary least squares on `log(x), log(y)`, which is transparent,
dependency-light, and exactly matches the power-law form used in the assignment.
For loss reporting it also fits `L(C) = E + A C^b` by scanning `E` below the
best observed loss and fitting the excess loss in log-log space.

Run:

```sh
uv run python scripts/chinchilla_isoflops.py --output-dir docs/figures
```

Selected optima:

| Compute FLOPs | Parameters | Dataset tokens | Final loss |
| ---: | ---: | ---: | ---: |
| 6.000e18 | 7.62093419e8 | 1.312175089e9 | 5.899930 |
| 1.000e19 | 8.06647749e8 | 2.066164157e9 | 5.617943 |
| 3.000e19 | 1.536852354e9 | 3.253402962e9 | 5.107177 |
| 6.000e19 | 1.952041776e9 | 5.122841182e9 | 4.830586 |
| 1.000e20 | 3.253402960e9 | 5.122841182e9 | 4.652893 |
| 3.000e20 | 5.903836027e9 | 8.469069902e9 | 4.311219 |
| 6.000e20 | 6.971055968e9 | 1.434502900e10 | 4.121241 |
| 1.000e21 | 6.859328563e9 | 2.429781066e10 | 4.002835 |
| 3.000e21 | 1.214890533e10 | 4.115597138e10 | 3.773188 |

Fitted model-size law:

```text
N_opt(C) = 1.1634106364 * C^0.4686826677
log-RMSE = 0.1380, log-R^2 = 0.9787
```

Fitted dataset-size law:

```text
D_opt(C) = 0.1432569563 * C^0.5313173323
log-RMSE = 0.1380, log-R^2 = 0.9834
```

Predictions:

| Compute FLOPs | Predicted parameters | Predicted dataset tokens |
| ---: | ---: | ---: |
| 1.000e23 | 7.005423390e10 | 2.379109118e11 |
| 1.000e24 | 2.061185392e11 | 8.085961958e11 |

The `1e24` FLOP result is a strong extrapolation beyond the largest observed budget
of `3e21` FLOPs. It illustrates the fitted trend, but should not be interpreted as a
precise guarantee for a real large-scale training run.

## Part 3: 48 B200-Hour Methodology

The hosted Stanford API is the only authoritative way to measure real assignment
validation loss. Since this user may not have a Stanford ID, Stanford VPN, or
Gradescope access, the implementation supports two equivalent data paths:

- Live path: `scripts/estimate_final_config.py --fetch-api --export-api-experiments ...`
  fetches experiments with `A3_API_KEY`.
- Offline path: `scripts/estimate_final_config.py --input results.json` imports
  a JSON export of completed runs.

Only completed experiments are used. Queued, running, failed, and timeout runs are
filtered out because the handout defines the final validation loss as the last
entry in `status.val_losses` for completed experiments.

### Experiment Design

With a 12 B200-hour scaling budget, the intended design is IsoFLOPs profiles at
several smaller compute budgets. A practical schedule is:

| Profile | Reserved budget | Model sizes |
| ---: | ---: | --- |
| 0.5 B200-hour | 1.5 hours total | 3 sizes around a small pilot optimum |
| 1.0 B200-hour | 3.0 hours total | 3 sizes centered from previous profile |
| 2.0 B200-hours | 6.0 hours total | 3 sizes centered from previous profile |
| Remaining 1.5 hours | refinement | learning-rate or model-size checks |

For each profile, choose `D = C / (6N)` and train several `N` values around the
expected optimum. The implementation groups completed runs by nearly equal
training FLOPs, selects the lowest-loss run per group, and fits the same power-law
forms used for the synthetic problem.

### Hyperparameter Policy

The final config generator maps predicted non-embedding parameters to a valid
Transformer architecture using the handout approximation:

```text
non_embedding_params = 12 * n_layer * d_model^2
```

It searches integer layer counts, rounds `d_model` to a head-compatible multiple,
uses full multi-head attention (`num_key_value_heads == num_attention_heads`),
sets `intermediate_size` near `8/3 * d_model` rounded upward, and validates the
result with the repository's `TrainingConfig` model. Token counts are quantized so
that:

```text
total_train_tokens % (seq_len * train_batch_size) == 0
total_optimizer_steps % n_evals == 0
```

Default optimizer settings match the handout example: AdamW, weight decay `0.01`,
`beta1=0.9`, `beta2=0.95`, gradient clipping `1.0`, warmup fraction `0.05`, and
final learning-rate fraction `0.1`. Peak learning rate is scaled mildly with model
size from the assignment's example config.

### Offline Demonstration

The checked-in fixture `tests/fixtures/completed_scaling_runs.json` is synthetic;
it proves the pipeline, not the real leaderboard answer. Run:

```sh
uv run python scripts/estimate_final_config.py \
  --input tests/fixtures/completed_scaling_runs.json \
  --target-flops 9.6e18 \
  --output-json docs/figures/sample_final_estimate.json
```

This emits a valid final payload with:

- predicted non-embedding parameters: `5.577096018e8`
- predicted train tokens: `2.868876553e9`
- predicted validation loss: `3.2072401901`
- generated architecture: 35 layers, `d_model=1152`, 18 heads, head dim 64
- quantized total train tokens: `2,868,903,936`

Again, this is not a Stanford API result. For real use, replace the fixture with
actual completed API experiment exports, or run with `--fetch-api` from the
Stanford network.

## Reproduction Commands

```sh
uv run pytest tests/test_analysis.py
uv run python scripts/chinchilla_isoflops.py --output-dir docs/figures
uv run python scripts/estimate_final_config.py \
  --input tests/fixtures/completed_scaling_runs.json \
  --target-flops 9.6e18 \
  --output-json docs/figures/sample_final_estimate.json
```

The repository's existing API tests also require a local PostgreSQL server because
`tests/conftest.py` creates and drops temporary databases.

## Design Notes

- No scipy or matplotlib dependency is required for the assignment-specific
  fitting path; SVG plots are written directly by `cs336_scaling.analysis.plotting`.
- The API client remains unchanged except that final submission is gated behind
  an explicit CLI flag.
- A pre-existing import cycle was fixed by moving the shared Pydantic base class
  to `cs336_scaling/pydantic_base.py` and keeping `cs336_scaling/schemas/base.py`
  as a compatibility re-export.
- Generated files in `docs/figures` are intentional deliverables, not scratch
  artifacts.
