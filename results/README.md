# Results

Two evaluations, each with the raw per-training predictions and the tables derived
from them. Everything here was produced by the scripts in `src/`; rerunning the
analyses regenerates every file except the contents of `units/`, which comes from
training.

```
loco/            leave-cultivar-out, 15 folds, 540 trainings
generalisation/  leave-year-out and leave-batch-out, 5 folds, 125 trainings
```

All errors are in percentage points of severity. `n` counts predictions, not leaves.

## Per-training predictions: `units/`

One pair of files per (model, fold, seed), named
`<model>__<fold>__seed<n>`:

- `.csv.gz` — one row per origin and horizon, with the true increment, the predicted
  increment, and the predictions under shuffled weather and shuffled frame order
- `.json` — validation MAE, epochs trained, parameter count, learned α where it
  applies, device and wall-clock seconds

These are the inputs to the analysis scripts. Predictions are seed-averaged before
any error is computed.

## Analysis tables

| File | Contents |
|---|---|
| `predictions_seedavg.csv.gz` | Seed-averaged predictions per origin and horizon |
| `pooled.csv` | MAE, RMSE and bias per model and horizon |
| `stratified.csv` | MAE split by severity at the origin, in 5 bins |
| `bootstrap.csv` | Paired differences against reference models, with 95% intervals from resampling whole leaves |
| `by_fold.csv` | Per-fold MAE, RMSE and bias (generalisation only) |
| `shuffle_checks.csv` | MAE with weather or frame order permuted (generalisation only) |
| `blends.csv.gz` | Post-hoc blends with per-fold weights chosen on the other folds (leave-cultivar-out only) |

In `bootstrap.csv`, `mae_diff_pp` is the model's MAE minus the reference's, so
negative favours the model, and an interval excluding zero is the comparison the
paper reports. In `generalisation/`, tables carry a `split_type` column separating
leave-year-out from leave-batch-out.

## Model labels

| Label | Model |
|---|---|
| `TCN_traits_d64`, `SSM_dt_traits_d64` | Traits only, single branch |
| `TCN_image_d64`, `SSM_dt_image_d64` | Image embeddings only, single branch |
| `TCN_late_d64`, `SSM_dt_late_d64`, `..._d128` | Gated late fusion of both branches |
| `SSM_alpha0_late_d64` | Late fusion with physical-time scaling disabled (α = 0) |
| `blend_*` | Post-hoc weighted blends of two trained models |
| `trait_RF`, `persistence` | Reference baselines |
| `TCN_traits_stage2a`, `SSM_dt_fused_stage2b` | Earlier model versions, kept as references; their training code is not in this repository |

`SSM_dt` is the state-space model whose step size scales with the physical time gap
between frames; `d` is the branch width. Persistence predicts no change.
