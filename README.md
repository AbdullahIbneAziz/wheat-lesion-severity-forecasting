# Wheat lesion severity forecasting

Forecasting lesion severity on individual wheat leaves 24, 72 and 120 hours
ahead, from image embeddings, pipeline-measured leaf traits, or both.

The question this repository addresses is whether adding leaf images to an
established trait-based forecast improves it, and whether any improvement survives
a change of growing season or sowing batch.

**Short answer:** images help when the model meets an unseen cultivar and, for the
TCN, an unseen year, but they hurt under a change of sowing batch. See
[Results](#results).

## Data

Images and traits come from the Anderegg & McDonald wheat leaf time-series released
by ETH Zurich, [10.3929/ethz-b-000739194](https://doi.org/10.3929/ethz-b-000739194)
(version 5, CC BY 4.0). The 11,768 trait-table frames cover 1,029 leaves from 95
plots, 15 cultivars and 4 fungicide/inoculation treatments, across the 2023 and
2024 seasons.

The forecast target is the change in the damaged fraction of leaf area between an
origin frame and a frame 24, 72 or 120 hours later, in percentage points. Severity
is measured by the image-analysis pipeline of the source dataset, so the targets are
pseudo-labels rather than expert annotation; no new annotation was produced here.

`data/` holds everything needed to train and analyse: the trait arrays, origins,
splits, reference predictions, and the 1,029 precomputed embedding files (12 MB).
The 64.61 GB of source images are not included and are not needed to reproduce the
results. See [data/README.md](data/README.md) for a description of each file.

## Method

**Image branch.** Each aligned leaf crop (8192 × 2048 px) is resized to 448 × 112 px,
preserving its 4:1 aspect ratio, and passed through a frozen DINOv2 ViT-S/14. The
384-dimensional CLS embedding is stored as float16, one `.npz` file per leaf.

**Sequence models.** Two architectures are used as co-primaries:

- a dilated temporal convolutional network (TCN), and
- a selective state-space model (SSM) whose step size is scaled by the physical time
  gap between frames, `Δ ∝ (Δt / 24 h)^α` with α learned. Frames are irregularly
  spaced, so this lets the model use real elapsed time rather than frame position.
  Implemented in plain PyTorch, with no `mamba-ssm` dependency.

**Fusion.** Trait and image branches are trained as separate encoders and combined by
a learned gate over the two representations (late fusion), with modality dropout
during training. Single-modality variants of each branch serve as controls.

**Evaluation.** Leaf-level grouping throughout: a leaf's origins never span the train
and test sides of a split. Early stopping uses a validation subset of training
leaves; no test data informs any choice, including the post-hoc blend weights, which
are fitted on the other folds. Confidence intervals come from a bootstrap that
resamples whole leaves. Predicted severity is clipped to [0, 100] pp, matching the
reference models.

Splits:

| Split | Folds | Tests generalisation to |
|---|---|---|
| Leave-cultivar-out (LOCO) | 15 | an unseen cultivar |
| Leave-year-out | 2 | an unseen growing season |
| Leave-batch-out | 3 | an unseen sowing/start-date batch |

## Results

Mean absolute error in percentage points of severity, lower is better, averaged over
seeds. Full tables, including 24 h and 120 h horizons, per-fold and
severity-stratified breakdowns, are in `results/`.

### Leave-cultivar-out, 72 h horizon (n = 5,704)

| Model | MAE (pp) |
|---|---|
| TCN late fusion, d=128 (3 seeds) | 2.105 |
| TCN late fusion, d=64 | **2.126** |
| Δt-SSM late fusion, d=128 | 2.143 |
| Δt-SSM late fusion, d=64 | 2.158 |
| TCN traits only, d=64 | 2.245 |
| Δt-SSM traits only, d=64 | 2.277 |
| Trait random forest (reference) | 2.325 |
| TCN image only, d=64 | 2.661 |
| Δt-SSM image only, d=64 | 2.675 |
| Persistence (no change) | 4.267 |

TCN late fusion at d=64 beats the reference traits TCN by 0.13 pp
(95% CI 0.07 to 0.18 pp) and the trait random forest by 0.20 pp
(CI 0.13 to 0.27 pp). Images alone are clearly worse than traits alone, so the gain
comes from combining the two rather than from the images carrying the signal by
themselves.

### Leave-year-out and leave-batch-out, 72 h horizon

| Model | Leave-year-out | Leave-batch-out |
|---|---|---|
| TCN late fusion, d=64 | **2.580** | 2.672 |
| Δt-SSM traits only, d=64 | 2.564 | 2.527 |
| TCN traits only, d=64 | 2.682 | **2.463** |
| Δt-SSM late fusion, d=64 | 2.646 | 2.669 |
| Δt-SSM late fusion, α = 0 | 2.609 | 2.808 |
| Trait random forest (reference) | 2.773 | 2.932 |
| Persistence (no change) | 4.267 | 4.267 |

Against its traits-only control at 72 h, late fusion helps for the TCN under
leave-year-out (−0.10 pp, CI −0.17 to −0.04) but hurts for the SSM (+0.08 pp,
CI +0.01 to +0.16), and hurts for both under leave-batch-out (+0.21 pp and +0.14 pp,
both CIs excluding zero). Both fusion models still beat the trait random forest under
every split. The conclusion we draw is that the gain from images is real under a
cultivar shift and, for the TCN, a year shift, but does not transfer to a batch
shift, where traits-only models are safer.

**Physical-time scaling.** The α = 0 ablation is the same architecture with the time
scaling switched off. Scaling by elapsed time helps under leave-batch-out, where
α = 0 is 0.14 pp worse (CI 0.11 to 0.17), and marginally hurts under leave-year-out,
where α = 0 is 0.04 pp better (CI 0.01 to 0.06). So this benefit is also
split-dependent.

**Shuffle checks** (`results/generalisation/shuffle_checks.csv`). Permuting the frame
order degrades every model at every horizon, by 0.12 to 1.04 pp, so the models are
using the sequence rather than fitting the severity level alone. Permuting the
weather features degrades 28 of the 30 model-horizon combinations; the two exceptions
are the Δt-SSM traits-only model at 24 h and 120 h under leave-year-out, where
shuffled weather is 0.01 and 0.08 pp *better*, suggesting that model leans on weather
little or unhelpfully when the season changes.

## Repository layout

```
src/        extraction, training and analysis scripts
notebooks/  the same steps as notebooks, in order
data/       trait arrays, splits, reference predictions, embeddings
results/    per-training predictions and the analysis tables
```

## Reproducing

Python 3.11 or newer. Install PyTorch first so the GPU build is used, then:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124   # or cpu/cu126
pip install -r requirements.txt
```

Then run, from the repository root:

```bash
python src/train_loco.py --resume              # 540 trainings
python src/analyse_loco.py
python src/train_generalisation.py --resume    # 125 trainings
python src/analyse_generalisation.py
```

`--quick` runs three short trainings as a smoke test. `--resume` skips trainings
already present in the results folder, so the analyses alone reproduce the published
tables from the included predictions; delete the relevant `units/` folder to retrain
from scratch. The notebooks in `notebooks/` wrap the same scripts.

Recomputing the embeddings from the source images is optional and downloads 64.61 GB:

```bash
python src/extract_embeddings.py --dry-run     # verify the file list, download nothing
python src/extract_embeddings.py --batch-size 32
```

It streams one leaf at a time and deletes each leaf's crops after embedding, so peak
working disk stays under 5 GB, and it resumes leaf by leaf if interrupted.

**The published results were produced** on an NVIDIA RTX 3060 (12 GB) with Python
3.13.14, torch 2.6.0+cu124, numpy 2.5.5 and pandas 3.1.2: embedding extraction 5.7 h
(download-bound), LOCO grid 39 min, generalisation grid 7 min. Training uses under
0.5 GB of VRAM and also runs on CPU. Results depend on the seeds, which are fixed in
the scripts; exact reproduction of the reported figures also depends on library
versions and GPU non-determinism.

## Limitations

- **Targets are pipeline measurements, not expert annotation.** Any bias in the source
  dataset's severity measurement is inherited here.
- **The leave-batch-out split is not fully independent by plot.** 10 of the 95 plots
  contribute leaves to more than one batch (187 of 1,029 leaves), so those folds share
  plot-level conditions. The leave-year-out split has no such overlap.
- **Two reference predictions cannot be regenerated from this repository.** The
  `TCN_traits_stage2a` and `SSM_dt_fused_stage2b` columns come from earlier model
  versions, whose training code is not included; their predictions are bundled in
  `data/reference_predictions_loco.csv.gz` so the comparisons can be reproduced. The
  trait random forest and persistence references are bundled on the same basis.
- **The 120 h horizon has the fewest origins** (4,507) and the widest intervals; the
  72 h horizon is the primary comparison.
- **Fold sizes are uneven.** The smallest LOCO folds hold 10 leaves of 1,029, and
  batch 3 holds
  119 against 444 and 466 in the others, so per-fold figures in
  `results/*/by_fold.csv` are noisier than the pooled ones.

## Citation and licence

Code in this repository is released under the MIT licence (see `LICENSE`). The
derived data in `data/` is based on the ETH Zurich dataset above, which is CC BY 4.0;
please cite version 5 of that record alongside this repository when reusing it.
