# Data

Derived from the Anderegg & McDonald wheat leaf time-series, ETH Zurich,
[10.3929/ethz-b-000739194](https://doi.org/10.3929/ethz-b-000739194) (version 5,
CC BY 4.0). The source images themselves are not redistributed here.

Everything needed for training and analysis is in this folder. Sample sizes are
fixed and asserted at load time: 1,029 leaves, 11,768 frames, 8,531 origins.

| File | Contents |
|---|---|
| `data_arrays.npz` | Model inputs and targets, aligned row-for-row with `origins.csv` |
| `origins.csv` | One row per forecast origin: leaf, plot, cultivar, treatment, year, batch, frame index, severity at the origin and at the target frame |
| `splits.csv` | One row per leaf: plot, cultivar, treatment, year, start time, frame count, batch |
| `reference_predictions_loco.csv.gz` | Predictions from the earlier traits TCN, early-fusion SSM, trait random forest and persistence, for the leave-cultivar-out comparison |
| `reference_predictions_generalisation.csv.gz` | Trait random forest and persistence predictions for the year and batch folds |
| `data_leaf.rds` | The source trait table, as published, used to map frames to image files |
| `crop_inventory.csv.gz` | Image file list with byte sizes, etags and URLs, used to verify downloads |
| `embeddings/` | 1,029 files, one per leaf: DINOv2 ViT-S/14 CLS embeddings |

## `data_arrays.npz`

| Array | Shape | Meaning |
|---|---|---|
| `X` | (8531, 12, 31) | Trait features per frame, up to 12 frames of history |
| `DT` | (8531, 12) | Hours since the previous frame |
| `LEN` | (8531,) | Number of real frames in each sequence; the rest is padding |
| `Y` | (8531, 3) | Severity change in pp at 24, 72 and 120 h; `NaN` where no frame exists at that horizon |
| `FEATURES` | (31,) | Names of the 31 trait features |

Finite targets per horizon: 7,003 at 24 h, 5,704 at 72 h, 4,507 at 120 h.

The 31 features are severity and its logit; lesion, pycnidia and rust counts and
densities (log1p); PLACL; insect damage fraction; leaf area, absolute and relative to
the first frame; lesion spacing statistics; time since the previous frame and
cumulative time (log1p); days since heading; four treatment indicators; and seven
weather summaries (temperature mean/min/max, relative humidity mean, hours above 85%
and 90% RH, degree-days above 5 °C). Values are standardised per fold using training
leaves only.

Severity is `la_damaged_f` from the source trait table, the damaged fraction of
leaf area, as measured by the source dataset's image-analysis pipeline.

## `embeddings/`

One `.npz` per leaf, named by leaf UID, each holding:

- `embeddings` — (n_frames, 384) float16, the frozen DINOv2 ViT-S/14 CLS embedding
- `crop_filenames` — the source image file for each row
- `timestamps` — capture time of each frame
- `meta_json` — model name, input size, preprocessing version, device, and a hash of
  the filename list

Preprocessing is recorded as `rect-448x112-v1`: the 8192 × 2048 px aligned crop
resized to 448 × 112 px, which preserves the 4:1 aspect ratio exactly and matches the
pixel count of a 224 × 224 input, then normalised with ImageNet statistics. Padding
to a square would have spent three quarters of the input on border.

Regenerate with `python src/extract_embeddings.py` (64.61 GB download; see the main
README).

## Splits

`splits.csv` defines all three split types used in the paper. Folds are formed by
`genotype` (15 leave-cultivar-out folds), `year` (2 folds, 2023 and 2024) and `batch`
(3 folds). Batches are start-date groups: leaves whose series begin in late May,
early-to-mid June, and mid-to-late June respectively, pooled across both years. Each
split type partitions the 1,029 leaves exactly, which the training scripts assert.

Note that 10 of the 95 plots contribute leaves to more than one batch, so the
leave-batch-out folds are not fully independent at plot level.
