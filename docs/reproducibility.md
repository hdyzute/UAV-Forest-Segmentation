# Reproducibility

What is fixed, where it is fixed, and how to check it. Applies to the active pipeline (`kbs_runs/`); the legacy
notebooks follow the same data pipeline but each carries its own copy of the code.

## Single source of truth

- Training code: the cell template in `kbs_runs/tools/build_notebooks.py`. Run notebooks are generated from it and
  differ only in the CONFIG cell (run name, model, encoder, loss, seed, AMP, patience).
- Never edit a generated notebook by hand. `python kbs_runs/tools/check_notebooks_in_sync.py` regenerates all of
  them in a temporary folder and fails if any committed notebook differs.
- A run is identified by its name `R<id>_<model>_<loss>_s<seed>`; the name is stored in every checkpoint and the
  RESUME cell refuses a checkpoint of another run.

## Data

| Item | Value | Where |
|---|---|---|
| Source | Forest Inspection dataset, 5 Kaggle datasets (3 sunny, 2 overcast) | `SUNNY_DIRS`, `OVERCAST_DIRS` |
| Split (by sequence) | train seq 1,3,4,5,8,9,10,12,14,15,16,17 · val 2,13,18 · test 6,7,11 | `SPLIT_CONFIG` |
| Sizes | 17,454 / 4,297 / 4,491 frames, asserted at start-up | data cell |
| Classes | 10 foreground + `Empty` (index 10), RGB → id through a fixed lookup table | `LABEL_COLORS`, `CLASS_NAMES` |
| Class weights | ENet `1/ln(1.02 + f_c)`, sum 11, hard-coded (computed once on the training split) | `class_weights` |
| Input | resize to 768 × 1280, ImageNet normalisation | `train_tf`, `val_tf` |
| Augmentation (train) | h/v flip 0.5, affine (scale 0.9–1.1, ±15°, ±6.25 % shift; fill `Empty`) 0.3, brightness/contrast 0.3 | `train_tf` |

The test split is used once per run, with the checkpoint of the best validation mIoU. `INTERIM_TEST` only prints
and never writes a results file.

## Seeds and determinism

- `seed_everything(SEED)`: Python, NumPy, torch (CPU and all GPUs), `PYTHONHASHSEED`,
  `cudnn.deterministic = True`, `cudnn.benchmark = False`.
- Data order: the training `DataLoader` has its own `torch.Generator` seeded with `SEED`; each worker is seeded with
  `SEED + worker_id`.
- Resume: `last.pth` stores model, criterion (learned loss weights / DWA history), optimizer, scheduler,
  GradScaler and the Python/NumPy/torch/CUDA RNG states, and training continues from the next epoch.
- Seeds used: 123 (main), 42 and 2026 (repeats). Tables report mean ± s.d. over the seeds that exist.

Limits: `torch.use_deterministic_algorithms` is not enabled, and some CUDA kernels (e.g. the backward of bilinear
upsampling) are non-deterministic, so two runs with the same seed can differ slightly. AMP (fp16 with GradScaler, or
bf16) and the GPU model (recorded in the results JSON as `gpu`) also affect the numbers. Compare configurations over
seeds, not single runs.

## Environment

- Training: Kaggle GPU notebooks. Packages are installed offline from the `uav-seg-offline-assets` dataset
  (`segmentation-models-pytorch` 0.5.0, as printed by the install cell); the rest is the Kaggle image.
  Encoder weights (ResNet-50, MiT-B4) are attached as datasets, so no download happens during a run.
- Local: `requirements.txt` (CPU torch is enough). Tested with Python 3.11, torch 2.15 CPU, smp 0.5.0,
  albumentations 2.0.8.

## Logging and outputs of a run

| File | Content |
|---|---|
| `outputs/training_log.csv` | per epoch: train/val loss, val mIoU, mean loss weights and loss terms, per-class val IoU (continued across sessions) |
| `outputs/status.json` | finished flag, last epoch, best epoch, best val mIoU |
| `outputs/results_<RUN>.json` | config (model, loss, seed, AMP, lr, wd, patience, GPU), best epoch, loss weights at best, test mIoU, per-class IoU/recall/precision, confusion matrix |
| `outputs/checkpoints/best.pth`, `last.pth` | best-validation weights; full training state for resume |
| `small_object_error_analysis_<RUN>.png`, `sample_predictions_<RUN>.png` | confusion matrix + small-class metrics; the same 3 test frames in every run |

Metric: mIoU over the 10 foreground classes from the accumulated confusion matrix (`Empty` excluded from the loss via
`ignore_index` and from the mean).

## Checks

| Check | Command | Needs |
|---|---|---|
| notebooks match the template | `python kbs_runs/tools/check_notebooks_in_sync.py` | Python only |
| every loss: finite, gradients, matches the original formulas, resume state | `python kbs_runs/tools/smoke_test_losses.py` | torch, smp |
| train → time-limit stop → resume → test → JSON on synthetic data | `python kbs_runs/tools/smoke_test_pipeline.py <notebook> <work_dir>` | torch, smp, albumentations |
| legacy per-class values still match the archived notebooks | `python kbs_runs/tools/add_legacy_per_class.py` (must leave `legacy_results.json` unchanged) | Python only |

Run the first three after any change to `build_notebooks.py`, before generating notebooks for Kaggle.
