# Week 7: E1, recent methods × objectives (UAVid++, EoMT, LOGCAN++)

> Repository note: the template that generated these notebooks and the tools referenced below
> (`tools/smoke_test_external.py`, `tools/check_dinov3_hf_loader.py`, `tools/check_eomt_checkpointing.py`,
> `../RESUBMIT_PLAN.md`) and runs R33, R36–R38 are not in this repository yet.

Answers the IVC editor's request for comparisons with 2025–2026 methods (see `../RESUBMIT_PLAN.md`).
Each method is trained on Forest Inspection (same split, 768 × 1280, augmentation, batch 4, seed 123) with three
objectives: its own paper's loss (`default`), weighted CE + Dice (`ced`) and the Unified Focal loss (`unified_focal`).
Within a method, only the loss changes; each method keeps its authors' optimizer recipe.

| Run | Method | Loss | Epochs | Recipe |
|---|---|---|---|---|
| R33 / R34 / R35 | UAVid++ (Chiciudean, Nedevschi & Oniga, TGRS 2026): frozen DINOv3 ViT-L/16 + UNet head | default / ced / unified_focal | 40 | AdamW lr 3e-5, wd 1e-3, 5-epoch linear warmup, cosine (per step) |
| R36 / R37 / R38 | EoMT (Kerssies et al., CVPR 2025): DINOv2-L/14 reg4, patch 16, 100 queries | default / ced / unified_focal | 50 | AdamW lr 1e-4, wd 0.05, layer-wise lr decay 0.8, two-stage warmup (500, 1000 steps), poly 0.9 (per step), grad clip 0.01, mask annealing |
| R39 / R40 / R41 | LOGCAN++ (Ma et al., TGRS 2025): RepViT-M2.3 + LoGCANPlus head | default / ced / unified_focal | 50 | AdamW lr 1e-4, wd 1e-4, poly 0.9 (per epoch) |

All runs: bf16 autocast, no early stopping (fixed schedule), the checkpoint with the best validation mIoU is tested.

## Kaggle inputs

Attach, in addition to the usual inputs (the 5 Forest datasets and the offline packages):

| What | Where to get it | Notes |
|---|---|---|
| **Code** (one dataset each, upload the repository as is) | `facebookresearch/dinov3` (commit 6876159), `vivichiciudean/uavidplusplus-code` (77134a3), `tue-mps/eomt` (aa017c3), `xwmaxwma/rssegmentation` (edf275f) | The notebooks import the authors' files directly; the code is not copied into this repository (UAVid++ is CC BY-NC-SA 4.0, rssegmentation has no license file). Commits are the ones the notebooks were written against. |
| **DINOv3 ViT-L/16 LVD-1689M** (UAVid++ runs) | Either Meta's original file (DINOv3 form, e-mailed links): `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`; or the Hugging Face copy `facebook/dinov3-vitl16-pretrain-lvd1689m`: `config.json` + `model.safetensors` in one dataset | Gated, DINOv3 License. The Hugging Face copy is converted back to the official keys in the notebook (`dinov3_state_dict_from_hf`); `tools/check_dinov3_hf_loader.py` shows identical features to the original format. Do not use the ViT-7B or SAT-493M repos. |
| **DINOv2 ViT-L/14 reg4** (EoMT runs) | Hugging Face `timm/vit_large_patch14_reg4_dinov2.lvd142m`, file `model.safetensors` (1,217,515,128 bytes, SHA-256 c893d722…7def27) | The dataset name must contain `reg4-dinov2` or `reg4_dinov2` (the notebook searches for it; case and `-`/`_` are ignored). Apache-2.0. |
| **RepViT-M2.3, distilled, 450 epochs** (LOGCAN++ runs) | GitHub `THU-MIG/RepViT`, release v1.0 (95,860,931 bytes) | File name must stay `repvit_m2_3_distill_450e.pth` (the name in the LOGCAN++ config). Checked: every parameter loads into the LOGCAN++ RepViT. |

Files are found automatically anywhere under `/kaggle/input` (the Forest image datasets are skipped while searching).
The notebooks also need `timm`, `transformers` (EoMT loss: `Mask2FormerLoss`), `scipy`, `einops` (LOGCAN++) and
`safetensors`. They are normally pre-installed on Kaggle; if an import fails, add the wheel to the offline packages.

GPU: bf16 is required, so no T4/P100. On a 24 GB card (L4) EoMT runs with activation checkpointing
(`EoMTSemantic.GRAD_CKPT = True`, on by default): each ViT block, head call and full-resolution score map is recomputed
in the backward pass instead of stored. Outputs and gradients are identical (`tools/check_eomt_checkpointing.py`),
at the cost of roughly one extra forward pass per step. The SMOKE run prints the peak GPU memory.

## How to run

1. **SMOKE first, once per method** (R33, R36, R39): set `SMOKE = True` in the CONFIG cell and Run All (a few minutes).
   It trains 2 epochs on 64 frames and prints `[SMOKE] a full epoch would take about … min; N epochs about … h`
   (read the value of epoch 2). Send that line. The SMOKE result is written as `results_<RUN>_SMOKE.json` and is not used.
2. If the estimate is far above ~25 h per run, tell us before starting: the epoch count will be reduced for all three
   objectives of that method (the comparison within a method stays fair).
3. Set `SMOKE = False`, Save Version → Save & Run All. Resume after `[TIME LIMIT]` exactly as for the other weeks
   (`RESUME_DIR`). A resume from a `last.pth` of the final epoch now runs only the test.
4. Download `<RUN>_logs.zip` (results JSON, training log) into `../results/`.

## What differs from each method's own setup (state in the paper)

- Common to all: our data pipeline (768 × 1280 resize, our augmentation, batch 4, bf16, 40/50 epochs on 17,454 frames),
  not the authors' crops, batch sizes or iteration budgets.
- UAVid++: the boundary-IoU term of their JointLoss is computed from the arg-max with NumPy and has no gradient, so it is
  left out (same updates). Class weights 1/sqrt(f_c) use the training-split frequencies of Section 4.1.
  Their best model uses DINOv3 ViT-H+/7B; we use ViT-L (their README lists ViT-L UNet at 80.82 % on UAVid++).
- EoMT: DINOv2 backbone (open weights) instead of DINOv3. For `ced` and `unified_focal` the per-pixel objective is
  applied to the log of the official semantic score map, sum_q sigmoid(mask_q) softmax(class_q)[c], of all 5 predictions
  (the same deep supervision as its own loss); the arg-max is the official inference. Mask annealing follows the
  official schedule as fractions of training (blocks anneal between 1/6 and 5/6 of the steps).
- LOGCAN++: `default` is plain (unweighted) CE + 0.8 CE on the auxiliary output, as in its config; `ced` and
  `unified_focal` are applied to the main and the auxiliary output with the same 0.8 weight.

## Local test

`python tools/smoke_test_external.py <folder with the 4 repositories> <work_dir>` runs every week7 notebook on CPU with
synthetic data and small random backbones of the same families (DINOv3 ViT-S/16, DINOv2 ViT-S/14): training,
time-limit stop, resume and test.
