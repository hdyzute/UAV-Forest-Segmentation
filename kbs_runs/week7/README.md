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

## Notebooks in this folder

Only **R34, R35** (UAVid++) and **R39, R40, R41** (LOGCAN++) are here (R33 and R36–R38 are not yet). All five have
already run and stopped at `[TIME LIMIT]`; their `last.pth` is on Kaggle (table below), so each one is **resumed**.

## Kaggle inputs

### 1. Common to all five notebooks

| Dataset | Role | Mount path (hard-coded in the notebook) |
|---|---|---|
| [leehien12/uav-forest-sunny](https://www.kaggle.com/datasets/leehien12/uav-forest-sunny) | Sunny images | `/kaggle/input/datasets/leehien12/uav-forest-sunny` |
| [leehien12/uav-forest-sunny-part1](https://www.kaggle.com/datasets/leehien12/uav-forest-sunny-part1) | Sunny images | `/kaggle/input/datasets/leehien12/uav-forest-sunny-part1` |
| [khesng/uav-forest-sunny-next](https://www.kaggle.com/datasets/khesng/uav-forest-sunny-next) | Sunny images | `/kaggle/input/datasets/khesng/uav-forest-sunny-next` |
| [hinlphmhng/uav-forest-overcast-1](https://www.kaggle.com/datasets/hinlphmhng/uav-forest-overcast-1) | Overcast images | `/kaggle/input/datasets/hinlphmhng/uav-forest-overcast-1` |
| [hinlphmhng/uav-forest-overcast-2](https://www.kaggle.com/datasets/hinlphmhng/uav-forest-overcast-2) | Overcast images | `/kaggle/input/datasets/hinlphmhng/uav-forest-overcast-2` |
| [hinlphmhng/uav-seg-offline-assets](https://www.kaggle.com/datasets/hinlphmhng/uav-seg-offline-assets) | Offline pip packages (smp, albumentations, …) | `/kaggle/input/datasets/hinlphmhng/uav-seg-offline-assets` |

### 2. Per notebook: code, weights and checkpoint

| Notebook | Code + weights to attach | Checkpoint to attach | `RESUME_DIR` (CONFIG cell) |
|---|---|---|---|
| `R34_uavidpp_ced_s123` | [1-dinov3-code](https://www.kaggle.com/datasets/itmeagain77/1-dinov3-code), [2-uavidplusplus-code](https://www.kaggle.com/datasets/itmeagain77/2-uavidplusplus-code), [7-dinov3-vitl16-pretrain-lvd1689m](https://www.kaggle.com/datasets/itmeagain77/7-dinov3-vitl16-pretrain-lvd1689m) | [honghiendeptrai/r34-checkpoint-3](https://www.kaggle.com/datasets/honghiendeptrai/r34-checkpoint-3) | `/kaggle/input/datasets/honghiendeptrai/r34-checkpoint-3` |
| `R35_uavidpp_unified_focal_s123` | same as R34 | [itmeagain77/r35-checkpoint-3](https://www.kaggle.com/datasets/itmeagain77/r35-checkpoint-3) | `/kaggle/input/datasets/itmeagain77/r35-checkpoint-3` |
| `R39_logcanpp_default_s123` | [4-rssegmentation](https://www.kaggle.com/datasets/itmeagain77/4-rssegmentation), [6-repvit](https://www.kaggle.com/datasets/itmeagain77/6-repvit) | [phmnguynkimquyn/r39-checkpoint-4](https://www.kaggle.com/datasets/phmnguynkimquyn/r39-checkpoint-4) | `/kaggle/input/datasets/phmnguynkimquyn/r39-checkpoint-4` |
| `R40_logcanpp_ced_s123` | same as R39 | [wennni/r40-checkpoint-4](https://www.kaggle.com/datasets/wennni/r40-checkpoint-4) | `/kaggle/input/datasets/wennni/r40-checkpoint-4` |
| `R41_logcanpp_unified_focal_s123` | same as R39 | [kimquyn050/r41-checkpoint-4](https://www.kaggle.com/datasets/kimquyn050/r41-checkpoint-4) | `/kaggle/input/datasets/kimquyn050/r41-checkpoint-4` |

- Attach **only the checkpoint of that run**: the RESUME cell takes the first `*last.pth` under `RESUME_DIR`, and
  attaching another run's checkpoint invites a wrong path.
- Check the mount path in the Input panel (copy path). If Kaggle mounts it elsewhere (e.g. `/kaggle/input/r34-checkpoint-3`),
  put that path in `RESUME_DIR`. A `.pth` that Kaggle unpacked into a folder is zipped back automatically.
- **Not needed** for these five notebooks: `3-eomt-code`, `5-vit-large-patch14-reg4-dinov2` (EoMT, R36–R38),
  `resnet50-pytorch-weights`, `smp-mit-b4-weights`, `r10-checkpoint`.

Code and weights are found automatically anywhere under `/kaggle/input` (the Forest image datasets are skipped while
searching), so the dataset names do not matter for them:

| Dataset | What the notebook looks for | Source |
|---|---|---|
| 1-dinov3-code | `hub/backbones.py` + `models/vision_transformer.py` | `facebookresearch/dinov3` (commit 6876159) |
| 2-uavidplusplus-code | `code/segmentation_heads.py` | `vivichiciudean/uavidplusplus-code` (77134a3), CC BY-NC-SA 4.0 |
| 7-dinov3-vitl16-pretrain-lvd1689m | `config.json` + `model.safetensors` (Hugging Face `facebook/dinov3-vitl16-pretrain-lvd1689m`), or Meta's `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` | Gated, DINOv3 License; the HF copy is converted back to the official keys (`dinov3_state_dict_from_hf`) |
| 4-rssegmentation | `rsseg/models/segheads/logcanplus_head.py` | `xwmaxwma/rssegmentation` (edf275f), no license file |
| 6-repvit | `repvit_m2_3_distill_450e.pth` (name must stay as is) | GitHub `THU-MIG/RepViT`, release v1.0 |
The notebooks also need `timm`, `transformers` (EoMT loss: `Mask2FormerLoss`), `scipy`, `einops` (LOGCAN++) and
`safetensors`. They are normally pre-installed on Kaggle; if an import fails, add the wheel to the offline packages.

GPU: bf16 is required, so no T4/P100. On a 24 GB card (L4) EoMT runs with activation checkpointing
(`EoMTSemantic.GRAD_CKPT = True`, on by default): each ViT block, head call and full-resolution score map is recomputed
in the backward pass instead of stored. Outputs and gradients are identical (`tools/check_eomt_checkpointing.py`),
at the cost of roughly one extra forward pass per step. The SMOKE run prints the peak GPU memory.

## How to run (resume from the checkpoints above)

1. Import the notebook into Kaggle. Add Input: the 6 common datasets (section 1) and the row of that notebook in
   section 2 (code + weights + its own checkpoint).
2. In the CONFIG cell: keep `SMOKE = False` and set `RESUME_DIR` to the value of section 2, e.g. for R34:
   ```python
   RESUME_DIR   = '/kaggle/input/datasets/honghiendeptrai/r34-checkpoint-3'
   ```
   Do not change anything else (same LR, EPOCHS, seed as the first session).
3. Accelerator: a GPU with bf16 (L4 or better; no T4/P100). Internet can stay off.
4. Save Version → Save & Run All. The RESUME cell prints `[RESUME] …: from epoch N | best … @ epoch …`; check that N
   continues the previous session. A `last.pth` of the final epoch runs only the test.
5. If it stops again with `[TIME LIMIT]`: create a new dataset from this version's output (e.g. `r34-checkpoint-5`),
   attach it **instead of** the old checkpoint, update `RESUME_DIR` (and this README), run again.
6. When finished, download `<RUN>_logs.zip` (results JSON, training log) into `../results/`.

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
