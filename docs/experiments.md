# Experiment registry

## Naming across manuscript versions

The same loss configurations have carried different "Exp" numbers. Always identify a configuration by its
`LOSS` key (used in run names, results JSON and the tables).

| Configuration | `LOSS` key | First draft (`paper/paper_skeleton.tex`) | Legacy folder name | KBS manuscript |
|---|---|---|---|---|
| CE, no class weights | — | Exp 1 | (no notebook in this repository) | — |
| ENet-weighted CE | `ce` | Exp 2 | `combined/*/exp1`, `sunny|overcast/*/exp2` | Exp 1 |
| weighted CE + Dice, 1:1 | `ced` | — | `exp2-CED` | Exp 2-CED |
| weighted CE + Focal, 1:1 | `cef` | — | `exp2-CEF` | Exp 2-CEF |
| weighted CE + Focal + Dice, 1:1:1 | `cefd` | Exp 3 | `exp3` | Exp 2-CEFD |
| uncertainty-weighted CE + Focal + Dice (proposed) | `adaptive` | Exp 4 | `exp4` | Exp 3 |
| CE + Lovász-Softmax | `lovasz` | — | — | baseline |
| CE + Focal-Tversky | `focal_tversky` | — | — | baseline |
| Unified Focal loss | `unified_focal` | — | — | baseline |
| DWA over CE, Focal, Dice | `dwa` | — | — | baseline |
| method's own loss (week 7 only) | `default` | — | — | recent-method comparison |

Class weights are always ENet weights `1/ln(1.02 + f_c)` normalised to sum to 11, computed on the training split.
Loss definitions: `build_criterion` in `kbs_runs/tools/build_notebooks.py`.

## Active runs (`kbs_runs/`)

Run name: `R<id>_<model>_<loss>_s<seed>`, e.g. `R01_unetpp_adaptive_s123`. The run list is `RUNS` in
`build_notebooks.py`; the schedule and status are in [`kbs_runs/README.md`](../kbs_runs/README.md).

| Block | Runs | Purpose |
|---|---|---|
| week 1 | R01–R08 | `adaptive` on all six backbones; `cefd` on UNet++ and MA-Net (seed 123) |
| week 2 | R09–R16 | modern imbalance baselines on UNet++; UNet++ ablation at seed 42 |
| week 3 | R17–R24 | UNet++ ablation at seed 2026; MA-Net `cefd`/`adaptive` at seeds 42 and 2026 |
| week 7 | R33–R41 | UAVid++, EoMT, LOGCAN++ × {`default`, `ced`, `unified_focal`} (R34, R35, R39–R41 in this repository) |

Shared recipe of R01–R24: AdamW lr 1e-4, weight decay 1e-4, cosine to 1e-6, 50 epochs, batch 4, 768 × 1280,
early stopping on validation mIoU (patience 10, or 15 for DeepLabV3+ and UNet++ `ced`), best-validation checkpoint
tested once. Week 7 keeps each method's own optimizer recipe (see `kbs_runs/week7/README.md`).

Runs R25–R32 and R33/R36–R38, and the template that generated week 7 (with `smoke_test_external.py`,
`check_dinov3_hf_loader.py`, `check_eomt_checkpointing.py`, `RESUBMIT_PLAN.md`), are referenced but not in this
repository yet.

## Legacy runs (`legacy/`, first manuscript, archived)

Backbones: DeepLabV3+ (ResNet-50), SegFormer (MiT-B4), UNet (ResNet-50), UNet++ (ResNet-50). 50 epochs unless noted.

| Regime | Split (train / val / test sequences) | Configurations | Seeds |
|---|---|---|---|
| `sunny/` | 1,3,4,5,8,9 / 2 / 6,7 | `exp2` (`ce`), `exp4` (`adaptive`) | 123; UNet++ `adaptive` also 2025 and 42 (100 epochs) |
| `overcast/` | 10,12,14,15,16,17 / 13,18 / 11 | `exp2` (`ce`), `exp4` (`adaptive`) | 123 |
| `combined/` | union of both | `exp1` (`ce`), `exp2-CED`, `exp2-CEF`, `exp3` (`cefd`), `exp4` (`adaptive`) | `exp1`/`exp2-*`: 123; `exp3`/`exp4`: 123, 42, 2026 |
| `wilduav_transfer/` | WildUAV | UNet++ pretrained on Forest Inspection with `adaptive`, fine-tuned on WildUAV | 123 |

Some folders also hold exported artefacts (`training_log*.csv`, `segmentation_evaluation.png`,
`small_object_error_analysis.png`), e.g. `combined/deeplabv3plus/exp2/` has no notebook, only these files.

### Known provenance issues (found while reorganising; not changed, to be checked)

The complete, re-runnable audit (duplicated seed runs, checkpoint selection, draft numbers that do not match any
notebook) is in [`final_audit.md`](final_audit.md); the list below is the short version.

The legacy notebooks are kept byte-for-byte as they were. The following does not match their labels:

1. **Weight decay confound.** Legacy `exp3` and `exp4` (and the WildUAV notebook) use `weight_decay=1e-2`;
   `exp1`/`exp2*` use `1e-4`. This is why `cefd` and `adaptive` were re-trained in `kbs_runs/` with 1e-4, while
   `ce`, `ced` and `cef` were kept from the legacy runs (`legacy_results.json`).
2. **Seed in code ≠ seed in label.** `combined/deeplabv3plus/exp2-CED/deeplabv3-ced.ipynb` and
   `combined/unet/exp2-CED/unet-ced.ipynb` set `SEED = 42`, but their test mIoU (0.8038, 0.8259) is stored in
   `legacy_results.json` as seed 123.
3. `combined/segformer/exp4/segformer-exp4-s42.ipynb` sets `SEED = 2026`; its result (0.8146) differs from
   `segformer-exp4-s2026.ipynb` (0.8137), so it is a separate run, but its seed is uncertain.
4. `sunny/unetpp/exp2/CEWithWeightsLoss.ipynb` sets `SEED = 42`; the first draft compares it with the seed-123
   `adaptive` run.
5. `sunny/unetpp/exp4/*` were trained for 100 epochs, all other legacy runs for 50.
6. The UPerNet and MA-Net legacy notebooks used for `legacy_results.json` are not in this repository;
   `combined/deeplabv3plus/exp1/deeplabv3plus-exp2.ipynb` is named with the first-draft numbering.
