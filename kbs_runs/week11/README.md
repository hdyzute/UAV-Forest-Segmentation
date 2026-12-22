# Week 11: seed-123 runs repeated under the shared protocol

Six results in the seed-123 tables come from original notebooks that did not follow the protocol of the other runs.
These notebooks repeat them with the current template (AdamW, lr 1e-4, wd 1e-4, no gradient clipping, seed 123).

| Priority | Run | Backbone | Loss | Old value | Problem in the original notebook |
|---|---|---|---|---|---|
| 1 | R67 | MA-Net (ResNet50, fp32) | `ced` | 83.83 | gradient clipping (max norm 1.0) |
| 1 | R66 | MA-Net (ResNet50, fp32) | `ce` | 79.59 | gradient clipping (max norm 1.0) |
| 1 | R68 | MA-Net (ResNet50, fp32) | `cef` | 81.13 | gradient clipping (max norm 1.0) |
| 1 | R69 | UPerNet (MiT-B4, bf16) | `ce` | 78.36 | gradient clipping (max norm 1.0), fp16 |
| 2 | R70 | DeepLabV3+ (ResNet50, fp16, patience 15) | `ced` | 80.38 | trained with seed 42, reported as seed 123 |
| 2 | R71 | UNet (ResNet50, fp16) | `ced` | 82.59 | trained with seed 42, reported as seed 123 |

Why it matters: with the same seed (123) and weight decay (1e-4), MA-Net reached 84.20 (1:1:1) and 84.42 (Exp 3) in the
original notebooks with clipping, but 82.31 and 82.44 in the current ones without it. The table therefore compares
clipped CE / CE + Dice / CE + Focal runs with unclipped 1:1:1 / Exp 3 runs. Clipping is the difference found in the
code; no separate experiment shows that it is the only cause.

## Running

Kaggle inputs, run and resume steps are the same as for weeks 1-9 (see ../README.md). MA-Net runs in fp32 and is the
slowest: the original runs took about 15 min per epoch, so 50 epochs need about 12.5 h, i.e. two sessions (resume with
`RESUME_DIR`). A checkpoint saved on a 2-GPU machine also resumes on a 1-GPU machine.

After each run, put `results_<RUN>.json` in ../results/kaggle/ and `<RUN>_training_log.csv` in ../results/logs/, then run
`python tools/make_tables_figures.py --seeds 123`. The new JSON replaces the old value with the same model, loss, and seed.
