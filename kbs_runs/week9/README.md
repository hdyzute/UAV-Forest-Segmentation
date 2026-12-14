# Week 9: static 1:1:1 on the remaining architectures, MA-Net CE + Dice seeds

Same template, Kaggle inputs, and resume procedure as weeks 1-6 (see ../README.md). Each notebook's settings
(encoder, AMP dtype, patience) match those of the backbone's Exp 3 run.

| Priority | Run | Backbone | Loss | Seed | Compare with |
|---|---|---|---|---|---|
| 1 | R60 | DeepLabV3+ (ResNet50, fp16, patience 15) | `cefd` (1:1:1) | 123 | Exp 3 81.04, CE + Dice 80.38 |
| 1 | R61 | SegFormer (MiT-B4, bf16) | `cefd` (1:1:1) | 123 | Exp 3 82.29, CE + Dice 81.33 |
| 1 | R62 | UPerNet (MiT-B4, bf16) | `cefd` (1:1:1) | 123 | Exp 3 82.80, CE + Dice 81.76 |
| 1 | R63 | UNet (ResNet50, fp16) | `cefd` (1:1:1) | 123 | Exp 3 83.00, CE + Dice 82.59 |
| 2 | R64 | MA-Net (ResNet50, fp32) | `ced` | 42 | CEFD 82.65, Exp 3 82.72 (seed 42) |
| 2 | R65 | MA-Net (ResNet50, fp32) | `ced` | 2026 | CEFD 82.64, Exp 3 82.67 (seed 2026) |

Questions answered:

- R60-R63: is static vs learned weighting indistinguishable on all six architectures, not only on the two
  chosen after seeing test results (UNet++, MA-Net)? Removes the dagger footnote of Tables 5-6 and the limitation.
  If Exp 3 is clearly above 1:1:1 on these four, the paper's wording must be softened.
- R64-R65: is the MA-Net drop of the three-term objectives (about 1.2-1.3 pp below CE + Dice) real or a seed effect
  of the single CE + Dice run? The paper says a second seed is needed.

MA-Net runs in fp32 and is the slowest backbone; expect 2 Kaggle sessions (resume with `RESUME_DIR`).

After each run, put `results_<RUN>.json` and `<RUN>_training_log.csv` in ../results/ (or the executed notebook in
kbs_done), then regenerate the tables with `python tools/make_tables_figures.py --seeds 123`.
