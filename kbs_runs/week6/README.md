# Week 6: revision runs (UNet++, priority order)

Same template, Kaggle inputs, and resume procedure as weeks 1-5 (see ../README.md). About 20 GPU-h per run (2 sessions).

| Priority | Run | Loss | Seed | Question it answers |
|---|---|---|---|---|
| 1 | R26 | FAMO | 42 | Is FAMO's lead over uncertainty weighting (85.29 vs 84.48, seed 123) stable over seeds? |
| 1 | R27 | Unified Focal | 42 | Same for the Unified Focal loss (85.46). |
| 2 | R28 | FAMO | 2026 | Third seed of FAMO. |
| 2 | R29 | Unified Focal | 2026 | Third seed of the Unified Focal loss. |
| 3 | R30 | `uw_fixed`: wCE 2.54, Focal 4.64, Dice 3.21, fixed from step 1 | 123 | FAMO and uncertainty weighting end at the same ratio 1.8 : 1.3 : 1. If R30 reaches FAMO, the gain comes from applying the ratio early; if it stays near 84.5, it does not. |
| 4 | R31 | `ced_d05`: wCE + 0.5 Dice | 123 | Static-weight sensitivity of CE + Dice (limitation in the paper: no grid search). |
| 4 | R32 | `ced_d2`: wCE + 2 Dice | 123 | Same, other side. |

Compare with: R11 (Unified Focal, s123), R25 (FAMO, s123), R01/R16/R20 (uncertainty, s123/42/2026),
R07/R15/R19 (1:1:1), R14/R18 and legacy CE + Dice (patience 15, also used for R31/R32).

After each run, put `results_<RUN>.json` and `<RUN>_training_log.csv` in ../results/ (or the executed notebook in kbs_done).
