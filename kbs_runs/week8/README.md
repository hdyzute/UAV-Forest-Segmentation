# Week 8: E1, seeds 42 and 2026 (UAVid++, EoMT, LOGCAN++)

The week7 runs (R33–R41) used seed 123 only. Week 8 repeats all nine configurations with seeds 42 and 2026, so that
the comparison of the three objectives within each recent method has three seeds, as for UNet++ and MA-Net.
Everything else is identical to week7: same template, recipes, epochs, inputs and resume procedure
(see `../week7/README.md`). Only `SEED` differs from the week7 notebook of the same method and loss.

| Run | Method | Loss | Seed | Epochs |
|---|---|---|---|---|
| R42 / R43 / R44 | LOGCAN++ | default / ced / unified_focal | 42 | 50 |
| R45 / R46 / R47 | LOGCAN++ | default / ced / unified_focal | 2026 | 50 |
| R48 / R49 / R50 | UAVid++ | default / ced / unified_focal | 42 | 40 |
| R51 / R52 / R53 | UAVid++ | default / ced / unified_focal | 2026 | 40 |
| R54 / R55 / R56 | EoMT | default / ced / unified_focal | 42 | 50 |
| R57 / R58 / R59 | EoMT | default / ced / unified_focal | 2026 | 50 |

Priority is the table order: LOGCAN++ first (its `default` and `ced` differ by only 0.22 pp at seed 123), then UAVid++
(lightest, frozen backbone), then EoMT (heaviest).

## GPU (RTX PRO 6000 on Kaggle)

- bf16 is required (Ampere or newer). The RTX PRO 6000 is a Blackwell card: the PyTorch build must support CUDA 12.8 or
  newer (sm_120). The SMOKE run fails at the first CUDA call if it does not.
- On a GPU with at least 70 GiB, EoMT turns activation checkpointing off by itself (about 25% faster, same values and
  gradients, `tools/check_eomt_checkpointing.py`). The log prints `[EoMT] activation checkpointing on/off`.
- A run that does not finish in one session stops at `MAX_HOURS = 11` with `last.pth`; resume with `RESUME_DIR` as usual.
  If Kaggle unpacks the uploaded `last.pth` into a folder, the RESUME cell zips it back by itself.

## How to run

1. SMOKE once per method on the new GPU (R42, R48, R54): `SMOKE = True`, Run All, send the `[SMOKE]` lines.
2. `SMOKE = False`, Save Version → Save & Run All, in the priority order above.
3. Download `<RUN>_logs.zip` into `../results/`. `make_tables_figures.py` then reports mean ± s.d. over the seeds in
   the recent-methods table.
