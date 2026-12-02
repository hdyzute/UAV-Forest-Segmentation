# Final research audit (2026-12-02)

Audit of the repository after the reorganisation, before the first commit of the new layout.
No result, configuration or archived notebook was changed. Everything below can be re-run:

```bash
python kbs_runs/tools/audit_legacy_notebooks.py      # config + outputs of every legacy notebook -> docs/audit/legacy_notebooks.csv
python kbs_runs/tools/audit_paper_traceability.py    # every table cell of the draft vs notebook outputs -> docs/audit/paper_traceability.csv
python kbs_runs/tools/check_notebooks_in_sync.py     # generated notebooks == template
python kbs_runs/tools/smoke_test_losses.py           # needs torch + smp
python kbs_runs/tools/smoke_test_pipeline.py kbs_runs/week1/R01_unetpp_adaptive_s123.ipynb <tmp>
```

Legend: **VERIFIED** = checked against files in this repository; **UNVERIFIED** = plausible but the evidence is
outside the repository; **NOT REPRODUCIBLE** = the repository contradicts the claim or the evidence is missing.

## Verdict

| Area | Status |
|---|---|
| Reorganisation preserved every archived file byte for byte | VERIFIED |
| Active pipeline (`kbs_runs/`): template, generated notebooks, configs, losses, train/resume/test | VERIFIED (CPU smoke tests) |
| Active pipeline: GPU results R01–R41 | NOT YET PRODUCED (`kbs_runs/results/` is empty) |
| `legacy_results.json` (KBS Table 2 inputs) | VERIFIED for 4 backbones, UNVERIFIED for UPerNet/MA-Net, 2 seed labels wrong |
| First-draft numbers (`paper/paper_skeleton.tex`) | 121 / 140 cells traced; **19 cells and several text claims NOT REPRODUCIBLE** |

The repository is ready to commit: the critical findings concern research results produced before this work, they
cannot be fixed by reorganising files, and they are now recorded here and in `docs/audit/`. They do block re-using
the first-draft numbers (section 3) until the authors resolve them.

## 1. Integrity of the archived notebooks — VERIFIED

- 65 legacy files + `paper_skeleton.tex` were moved with `git mv`. The blob of every moved file equals its blob in
  `HEAD` (`git diff --cached -M`: 66 × R100), and the file on disk equals the `HEAD` blob byte for byte for all 65
  legacy files.
- Found during the audit: 7 legacy files (5 `training_log*.csv`, `segformer-exp3-s123.ipynb`, the WildUAV notebook)
  mix LF and CRLF line endings. With `core.autocrlf=true` the checkout of 2026-11-22 had rewritten them on disk (the
  repository content was intact). Fixed: `.gitattributes` marks `legacy/** -text` and the 7 files were restored from
  the index, so the disk now holds the original bytes and a future `git add` cannot alter them.
  `paper/paper_skeleton.tex` still differs on disk by line endings only (repository blob unchanged; it is a draft,
  not evidence).
- No exact duplicate files exist. The only deleted file is `paper_skeleton.log` (a failed LaTeX build log).

## 2. Experiment-by-experiment check

Full table: `docs/audit/legacy_notebooks.csv` (55 notebooks: model, encoder, seed, epochs, lr, weight decay, loss
class, class weights, test split, GPU, epochs logged, checkpoints loaded, best val and test mIoU, per-class IoU).

### Active runs (`kbs_runs/`) — VERIFIED

- All 24 rows of the schedule in `kbs_runs/README.md` match a notebook whose `RUN_NAME`, model, loss and seed agree
  with the file name. Shared recipe identical in every CONFIG (AdamW lr 1e-4, wd 1e-4, 50 epochs, batch 4); per-backbone
  AMP/patience as documented (MA-Net without AMP, SegFormer bf16, patience 15 for DeepLabV3+ and UNet++ `ced`).
- Week 7 (R34, R35, R39–R41): `RUN_NAME`, seed 123, recipe (UAVid++ 40 epochs lr 3e-5 wd 1e-3; LOGCAN++ 50 epochs
  lr 1e-4 wd 1e-4), bf16 and patience = epochs (no early stopping) match `week7/README.md`.
- The hard-coded ENet class weights equal the weights the legacy notebooks computed on the same 17,454 training frames.
- No checkpoints or results are in the repository yet: tables of the KBS version cannot be built beyond the legacy part.

### Legacy runs — configuration findings

| # | Finding | Severity |
|---|---|---|
| L1 | `combined/unetpp/exp4/unetpp-exp4-s123.ipynb` and `-s42.ipynb` contain **identical** train/val logs for all 50 epochs (same losses and mIoU at every epoch); both resume at epoch 30 from `wennni/e29-unetpp-s2026`. They are one run, not two seeds. The s123 copy tests a different checkpoint (`e45-unetpp-s123-exp4`, val 0.8368) than its own best (epoch 48, val 0.8375). | critical |
| L2 | Seed in code ≠ label: `combined/deeplabv3plus/exp2-CED` and `combined/unet/exp2-CED` use `SEED = 42` but are stored as seed 123 in `legacy_results.json`; `combined/segformer/exp4/segformer-exp4-s42.ipynb` uses `SEED = 2026` (its result differs from the s2026 notebook). | high |
| L3 | Weight decay 1e-2 in legacy `exp3`/`exp4` and the WildUAV notebook vs 1e-4 in `exp1`/`exp2*`: the draft's Exp 2 vs Exp 4 comparison changes loss and regularisation at once. Handled in `kbs_runs/` (all re-runs use 1e-4). | high |
| L4 | Sunny UNet++: `exp2` uses seed 42 (draft: "seed 123 unless noted"); `exp4` uses 100 epochs (others 50); `exp4/seed2025` resumes from a checkpoint named `addaptive123`, its log stops at epoch 58 but it is tested on an epoch-97 checkpoint (epochs 59–97 not in the repository). | high |
| L5 | Test checkpoint not the best-validation one, contrary to the stated protocol: sunny UNet++ `exp2` (`BEST_CKPT = ''`, the in-memory last-epoch model is tested), sunny UNet++ `exp4/seed123` (test cell points to seed 42's epoch-40 checkpoint; no load is printed, so the in-memory model was tested), combined UNet++ `exp4-s123` (see L1). | high |
| L6 | `combined/deeplabv3plus/exp1` has a resume cell that tries to load a UNet++ checkpoint (`checkpoint-e25-unetpp-addaptive123`); no "model loaded" follows, so the test (0.7617) most likely used the in-memory model. | medium |
| L7 | Three notebooks print two different test mIoU values (test cell averages all 10 classes; the "full metrics" cell averages only classes present in the test set): `overcast/deeplabv3plus/exp2` 0.6607 / 0.6706, `combined/segformer/exp1` 0.7711 / 0.7697, `combined/unetpp/exp1` 0.7956 / 0.7936. The draft and `legacy_results.json` mix the two definitions. | medium |
| L8 | 24 of 55 notebooks have code cells that were never executed (mostly plotting/zip cells); outputs of executed cells are complete for training and test. Several notebooks' code was edited after execution (e.g. L5). | low |
| L9 | 53 of 55 notebooks ran on an NVIDIA RTX PRO 6000 Blackwell, 1 on a T4; the draft states "a single NVIDIA Tesla T4". | low |

All legacy notebooks: class weights computed on the training split, test sequences as documented
(combined seq6/7/11, sunny seq6/7, overcast seq11), 768 × 1280, 50 epochs except L4.

## 3. Traceability of the draft's numbers (`paper/paper_skeleton.tex`)

Full table: `docs/audit/paper_traceability.csv` (140 cells: table, cell, paper value, source notebook, values printed by
the notebook, status).

| Table / claim | Cells | Traced | Not traced |
|---|---|---|---|
| Weather consistency (mIoU, 3 regimes × 4 models × Exp 2/4) | 24 | 22 (1 only within rounding: SegFormer combined Exp 2 0.7698 vs 0.7697) | 2 |
| Per-class IoU (combined) | 80 | 70 | 10 (UNet++ Exp 4 column) |
| Small-object recall (combined) | 32 | 28 | 4 (UNet++ Exp 4 column) |
| Text: sunny UNet++ seeds 2025 / 42, combined UNet++ Exp 3 | 3 | 2 | 1 |
| WildUAV transfer | 1 | 0 | 1 |

Not reproducible from the repository:

| # | Claim in the draft | What the source notebook shows |
|---|---|---|
| P1 | Combined UNet++ Exp 4 = 0.8374, with its per-class IoU and recall column (15 cells) | `unetpp-exp4-s123.ipynb`: 0.8483, and every per-class value differs (e.g. Fallen trees 0.6995 vs 0.6707). No notebook in the repository prints this column. The run itself is the duplicated one of L1. |
| P2 | Combined UNet++ Exp 3 (fixed 1:1:1) = 0.8115, hence "+2.59 pp of Exp 4 over Exp 3" | `unetpp-exp3-s123.ipynb`: 0.8474; with the notebooks Exp 4 − Exp 3 = +0.09 pp. The central ablation claim is not supported by the archived runs (both with wd 1e-2, L3). |
| P3 | Sunny UNet Exp 2 = 0.8174 (gain +1.40 pp) | `unet-exp2-sunny.ipynb`: 0.7738 (gain would be +5.76 pp). |
| P4 | WildUAV: real-only 88.4 %, pretrain + fine-tune 88.6 % (+0.2) | notebook: 87.61 % and 87.96 % (+0.35), on `val.txt`, which is also used for checkpoint selection (no independent test set). The draft does not say so. |
| P5 | Sunny UNet++ seed-123 Exp 2/Exp 4 (0.8142 / 0.8362) and seeds 2025 / 42 (0.8365 / 0.8230) | values are printed, but with the checkpoint issues of L4/L5 and the seed issue of L4. Traced, not trustworthy. |
| P6 | Overcast DeepLabV3+ Exp 2 = 0.6706 | printed only by the "classes present" metric; the standard 10-class value in the same notebook is 0.6607 (L7). |

`legacy_results.json` vs notebooks (KBS Table 2): all DeepLabV3+, SegFormer, UNet and UNet++ entries match a
notebook except UNet++ `ce` (0.7954 vs printed 0.7956 / 0.7936) and SegFormer `ce` (0.7698 vs 0.7711 / 0.7697);
seed labels of two `ced` entries are wrong (L2). UPerNet and MA-Net entries cannot be checked (notebooks missing).

## 4. Reproducibility of the pipeline

VERIFIED in this audit (Python 3.11, torch 2.15 CPU, smp 0.5.0, albumentations 2.0.8):
`check_notebooks_in_sync.py` (25/25), `smoke_test_losses.py` (9 losses ALL OK, static losses equal the original
formulas), `smoke_test_pipeline.py` on R01, R02, R04, R12 (train → time-limit stop → resume → test → JSON),
`add_legacy_per_class.py` (reproduces `legacy_results.json` unchanged), `make_tables_figures.py` (runs on the legacy
data), all `tools/*.py` compile.

UNVERIFIED (outside the repository):
- GPU training itself and its numbers; bitwise determinism on GPU is not expected (see `docs/reproducibility.md`).
- 26 Kaggle inputs from 7 accounts: 5 Forest Inspection datasets, offline packages, 2 encoder-weight datasets,
  3 WildUAV data/split datasets, and 15 checkpoint datasets used by legacy resumes/tests (`docs/audit/legacy_notebooks.csv`, columns `resume_from`,
  `test_ckpt`). Their availability and immutability were not checked; Kaggle datasets can be re-versioned or deleted.
- Kaggle base image versions (torch, albumentations, CUDA) are not pinned; only smp 0.5.0 is (offline wheel).
- Week 7 depends on four external repositories at fixed commits and gated DINOv3 weights.

## 5. References and missing components

- No stale paths to the old layout remain in `.py`, `.md` or `.tex` files; all relative links in the documentation
  resolve.
- Referenced but not in the repository: `kbs_runs/RESUBMIT_PLAN.md`; `tools/smoke_test_external.py`,
  `tools/check_dinov3_hf_loader.py`, `tools/check_eomt_checkpointing.py`; the template that generated week 7;
  runs R25–R33 and R36–R38; `submission_kbs_final/main.tex` (input of `build_legacy_results.py`); legacy UPerNet and
  MA-Net notebooks; the unweighted-CE "Exp 1" runs of the first draft; all checkpoints.

## 6. Summary by status

**VERIFIED**: byte integrity of the archive; layout and references; generator ↔ notebooks; KBS run configs ↔ README;
loss implementations and the train/resume/test/JSON pipeline on CPU; 121 of 140 draft cells; of the 18
`legacy_results.json` mIoU entries, 10 match a notebook exactly, 1 within rounding, 1 does not, 6 have no notebook.

**UNVERIFIED**: GPU results of any run (none in the repository for R01–R41); UPerNet/MA-Net legacy entries; Kaggle
inputs and checkpoints; week 7 code paths; KBS manuscript tables (`main.tex` not here).

**NOT REPRODUCIBLE from the repository**: P1–P4 (and P5/P6 as trustworthy values); the three-seed claim for combined
UNet++ Exp 4 (L1); seed labels in L2; best-validation checkpoint selection in L5.

## 7. Recommendations (for the authors; nothing here was changed)

1. Do not reuse the first-draft numbers for UNet++ (combined Exp 3/Exp 4, sunny runs), sunny UNet Exp 2 or WildUAV
   until their source is found. If the original notebooks exist elsewhere, add them to `legacy/` and re-run
   `audit_paper_traceability.py`; otherwise report the values the archived notebooks print, or re-run.
2. Treat the combined UNet++ Exp 4 "seeds" as at most two independent runs (s123 ≡ s42). The KBS re-runs R01, R16 and
   R20 (adaptive, seeds 123/42/2026, wd 1e-4) replace them; prefer those for any multi-seed statement.
3. Fix the seed labels of the two legacy `ced` entries in `legacy_results.json` (or re-run them at seed 123) and
   state in the paper which mIoU definition is used (all 10 classes; recommended, as in `kbs_runs/`).
4. Report WildUAV as validation results or add an independent test split; state the GPU actually used.
5. Commit the missing components (section 5), at least the week 7 template and its tools, and commit
   `results_<RUN>.json` + training logs into `kbs_runs/results/` as runs finish.
6. Snapshot the checkpoints and datasets the paper depends on (e.g. a versioned Kaggle/Zenodo dataset with SHA-256
   checksums) so the results survive account changes.
