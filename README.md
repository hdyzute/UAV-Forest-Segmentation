# Adaptive Multi-Loss Optimization for Class-Imbalanced UAV Forest Segmentation

Semantic segmentation of UAV forest-inspection imagery (Forest Inspection dataset, 10 classes + `Empty`) with a
compound loss (weighted CE + Focal + Dice) whose term weights are learned by homoscedastic uncertainty weighting
(Kendall et al., 2018). The research question is whether *adaptive* weighting of the loss terms improves
segmentation of rare, small classes (fallen trees, fence, car, building) over fixed weightings and over recent
imbalance-aware losses, consistently across architectures, seeds and weather regimes.

All training runs on Kaggle GPUs from self-contained notebooks; everything that runs locally (notebook generation,
tests, tables and figures) needs no GPU and no data.

## Repository layout

```
.
├── kbs_runs/                  ACTIVE pipeline (KBS revision, IVC resubmission)
│   ├── tools/                 single source of truth: notebook generators, tests, analysis
│   ├── week1/ week2/ week3/   generated run notebooks R01–R24 (do not edit by hand)
│   ├── week7/                 recent-method comparison R34–R41 (UAVid++, EoMT, LOGCAN++)
│   ├── figures/               generated qualitative-figure notebook
│   ├── results/               downloaded results_<RUN>.json + training logs (input of the tables)
│   └── out/                   generated LaTeX tables and figures (git-ignored, rebuild any time)
├── legacy/                    ARCHIVE: original per-run notebooks of the first manuscript, with outputs
│   ├── sunny/ overcast/ combined/      weather regimes × backbone × experiment
│   └── wilduav_transfer/      sim-to-real transfer study on WildUAV
├── paper/                     manuscript draft (paper_skeleton.tex, IEEEtran)
├── docs/
│   ├── experiments.md         experiment registry, naming across manuscript versions, known provenance issues
│   ├── final_audit.md         integrity / traceability audit of all results (+ audit/*.csv)
│   └── reproducibility.md     data split, seeds, determinism, resume protocol, logging, checks
└── requirements.txt           local environment (tests, tables, figures)
```

**Why this split.** `kbs_runs/` is the only place where training code is maintained: one template
(`kbs_runs/tools/build_notebooks.py`) generates every run notebook, and runs differ only in their CONFIG cell.
`legacy/` holds the hand-written notebooks that produced the first manuscript's numbers; they are kept unchanged,
with their outputs, as the evidence behind `kbs_runs/tools/legacy_results.json` and are never re-run.
Exploratory work belongs in neither: start it in a scratch notebook outside the tracked folders and move the code into
the template once it is part of an experiment.

## Quick start

```bash
pip install -r requirements.txt

# 1. verify that the committed notebooks match the template (no torch needed)
python kbs_runs/tools/check_notebooks_in_sync.py

# 2. CPU smoke tests of the training code (torch + smp needed, a few minutes)
python kbs_runs/tools/smoke_test_losses.py
python kbs_runs/tools/smoke_test_pipeline.py kbs_runs/week1/R01_unetpp_adaptive_s123.ipynb <tmp_dir>

# 3. tables and figures of the paper from kbs_runs/results/ (+ legacy_results.json)
python kbs_runs/tools/make_tables_figures.py
```

Running an experiment (Kaggle, resume after the 12 h limit, what to download) is described in
[`kbs_runs/README.md`](kbs_runs/README.md). To add or change a run, edit `RUNS` / the template in
`build_notebooks.py`, regenerate, and commit the template and the notebooks together.

## Data

Forest Inspection dataset (simulated UAV forest flights, 18 sequences, 26,242 frames, sunny and overcast), used
through five Kaggle datasets. The split is by sequence and fixed: 17,454 / 4,297 / 4,491 frames (train / val / test);
the notebooks assert these counts. Details: [`docs/reproducibility.md`](docs/reproducibility.md).
The data and model weights are not stored in this repository.

## Results provenance

| Numbers | Produced by | Stored in |
|---|---|---|
| Weather-regime study (sunny / overcast / combined), first manuscript | `legacy/` notebooks (outputs inside) | the notebooks, `paper/paper_skeleton.tex` |
| Exp1, CE+Dice, CE+Focal, seed 123, all six backbones (not re-trained) | legacy combined-regime runs | `kbs_runs/tools/legacy_results.json` |
| Ablation, baselines, multi-seed, MA-Net (R01–R24) | `kbs_runs/week1–3` | `kbs_runs/results/` |
| Recent methods × objectives (R34–R41) | `kbs_runs/week7` | `kbs_runs/results/` |

**Caveat:** 19 of 140 table cells of the first draft (notably combined UNet++ Exp 3/Exp 4, sunny UNet Exp 2, WildUAV)
do not match the archived notebooks, and two legacy "seeds" are the same run. See
[`docs/final_audit.md`](docs/final_audit.md) before reusing any legacy number.

Experiment names changed between manuscript versions (e.g. "Exp 4" in the first draft is "Exp 3" in the KBS
version); see the mapping in [`docs/experiments.md`](docs/experiments.md) before comparing numbers.
