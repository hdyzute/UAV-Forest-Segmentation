# Run results (input of `tools/make_tables_figures.py`)

Put here what each finished Kaggle run produces (unzip `<RUN>_logs.zip`):

```
results/
├── results_<RUN>.json            test metrics + run config, one per finished run (any sub-folder is fine)
└── logs/<RUN>_training_log.csv   per-epoch log; R01's is used for the loss-weight figure
```

These files are small and are the evidence behind the tables: commit them. Checkpoints (`*.pth`) stay on Kaggle
and are git-ignored. `results_<RUN>_SMOKE.json` (week 7 SMOKE runs) and interim tests are not results; do not add them.
Seed-123 `ce` / `ced` / `cef` runs that were not re-trained come from `tools/legacy_results.json`.
