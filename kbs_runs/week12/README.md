# Week 12: seed-123 runs whose original training was not finished

Six results in the seed-123 tables come from original notebooks that stopped before epoch 50 without early stopping
(four diverged to NaN in fp16, two were interrupted). Their test values use the best checkpoint saved up to that point.
These notebooks repeat them from scratch with the current template (AdamW, lr 1e-4, wd 1e-4, cosine over 50 epochs, no
gradient clipping, seed 123, early stopping with patience 10).

| Priority | Run | Backbone | Loss | Old value | Epoch of the old checkpoint | Why the old run stopped |
|---|---|---|---|---|---|---|
| 1 | R72 | UNet++ (ResNet50, fp16) | `ce` | 79.54 | 30 | interrupted at epoch 31 |
| 1 | R73 | SegFormer (MiT-B4, bf16) | `ce` | 76.98 | 21 | NaN from epoch 23 (fp16) |
| 1 | R74 | SegFormer (MiT-B4, bf16) | `ced` | 81.33 | 27 | NaN from epoch 29 (fp16) |
| 2 | R76 | UPerNet (MiT-B4, bf16) | `ced` | 81.76 | 27 | interrupted after epoch 28 |
| 2 | R75 | SegFormer (MiT-B4, bf16) | `cef` | 78.23 | 16 | NaN from epoch 17 (fp16) |
| 2 | R77 | UPerNet (MiT-B4, bf16) | `cef` | 79.48 | 24 | NaN from epoch 25 (fp16) |

Why it matters: the tables compare these runs with 1:1:1 and Exp 3 runs of the same architectures whose best checkpoints
are from epochs 44 to 50. R72 is the baseline of the largest per-class gains quoted in the paper (Fence, Fallen trees).

Do not resume from the old checkpoints: start each run with `RESUME_DIR = ''`. SegFormer and UPerNet use bf16, as their
1:1:1 and Exp 3 runs do, because fp16 diverged.

## Running

Kaggle inputs, run and resume steps are the same as for weeks 1-9 (see ../README.md). The original runs took about 21 to
25 min per epoch, so on that hardware 50 epochs need about 18 to 21 h, i.e. two sessions (resume with `RESUME_DIR`);
a faster GPU needs less.

After each run, put `results_<RUN>.json` in ../results/kaggle/ and `<RUN>_training_log.csv` in ../results/logs/, then run
`python tools/make_tables_figures.py --seeds 123`. The new JSON replaces the old value with the same model, loss, and seed.
