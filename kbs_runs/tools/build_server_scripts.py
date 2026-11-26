"""Turn the Kaggle notebook template into plain Python scripts for a GPU server (one script per run).

Usage: python build_server_scripts.py <out_dir> [run id ...]     (default: R31 R32 and week7 R33-R41)

The scripts are the notebook cells of tools/build_notebooks.py, unchanged except for the Kaggle-specific parts:
  - no `!pip install` cell (the server installs requirements.txt),
  - paths come from environment variables (defaults relative to the folder the script is started from):
      FOREST_DATA  folder with the Forest Inspection sequences seq1 ... seq18 (each with color/ and labels/)
      EXT_INPUTS   folder with the unpacked authors' repositories and pretrained weights (week7 models, ResNet-50)
      OUT_ROOT     output folder; each run writes to OUT_ROOT/<RUN_NAME>/
  - no 11 h session limit (MAX_HOURS can still be set), and automatic resume: if OUT_ROOT/<RUN_NAME>/checkpoints/last.pth
    exists, the run continues from it (a finished run then only re-runs the test),
  - EOMT_GRAD_CKPT=0 turns EoMT's activation checkpointing off (same results, faster, needs a ~48 GB GPU),
  - SMOKE=1 in the environment = the notebooks' SMOKE mode (64 frames, 2 epochs, prints the time of a full epoch);
    it writes to OUT_ROOT/<RUN_NAME>_SMOKE/, so the real run never resumes from a SMOKE checkpoint,
  - the torch hub cache is torch.hub.get_dir() instead of /root/.cache, figures are saved without a display, and the
    DOWNLOAD cell only zips the small files (checkpoints stay in OUT_ROOT/<RUN_NAME>/checkpoints/).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_notebooks as bn  # noqa: E402

DEFAULT_RUNS = ['R31', 'R32', 'R33', 'R34', 'R35', 'R36', 'R37', 'R38', 'R39', 'R40', 'R41']


def sub(src, old, new, count=1):
    assert src.count(old) == count, f'template changed, cannot find: {old!r}'
    return src.replace(old, new)


def server_cells(cfg):
    cells = []
    for i, (kind, src) in enumerate(bn.CELLS):
        if kind != 'code' or src.startswith('!pip'):
            continue
        if i == 1:
            src = src.format(**cfg)
            src = sub(src, 'import time\n', 'import os, time\n')
            src = sub(src, "SMOKE        = False", "SMOKE        = os.environ.get('SMOKE', '0') == '1'")
            src = sub(src, 'NUM_WORKERS  = 32', 'NUM_WORKERS  = min(32, os.cpu_count() or 4)')
            src = sub(src, "MAX_HOURS    = 11.0           # stop cleanly (last.pth saved) before Kaggle's 12 h limit",
                      "MAX_HOURS    = float(os.environ.get('MAX_HOURS', '1e9'))   # no session limit on the server")
            src = sub(src, "RESUME_DIR   = ''", "RESUME_DIR   = os.environ.get('RESUME_DIR', '')   # '' = automatic (see the RESUME part)")
            src = sub(src, f"ENCODER_WEIGHT_DIR = '{cfg['weight_dir']}'",
                      "ENCODER_WEIGHT_DIR = os.path.join(os.environ.get('EXT_INPUTS', 'inputs'), 'resnet50-weights')")
        if 'SUNNY_DIRS = [' in src:
            start, end = src.index('SUNNY_DIRS = ['), src.index('SPLIT_CONFIG = {')
            src = src[:start] + ("DATA_ROOT = Path(os.environ.get('FOREST_DATA', 'data/forest'))\n"
                                 "assert DATA_ROOT.exists(), f'FOREST_DATA folder not found: {DATA_ROOT.resolve()}'\n"
                                 "SUNNY_DIRS, OVERCAST_DIRS = [DATA_ROOT], []   # all 18 sequences under one folder\n") + src[end:]
        src = src.replace("OUTPUT_DIR = Path('/kaggle/working/outputs') if os.path.exists('/kaggle') else Path('outputs')",
                          "OUTPUT_DIR = Path(os.environ.get('OUT_ROOT', 'outputs')) / (RUN_NAME + ('_SMOKE' if SMOKE else ''))")
        src = src.replace("INPUT_ROOT = Path('/kaggle/input') if os.path.exists('/kaggle/input') else Path('.')",
                          "INPUT_ROOT = Path(os.environ.get('EXT_INPUTS', 'inputs'))")
        src = src.replace("EXT_DIR = Path('/kaggle/working/ext') if os.path.exists('/kaggle/working') else Path('ext')",
                          "EXT_DIR = OUTPUT_DIR / 'ext'")
        src = src.replace('    GRAD_CKPT = True\n',
                          "    GRAD_CKPT = os.environ.get('EOMT_GRAD_CKPT', '1') == '1'   # 0: faster, needs ~48 GB\n")
        src = src.replace("CACHE_DIR = '/root/.cache/torch/hub/checkpoints/'",
                          "CACHE_DIR = os.path.join(torch.hub.get_dir(), 'checkpoints')")
        if 'if RESUME_DIR:\n' in src:
            src = sub(src, 'if RESUME_DIR:\n',
                      "if not RESUME_DIR and (CKPT_DIR / 'last.pth').exists():   # server: continue an interrupted run\n"
                      "    RESUME_DIR = str(OUTPUT_DIR)\n"
                      "if RESUME_DIR:\n")
        src = src.replace("print(f'[TIME LIMIT] stopped after epoch {epoch}. Save this version, add its output as a dataset, '\n"
                          "              f'set RESUME_DIR and run again.')",
                          "print(f'[TIME LIMIT] stopped after epoch {epoch} (MAX_HOURS). Start the same script again to resume.')")
        if src.lstrip().startswith('# ============================================================\n# ANALYSIS FIGURES'):
            src = sub(src, 'import matplotlib\n', "import matplotlib\nmatplotlib.use('Agg')\n")
            src = sub(src, 'plt.show()', 'plt.close(fig)', count=2)
        if '# DOWNLOAD' in src:
            src = ('''# ============================================================
# PACK — zip the small files (training log, status, results JSON, figures) for sending back
# ============================================================
import zipfile
small_zip = OUTPUT_DIR.parent / f'{OUTPUT_DIR.name}_logs.zip'
with zipfile.ZipFile(small_zip, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in OUTPUT_DIR.glob('*'):
        if p.is_file():
            z.write(p, arcname=p.name)
print(f'[DONE] {small_zip} ({small_zip.stat().st_size / 1e6:.1f} MB); checkpoints in {CKPT_DIR}')
''')
        cells.append(src)
    return cells


def main():
    out = Path(sys.argv[1]).resolve()
    wanted = sys.argv[2:] or DEFAULT_RUNS
    runs = {r[0]: r for week in bn.RUNS.values() for r in week}
    out.mkdir(parents=True, exist_ok=True)
    for rid in wanted:
        _, model, loss, seed = runs[rid]
        bb = bn.BACKBONES[model]
        run_name = f'{rid}_{model}_{loss}_s{seed}'
        cfg = dict(run_name=run_name, model=model, encoder=bb['encoder'], loss=loss, seed=seed,
                   amp=bb['amp'], amp_dtype=bb.get('amp_dtype', 'float16'),
                   patience=bn.PATIENCE_OVERRIDE.get((model, loss), bb['patience']),
                   weight_dir={'resnet50': bn.RESNET_DIR, 'mit_b4': bn.MIT_DIR}.get(bb['encoder'], ''),
                   lr=bb.get('lr', '1e-4'), wd=bb.get('wd', '1e-4'), epochs=bb.get('epochs', 50),
                   recipe=bb.get('recipe', 'default'), grad_clip=bb.get('grad_clip', 0.0))
        head = (f'"""{run_name}: model {model}/{bb["encoder"]}, loss {loss}, seed {seed}.\n'
                'Generated by kbs_runs/tools/build_server_scripts.py from the notebook template; see README.md.\n'
                'Start again after an interruption: it resumes from OUT_ROOT/<RUN_NAME>/checkpoints/last.pth."""\n')
        text = head + '\n\n'.join(server_cells(cfg))
        compile(text, run_name, 'exec')
        with open(out / f'{run_name}.py', 'w', encoding='utf-8', newline='\n') as f:   # LF: the scripts run on Linux
            f.write(text)
        print('wrote', out / f'{run_name}.py')


if __name__ == '__main__':
    main()
