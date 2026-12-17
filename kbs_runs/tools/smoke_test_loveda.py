"""CPU end-to-end check of the LoveDA notebooks (week10) on a fake LoveDA tree.

Usage:  python tools/smoke_test_loveda.py <work_dir> [notebook ...]   (default: LD01 and LD04)
Needs torch, segmentation-models-pytorch 0.5.0, albumentations, opencv. For each notebook:
  1. session A stops at the time limit after epoch 1 and leaves <RUN>_last.pth;
  2. session B resumes from that file after Kaggle-style unpacking (folder instead of .pth), trains epoch 2,
     evaluates on Val and writes the Test predictions;
  3. session C, given B's output, copies the finished results and trains nothing.
The data split sizes match LoveDA (2522 / 1669 / 1796 tiles) but the tiles are 32x32; IMG_SIZE is patched to 64x64.
"""
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def make_fake_loveda(root):
    rng = np.random.default_rng(0)
    layout = {'Train': ('Train', 1261, 1261, True), 'Val': ('Val/Val', 835, 834, True),
              'Test': ('Test', 898, 898, False)}
    for split, (rel, n_urban, n_rural, masks) in layout.items():
        for area, n in (('Urban', n_urban), ('Rural', n_rural)):
            d = root / rel / area
            (d / 'images_png').mkdir(parents=True, exist_ok=True)
            if masks:
                (d / 'masks_png').mkdir(parents=True, exist_ok=True)
            for i in range(n):
                name = f'{area[0]}{i:05d}.png'
                cv2.imwrite(str(d / 'images_png' / name), rng.integers(0, 255, (32, 32, 3), dtype=np.uint8))
                if masks:
                    m = np.kron(rng.integers(0, 8, (4, 4)), np.ones((8, 8))).astype(np.uint8)   # 0 = no-data
                    cv2.imwrite(str(d / 'masks_png' / name), m)


def code_cells(nb_path):
    nb = json.loads(Path(nb_path).read_text(encoding='utf-8'))
    return [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']


def patch(src, old, new):
    assert old in src, f'not found: {old!r}'
    return src.replace(old, new)


def run_session(nb_path, cwd, data_root, resume_dir='', max_hours=11.0):
    cells = code_cells(nb_path)[1:]                      # skip the offline pip install
    cells[0] = patch(cells[0], "SMOKE        = False", "SMOKE        = True")
    cells[0] = patch(cells[0], "IMG_SIZE     = (1024, 1024)", "IMG_SIZE     = (64, 64)")
    cells[0] = patch(cells[0], "LOVEDA_ROOT  = ''", f"LOVEDA_ROOT  = r'{data_root}'")
    cells[0] = patch(cells[0], "RESUME_DIR   = ''", f"RESUME_DIR   = r'{resume_dir}'")
    cells[0] = patch(cells[0], "MAX_HOURS    = 11.0", f"MAX_HOURS    = {max_hours}")
    cells[0] = patch(cells[0], "ENCODER      = 'resnet50'", "ENCODER      = 'resnet18'")    # small checkpoints (disk)
    src = '\n\n'.join(cells)
    src = patch(src, "encoder_weights='imagenet'", "encoder_weights=None")            # no download in the test
    src = patch(src, "CACHE_DIR = '/root/.cache/torch/hub/checkpoints/'", f"CACHE_DIR = r'{cwd}/cache'")
    src = patch(src, "NUM_WORKERS = min(8, os.cpu_count() or 2)", "NUM_WORKERS = 0")  # exec'd classes do not pickle
    cwd.mkdir(parents=True, exist_ok=True)
    old = os.getcwd()
    os.chdir(cwd)
    try:
        exec(compile(src, str(nb_path), 'exec'), {'__name__': '__main__'})
    finally:
        os.chdir(old)
    return cwd / 'outputs'


def unpack_like_kaggle(pth, dest):
    """A .pth is a zip archive; Kaggle extracts it into a folder named after the file."""
    folder = dest / pth.stem
    with zipfile.ZipFile(pth) as z:
        z.extractall(folder)
    return folder


def main():
    work = Path(sys.argv[1]).resolve()
    nbs = [Path(p) for p in sys.argv[2:]] or sorted((ROOT / 'week10').glob('LD0[14]_*.ipynb'))
    data = work / 'LoveDA'
    if not (data / 'Train').exists():
        make_fake_loveda(data)
    for nb in nbs:
        run = nb.stem
        base = work / run
        shutil.rmtree(base, ignore_errors=True)
        print(f'\n######## {run}: session A (stops after epoch 1)')
        out_a = run_session(nb, base / 'A', data, max_hours=1e-9)
        last = out_a / f'{run}_SMOKE_last.pth'
        assert last.exists() and not list(out_a.glob('results_*.json')), 'session A should stop with last.pth only'

        print(f'######## {run}: session B (resume from an unpacked last.pth)')
        resume = base / 'resume_input'
        resume.mkdir(parents=True)
        # the notebook looks for <RUN>_last.pth, i.e. the non-SMOKE name: rename as a real run would have it
        renamed = resume / f'{run}_last.pth'
        shutil.copy(last, renamed)
        unpack_like_kaggle(renamed, resume)
        renamed.unlink()
        shutil.copy(out_a / f'{run}_SMOKE_training_log.csv', resume / f'{run}_training_log.csv')
        out_b = run_session(nb, base / 'B', data, resume_dir=resume)
        res = json.loads((out_b / f'results_{run}_SMOKE.json').read_text())
        assert res['epochs'] == 2 and len(res['test']['iou']) == 7, res
        cm = np.array(res['test']['confusion_matrix'])
        assert cm.shape == (7, 7) and cm.sum() > 0
        log = (out_b / f'{run}_SMOKE_training_log.csv').read_text().splitlines()
        assert [l.split(',')[0] for l in log[1:]] == ['2'], f'log should hold epoch 2 only (SMOKE name differs): {log}'
        with zipfile.ZipFile(out_b / f'{run}_SMOKE_test_pred.zip') as z:
            names = z.namelist()
            assert len(names) == 4, names
            pred = cv2.imdecode(np.frombuffer(z.read(names[0]), np.uint8), cv2.IMREAD_UNCHANGED)
            assert pred.shape == (64, 64) and pred.max() <= 6, (pred.shape, pred.max())
        print(f'   Val mIoU {res["test"]["miou"]:.4f}, test predictions {len(names)}')

        print(f'######## {run}: session C (already finished)')
        done = base / 'done_input'
        shutil.copytree(out_b, done)
        for p in done.glob(f'*{run}_SMOKE*'):          # real runs have no _SMOKE suffix
            os.replace(p, p.with_name(p.name.replace('_SMOKE', '')))
        out_c = run_session(nb, base / 'C', data, resume_dir=done)
        assert (out_c / f'results_{run}.json').exists() and not list(out_c.glob('*_last.pth'))
        print(f'OK {run}')
    print('\nALL OK')


if __name__ == '__main__':
    main()
