"""CPU smoke test of the week7 notebooks (UAVid++, EoMT, LOGCAN++) with the authors' code and tiny random weights.

Needs torch, timm, transformers, einops, scipy, segmentation-models-pytorch, albumentations, safetensors, and a folder
with clones of the four repositories (the same ones attached on Kaggle, see week7/README.md):
    <repos>/dinov3                (github.com/facebookresearch/dinov3)
    <repos>/uavidplusplus-code    (github.com/vivichiciudean/uavidplusplus-code)
    <repos>/eomt                  (github.com/tue-mps/eomt)
    <repos>/rssegmentation        (github.com/xwmaxwma/rssegmentation)
The large backbones are replaced by small ones of the same family (DINOv3 ViT-S/16, DINOv2 ViT-S/14 reg4) so that the
test runs on a CPU; everything else (heads, losses, optimizer recipes, mask annealing, resume, test) is the notebook code.

Usage: python smoke_test_external.py <repos> <work_dir> [notebook ...]   (default: all week7 notebooks)
Each notebook runs 2 epochs on synthetic 128x256 data; the first one is also stopped after epoch 1 and resumed."""
import json
import os
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
repos, work = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
notebooks = [Path(p).resolve() for p in sys.argv[3:]] or sorted((HERE.parent / 'week7').glob('R*.ipynb'))
work.mkdir(parents=True, exist_ok=True)
os.chdir(work)

# ---------------------------------------------------------------- tiny weights with the official file names
fake = repos / '_smoke_weights'
fake.mkdir(exist_ok=True)
sys.path.insert(0, str(repos / 'dinov3'))
import dinov3.hub.backbones as hb
small_dino = lambda pretrained=False, **kw: hb.dinov3_vits16(pretrained=False)
if not (fake / 'dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth').exists():
    torch.save(small_dino().state_dict(), fake / 'dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth')
hb.dinov3_vitl16 = small_dino

import timm
_create = timm.create_model
timm.create_model = lambda name, **kw: _create(name.replace('vit_large', 'vit_small'), **kw)
st = fake / 'vit-small-patch14-reg4-dinov2' / 'model.safetensors'   # hyphens, as Kaggle names datasets
if not st.exists():
    from safetensors.torch import save_file
    st.parent.mkdir(exist_ok=True)
    save_file(_create('vit_small_patch14_reg4_dinov2.lvd142m', pretrained=False, num_classes=0).state_dict(), str(st))

rv = fake / 'repvit_m2_3_distill_450e.pth'
if not rv.exists():
    import importlib.util
    spec = importlib.util.spec_from_file_location('repvit_tmp', repos / 'rssegmentation/rsseg/models/backbones/repvit.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    torch.save({}, rv)
    net = mod.repvit_m2_3(init_cfg=dict(checkpoint=str(rv)), out_indices=[7, 15, 51, 54])
    torch.save({'model': net.state_dict()}, rv)

# ---------------------------------------------------------------- synthetic data (as smoke_test_pipeline.py)
COLORS = [(0, 255, 255), (0, 127, 0), (19, 132, 69), (0, 53, 65), (130, 76, 0), (152, 251, 152),
          (151, 126, 171), (250, 150, 0), (115, 176, 195), (123, 123, 123)]
rng = np.random.default_rng(0)
files = {}
for split, n in [('train', 8), ('val', 4), ('test', 4)]:
    d = work / 'data' / split
    d.mkdir(parents=True, exist_ok=True)
    files[split] = []
    for i in range(n):
        img = rng.integers(0, 255, (128, 256, 3), dtype=np.uint8)
        lab = rng.integers(0, 10, (8, 16))
        mask = np.array(COLORS, dtype=np.uint8)[np.kron(lab, np.ones((16, 16), dtype=int))]
        Image.fromarray(img).save(d / f'{i}.png'); Image.fromarray(mask).save(d / f'{i}_m.png')
        files[split].append((str(d / f'{i}.png'), str(d / f'{i}_m.png')))

def patched(src, resume_dir, max_hours):
    if src.startswith('!pip'):
        return ''
    if 'RUN_NAME' in src and 'SESSION_START' in src:   # config
        lines = []
        for line in src.splitlines():
            key = line.split('=')[0].strip()
            repl = {'EPOCHS': 'EPOCHS = 2', 'IMG_SIZE': 'IMG_SIZE = (128, 256)', 'MAX_HOURS': f'MAX_HOURS = {max_hours}',
                    'RESUME_DIR': f'RESUME_DIR = {resume_dir!r}', 'BATCH_SIZE': 'BATCH_SIZE = 2', 'NUM_WORKERS': 'NUM_WORKERS = 0',
                    'PATIENCE': 'PATIENCE = 2'}.get(key)
            lines.append(repl if repl and '=' in line and not line.lstrip().startswith('#') else line)
        src = '\n'.join(lines)
    if 'collect_pairs_from_dirs' in src:              # data paths -> synthetic files
        src = "import os\nfrom pathlib import Path\n" + f"train_files, val_files, test_files = {files['train']!r}, {files['val']!r}, {files['test']!r}"
    if 'EXTERNAL_MODELS = (' in src:                  # inputs -> the local clones
        src = src.replace("INPUT_ROOT = Path('/kaggle/input') if os.path.exists('/kaggle/input') else Path('.')",
                          f'INPUT_ROOT = Path({str(repos)!r})')
    src = src.replace('persistent_workers=True, prefetch_factor=2,', '').replace(',\n                        persistent_workers=True, prefetch_factor=2)', ')')
    src = src.replace(', prefetch_factor=2', '').replace('num_workers=16', 'num_workers=0')
    src = src.replace("torch.cuda.get_rng_state_all()", "[]").replace("torch.cuda.set_rng_state_all([s.cpu() for s in rs['cuda']])", "pass")
    src = src.replace("torch.amp.autocast('cuda',", "torch.amp.autocast('cpu',")
    return src

def session(cells, resume_dir, max_hours):
    g = {}
    for src in cells:
        exec(patched(src, resume_dir, max_hours), g)
    return g

ok = True
for k, nb in enumerate(notebooks):
    cells = [''.join(c['source']) for c in json.loads(nb.read_text(encoding='utf-8'))['cells'] if c['cell_type'] == 'code']
    run = work / nb.stem
    shutil.rmtree(run, ignore_errors=True); run.mkdir()
    os.chdir(run)
    out = run / 'outputs'
    try:
        if k == 0:                                     # time-limit stop after epoch 1, then resume
            g1 = session(cells, '', 1e-9)
            assert not g1['TRAINING_FINISHED'] and (out / 'checkpoints' / 'last.pth').exists()
            os.rename(out, run / 'prev_session')
            g = session(cells, str(run / 'prev_session'), 11.0)
            assert g['TRAINING_FINISHED']
            # resume from the last.pth of the final epoch: nothing to train, the test must still run
            os.rename(out, run / 'final_session')
            g = session(cells, str(run / 'final_session'), 11.0)
            assert next(out.glob('results_*.json'), None) is not None, 'test-only resume wrote no results JSON'
            shutil.copy(run / 'final_session' / 'training_log.csv', out / 'training_log.csv')
        else:
            g = session(cells, '', 11.0)
        assert g['TRAINING_FINISHED']
        res = json.loads(next(out.glob('results_*.json')).read_text())
        log = (out / 'training_log.csv').read_text().strip().splitlines()
        assert [l.split(',')[0] for l in log[1:]] == ['1', '2'], log
        lrs = [round(pg['lr'], 8) for pg in g['optimizer'].param_groups[:1] + g['optimizer'].param_groups[-1:]]
        print(f'PASS {nb.stem}: model {type(g["model"]).__name__}, criterion {type(g["criterion"]).__name__}, '
              f'test mIoU {res["test"]["miou"]:.4f}, trainable {sum(p.numel() for p in g["model"].parameters() if p.requires_grad):,}, '
              f'lr first/last group {lrs}')
    except Exception as e:
        ok = False
        import traceback; traceback.print_exc()
        print(f'FAIL {nb.stem}: {type(e).__name__}: {e}')
    finally:
        os.chdir(work)

print('ALL OK' if ok else 'SOME NOTEBOOKS FAILED')
sys.exit(0 if ok else 1)
