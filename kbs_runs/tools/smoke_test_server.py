"""CPU test of the server scripts (build_server_scripts.py) as they will be started on the server.

Unlike smoke_test_external.py, the data and the external inputs are found the server way: FOREST_DATA points to a
synthetic copy of the Zenodo layout (seq1 ... seq18 with color/ and labels/, exactly as many frames per sequence as the
Zenodo archives, tiny images), EXT_INPUTS to a folder with the authors' repositories (taken from the package's inputs/)
and small random weights under the official file names. Each script runs in SMOKE mode (2 epochs); the first one is
stopped after epoch 1 (MAX_HOURS), restarted (automatic resume) and restarted once more (test only).

Usage: python smoke_test_server.py <package inputs/ folder> <scripts folder> <work_dir> [script name ...]"""
import os
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import numpy as np
import torch
from PIL import Image

pkg_inputs, scripts_dir, work = (Path(p).resolve() for p in sys.argv[1:4])
scripts = [scripts_dir / s for s in sys.argv[4:]] or sorted(scripts_dir.glob('R*.py'))
work.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- synthetic Forest data, Zenodo layout and counts
FRAMES = {1: 1468, 2: 1501, 3: 1469, 4: 1432, 5: 1447, 6: 1437, 7: 1436, 8: 1464, 9: 1397,
          10: 1522, 11: 1618, 12: 1556, 13: 1398, 14: 1398, 15: 1341, 16: 1489, 17: 1471, 18: 1398}
COLORS = np.array([(0, 255, 255), (0, 127, 0), (19, 132, 69), (0, 53, 65), (130, 76, 0), (152, 251, 152),
                   (151, 126, 171), (250, 150, 0), (115, 176, 195), (123, 123, 123)], dtype=np.uint8)
data = work / 'data' / 'forest'
rng = np.random.default_rng(0)
if not (data / '_complete').exists():
    shutil.rmtree(data, ignore_errors=True)
    imgs = [Image.fromarray(rng.integers(0, 255, (16, 32, 3), dtype=np.uint8)) for _ in range(8)]
    labs = [Image.fromarray(COLORS[np.kron(rng.integers(0, 10, (2, 4)), np.ones((8, 8), dtype=int))]) for _ in range(8)]
    for s, n in FRAMES.items():
        (data / f'seq{s}' / 'color').mkdir(parents=True)
        (data / f'seq{s}' / 'labels').mkdir()
        for i in range(n):
            imgs[i % 8].save(data / f'seq{s}' / 'color' / f'{i:06d}.png')
            labs[i % 8].save(data / f'seq{s}' / 'labels' / f'{i:06d}.png')
    (data / '_complete').write_text('ok')

# ---------------------------------------------------------------- inputs: real repositories, small weights
inputs = work / 'inputs'
if not inputs.exists():
    inputs.mkdir()
    for repo in ['dinov3', 'uavidplusplus-code', 'eomt', 'rssegmentation']:
        shutil.copytree(pkg_inputs / repo, inputs / repo)
    shutil.copytree(pkg_inputs / 'resnet50-weights', inputs / 'resnet50-weights')
sys.path.insert(0, str(inputs / 'dinov3'))
import dinov3.hub.backbones as hb
small_dino = lambda pretrained=False, **kw: hb.dinov3_vits16(pretrained=False)
(inputs / 'dinov3-weights').mkdir(exist_ok=True)
if not (inputs / 'dinov3-weights' / 'dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth').exists():
    torch.save(small_dino().state_dict(), inputs / 'dinov3-weights' / 'dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth')
hb.dinov3_vitl16 = small_dino

import timm
_create = timm.create_model
timm.create_model = lambda name, **kw: _create(name.replace('vit_large', 'vit_small'), **kw)
st = inputs / 'vit-small-patch14-reg4_dinov2' / 'model.safetensors'
if not st.exists():
    from safetensors.torch import save_file
    st.parent.mkdir(exist_ok=True)
    save_file(_create('vit_small_patch14_reg4_dinov2.lvd142m', pretrained=False, num_classes=0).state_dict(), str(st))
rv = inputs / 'repvit-m2-3-weights' / 'repvit_m2_3_distill_450e.pth'
if not rv.exists():
    import importlib.util
    rv.parent.mkdir(exist_ok=True)
    spec = importlib.util.spec_from_file_location('repvit_tmp', inputs / 'rssegmentation/rsseg/models/backbones/repvit.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    torch.save({}, rv)
    net = mod.repvit_m2_3(init_cfg=dict(checkpoint=str(rv)), out_indices=[7, 15, 51, 54])
    torch.save({'model': net.state_dict()}, rv)

os.environ.update(FOREST_DATA=str(data), EXT_INPUTS=str(inputs), OUT_ROOT=str(work / 'outputs'), SMOKE='1',
                  TORCH_HOME=str(work / 'torch_home'), HF_HUB_OFFLINE='1')   # offline: ResNet-50 from resnet50-weights/


def cpu_small(src):
    """Only what a CPU needs: small images and batch, no worker processes, no CUDA calls."""
    for old, new in [('IMG_SIZE     = (768, 1280)', 'IMG_SIZE     = (128, 256)'), ('BATCH_SIZE   = 4', 'BATCH_SIZE   = 2'),
                     ('NUM_WORKERS  = min(32, os.cpu_count() or 4)', 'NUM_WORKERS  = 0'),
                     ('persistent_workers=True, prefetch_factor=2,', ''),
                     (',\n                        persistent_workers=True, prefetch_factor=2)', ')'),
                     (', prefetch_factor=2', ''), ('num_workers=16', 'num_workers=0'),
                     ('torch.cuda.get_rng_state_all()', '[]'),
                     ("torch.cuda.set_rng_state_all([s.cpu() for s in rs['cuda']])", 'pass'),
                     ("torch.amp.autocast('cuda',", "torch.amp.autocast('cpu',")]:
        src = src.replace(old, new)
    return src


def session(script, **env):
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        g = {'__name__': '__main__'}
        exec(compile(cpu_small(script.read_text(encoding='utf-8')), str(script), 'exec'), g)
        return g
    finally:
        for k, v in old.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)


ok = True
os.chdir(work)
for k, script in enumerate(scripts):
    run = script.stem
    out = work / 'outputs' / f'{run}_SMOKE'          # SMOKE runs write to their own folder
    shutil.rmtree(out, ignore_errors=True)
    try:
        if k == 0:
            g = session(script, MAX_HOURS='1e-9')
            assert not g['TRAINING_FINISHED'] and (out / 'checkpoints' / 'last.pth').exists()
            g = session(script)                                  # automatic resume
            assert g['TRAINING_FINISHED']
            for p in out.glob('results_*.json'):
                p.unlink()
            g = session(script)                                  # finished run: test only
            assert g['start_epoch'] == 3, g['start_epoch']
        else:
            g = session(script)
        assert g['TRAINING_FINISHED']
        res = next(out.glob(f'results_{run}_SMOKE.json'))
        log = (out / 'training_log.csv').read_text().strip().splitlines()
        assert [l.split(',')[0] for l in log[1:]] == ['1', '2'], log
        assert (work / 'outputs' / f'{run}_SMOKE_logs.zip').exists()
        print(f'PASS {run}: {type(g["model"]).__name__} / {type(g["criterion"]).__name__}, '
              f'{len(g["train_files"])} train frames, {res.name}', flush=True)
    except Exception as e:
        ok = False
        import traceback; traceback.print_exc()
        print(f'FAIL {run}: {type(e).__name__}: {e}', flush=True)

print('ALL OK' if ok else 'SOME SCRIPTS FAILED')
sys.exit(0 if ok else 1)
