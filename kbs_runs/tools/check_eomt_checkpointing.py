"""Check that the week7 EoMT wrapper with activation checkpointing (GRAD_CKPT) gives the same outputs and gradients as
the authors' EoMT.forward. Uses a small random DINOv2-style ViT (timm vit_small_patch14_reg4_dinov2, patch 16) and
mask-annealing probabilities below 1, so the random query masking is exercised as well.

Usage: python check_eomt_checkpointing.py <folder with the eomt repository>"""
import importlib.util
import json
import sys
import types
from pathlib import Path

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

HERE = Path(__file__).resolve().parent
root = Path(sys.argv[1]).resolve()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sys.modules['models'] = types.ModuleType('models')
sys.modules['models'].__path__ = []
load('models.scale_block', root / 'models' / 'scale_block.py')
eomt_mod = load('models.eomt', root / 'models' / 'eomt.py')

# the notebook's wrapper, taken from the generated week7 notebook
nb = json.loads(next((HERE.parent / 'week7').glob('R36_*.ipynb')).read_text(encoding='utf-8'))
cell = next(''.join(c['source']) for c in nb['cells'] if 'class EoMTSemantic' in ''.join(c['source']))
g = {'torch': torch, 'nn': nn, 'F': F}
exec(cell[cell.index('class EoMTSemantic'):cell.index('class LoGCANPlusPlus')], g)
EoMTSemantic = g['EoMTSemantic']

img = (128, 256)
torch.manual_seed(0)
enc = nn.Module()
enc.backbone = timm.create_model('vit_small_patch14_reg4_dinov2', pretrained=False, img_size=img, patch_size=16,
                                 num_classes=0)
enc.register_buffer('pixel_mean', torch.zeros(1, 3, 1, 1))
enc.register_buffer('pixel_std', torch.ones(1, 3, 1, 1))
model = EoMTSemantic.__new__(EoMTSemantic)
nn.Module.__init__(model)
model.net = eomt_mod.EoMT(encoder=enc, num_classes=10, num_q=20)
model.img_size = img
model.extra = {}
model.train()
model.net.attn_mask_probs.copy_(torch.tensor([1.0, 0.6, 0.3, 0.0]))

x = torch.randn(2, 3, *img)
w = torch.randn(2, 10, *img)


def run(ckpt):
    model.GRAD_CKPT = ckpt
    model.zero_grad(set_to_none=True)
    torch.manual_seed(123)                      # same random query masking in both runs
    out = model(x)
    aux = model.aux_logits()
    loss = (out * w).mean() + sum((a * w).mean() for a in aux) \
        + sum(m.float().pow(2).mean() + c.float().pow(2).mean()
              for m, c in zip(model.extra['mask_logits'], model.extra['class_logits']))
    loss.backward()
    grads = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
    return out.detach(), [a.detach() for a in aux], grads


ref_out, ref_aux, ref_g = run(False)
ck_out, ck_aux, ck_g = run(True)
d_out = max((ref_out - ck_out).abs().max().item(), *[(a - b).abs().max().item() for a, b in zip(ref_aux, ck_aux)])
assert ref_g.keys() == ck_g.keys(), 'different parameters received gradients'
d_g = max(((ref_g[k] - ck_g[k]).abs().max() / ref_g[k].abs().max().clamp_min(1e-12)).item() for k in ref_g)
print(f'{len(ref_g)} parameters with gradients; max |diff| outputs = {d_out:.2e}, max relative |diff| grads = {d_g:.2e}')
assert d_out < 1e-5 and d_g < 1e-4
print('OK: checkpointed forward matches EoMT.forward')
