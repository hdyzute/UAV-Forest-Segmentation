"""Check that the week7 notebooks load the Hugging Face copy of DINOv3 exactly like Meta's original checkpoint.

Builds a randomly initialized official DINOv3 ViT, converts its weights to the Hugging Face format with the logic of
transformers' convert_dinov3_vit_to_hf.py, loads them back with the notebook's dinov3_state_dict_from_hf, and compares
the features (get_intermediate_layers, as used by UAVid++). It also loads the converted weights into transformers'
DINOv3ViTModel (strict), which checks the key names against the installed transformers.

Usage: python check_dinov3_hf_loader.py <folder with the dinov3 repository> [vits16|vitl16]"""
import json
import re
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
repo, arch = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else 'vits16')
sys.path.insert(0, repo)
import dinov3.hub.backbones as hb

# the notebook's loader, taken from the generated week7 notebook
nb = json.loads(next((HERE.parent / 'week7').glob('R33_*.ipynb')).read_text(encoding='utf-8'))
cell = next(''.join(c['source']) for c in nb['cells'] if 'def dinov3_state_dict_from_hf' in ''.join(c['source']))
src = cell[cell.index('def dinov3_state_dict_from_hf'):cell.index('class UAVidppDinoV3UNet')]
g = {'torch': torch}
exec(src, g)

torch.manual_seed(0)
official = getattr(hb, f'dinov3_{arch}')(pretrained=False).eval()
orig = {k: v.clone() for k, v in official.state_dict().items()}

# forward conversion, as in transformers/models/dinov3_vit/convert_dinov3_vit_to_hf.py
MAP = {r"cls_token": r"embeddings.cls_token", r"mask_token": r"embeddings.mask_token",
       r"storage_tokens": r"embeddings.register_tokens", r"patch_embed.proj": r"embeddings.patch_embeddings",
       r"periods": r"inv_freq", r"rope_embed": r"rope_embeddings",
       r"blocks.(\d+).attn.proj": r"layer.\1.attention.o_proj", r"blocks.(\d+).attn.": r"layer.\1.attention.",
       r"blocks.(\d+).ls(\d+).gamma": r"layer.\1.layer_scale\2.lambda1", r"blocks.(\d+).mlp.fc1": r"layer.\1.mlp.up_proj",
       r"blocks.(\d+).mlp.fc2": r"layer.\1.mlp.down_proj", r"blocks.(\d+).mlp": r"layer.\1.mlp",
       r"blocks.(\d+).norm": r"layer.\1.norm"}
sd = dict(orig)
for key in [k for k in sd if 'qkv' in k and not k.endswith('bias_mask')]:
    q, k_, v = torch.chunk(sd.pop(key), 3, dim=0)
    sd[key.replace('qkv', 'q_proj')], sd[key.replace('qkv', 'k_proj')], sd[key.replace('qkv', 'v_proj')] = q, k_, v
hf = {}
for key, t in sd.items():
    new = key
    for p, r in MAP.items():
        new = re.sub(p, r, new)
    if 'bias_mask' in key or 'attn.k_proj.bias' in key or 'inv_freq' in new:
        continue
    if 'embeddings.mask_token' in new:
        t = t.unsqueeze(1)
    if new.startswith('layer.'):
        new = f'model.{new}'
    hf[new] = t

torch.manual_seed(1)
fresh = getattr(hb, f'dinov3_{arch}')(pretrained=False).eval()
fresh.load_state_dict(g['dinov3_state_dict_from_hf'](hf, fresh.state_dict()), strict=True)
x = torch.randn(2, 3, 128, 256)
with torch.no_grad():
    a = official.get_intermediate_layers(x, n=1, reshape=True)[0]
    b = fresh.get_intermediate_layers(x, n=1, reshape=True)[0]
print(f'{arch}: official vs HF-loaded features, max |diff| = {(a - b).abs().max().item():.2e}, shape {tuple(a.shape)}')
assert torch.allclose(a, b, atol=1e-5)

try:
    from transformers import DINOv3ViTConfig, DINOv3ViTModel
    cfg = dict(vits16=dict(hidden_size=384, intermediate_size=1536, num_hidden_layers=12, num_attention_heads=6, proj_bias=True),
               vitl16=dict(hidden_size=1024, intermediate_size=4096, num_hidden_layers=24, num_attention_heads=16))[arch]
    m = DINOv3ViTModel(DINOv3ViTConfig(patch_size=16, num_register_tokens=4, use_gated_mlp=False, hidden_act='gelu', **cfg)).eval()
    m.load_state_dict(hf, strict=True)
    with torch.no_grad():
        h = m(pixel_values=x).last_hidden_state[:, 5:].transpose(1, 2).reshape(a.shape)
    print(f'transformers DINOv3ViTModel accepts these keys (strict); max |diff| to official = {(a - h).abs().max().item():.2e}')
except ImportError:
    print('transformers without DINOv3: key-name check skipped')
print('OK')
