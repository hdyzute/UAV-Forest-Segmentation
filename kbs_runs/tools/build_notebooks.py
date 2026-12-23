"""Generate one Kaggle notebook per planned run from a single template.

Usage:  python build_notebooks.py [week ...]
Writes week1/ ... week12/ next to this tools/ folder (only the listed weeks if given).
Only the CONFIG cell differs between notebooks; everything else is identical.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RESNET_DIR = '/kaggle/input/datasets/itmeagain77/resnet50-pytorch-weights'
MIT_DIR = '/kaggle/input/datasets/phmnguynkimquyn/smp-mit-b4-weights'

# Per-backbone settings copied from the original seed-123 notebooks.
BACKBONES = {
    'unetpp':        dict(encoder='resnet50', amp=True,  patience=10),
    'manet':         dict(encoder='resnet50', amp=False, patience=10),
    'upernet':       dict(encoder='mit_b4',   amp=True,  patience=10, amp_dtype='bfloat16'),  # fp16 gave non-finite losses in R03 (epoch 22)
    'segformer':     dict(encoder='mit_b4',   amp=True,  patience=10, amp_dtype='bfloat16'),  # fp16 diverged (NaN) in R04
    'deeplabv3plus': dict(encoder='resnet50', amp=True,  patience=15),
    'unet':          dict(encoder='resnet50', amp=True,  patience=10),
    # E1 (week7): recent methods, official code imported from the authors' repositories (see week7/README.md).
    # Each keeps its authors' optimizer recipe for all three objectives; no early stopping (fixed schedule,
    # best validation checkpoint), bf16 autocast.
    'uavidpp':  dict(encoder='dinov3_vitl16', amp=True, amp_dtype='bfloat16', patience=40, epochs=40,
                     lr='3e-5', wd='1e-3', recipe='uavidpp', grad_clip=0.0),   # UAVid++ (TGRS 2026), README settings
    'eomt':     dict(encoder='dinov2_vitl14_reg4', amp=True, amp_dtype='bfloat16', patience=50, epochs=50,
                     lr='1e-4', wd='0.05', recipe='eomt', grad_clip=0.01),     # EoMT (CVPR 2025), official defaults
    'logcanpp': dict(encoder='repvit_m2_3', amp=True, amp_dtype='bfloat16', patience=50, epochs=50,
                     lr='1e-4', wd='1e-4', recipe='logcanpp', grad_clip=0.0),  # LOGCAN++ (TGRS 2025), loveda config
}
# UNet++ CE+Dice was originally trained with patience 15.
PATIENCE_OVERRIDE = {('unetpp', 'ced'): 15, ('unetpp', 'ced_d05'): 15, ('unetpp', 'ced_d2'): 15}

RUNS = {
    'week1': [
        ('R01', 'unetpp', 'adaptive', 123), ('R02', 'manet', 'adaptive', 123),
        ('R03', 'upernet', 'adaptive', 123), ('R04', 'segformer', 'adaptive', 123),
        ('R05', 'deeplabv3plus', 'adaptive', 123), ('R06', 'unet', 'adaptive', 123),
        ('R07', 'unetpp', 'cefd', 123), ('R08', 'manet', 'cefd', 123),
    ],
    'week2': [
        ('R09', 'unetpp', 'lovasz', 123), ('R10', 'unetpp', 'focal_tversky', 123),
        ('R11', 'unetpp', 'unified_focal', 123), ('R12', 'unetpp', 'dwa', 123),
        ('R13', 'unetpp', 'ce', 42), ('R14', 'unetpp', 'ced', 42),
        ('R15', 'unetpp', 'cefd', 42), ('R16', 'unetpp', 'adaptive', 42),
    ],
    'week3': [
        ('R17', 'unetpp', 'ce', 2026), ('R18', 'unetpp', 'ced', 2026),
        ('R19', 'unetpp', 'cefd', 2026), ('R20', 'unetpp', 'adaptive', 2026),
        ('R21', 'manet', 'cefd', 42), ('R22', 'manet', 'adaptive', 42),
        ('R23', 'manet', 'cefd', 2026), ('R24', 'manet', 'adaptive', 2026),
    ],
    'week5': [
        ('R25', 'unetpp', 'famo', 123),
    ],
    # Revision runs, in priority order (see week6/README.md).
    'week6': [
        ('R26', 'unetpp', 'famo', 42), ('R27', 'unetpp', 'unified_focal', 42),
        ('R28', 'unetpp', 'famo', 2026), ('R29', 'unetpp', 'unified_focal', 2026),
        ('R30', 'unetpp', 'uw_fixed', 123),
        ('R31', 'unetpp', 'ced_d05', 123), ('R32', 'unetpp', 'ced_d2', 123),
    ],
    # E1: recent methods x objectives (see week7/README.md). 'default' = the loss of the method's own paper.
    'week7': [
        ('R33', 'uavidpp', 'default', 123), ('R34', 'uavidpp', 'ced', 123), ('R35', 'uavidpp', 'unified_focal', 123),
        ('R36', 'eomt', 'default', 123), ('R37', 'eomt', 'ced', 123), ('R38', 'eomt', 'unified_focal', 123),
        ('R39', 'logcanpp', 'default', 123), ('R40', 'logcanpp', 'ced', 123), ('R41', 'logcanpp', 'unified_focal', 123),
    ],
    # E1 seeds 42 and 2026 (see week8/README.md), same settings as week7. Priority: LOGCAN++, UAVid++, EoMT.
    'week8': [
        ('R42', 'logcanpp', 'default', 42), ('R43', 'logcanpp', 'ced', 42), ('R44', 'logcanpp', 'unified_focal', 42),
        ('R45', 'logcanpp', 'default', 2026), ('R46', 'logcanpp', 'ced', 2026), ('R47', 'logcanpp', 'unified_focal', 2026),
        ('R48', 'uavidpp', 'default', 42), ('R49', 'uavidpp', 'ced', 42), ('R50', 'uavidpp', 'unified_focal', 42),
        ('R51', 'uavidpp', 'default', 2026), ('R52', 'uavidpp', 'ced', 2026), ('R53', 'uavidpp', 'unified_focal', 2026),
        ('R54', 'eomt', 'default', 42), ('R55', 'eomt', 'ced', 42), ('R56', 'eomt', 'unified_focal', 42),
        ('R57', 'eomt', 'default', 2026), ('R58', 'eomt', 'ced', 2026), ('R59', 'eomt', 'unified_focal', 2026),
    ],
    # Static 1:1:1 on the four remaining architectures, and MA-Net CE + Dice seeds 42/2026 (see week9/README.md).
    'week9': [
        ('R60', 'deeplabv3plus', 'cefd', 123), ('R61', 'segformer', 'cefd', 123),
        ('R62', 'upernet', 'cefd', 123), ('R63', 'unet', 'cefd', 123),
        ('R64', 'manet', 'ced', 42), ('R65', 'manet', 'ced', 2026),
    ],
    # Seed-123 runs whose original notebook did not follow the shared protocol (see week11/README.md).
    'week11': [
        ('R66', 'manet', 'ce', 123), ('R67', 'manet', 'ced', 123), ('R68', 'manet', 'cef', 123),
        ('R69', 'upernet', 'ce', 123),
        ('R70', 'deeplabv3plus', 'ced', 123), ('R71', 'unet', 'ced', 123),
    ],
    # Seed-123 runs whose original training stopped before it was finished (see week12/README.md).
    'week12': [
        ('R72', 'unetpp', 'ce', 123),
        ('R73', 'segformer', 'ce', 123), ('R74', 'segformer', 'ced', 123), ('R75', 'segformer', 'cef', 123),
        ('R76', 'upernet', 'ced', 123), ('R77', 'upernet', 'cef', 123),
    ],
}

# ---------------------------------------------------------------- template
CELLS = []

CELLS.append(('code', r'''!pip install --no-index --find-links /kaggle/input/datasets/hinlphmhng/uav-seg-offline-assets/offline_assets/packages segmentation-models-pytorch albumentations omegaconf torchmetrics'''))

CELLS.append(('code', r'''# ============================================================
# CONFIG — the only cell that differs between runs
# ============================================================
import time
SESSION_START = time.time()

RUN_NAME     = '{run_name}'
MODEL_NAME   = '{model}'
ENCODER      = '{encoder}'
LOSS         = '{loss}'        # ce | ced | cef | cefd | adaptive | lovasz | focal_tversky | unified_focal | dwa | famo | uw_fixed | ced_d05 | ced_d2 | default (week7 models: loss of the method's paper)
SEED         = {seed}
USE_AMP      = {amp}
AMP_DTYPE    = '{amp_dtype}'   # 'float16' (with GradScaler) or 'bfloat16' (fp32 range, no overflow)
PATIENCE     = {patience}

LR           = {lr}
WEIGHT_DECAY = {wd}
EPOCHS       = {epochs}
RECIPE       = '{recipe}'     # optimizer/schedule: default (AdamW + per-epoch cosine) | uavidpp | eomt | logcanpp
GRAD_CLIP    = {grad_clip}           # max grad norm, 0 = off (EoMT: 0.01)
SMOKE        = False          # True: 64 frames, 2 epochs: checks the inputs and prints the time of a full epoch (results_<RUN>_SMOKE.json, ignored by the tables)
BATCH_SIZE   = 4
IMG_SIZE     = (768, 1280)
NUM_WORKERS  = 32
MAX_HOURS    = 11.0           # stop cleanly (last.pth saved) before Kaggle's 12 h limit

# Resume: add the previous session's output as an input dataset and put its folder here.
# Leave '' for a fresh start.
RESUME_DIR   = ''

ENCODER_WEIGHT_DIR = '{weight_dir}'
print(f'[CONFIG] {{RUN_NAME}} | {{MODEL_NAME}}/{{ENCODER}} | loss={{LOSS}} | seed={{SEED}} | amp={{USE_AMP}} | wd={{WEIGHT_DECAY}}')'''))

CELLS.append(('code', r'''import os
from pathlib import Path

SUNNY_DIRS = [
    Path('/kaggle/input/datasets/leehien12/uav-forest-sunny-part1'),
    Path('/kaggle/input/datasets/khesng/uav-forest-sunny-next'),
    Path('/kaggle/input/datasets/leehien12/uav-forest-sunny'),
]
OVERCAST_DIRS = [
    Path('/kaggle/input/datasets/hinlphmhng/uav-forest-overcast-1'),
    Path('/kaggle/input/datasets/hinlphmhng/uav-forest-overcast-2'),
]
SPLIT_CONFIG = {
    'train': ['seq1', 'seq3', 'seq4', 'seq5', 'seq8', 'seq9',
              'seq10', 'seq12', 'seq14', 'seq15', 'seq16', 'seq17'],
    'val':   ['seq2', 'seq13', 'seq18'],
    'test':  ['seq6', 'seq7', 'seq11'],
}

def collect_pairs_from_dirs(base_dirs, split_config):
    data = {'train': [], 'val': [], 'test': []}
    found = {}
    for base_path in base_dirs:
        if not Path(base_path).exists():
            print(f'  [WARN] missing: {base_path}')
            continue
        for color_dir in Path(base_path).rglob('color'):
            if not color_dir.is_dir():
                continue
            seq_dir, seq_name = color_dir.parent, color_dir.parent.name
            mask_dir = seq_dir / 'labels'
            if not mask_dir.exists():
                mask_dir = seq_dir / 'label'
            if not mask_dir.exists():
                continue
            target = next((k for k, v in split_config.items() if seq_name in v), None)
            if target is None:
                continue
            n = 0
            for img_p in sorted(list(color_dir.glob('*.png')) + list(color_dir.glob('*.jpg'))):
                mask_p = (mask_dir / img_p.name).with_suffix('.png')
                if not mask_p.exists():
                    mask_p = (mask_dir / img_p.name).with_suffix('.jpg')
                if mask_p.exists():
                    data[target].append((str(img_p), str(mask_p)))
                    n += 1
            found[seq_name] = (target, n)
    return data, found

data, found_seqs = collect_pairs_from_dirs(SUNNY_DIRS + OVERCAST_DIRS, SPLIT_CONFIG)
train_files, val_files, test_files = data['train'], data['val'], data['test']
missing = set(sum(SPLIT_CONFIG.values(), [])) - set(found_seqs)
assert not missing, f'Missing sequences: {sorted(missing)}'
print(f'TRAIN {len(train_files):,} | VAL {len(val_files):,} | TEST {len(test_files):,}')
assert (len(train_files), len(val_files), len(test_files)) == (17454, 4297, 4491), 'Unexpected split sizes'
FULL_TRAIN_BATCHES, FULL_VAL_BATCHES, EPOCHS_FULL = len(train_files) // BATCH_SIZE, -(-len(val_files) // BATCH_SIZE), EPOCHS
if globals().get('SMOKE', False):
    train_files, val_files, test_files = train_files[:16 * BATCH_SIZE], val_files[:8 * BATCH_SIZE], test_files[:8 * BATCH_SIZE]
    EPOCHS = 2
    print(f'[SMOKE] {len(train_files)} train / {len(val_files)} val / {len(test_files)} test frames, {EPOCHS} epochs')
'''))

CELLS.append(('code', r'''import numpy as np
from PIL import Image

LABEL_COLORS = [
    (0, 255, 255), (0, 127, 0), (19, 132, 69), (0, 53, 65), (130, 76, 0),
    (152, 251, 152), (151, 126, 171), (250, 150, 0), (115, 176, 195),
    (123, 123, 123), (0, 0, 0),
]
CLASS_NAMES = ['Sky', 'Deciduous_trees', 'Coniferous_trees', 'Fallen_trees',
               'Dirt_ground', 'Ground_vegetation', 'Rocks', 'Building',
               'Fence', 'Car', 'Empty']
NUM_CLASSES = len(CLASS_NAMES)   # 11, Empty = index 10
EMPTY_CLASS = NUM_CLASSES - 1
PALETTE = np.array(LABEL_COLORS, dtype=np.uint8)

RGB_TO_CLASS_LUT = np.full((256, 256, 256), EMPTY_CLASS, dtype=np.uint8)
for cid, color in enumerate(LABEL_COLORS):
    RGB_TO_CLASS_LUT[color] = cid

def fast_rgb_to_mask(rgb_arr):
    return RGB_TO_CLASS_LUT[rgb_arr[..., 0], rgb_arr[..., 1], rgb_arr[..., 2]]
'''))

CELLS.append(('code', r'''import os, random
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')   # less fragmentation; set before CUDA starts
import torch

def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(SEED)
AMP_DTYPE_T = torch.bfloat16 if globals().get('AMP_DTYPE', 'float16') == 'bfloat16' else torch.float16
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('[INFO] Device:', torch.cuda.get_device_name() if DEVICE == 'cuda' else 'cpu')

OUTPUT_DIR = Path('/kaggle/working/outputs') if os.path.exists('/kaggle') else Path('outputs')
CKPT_DIR = OUTPUT_DIR / 'checkpoints'
CKPT_DIR.mkdir(parents=True, exist_ok=True)
'''))

CELLS.append(('code', r'''from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

class ForestDataset(Dataset):
    def __init__(self, file_list, transform=None):
        self.file_list = file_list
        self.transform = transform

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        img_path, mask_path = self.file_list[idx]
        img = np.array(Image.open(img_path).convert('RGB'))
        mask = fast_rgb_to_mask(np.array(Image.open(mask_path).convert('RGB')))
        if self.transform:
            aug = self.transform(image=img, mask=mask)
            img, mask = aug['image'], aug['mask']
        return img, mask.long()

H, W = IMG_SIZE
train_tf = A.Compose([
    A.Resize(height=H, width=W),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.Affine(scale=(0.9, 1.1), rotate=(-15, 15),
             translate_percent={'x': (-0.0625, 0.0625), 'y': (-0.0625, 0.0625)},
             p=0.3, border_mode=0, fill=0, fill_mask=EMPTY_CLASS),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])
val_tf = A.Compose([
    A.Resize(height=H, width=W),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

def worker_init_fn(worker_id):
    np.random.seed(SEED + worker_id)
    random.seed(SEED + worker_id)

train_ds = ForestDataset(train_files, train_tf)
val_ds = ForestDataset(val_files, val_tf)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=True, drop_last=True,
                          persistent_workers=True, prefetch_factor=2,
                          worker_init_fn=worker_init_fn,
                          generator=torch.Generator().manual_seed(SEED))
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=16, pin_memory=True,
                        persistent_workers=True, prefetch_factor=2)
print(f'[OK] Train {len(train_loader)} batches | Val {len(val_loader)} batches')
'''))

CELLS.append(('code', r'''# ============================================================
# EXTERNAL MODELS (week7, E1): UAVid++ (TGRS 2026), EoMT (CVPR 2025), LOGCAN++ (TGRS 2025).
# The model code is imported unmodified from the authors' repositories, attached as Kaggle datasets
# (see week7/README.md); this cell only wraps them so that every model returns per-pixel logits
# (B, NUM_CLASSES, H, W) and can be trained with any objective of this study.
# ============================================================
import sys, json, types, shutil, importlib.util
import torch.nn as nn
import torch.utils.checkpoint
import torch.nn.functional as F

EXTERNAL_MODELS = ('uavidpp', 'eomt', 'logcanpp')
INPUT_ROOT = Path('/kaggle/input') if os.path.exists('/kaggle/input') else Path('.')
EXT_DIR = Path('/kaggle/working/ext') if os.path.exists('/kaggle/working') else Path('ext')

def _walk_inputs():
    """os.walk over INPUT_ROOT that follows symlinked datasets and skips the Forest image folders (large, no code)."""
    skip = {os.path.realpath(p) for p in list(globals().get('SUNNY_DIRS', [])) + list(globals().get('OVERCAST_DIRS', []))}
    seen = set()
    for dirpath, dirnames, filenames in os.walk(INPUT_ROOT, followlinks=True):
        real = os.path.realpath(dirpath)
        if real in skip or real in seen:
            dirnames[:] = []
            continue
        seen.add(real)
        dirnames.sort()
        yield dirpath, dirnames, sorted(filenames)

def find_input(suffix, contains=None, check=None):
    """First file or folder under INPUT_ROOT whose path ends with `suffix`, contains `contains` and passes `check`."""
    same_name = []
    for dirpath, dirnames, filenames in _walk_inputs():
        for name in dirnames + filenames:
            p = Path(dirpath) / name
            if name == Path(suffix).name:
                same_name.append(p.as_posix())
            # `contains` ignores case and '-' vs '_' (Kaggle turns '_' in dataset names into '-')
            hit_contains = contains is None or contains.lower().replace('-', '_') in p.as_posix().lower().replace('-', '_')
            if p.as_posix().endswith(suffix) and hit_contains and (check is None or check(p)):
                return p
    tops = sorted({'/'.join(Path(d).relative_to(INPUT_ROOT).parts[:3]) for d, _, _ in _walk_inputs()
                   if 0 < len(Path(d).relative_to(INPUT_ROOT).parts) <= 3})
    raise FileNotFoundError(
        f'No input ends with {suffix!r}' + (f' (containing {contains!r})' if contains else '') + f' under {INPUT_ROOT}.\n'
        f'  Files named {Path(suffix).name!r}: {same_name[:10] or "none"}\n'
        f'  Attached input folders: {tops[:40]}\n'
        '  Attach the dataset listed in week7/README.md (the repository as uploaded, not only a sub-folder or a .zip).')

def load_file_module(name, path):
    """Import one source file as module `name` (avoids package __init__ files with unrelated dependencies)."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def stub_packages(*names):
    for n in names:
        if n not in sys.modules:
            m = types.ModuleType(n); m.__path__ = []; sys.modules[n] = m

def _is_dinov3_vitl_hf(p):
    """Hugging Face folder of facebook/dinov3-vitl16-pretrain-lvd1689m (transformers format)."""
    cfg = p.parent / 'config.json'
    if not cfg.exists():
        return False
    c = json.loads(cfg.read_text())
    return c.get('model_type') == 'dinov3_vit' and c.get('hidden_size') == 1024 and c.get('num_hidden_layers') == 24

def dinov3_state_dict_from_hf(hf, ref):
    """Inverse of transformers' convert_dinov3_vit_to_hf.py (ViT models with a plain MLP): Hugging Face keys ->
    the official DINOv3 keys, q/k/v re-fused into qkv. The converter drops the key bias, which DINOv3 multiplies by
    zero (bias_mask), so it is restored as zeros; bias_mask and the RoPE periods come from the model's own init (`ref`)."""
    import re
    out = {}
    for k, v in hf.items():
        if k.startswith('rope_embeddings'):
            continue
        k = k[len('model.'):] if k.startswith('model.') else k
        for pat, rep in [(r'^layer\.(\d+)\.attention\.o_proj', r'blocks.\1.attn.proj'),
                         (r'^layer\.(\d+)\.attention\.', r'blocks.\1.attn.'),
                         (r'^layer\.(\d+)\.layer_scale(\d)\.lambda1', r'blocks.\1.ls\2.gamma'),
                         (r'^layer\.(\d+)\.mlp\.up_proj', r'blocks.\1.mlp.fc1'),
                         (r'^layer\.(\d+)\.mlp\.down_proj', r'blocks.\1.mlp.fc2'),
                         (r'^layer\.(\d+)\.', r'blocks.\1.'),
                         (r'^embeddings\.patch_embeddings\.', 'patch_embed.proj.')]:
            k = re.sub(pat, rep, k)
        k = {'embeddings.cls_token': 'cls_token', 'embeddings.mask_token': 'mask_token',
             'embeddings.register_tokens': 'storage_tokens'}.get(k, k)
        out[k] = v
    out['mask_token'] = out['mask_token'].reshape(ref['mask_token'].shape)
    i = 0
    while f'blocks.{i}.attn.q_proj.weight' in out:
        p = f'blocks.{i}.attn.'
        out[p + 'qkv.weight'] = torch.cat([out.pop(p + 'q_proj.weight'), out.pop(p + 'k_proj.weight'), out.pop(p + 'v_proj.weight')])
        qb, vb = out.pop(p + 'q_proj.bias'), out.pop(p + 'v_proj.bias')
        out[p + 'qkv.bias'] = torch.cat([qb, out.pop(p + 'k_proj.bias', torch.zeros_like(qb)), vb])
        i += 1
    missing = [k for k in ref if k not in out]
    assert all(k.endswith('bias_mask') or k.startswith('rope_embed') for k in missing), f'not in the checkpoint: {missing[:10]}'
    assert not [k for k in out if k not in ref], f'unexpected keys: {[k for k in out if k not in ref][:10]}'
    out.update({k: ref[k] for k in missing})
    return out

class UAVidppDinoV3UNet(nn.Module):
    """UAVid++ (Chiciudean, Nedevschi & Oniga, TGRS 2026): frozen DINOv3 ViT-L/16 (LVD-1689M) and the authors'
    UNet-inspired head (code/segmentation_heads.py) on the last-layer patch features; logits are upsampled
    bilinearly to the input size, as in their dinov3_wrapper.py. Only the head is trained."""
    def __init__(self, num_classes, img_size):
        super().__init__()
        # the DINOv3 package folder (holds hub/backbones.py and models/vision_transformer.py), whatever the dataset is called;
        # its own imports need the folder to be named 'dinov3', so a differently named copy is placed in EXT_DIR
        pkg = find_input('hub/backbones.py', check=lambda p: (p.parents[1] / 'models' / 'vision_transformer.py').exists()).parents[1]
        if pkg.name != 'dinov3':
            dst = EXT_DIR / 'dinov3'
            if not dst.exists():
                shutil.copytree(pkg, dst)
            pkg = dst
        sys.path.insert(0, str(pkg.parent))
        from dinov3.hub.backbones import dinov3_vitl16
        self.backbone = dinov3_vitl16(pretrained=False)
        # weights: Meta's original file, or the Hugging Face copy (facebook/dinov3-vitl16-pretrain-lvd1689m)
        try:
            w = find_input('dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth')
            sd = torch.load(w, map_location='cpu')
        except FileNotFoundError:
            from safetensors.torch import load_file
            w = find_input('model.safetensors', check=_is_dinov3_vitl_hf)
            sd = dinov3_state_dict_from_hf(load_file(str(w)), self.backbone.state_dict())
        self.backbone.load_state_dict(sd, strict=True)
        print('[DINOv3] ViT-L/16 LVD-1689M weights:', w)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        heads = load_file_module('uavidpp_segmentation_heads', find_input('code/segmentation_heads.py'))
        gh, gw = img_size[0] // 16, img_size[1] // 16
        self.head = heads.UNetHead(self.backbone.embed_dim, num_labels=num_classes, H=gh, W=gw)
        self.extra = {}

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()             # frozen backbone stays in inference mode
        return self

    def forward(self, x):
        with torch.no_grad():
            feat = self.backbone.get_intermediate_layers(x, n=1, reshape=True)[0]   # (B, C, H/16, W/16)
        logits = self.head(feat.permute(0, 2, 3, 1).contiguous())
        return F.interpolate(logits, size=x.shape[-2:], mode='bilinear', align_corners=False)

class EoMTSemantic(nn.Module):
    """EoMT (Kerssies et al., CVPR 2025), authors' models/eomt.py: DINOv2-L/14 with 4 registers (timm, patch embedding
    resampled to 16 as in the official configs), 100 queries, masked attention in the last 4 blocks with mask annealing.
    The output is the official semantic inference, sum_q sigmoid(mask_q) * softmax(class_q)[c] with the mask logits
    upsampled to the input size, returned as its log: the arg-max is unchanged, and softmax(log s) = s / sum_c s is the
    per-pixel class distribution used by the per-pixel objectives. All 5 predictions are kept for deep supervision."""
    AUX_WEIGHT = 1.0                    # official loss sums all blocks with equal weight

    def __init__(self, num_classes, img_size, num_q=100):
        super().__init__()
        import timm
        root = find_input('models/eomt.py').parents[1]
        stub_packages('models')
        load_file_module('models.scale_block', root / 'models' / 'scale_block.py')
        eomt_mod = load_file_module('models.eomt', root / 'models' / 'eomt.py')
        w = find_input('model.safetensors', contains='reg4_dinov2')
        enc = nn.Module()
        enc.backbone = timm.create_model('vit_large_patch14_reg4_dinov2.lvd142m', pretrained=True,
                                         pretrained_cfg_overlay=dict(file=str(w)),
                                         img_size=tuple(img_size), patch_size=16, num_classes=0)
        # inputs are already ImageNet-normalized by the data pipeline, so EoMT's own normalization is the identity
        enc.register_buffer('pixel_mean', torch.zeros(1, 3, 1, 1))
        enc.register_buffer('pixel_std', torch.ones(1, 3, 1, 1))
        self.net = eomt_mod.EoMT(encoder=enc, num_classes=num_classes, num_q=num_q)
        self.img_size = tuple(img_size)
        self.extra = {}

    def to_pixel_logits(self, mask_logits, class_logits):
        m = F.interpolate(mask_logits, self.img_size, mode='bilinear')
        s = torch.einsum('bqhw, bqc -> bchw', m.sigmoid(), class_logits.softmax(dim=-1)[..., :-1])
        return s.float().clamp_min(1e-6).log()

    # Activation checkpointing (training only): the same computation as the authors' EoMT.forward, with each ViT block,
    # each prediction head call and each full-resolution score map recomputed in the backward pass instead of stored.
    # Values and gradients are unchanged (tools/check_eomt_checkpointing.py); it is what lets ViT-L at 768 x 1280,
    # batch 4, fit on a 24 GB GPU.
    GRAD_CKPT = True
    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 70 * 2**30:
        GRAD_CKPT = False      # 80-96 GB GPU (A100/H100 80 GB, RTX PRO 6000): activations fit, about 25% faster, same values

    def _ckpt(self, fn, *args):
        if self.GRAD_CKPT and self.training and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def _block(self, block, x, attn_mask):
        x = x + block.ls1(self.net._attn(block.attn, block.norm1(x), attn_mask, rope=None))
        return x + block.ls2(block.mlp(block.norm2(x)))

    def _predict(self, x):
        return self.net._predict(self.net.encoder.backbone.norm(x))

    def _net_forward(self, x):
        net, bb = self.net, self.net.encoder.backbone
        x = (x - net.encoder.pixel_mean) / net.encoder.pixel_std
        x = bb._pos_embed(bb.patch_embed(x))
        first = len(bb.blocks) - net.num_blocks
        attn_mask, masks, classes = None, [], []
        for i, block in enumerate(bb.blocks):
            if i == first:
                x = torch.cat((net.q.weight[None, :, :].expand(x.shape[0], -1, -1), x), dim=1)
            if net.masked_attn_enabled and i >= first:
                m, c = self._ckpt(self._predict, x)
                masks.append(m)
                classes.append(c)
                attn_mask = net._attn_mask(x, m, i)          # mask annealing draws its random queries here, as in EoMT
            x = self._ckpt(self._block, block, x, attn_mask)
        m, c = self._ckpt(self._predict, x)
        return masks + [m], classes + [c]

    def forward(self, x):
        masks, classes = self._net_forward(x) if self.GRAD_CKPT else self.net(x)
        self.extra = {'mask_logits': masks, 'class_logits': classes}
        return self._ckpt(self.to_pixel_logits, masks[-1], classes[-1])

    def aux_logits(self):
        ex = self.extra
        return [self._ckpt(self.to_pixel_logits, m, c) for m, c in zip(ex['mask_logits'][:-1], ex['class_logits'][:-1])]

    def on_train_step(self, step, total):
        # official mask annealing: block i goes from 1 to 0 (poly 0.9) between (i+1)/6 and (i+2)/6 of training
        # (Cityscapes config: start steps 3317, 6634, 9951, 13268 of ~19,900)
        for i in range(self.net.num_blocks):
            s, e = (i + 1) * total / 6, (i + 2) * total / 6
            p = 1.0 if step < s else 0.0 if step >= e else (1.0 - (step - s) / (e - s)) ** 0.9
            self.net.attn_mask_probs[i] = p

class LoGCANPlusPlus(nn.Module):
    """LOGCAN++ (Ma et al., TGRS 2025), authors' rssegmentation code and configs/loveda/logcanplus.py: RepViT-M2.3
    (distilled ImageNet weights, out_indices [7, 15, 51, 54], frozen BN statistics as in their RepViT.train) +
    LoGCANPlus_Head (96 channels, 8 heads, 4x4 patches) + 1x1 classifier; main output x4, auxiliary coarse prediction x32."""
    AUX_WEIGHT = 0.8                    # official loss: CE(main) + 0.8 CE(aux)

    def __init__(self, num_classes):
        super().__init__()
        head_path = find_input('rsseg/models/segheads/logcanplus_head.py')
        root = head_path.parents[3]
        stub_packages('rsseg', 'rsseg.models', 'rsseg.models.basemodules', 'rsseg.models.backbones', 'rsseg.models.segheads')
        load_file_module('rsseg.models.basemodules.dysample', root / 'rsseg/models/basemodules/dysample.py')
        head_mod = load_file_module('rsseg.models.segheads.logcanplus_head', head_path)
        repvit_mod = load_file_module('rsseg.models.backbones.repvit', root / 'rsseg/models/backbones/repvit.py')
        w = find_input('repvit_m2_3_distill_450e.pth')
        self.backbone = repvit_mod.repvit_m2_3(init_cfg=dict(type='Pretrained', checkpoint=str(w)),
                                               out_indices=[7, 15, 51, 54])
        self.seghead = head_mod.LoGCANPlus_Head(transform_channel=96, in_channel=[80, 160, 320, 640],
                                                num_class=num_classes, num_heads=8, patch_size=(4, 4))
        self.classifier = nn.Conv2d(96, num_classes, kernel_size=1)     # Base_Classifier
        self.extra = {}

    def forward(self, x):
        out, aux = self.seghead(self.backbone(x))
        self.extra = {'aux': F.interpolate(aux, scale_factor=32, mode='bilinear')}
        return F.interpolate(self.classifier(out), scale_factor=4, mode='bilinear')

    def aux_logits(self):
        return [self.extra['aux']]

def build_external_model(name):
    if name == 'uavidpp':
        return UAVidppDinoV3UNet(NUM_CLASSES, IMG_SIZE)
    if name == 'eomt':
        print(f'[EoMT] activation checkpointing {"on" if EoMTSemantic.GRAD_CKPT else "off (large GPU)"}')
        return EoMTSemantic(NUM_CLASSES, IMG_SIZE)
    if name == 'logcanpp':
        assert IMG_SIZE[0] % 128 == 0 and IMG_SIZE[1] % 128 == 0, 'LOGCAN++ needs H, W divisible by 32 x 4 patches'
        return LoGCANPlusPlus(NUM_CLASSES)
    raise ValueError(name)
'''))

CELLS.append(('code', r'''import shutil, glob
import torch.nn as nn
import segmentation_models_pytorch as smp

if MODEL_NAME in EXTERNAL_MODELS:
    model = build_external_model(MODEL_NAME).to(DEVICE)
else:
    CACHE_DIR = '/root/.cache/torch/hub/checkpoints/'
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_name = {'resnet50': 'resnet50-19c8e357.pth', 'mit_b4': 'mit_b4.pth'}[ENCODER]
    pth_files = glob.glob(os.path.join(ENCODER_WEIGHT_DIR, '*.pth'))
    if pth_files and not os.path.exists(os.path.join(CACHE_DIR, cache_name)):
        shutil.copy(pth_files[0], os.path.join(CACHE_DIR, cache_name))
    print('[OK] encoder weights:', pth_files[:1] or 'download from internet')

    MODELS = {
        'unet':          smp.Unet,
        'unetpp':        smp.UnetPlusPlus,
        'deeplabv3plus': smp.DeepLabV3Plus,
        'segformer':     smp.Segformer,
        'manet':         smp.MAnet,
        'upernet':       smp.UPerNet,
    }
    model = MODELS[MODEL_NAME](encoder_name=ENCODER, encoder_weights='imagenet',
                               in_channels=3, classes=NUM_CLASSES).to(DEVICE)
print(f'[MODEL] {MODEL_NAME}/{ENCODER} | params {sum(p.numel() for p in model.parameters()):,} '
      f'| trainable {sum(p.numel() for p in model.parameters() if p.requires_grad):,}')
'''))

CELLS.append(('code', r'''from tqdm import tqdm

# ENet weights w = 1/ln(1.02 + f_c), normalised to sum to NUM_CLASSES,
# computed once on the fixed training split (17,454 frames).
class_weights = torch.tensor([0.2260, 0.2128, 0.1355, 1.4142, 0.9162, 0.1129,
                              0.9421, 1.6558, 1.8006, 1.7720, 1.8119],
                             dtype=torch.float32).to(DEVICE)
'''))

CELLS.append(('code', r'''# ============================================================
# OBJECTIVES AND OPTIMIZERS OF THE WEEK7 METHODS (LOSS = 'default', RECIPE != 'default')
# ============================================================
import math

# Pixel frequencies (%) of the 10 classes on the training split (Section 4.1 / Fig. 1 of the manuscript).
TRAIN_FREQ = [15.21, 16.36, 28.33, 0.57, 1.99, 35.41, 1.88, 0.19, 0.0131, 0.045]

class PlainCE(nn.Module):
    """Unweighted cross-entropy (LOGCAN++ default; auxiliary term added by AuxSupervision)."""
    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(ignore_index=EMPTY_CLASS)

    def forward(self, logits, targets):
        l = self.ce(logits, targets)
        return l, {'focal': 0.0, 'dice': 0.0, 'ce': l.item(), 'w_focal': 0.0, 'w_dice': 0.0, 'w_ce': 1.0}

    def get_weights(self):
        return {'w_focal': 0.0, 'w_dice': 0.0, 'w_ce': 1.0}

class UAVidppJointLoss(nn.Module):
    """UAVid++ JointLoss (code/loss.py, lambda_ce = lambda_dice = lambda_b = 1): CE with class weights
    1/sqrt(f_c), normalized to sum to the number of classes (utils.compute_class_weights), plus their soft Dice
    (softmax, smooth 1, sums over the batch, mean over the classes, ignored pixels masked). Their third term, a
    class-balanced boundary IoU, is computed from the arg-max with NumPy and carries no gradient, so leaving it
    out gives the same parameter updates."""
    def __init__(self, smooth=1.0):
        super().__init__()
        f = torch.tensor(TRAIN_FREQ) / sum(TRAIN_FREQ)
        w = 1.0 / torch.sqrt(f + 1e-6)
        w = w / w.sum() * len(TRAIN_FREQ)
        self.register_buffer('w', torch.cat([w, torch.zeros(1)]))   # Empty is ignored anyway
        self.smooth = smooth

    def forward(self, logits, targets):
        logits = logits.float()
        l_ce = F.cross_entropy(logits, targets, weight=self.w, ignore_index=EMPTY_CLASS)
        probs = logits.softmax(1)
        valid = (targets != EMPTY_CLASS).float()
        dice = []
        for c in range(NUM_CLASSES - 1):
            t = (targets == c).float() * valid
            p = probs[:, c] * valid
            dice.append((2 * (p * t).sum() + self.smooth) / (p.sum() + t.sum() + self.smooth))
        l_dice = 1.0 - torch.stack(dice).mean()
        return l_ce + l_dice, {'focal': 0.0, 'dice': l_dice.item(), 'ce': l_ce.item(),
                               'w_focal': 0.0, 'w_dice': 1.0, 'w_ce': 1.0}

    def get_weights(self):
        return {'w_focal': 0.0, 'w_dice': 1.0, 'w_ce': 1.0}

class EoMTMaskClassificationLoss(nn.Module):
    """EoMT default (training/mask_classification_loss.py, Mask2Former loss from transformers): Hungarian matching,
    then 5 * mask BCE + 5 * mask Dice (12,544 sampled points) + 2 * class CE (no-object weight 0.1), summed over the
    5 predictions. One target mask per class present in the image; Empty pixels belong to no mask.
    Logged as: 'focal' column = mask BCE, 'dice' = mask Dice, 'ce' = class CE (sums over the 5 predictions)."""
    handles_aux = True
    COEF = {'mask': 5.0, 'dice': 5.0, 'cross_entropy': 2.0}

    def __init__(self, model_):
        super().__init__()
        mod = load_file_module('eomt_mask_classification_loss', find_input('training/mask_classification_loss.py'))
        self.m2f = mod.MaskClassificationLoss(num_points=12544, oversample_ratio=3.0, importance_sample_ratio=0.75,
                                              mask_coefficient=5.0, dice_coefficient=5.0, class_coefficient=2.0,
                                              num_labels=NUM_CLASSES, no_object_coefficient=0.1)
        self._model = [model_]          # a list, so that the model is not registered as a sub-module

    def forward(self, logits, targets):
        tgts = []
        for t in targets:
            labels = torch.unique(t)
            labels = labels[labels != EMPTY_CLASS]
            tgts.append({'masks': torch.stack([t == l for l in labels]), 'labels': labels})
        ex = self._model[0].extra
        total, parts = 0.0, {'mask': 0.0, 'dice': 0.0, 'cross_entropy': 0.0}
        for m, c in zip(ex['mask_logits'], ex['class_logits']):
            for key, value in self.m2f(masks_queries_logits=m.float(), targets=tgts, class_queries_logits=c.float()).items():
                k = next(k for k in self.COEF if k in key)
                total = total + self.COEF[k] * value
                parts[k] += value.item()
        return total, {'focal': parts['mask'], 'dice': parts['dice'], 'ce': parts['cross_entropy'],
                       'w_focal': 5.0, 'w_dice': 5.0, 'w_ce': 2.0}

    def get_weights(self):
        return {'w_focal': 5.0, 'w_dice': 5.0, 'w_ce': 2.0}

def build_default_criterion():
    if MODEL_NAME == 'uavidpp':
        return UAVidppJointLoss()
    if MODEL_NAME == 'eomt':
        return EoMTMaskClassificationLoss(model)
    if MODEL_NAME == 'logcanpp':
        return PlainCE()
    raise ValueError(f"LOSS = 'default' is defined only for {EXTERNAL_MODELS}")

class AuxSupervision(nn.Module):
    """Applies the objective also to the model's auxiliary outputs, as each method's own loss does:
    LOGCAN++ coarse prediction (weight 0.8), EoMT intermediate blocks (weight 1)."""
    def __init__(self, base, model_, weight):
        super().__init__()
        self.base, self._model, self.weight = base, [model_], weight

    def forward(self, logits, targets):
        loss, comp = self.base(logits, targets)
        for a in self._model[0].aux_logits():
            loss = loss + self.weight * self.base(a, targets)[0]
        return loss, comp

    def get_weights(self):
        return self.base.get_weights()

def attach_aux(criterion_):
    if not hasattr(model, 'aux_logits') or getattr(criterion_, 'handles_aux', False):
        return criterion_
    assert not list(criterion_.parameters()) and not any(hasattr(criterion_, a) for a in ('end_epoch', 'after_step')), \
        'learned or stateful loss weighting is not supported for models with auxiliary outputs'
    return AuxSupervision(criterion_, model, model.AUX_WEIGHT)

def build_optimizer(model_, criterion_):
    """Returns (optimizer, scheduler, step_per_iteration)."""
    params = list(model_.parameters()) + list(criterion_.parameters())
    if RECIPE == 'default':             # all earlier runs: AdamW + cosine per epoch
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)
        return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-6), False
    trainable = [p for p in params if p.requires_grad]
    total = EPOCHS * len(train_loader)
    if RECIPE == 'uavidpp':             # AdamW, linear warmup over 5 epochs (from 0.1 x lr), cosine to 1e-6, per step
        opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=WEIGHT_DECAY)
        warm = min(5 * len(train_loader), total // 2)
        sched = torch.optim.lr_scheduler.SequentialLR(opt, [
            torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, end_factor=1.0, total_iters=warm),
            torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total - warm, eta_min=1e-6)], milestones=[warm])
        return opt, sched, True
    if RECIPE == 'logcanpp':            # AdamW, poly 0.9 per epoch
        opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=WEIGHT_DECAY)
        return opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda e: (1 - e / EPOCHS) ** 0.9), False
    if RECIPE == 'eomt':                # official configure_optimizers: layer-wise lr decay 0.8, two-stage warmup, poly 0.9
        backbone = model_.net.encoder.backbone
        enc_names = {n for n, _ in backbone.named_parameters()}
        n_blocks, block_i, bb_groups, other_groups = len(backbone.blocks), len(backbone.blocks), [], []
        prefix = 'net.encoder.backbone.'
        for name, p in reversed(list(model_.named_parameters())):
            lr = LR
            if name.startswith(prefix) and name[len(prefix):] in enc_names:
                parts, is_block = name.split('.'), False
                for i, k in enumerate(parts):
                    if k == 'blocks':
                        block_i, is_block = int(parts[i + 1]), True
                if is_block or block_i == 0:
                    lr *= 0.8 ** (n_blocks - 1 - block_i)
                if 'backbone.norm' in name:
                    lr = LR
                bb_groups.append({'params': [p], 'lr': lr})
            else:
                other_groups.append({'params': [p], 'lr': lr})
        other_groups += [{'params': [p], 'lr': LR} for p in criterion_.parameters()]
        opt = torch.optim.AdamW(bb_groups + other_groups, weight_decay=WEIGHT_DECAY)
        sched_mod = load_file_module('eomt_schedule', find_input('training/two_stage_warmup_poly_schedule.py'))
        sched = sched_mod.TwoStageWarmupPolySchedule(opt, num_backbone_params=len(bb_groups), warmup_steps=(500, 1000),
                                                     total_steps=total, poly_power=0.9)
        return opt, sched, True
    raise ValueError(RECIPE)
'''))

CELLS.append(('code', r'''# ============================================================
# LOSSES — every criterion returns (loss, components) with the same keys
# ============================================================
import torch.nn.functional as F

def make_ce():
    return nn.CrossEntropyLoss(weight=class_weights, ignore_index=EMPTY_CLASS)

def make_focal():
    return smp.losses.FocalLoss(mode=smp.losses.MULTICLASS_MODE, gamma=2.0)

def make_dice():
    return smp.losses.DiceLoss(mode=smp.losses.MULTICLASS_MODE, from_logits=True,
                               classes=list(range(NUM_CLASSES - 1)))

class FixedWeightLoss(nn.Module):
    """Exp1 (ce), Exp2-CED, Exp2-CEF, Exp2-CEFD (1:1:1): static weights."""
    def __init__(self, w_ce=1.0, w_focal=0.0, w_dice=0.0):
        super().__init__()
        self.w = {'ce': w_ce, 'focal': w_focal, 'dice': w_dice}
        self.ce = make_ce()
        self.focal = make_focal() if w_focal else None
        self.dice = make_dice() if w_dice else None

    def forward(self, logits, targets):
        l = {'ce': self.ce(logits, targets)}
        l['focal'] = self.focal(logits, targets) if self.focal else torch.zeros((), device=logits.device)
        l['dice'] = self.dice(logits, targets) if self.dice else torch.zeros((), device=logits.device)
        loss = sum(self.w[k] * l[k] for k in l)
        return loss, {**{k: v.item() for k, v in l.items()}, **{f'w_{k}': self.w[k] for k in l}}

    def get_weights(self):
        return {f'w_{k}': v for k, v in self.w.items()}

class AdaptiveFocalDiceLoss(nn.Module):
    """Exp3: homoscedastic uncertainty weighting (Kendall et al., 2018).
    Logged w_* = exp(-s_k); the effective weight in the paper is 0.5*exp(-s_k)."""
    def __init__(self):
        super().__init__()
        self.focal, self.dice, self.ce = make_focal(), make_dice(), make_ce()
        self.log_sigma_focal = nn.Parameter(torch.zeros(1))
        self.log_sigma_dice = nn.Parameter(torch.zeros(1))
        self.log_sigma_ce = nn.Parameter(torch.zeros(1))

    def forward(self, logits, targets):
        l_f, l_d, l_c = self.focal(logits, targets), self.dice(logits, targets), self.ce(logits, targets)
        w_f, w_d, w_c = (torch.exp(-s) for s in (self.log_sigma_focal, self.log_sigma_dice, self.log_sigma_ce))
        loss = (0.5 * w_f * l_f + 0.5 * self.log_sigma_focal
                + 0.5 * w_d * l_d + 0.5 * self.log_sigma_dice
                + 0.5 * w_c * l_c + 0.5 * self.log_sigma_ce)
        return loss.squeeze(), {'focal': l_f.item(), 'dice': l_d.item(), 'ce': l_c.item(),
                                'w_focal': w_f.item(), 'w_dice': w_d.item(), 'w_ce': w_c.item()}

    def get_weights(self):
        return {'w_focal': torch.exp(-self.log_sigma_focal).item(),
                'w_dice': torch.exp(-self.log_sigma_dice).item(),
                'w_ce': torch.exp(-self.log_sigma_ce).item()}

class CEPlusLoss(nn.Module):
    """Baselines: weighted CE + an overlap loss (Lovasz-Softmax or Focal-Tversky), 1:1."""
    def __init__(self, second):
        super().__init__()
        self.ce = make_ce()
        if second == 'lovasz':
            # Berman et al., CVPR 2018
            self.second = smp.losses.LovaszLoss(mode=smp.losses.MULTICLASS_MODE,
                                                ignore_index=EMPTY_CLASS, from_logits=True)
        else:
            # Focal-Tversky (Abraham & Khan, 2019): FN weight 0.7, FP weight 0.3, exponent 1/gamma = 0.75.
            # smp: alpha weights FP, beta weights FN; gamma is applied to the class-averaged loss.
            self.second = smp.losses.TverskyLoss(mode=smp.losses.MULTICLASS_MODE,
                                                 classes=list(range(NUM_CLASSES - 1)),
                                                 from_logits=True, alpha=0.3, beta=0.7, gamma=0.75)

    def forward(self, logits, targets):
        l_c, l_s = self.ce(logits, targets), self.second(logits, targets)
        # the overlap term is logged in the 'dice' column of the CSV
        return l_c + l_s, {'focal': 0.0, 'dice': l_s.item(), 'ce': l_c.item(),
                           'w_focal': 0.0, 'w_dice': 1.0, 'w_ce': 1.0}

    def get_weights(self):
        return {'w_focal': 0.0, 'w_dice': 1.0, 'w_ce': 1.0}

class UnifiedFocalLoss(nn.Module):
    """Symmetric Unified Focal loss (Yeung et al., CMIG 2022), multi-class version.
    Follows the official implementation (mlyg/unified-focal-loss, sym_unified_focal_loss):
      L = lam * L_focal_tversky + (1 - lam) * L_focal,  lam=0.5, delta=0.6, gamma=0.5
      L_focal          = mean_i (1 - p_t)^gamma * (-log p_t)
      L_focal_tversky  = mean_c (1 - TI_c)^(1 - gamma),  TI_c = TP/(TP + delta*FN + (1-delta)*FP)
    Extended to multi-class by weighting all foreground classes equally; Empty pixels are ignored."""
    def __init__(self, lam=0.5, delta=0.6, gamma=0.5, eps=1e-7):
        super().__init__()
        self.lam, self.delta, self.gamma, self.eps = lam, delta, gamma, eps

    def forward(self, logits, targets):
        logits = logits.float()
        valid = targets != EMPTY_CLASS
        prob = F.softmax(logits, dim=1).clamp(self.eps, 1 - self.eps)
        tgt = targets.clone()
        tgt[~valid] = 0
        p_t = prob.gather(1, tgt.unsqueeze(1)).squeeze(1)[valid]
        l_focal = ((1 - p_t) ** self.gamma * -torch.log(p_t)).mean()

        C = NUM_CLASSES - 1
        onehot = F.one_hot(tgt, NUM_CLASSES).permute(0, 3, 1, 2).float()[:, :C]
        p = prob[:, :C] * valid.unsqueeze(1)
        onehot = onehot * valid.unsqueeze(1)
        dims = (0, 2, 3)
        tp, fn, fp = (p * onehot).sum(dims), ((1 - p) * onehot).sum(dims), (p * (1 - onehot)).sum(dims)
        ti = (tp + self.eps) / (tp + self.delta * fn + (1 - self.delta) * fp + self.eps)
        present = onehot.sum(dims) > 0
        l_ft = ((1 - ti[present]) ** (1 - self.gamma)).mean()

        loss = self.lam * l_ft + (1 - self.lam) * l_focal
        return loss, {'focal': l_focal.item(), 'dice': l_ft.item(), 'ce': 0.0,
                      'w_focal': 1 - self.lam, 'w_dice': self.lam, 'w_ce': 0.0}

    def get_weights(self):
        return {'w_focal': 1 - self.lam, 'w_dice': self.lam, 'w_ce': 0.0}

class DWALoss(nn.Module):
    """Dynamic Weight Average (Liu et al., CVPR 2019) over CE, Focal and Dice.
    lambda_k(t) = K * softmax_k(r_k / T), r_k = L_k(t-1) / L_k(t-2), T = 2; lambda = 1 for the first two epochs."""
    KEYS = ('ce', 'focal', 'dice')

    def __init__(self, T=2.0):
        super().__init__()
        self.T = T
        self.ce, self.focal, self.dice = make_ce(), make_focal(), make_dice()
        self.register_buffer('hist', torch.zeros(2, 3))      # epoch-mean losses of t-2, t-1
        self.register_buffer('n_epochs', torch.zeros((), dtype=torch.long))
        self.register_buffer('lam', torch.ones(3))

    def end_epoch(self, avg):
        cur = torch.tensor([avg[k] for k in self.KEYS], device=self.hist.device)
        self.hist[0] = self.hist[1].clone()
        self.hist[1] = cur
        self.n_epochs += 1
        if self.n_epochs >= 2:
            r = self.hist[1] / self.hist[0].clamp_min(1e-12)
            self.lam = 3 * torch.softmax(r / self.T, dim=0)

    def forward(self, logits, targets):
        l = {'ce': self.ce(logits, targets), 'focal': self.focal(logits, targets), 'dice': self.dice(logits, targets)}
        loss = sum(self.lam[i] * l[k] for i, k in enumerate(self.KEYS))
        return loss, {**{k: v.item() for k, v in l.items()},
                      **{f'w_{k}': self.lam[i].item() for i, k in enumerate(self.KEYS)}}

    def get_weights(self):
        return {f'w_{k}': self.lam[i].item() for i, k in enumerate(self.KEYS)}

class FAMOLoss(nn.Module):
    """FAMO (Liu et al., NeurIPS 2023) over CE, Focal and Dice, following the official code (Cranial-XIX/FAMO):
      loss = sum_k z_k log L_k / c,  z = softmax(xi),  c = sum_k z_k / L_k  (c detached, min losses = 0)
    so the gradient weights each raw term by w_k = z_k / (c L_k), with sum_k w_k = 1 (logged as w_*).
    After every optimizer step, xi is updated by Adam (lr 0.025, weight decay gamma = 0.01, the official
    Cityscapes setting) from the decrease of log L_k on the same batch, measured by one extra no-grad
    forward pass in train mode, as in the official training loop. Adam is written out so that its state
    is part of state_dict and survives resume."""
    KEYS = ('ce', 'focal', 'dice')

    def __init__(self, w_lr=0.025, gamma=0.01, eps=1e-8):
        super().__init__()
        self.w_lr, self.gamma, self.eps = w_lr, gamma, eps
        self.ce, self.focal, self.dice = make_ce(), make_focal(), make_dice()
        self.register_buffer('xi', torch.zeros(3))
        self.register_buffer('adam_m', torch.zeros(3))
        self.register_buffer('adam_v', torch.zeros(3))
        self.register_buffer('adam_t', torch.zeros((), dtype=torch.long))
        self.prev = None

    def terms(self, logits, targets):
        return torch.stack([self.ce(logits, targets), self.focal(logits, targets),
                            self.dice(logits, targets)]).float()

    def forward(self, logits, targets):
        l = self.terms(logits, targets)
        z = torch.softmax(self.xi, 0)
        D = l + self.eps
        c = (z / D).sum().detach()
        loss = (D.log() * z / c).sum()
        if self.training:
            self.prev = l.detach()
        w = z / (c * D.detach())
        return loss, {**{k: l[i].item() for i, k in enumerate(self.KEYS)},
                      **{f'w_{k}': w[i].item() for i, k in enumerate(self.KEYS)}}

    @torch.no_grad()
    def after_step(self, model_, imgs, masks):
        if self.prev is None:
            return
        with torch.amp.autocast('cuda', dtype=AMP_DTYPE_T, enabled=USE_AMP):
            cur = self.terms(model_(imgs), masks)
        if not torch.isfinite(cur).all():
            return
        delta = (self.prev + self.eps).log() - (cur + self.eps).log()
        z = torch.softmax(self.xi, 0)
        g = z * (delta - (z * delta).sum()) + self.gamma * self.xi     # softmax Jacobian^T delta + L2 (torch Adam)
        self.adam_t += 1
        t = self.adam_t.item()
        self.adam_m.mul_(0.9).add_(0.1 * g)
        self.adam_v.mul_(0.999).add_(0.001 * g * g)
        denom = (self.adam_v / (1 - 0.999 ** t)).sqrt() + 1e-8
        self.xi -= self.w_lr * self.adam_m / (1 - 0.9 ** t) / denom
        self.prev = None

    def get_weights(self):
        z = torch.softmax(self.xi, 0)
        return {f'z_{k}': z[i].item() for i, k in enumerate(self.KEYS)}

def build_criterion(name):
    if name == 'ce':            return FixedWeightLoss(1.0, 0.0, 0.0)
    if name == 'ced':           return FixedWeightLoss(1.0, 0.0, 1.0)
    if name == 'cef':           return FixedWeightLoss(1.0, 1.0, 0.0)
    if name == 'cefd':          return FixedWeightLoss(1.0, 1.0, 1.0)
    # uncertainty weighting's final effective weights (UNet++, R01) fixed from the first step
    if name == 'uw_fixed':      return FixedWeightLoss(2.54, 4.64, 3.21)
    if name == 'ced_d05':       return FixedWeightLoss(1.0, 0.0, 0.5)
    if name == 'ced_d2':        return FixedWeightLoss(1.0, 0.0, 2.0)
    if name == 'adaptive':      return AdaptiveFocalDiceLoss()
    if name == 'lovasz':        return CEPlusLoss('lovasz')
    if name == 'focal_tversky': return CEPlusLoss('focal_tversky')
    if name == 'unified_focal': return UnifiedFocalLoss()
    if name == 'dwa':           return DWALoss()
    if name == 'famo':          return FAMOLoss()
    if name == 'default':       return build_default_criterion()    # week7 methods: their own paper's loss
    raise ValueError(name)

criterion = build_criterion(LOSS).to(DEVICE)
criterion = attach_aux(criterion)     # auxiliary outputs (LOGCAN++, EoMT); no-op for the smp models
optimizer, scheduler, SCHED_PER_ITER = build_optimizer(model, criterion)
scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP and AMP_DTYPE_T == torch.float16)
print(f'[LOSS] {LOSS} -> {type(criterion).__name__} | initial weights {criterion.get_weights()}')
'''))

CELLS.append(('code', r'''def confusion(model_, loader, desc):
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    total_loss, n = 0.0, 0
    with torch.no_grad():
        for imgs, masks in tqdm(loader, desc=desc):
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            with torch.amp.autocast('cuda', dtype=AMP_DTYPE_T, enabled=USE_AMP):
                out = model_(imgs)
                loss, _ = criterion(out, masks)
            total_loss += loss.item(); n += 1
            p = out.argmax(1).cpu().numpy().ravel()
            t = masks.cpu().numpy().ravel()
            cm += np.bincount(t * NUM_CLASSES + p, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
    return cm, total_loss / max(n, 1)

def metrics_from_cm(cm):
    """Per-class IoU/recall/precision for the 10 foreground classes; mIoU = their mean."""
    tp = np.diag(cm).astype(float)
    gt, pred = cm.sum(1).astype(float), cm.sum(0).astype(float)
    iou = np.divide(tp, gt + pred - tp, out=np.zeros_like(tp), where=(gt + pred - tp) > 0)
    rec = np.divide(tp, gt, out=np.zeros_like(tp), where=gt > 0)
    prec = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    fg = slice(0, NUM_CLASSES - 1)
    return float(iou[fg].mean()), iou[fg], rec[fg], prec[fg]
'''))

CELLS.append(('code', r'''# ============================================================
# RESUME (only if RESUME_DIR is set)
# ============================================================
import csv, json, re, zipfile

LOG_FILE = OUTPUT_DIR / 'training_log.csv'
start_epoch, best_val_miou, best_epoch, no_improve = 1, -1.0, 0, 0
clean_name = lambda name: re.sub(r' \(\d+\)(?=\.[^.]+$|$)', '', name)

def repack_unzipped_pth(root, suffix):
    """A .pth file is a zip archive, and Kaggle unpacks zip archives when a dataset is created: R01_..._last.pth
    then arrives as a folder R01_..._last/last/{data.pkl, data/0, data/1, ..., version}. Zip that folder back
    into a .pth file (stored, byte for byte) and return its path; None if there is no such folder."""
    if not suffix.endswith('.pth'):
        return None
    stem = suffix[:-len('.pth')]
    for pkl in sorted(Path(root).rglob('data.pkl')):
        rec, top = pkl.parent, pkl.parent.parent      # rec = record folder inside the archive, top = unpacked folder
        if not ((rec / 'version').is_file() or (rec / '.data' / 'version').is_file()):
            continue
        if not (clean_name(rec.name).endswith(stem) or clean_name(top.name).endswith(stem)):
            continue
        name = clean_name(top.name) if clean_name(top.name).endswith(stem) else f'{clean_name(top.name)}_{stem}'
        out = OUTPUT_DIR.parent / 'repacked' / f'{name}.pth'
        out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out, 'w', zipfile.ZIP_STORED) as z:
            for p in sorted(rec.rglob('*')):
                if p.is_file():
                    z.write(p, arcname=p.relative_to(top).as_posix())
        print(f'[RESUME] {top.relative_to(root)}/ is a {suffix} that Kaggle unpacked; zipped it back to {out}')
        return out
    return None

def find_one(root, suffix):
    """First file under root whose name ends with suffix (accepts e.g. R01_..._last.pth,
    and browser copies such as R01_..._last (1).pth). Falls back to a .pth that Kaggle unpacked into a folder."""
    hits = sorted(p for p in Path(root).rglob('*') if p.is_file() and clean_name(p.name).endswith(suffix))
    return hits[0] if hits else repack_unzipped_pth(root, suffix)

if RESUME_DIR:
    rd = Path(RESUME_DIR)
    assert rd.exists(), f'RESUME_DIR does not exist: {rd}. Check the path in the Input panel.'
    last = find_one(rd, 'last.pth')
    if last is None:
        found = [str(p.relative_to(rd)) for p in rd.rglob('*') if p.is_file()]
        raise FileNotFoundError(f'No *last.pth under {rd}. Files found: {found[:20]}')
    ck = torch.load(last, map_location=DEVICE, weights_only=False)
    assert ck['run_name'] == RUN_NAME, f"Checkpoint belongs to {ck['run_name']}, not {RUN_NAME}"
    model.load_state_dict(ck['model_state_dict'])
    criterion.load_state_dict(ck['criterion_state_dict'])
    optimizer.load_state_dict(ck['optimizer_state_dict'])
    scheduler.load_state_dict(ck['scheduler_state_dict'])
    if scaler.is_enabled():
        assert ck['scaler_state_dict'], ('Checkpoint was saved without a GradScaler (bfloat16 / no AMP) but this CONFIG '
                                         "uses AMP_DTYPE='float16'. Set AMP_DTYPE to the dtype the run was trained with.")
        scaler.load_state_dict(ck['scaler_state_dict'])
    elif ck['scaler_state_dict']:
        print('[WARN] checkpoint was trained with float16 + GradScaler; continuing in bfloat16 / no AMP. '
              'State this precision switch (epoch %d) in the paper.' % ck['epoch'])
    rs = ck['random_states']
    random.setstate(rs['python']); np.random.set_state(rs['numpy'])
    torch.set_rng_state(rs['torch'].cpu())
    torch.cuda.set_rng_state_all([s.cpu() for s in rs['cuda']][:torch.cuda.device_count()])
    start_epoch = ck['epoch'] + 1
    best_val_miou, best_epoch, no_improve = ck['best_val_miou'], ck['best_epoch'], ck['no_improve']
    for suffix, dst in [('best.pth', CKPT_DIR / 'best.pth'), ('training_log.csv', LOG_FILE)]:
        src = find_one(rd, suffix)
        if src is None:
            print(f'[WARN] no *{suffix} in {rd}' + (' - the final test needs best.pth!' if suffix == 'best.pth' else ''))
        elif not dst.exists():
            shutil.copy(src, dst)
    print(f'[RESUME] {last.name}: from epoch {ck["epoch"]} | best {best_val_miou:.4f} @ epoch {best_epoch}')

if not LOG_FILE.exists():
    with open(LOG_FILE, 'w', newline='') as f:
        csv.writer(f).writerow(['epoch', 'train_loss', 'val_loss', 'miou',
                                'w_focal', 'w_dice', 'w_ce', 'l_focal', 'l_dice', 'l_ce',
                                *CLASS_NAMES[:-1]])
'''))

CELLS.append(('code', r'''# ============================================================
# TRAIN — saves last.pth every epoch and best.pth on improvement
# ============================================================
import gc

TRAINING_FINISHED = start_epoch > EPOCHS
epoch = start_epoch - 1          # defined even when nothing is left to train (resume from the final last.pth -> test only)
epoch_time = 0.0
for epoch in range(start_epoch, EPOCHS + 1):
    t0 = time.time()
    model.train(); criterion.train()
    sums = {k: 0.0 for k in ('focal', 'dice', 'ce', 'w_focal', 'w_dice', 'w_ce')}
    train_loss, n_train, n_skipped = 0.0, 0, 0
    pbar = tqdm(train_loader, desc=f'E{epoch} [TRAIN]')
    for it, (imgs, masks) in enumerate(pbar):
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        if hasattr(model, 'on_train_step'):     # EoMT mask annealing, from the global step (resume-safe)
            model.on_train_step((epoch - 1) * len(train_loader) + it, EPOCHS * len(train_loader))
        optimizer.zero_grad()
        with torch.amp.autocast('cuda', dtype=AMP_DTYPE_T, enabled=USE_AMP):
            out = model(imgs)
            loss, comp = criterion(out, masks)
        if not torch.isfinite(loss):          # skip a non-finite batch instead of corrupting the weights
            n_skipped += 1
            if n_skipped > 20:
                raise RuntimeError(f'{n_skipped} non-finite losses in epoch {epoch}; last.pth (epoch {epoch - 1}) is untouched - '
                                   'resume from it, e.g. with AMP_DTYPE = "bfloat16".')
            continue
        scaler.scale(loss).backward()
        if GRAD_CLIP:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g['params']], GRAD_CLIP)
        scaler.step(optimizer); scaler.update()
        if SCHED_PER_ITER:
            scheduler.step()
        if hasattr(criterion, 'after_step'):    # FAMO: update the task logits from the loss decrease
            criterion.after_step(model, imgs, masks)
        train_loss += loss.item(); n_train += 1
        for k in sums:
            sums[k] += comp[k]
        pbar.set_postfix(loss=f'{loss.item():.4f}', wF=f"{comp['w_focal']:.2f}",
                         wD=f"{comp['w_dice']:.2f}", wCE=f"{comp['w_ce']:.2f}")

    finite = all(torch.isfinite(v).all() for v in list(model.state_dict().values()) + list(criterion.state_dict().values())
                 if v.is_floating_point())
    if not finite or n_train == 0:
        raise RuntimeError(f'{"No valid batch" if n_train == 0 else "Non-finite weights"} in epoch {epoch}: nothing was saved, last.pth still holds epoch {epoch - 1}. '
                           'Resume from it (e.g. with AMP_DTYPE = "bfloat16").')
    if n_skipped:
        print(f'  [WARN] skipped {n_skipped} batch(es) with a non-finite loss')
    t_train = time.time() - t0
    model.eval(); criterion.eval()
    cm, val_loss = confusion(model, val_loader, f'E{epoch} [VAL]')
    miou, ious, _, _ = metrics_from_cm(cm)
    avg = {k: v / n_train for k, v in sums.items()}
    if hasattr(criterion, 'end_epoch'):
        criterion.end_epoch(avg)
    if not SCHED_PER_ITER:
        scheduler.step()
    epoch_time = time.time() - t0
    print(f'\n> Epoch {epoch:03d} | train {train_loss / n_train:.4f} | val {val_loss:.4f} | '
          f'mIoU {miou:.4f} | {epoch_time:.0f}s | weights F/D/CE '
          f"{avg['w_focal']:.3f}/{avg['w_dice']:.3f}/{avg['w_ce']:.3f}")
    if globals().get('SMOKE', False):
        est = t_train * FULL_TRAIN_BATCHES / len(train_loader) + (epoch_time - t_train) * FULL_VAL_BATCHES / len(val_loader)
        print(f'  [SMOKE] a full epoch would take about {est / 60:.0f} min; {EPOCHS_FULL} epochs about '
              f'{est * EPOCHS_FULL / 3600:.1f} h (epoch 1 includes warm-up overhead, read epoch 2)')
        if torch.cuda.is_available():
            print(f'  [SMOKE] peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB '
                  f'of {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB '
                  f'({torch.cuda.get_device_name(0)})')
    with open(LOG_FILE, 'a', newline='') as f:
        csv.writer(f).writerow([epoch, train_loss / n_train, val_loss, miou,
                                avg['w_focal'], avg['w_dice'], avg['w_ce'],
                                avg['focal'], avg['dice'], avg['ce'], *[f'{x:.4f}' for x in ious]])

    if miou > best_val_miou:
        best_val_miou, best_epoch, no_improve = miou, epoch, 0
        torch.save({'run_name': RUN_NAME, 'epoch': epoch, 'miou': miou,
                    'model_state_dict': model.state_dict(),
                    'criterion_state_dict': criterion.state_dict(),
                    'loss_weights': criterion.get_weights()}, CKPT_DIR / 'best.pth')
        print(f'  [BEST] val mIoU {miou:.4f} @ epoch {epoch}')
    else:
        no_improve += 1

    torch.save({'run_name': RUN_NAME, 'epoch': epoch,
                'best_val_miou': best_val_miou, 'best_epoch': best_epoch, 'no_improve': no_improve,
                'model_state_dict': model.state_dict(),
                'criterion_state_dict': criterion.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'random_states': {'python': random.getstate(), 'numpy': np.random.get_state(),
                                  'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}},
               CKPT_DIR / 'last.pth')
    del cm; gc.collect(); torch.cuda.empty_cache()

    if no_improve >= PATIENCE:
        print(f'[EARLY STOP] epoch {epoch}')
        TRAINING_FINISHED = True
        break
    if epoch == EPOCHS:
        TRAINING_FINISHED = True
        break
    if (time.time() - SESSION_START) + 1.15 * epoch_time > MAX_HOURS * 3600:
        print(f'[TIME LIMIT] stopped after epoch {epoch}. Save this version, add its output as a dataset, '
              f'set RESUME_DIR and run again.')
        break

json.dump({'run_name': RUN_NAME, 'finished': TRAINING_FINISHED, 'last_epoch': epoch,
           'best_epoch': best_epoch, 'best_val_miou': best_val_miou},
          open(OUTPUT_DIR / 'status.json', 'w'), indent=2)
print('TRAINING_FINISHED =', TRAINING_FINISHED)
'''))

CELLS.append(('code', r'''# ============================================================
# TEST — runs only after training has finished; writes results_<RUN_NAME>.json
# ============================================================
INTERIM_TEST = False   # True: test the current best.pth even if training is not finished (printed only, no JSON)

if not TRAINING_FINISHED and not INTERIM_TEST:
    print(f'Training stopped at epoch {epoch}/{EPOCHS} (time limit) - resume in the next session before the final test.\n'
          'Set INTERIM_TEST = True in this cell to see an interim test result now.')
elif not TRAINING_FINISHED:
    best = torch.load(CKPT_DIR / 'best.pth', map_location=DEVICE, weights_only=False)
    model.load_state_dict(best['model_state_dict']); model.eval(); criterion.eval()
    test_loader = DataLoader(ForestDataset(test_files, val_tf), batch_size=BATCH_SIZE,
                             shuffle=False, num_workers=16, pin_memory=True, prefetch_factor=2)
    cm_test, _ = confusion(model, test_loader, 'TEST (interim)')
    miou_t, iou_t, rec_t, prec_t = metrics_from_cm(cm_test)
    print(f'INTERIM test mIoU after epoch {best["epoch"]} (not for the paper, no JSON written): {miou_t:.4f}')
    for n_, a in zip(CLASS_NAMES[:-1], iou_t):
        print(f'  {n_:<20}{a:.4f}')
else:
    best = torch.load(CKPT_DIR / 'best.pth', map_location=DEVICE, weights_only=False)
    model.load_state_dict(best['model_state_dict'])
    criterion.load_state_dict(best['criterion_state_dict'])
    model.eval(); criterion.eval()
    test_loader = DataLoader(ForestDataset(test_files, val_tf), batch_size=BATCH_SIZE,
                             shuffle=False, num_workers=16, pin_memory=True, prefetch_factor=2)
    cm_test, _ = confusion(model, test_loader, 'TEST')
    miou_t, iou_t, rec_t, prec_t = metrics_from_cm(cm_test)
    names = CLASS_NAMES[:-1]
    results = {
        'run_name': RUN_NAME, 'model': MODEL_NAME, 'encoder': ENCODER, 'loss': LOSS, 'seed': SEED,
        'use_amp': USE_AMP, 'amp_dtype': str(AMP_DTYPE_T), 'weight_decay': WEIGHT_DECAY, 'lr': LR, 'patience': PATIENCE,
        'gpu': torch.cuda.get_device_name() if DEVICE == 'cuda' else 'cpu',
        'best_epoch': best['epoch'], 'best_val_miou': best['miou'],
        'loss_weights_at_best': best['loss_weights'],
        'test': {'miou': miou_t,
                 'iou': dict(zip(names, iou_t.tolist())),
                 'recall': dict(zip(names, rec_t.tolist())),
                 'precision': dict(zip(names, prec_t.tolist())),
                 'confusion_matrix': cm_test.tolist()},
    }
    results['smoke'] = bool(globals().get('SMOKE', False))
    out_json = OUTPUT_DIR / f"results_{RUN_NAME}{'_SMOKE' if results['smoke'] else ''}.json"
    json.dump(results, open(out_json, 'w'), indent=2)
    print(f'\nTEST mIoU (10 classes): {miou_t:.4f}   -> {out_json}')
    print(f"{'Class':<20}{'IoU':>8}{'Recall':>8}{'Prec':>8}")
    for n_, a, b, c in zip(names, iou_t, rec_t, prec_t):
        print(f'{n_:<20}{a:8.4f}{b:8.4f}{c:8.4f}')
'''))

CELLS.append(('code', r'''# ============================================================
# ANALYSIS FIGURES (same content as the old notebooks): small-object error analysis
# and sample predictions. Saved next to the results JSON.
# ============================================================
import matplotlib
import matplotlib.pyplot as plt

SMALL_CLASSES = {3: 'Fallen_trees', 8: 'Fence', 9: 'Car', 7: 'Building'}
TAG = '' if TRAINING_FINISHED else '_interim'

if 'cm_test' not in globals():
    print(f'Analysis skipped: no test result yet (TRAINING_FINISHED = {TRAINING_FINISHED}, last epoch = {epoch}).\n'
          'Run the TEST cell first; if training stopped at the time limit, resume it or set INTERIM_TEST = True.')
else:
    n = NUM_CLASSES - 1
    cm10 = cm_test[:n, :n].astype(float)
    cm_norm = np.divide(cm10, cm10.sum(1, keepdims=True), out=np.zeros_like(cm10), where=cm10.sum(1, keepdims=True) > 0)

    print('Small-object errors (test set):')
    for cid, name in SMALL_CLASSES.items():
        row = cm_test[cid].astype(float); row[cid] = 0; row[-1] = 0
        top = np.argsort(row)[::-1][:3]
        conf = ', '.join(f'{CLASS_NAMES[j]} {100 * row[j] / cm_test[cid].sum():.1f}%' for j in top if row[j] > 0)
        print(f'  {name:<14} IoU {100 * iou_t[cid]:5.2f} | recall {100 * rec_t[cid]:5.2f} | '
              f'precision {100 * prec_t[cid]:5.2f} | confused with: {conf}')

    fig, axes = plt.subplots(1, 2, figsize=(18, 7.5), gridspec_kw={'width_ratios': [1.25, 1]})
    im = axes[0].imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
    labels = [c.replace('_', '\n') for c in CLASS_NAMES[:n]]
    axes[0].set_xticks(range(n)); axes[0].set_xticklabels(labels, fontsize=8, rotation=45, ha='right')
    axes[0].set_yticks(range(n)); axes[0].set_yticklabels(labels, fontsize=8)
    axes[0].set_xlabel('Predicted'); axes[0].set_ylabel('Ground truth')
    axes[0].set_title(f'{RUN_NAME}{TAG}: confusion matrix (row-normalized)')
    plt.colorbar(im, ax=axes[0], fraction=0.046)
    for i in range(n):
        for j in range(n):
            axes[0].text(j, i, f'{cm_norm[i, j]:.2f}', ha='center', va='center', fontsize=7,
                         color='white' if cm_norm[i, j] > 0.5 else 'black', fontweight='bold' if i == j else 'normal')
    for cid in SMALL_CLASSES:
        axes[0].add_patch(plt.Rectangle((-0.5, cid - 0.5), n, 1, fill=False, edgecolor='red', lw=1.5, ls='--'))

    ids = list(SMALL_CLASSES)
    x = np.arange(len(ids)); w = 0.27
    for k, (vals, lab, col) in enumerate([([100 * iou_t[c] for c in ids], 'IoU', '#2a78d6'),
                                          ([100 * prec_t[c] for c in ids], 'Precision', '#1baf7a'),
                                          ([100 * (1 - rec_t[c]) for c in ids], 'Miss rate', '#eb6834')]):
        b = axes[1].bar(x + (k - 1) * w, vals, w - 0.02, label=lab, color=col)
        axes[1].bar_label(b, fmt='%.1f', fontsize=8, padding=1)
    axes[1].set_xticks(x); axes[1].set_xticklabels([SMALL_CLASSES[c].replace('_', '\n') for c in ids])
    axes[1].set_ylim(0, 105); axes[1].set_ylabel('%'); axes[1].legend(); axes[1].set_title('Small objects')
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f'small_object_error_analysis_{RUN_NAME}{TAG}.png', dpi=150, bbox_inches='tight')
    plt.show()

    # sample predictions: the same 3 test frames in every run, so runs can be compared side by side
    idx = np.linspace(0, len(test_files) - 1, 3).astype(int)
    fig, axes = plt.subplots(3, 3, figsize=(15, 9))
    with torch.no_grad():
        for r, i in enumerate(idx):
            img = np.array(Image.open(test_files[i][0]).convert('RGB'))
            gt = fast_rgb_to_mask(np.array(Image.open(test_files[i][1]).convert('RGB')))
            x_in = val_tf(image=img)['image'].unsqueeze(0).to(DEVICE)
            with torch.amp.autocast('cuda', dtype=AMP_DTYPE_T, enabled=USE_AMP):
                pred = model(x_in).argmax(1)[0].cpu().numpy()
            for c, (p, t) in enumerate([(img, Path(test_files[i][0]).parent.parent.name + '/' + Path(test_files[i][0]).name),
                                        (PALETTE[gt], 'Ground truth'), (PALETTE[pred], 'Prediction')]):
                axes[r, c].imshow(p); axes[r, c].set_title(t, fontsize=9); axes[r, c].axis('off')
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f'sample_predictions_{RUN_NAME}{TAG}.png', dpi=120, bbox_inches='tight')
    plt.show()
'''))

CELLS.append(('code', r'''# ============================================================
# DOWNLOAD — zip logs/results/figures, copy checkpoints, and show download links.
# Runs last, so it also works after a [TIME LIMIT] stop (then it packs last.pth for resuming).
# ============================================================
import os, shutil, zipfile

WORK_DIR = OUTPUT_DIR.parent                     # /kaggle/working on Kaggle
pack_dir = WORK_DIR / 'download'; pack_dir.mkdir(parents=True, exist_ok=True)

# 1) small files: training_log.csv, status.json, results JSON, analysis figures
small_zip = pack_dir / f'{RUN_NAME}_logs.zip'
with zipfile.ZipFile(small_zip, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in OUTPUT_DIR.glob('*'):
        if p.is_file():
            z.write(p, arcname=p.name)
print(f'{small_zip.name}: {small_zip.stat().st_size / 1e6:.1f} MB')

# 2) checkpoints: best.pth (model only) and last.pth (model + optimizer, needed to RESUME)
#    .pth is already compressed, so it is copied as is. The RESUME cell accepts the RUN_NAME prefix.
for name in ['best.pth', 'last.pth']:
    src = CKPT_DIR / name
    if src.exists():
        dst = pack_dir / f'{RUN_NAME}_{name}'
        shutil.copy(src, dst)
        print(f'{dst.name}: {dst.stat().st_size / 1e6:.0f} MB')

os.chdir(WORK_DIR)                               # FileLink needs a path relative to /kaggle/working
try:
    from IPython.display import FileLink, display
    for p in sorted(pack_dir.glob('*')):
        display(FileLink(str(p.relative_to(WORK_DIR))))
except ImportError:
    print('\n'.join(str(p) for p in sorted(pack_dir.glob('*'))))
'''))

# ---------------------------------------------------------------- build
def nb_json(cells):
    out = []
    for kind, src in cells:
        lines = src.splitlines(keepends=True)
        cell = {'cell_type': kind, 'metadata': {}, 'source': lines}
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        out.append(cell)
    return {'cells': out, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                       'language_info': {'name': 'python'}},
            'nbformat': 4, 'nbformat_minor': 5}

def main():
    weeks = sys.argv[1:] or list(RUNS)
    for week in weeks:
        runs = RUNS[week]
        d = ROOT / week
        d.mkdir(parents=True, exist_ok=True)
        for rid, model, loss, seed in runs:
            bb = BACKBONES[model]
            run_name = f'{rid}_{model}_{loss}_s{seed}'
            cfg = dict(run_name=run_name, model=model, encoder=bb['encoder'], loss=loss, seed=seed,
                       amp=bb['amp'], amp_dtype=bb.get('amp_dtype', 'float16'), patience=PATIENCE_OVERRIDE.get((model, loss), bb['patience']),
                       weight_dir={'resnet50': RESNET_DIR, 'mit_b4': MIT_DIR}.get(bb['encoder'], ''),
                       lr=bb.get('lr', '1e-4'), wd=bb.get('wd', '1e-4'), epochs=bb.get('epochs', 50),
                       recipe=bb.get('recipe', 'default'), grad_clip=bb.get('grad_clip', 0.0))
            cells = [(k, s.format(**cfg) if i == 1 else s) for i, (k, s) in enumerate(CELLS)]
            title = (f'# {run_name}\n\nModel **{model}/{bb["encoder"]}**, loss **{loss}**, seed **{seed}**.\n\n'
                     '1. Run all cells (Save Version -> Save & Run All).\n'
                     '2. If it stops with `[TIME LIMIT]`: add this version\'s output as a dataset, '
                     'set `RESUME_DIR` in the CONFIG cell, run again.\n'
                     f'3. When finished, download `outputs/results_{run_name}.json`, `training_log.csv` '
                     'and `checkpoints/best.pth`.\n')
            nb = nb_json([('markdown', title)] + cells)
            (d / f'{run_name}.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding='utf-8')
            print('wrote', week, run_name)

if __name__ == '__main__':
    main()
