"""Generate the LoveDA Kaggle notebooks (E2 of RESUBMIT_PLAN.md: a large real benchmark).

Usage:  python build_loveda_notebooks.py
Writes week10/ next to this tools/ folder, one notebook per (loss, seed): UNet++ ResNet50 on LoveDA.

Protocol (the official repository trains on Train and evaluates on Val, whose masks are public):
  train on Train (2,522 tiles), fixed number of epochs, no early stopping, and evaluate the FINAL model on Val
  (1,669 tiles), so no checkpoint is selected on the reported images. mIoU over the 7 classes (no-data ignored).
  Predictions for the 1,796 Test tiles are also written for the evaluation server (optional).
The model, losses, ENet weights, confusion matrix and metrics cells are the WildUAV ones (build_week4_notebooks.py),
so the loss definitions are identical to WildUAV: every class is active, only IGNORE pixels are excluded.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_notebooks import RESNET_DIR, nb_json
from build_week4_notebooks import WU

ROOT = Path(__file__).resolve().parent.parent

# (run id, loss, seed). Order = priority: the four ablation objectives, then the Unified Focal loss.
LOVEDA_RUNS = [
    ('LD01', 'ce', 123), ('LD02', 'ced', 123), ('LD03', 'cefd', 123), ('LD04', 'adaptive', 123),
    ('LD05', 'unified_focal', 123),
]


def patched(src, *pairs):
    """str.replace that fails loudly if the WildUAV cell changed and a replacement no longer applies."""
    for old, new in pairs:
        assert old in src, f'template text not found: {old[:60]!r}'
        src = src.replace(old, new)
    return src


LD = []

LD.append(('code', WU[0][1]))   # offline pip install

LD.append(('code', r'''# ============================================================
# CONFIG — the only cell that differs between LoveDA notebooks
# ============================================================
import time
SESSION_START = time.time()

RUN          = '{run}'
LOSS         = '{loss}'        # ce | ced | cefd | adaptive | unified_focal (same definitions as WildUAV)
SEED         = {seed}
MODEL_NAME   = 'unetpp'
ENCODER      = 'resnet50'
USE_AMP      = True
AMP_DTYPE    = 'float16'

LR           = 1e-4
WEIGHT_DECAY = 1e-4            # same as every Forest Inspection and WildUAV run
EPOCHS       = 50              # fixed length, no early stopping: the FINAL model is evaluated on Val
BATCH_SIZE   = 4
IMG_SIZE     = (1024, 1024)    # native LoveDA tile size, no resizing
MAX_HOURS    = 11.0            # save last.pth and stop before Kaggle's 12 h limit; resume with RESUME_DIR
EVAL_EVERY   = 10              # print Val mIoU every N epochs - monitoring only, never used to pick a model
PREDICT_TEST = True            # write Test predictions (PNG, class ids 0-6) for the evaluation server

SMOKE        = False           # True: 2 epochs on 16 training / 8 Val / 4 Test tiles (NOT for the paper)
MULTI_GPU    = True            # several GPUs: each batch of 4 is split over them (nn.DataParallel)

# Folder that contains Train/ and Val/ (and Test/). '' = search /kaggle/input for it.
LOVEDA_ROOT  = ''
# Output of an earlier session of THIS notebook (add it as an input dataset) to resume from its last.pth.
RESUME_DIR   = ''
ENCODER_WEIGHT_DIR = '{resnet_dir}'
print(f'[CONFIG] {{RUN}} | loss={{LOSS}} | seed={{SEED}} | {{IMG_SIZE}} | {{EPOCHS}} epochs | SMOKE={{SMOKE}}')'''))

LD.append(('code', r'''import os
from pathlib import Path
import numpy as np

# Layout of the Zenodo release (record 5706578): <root>/{Train,Val,Test}/{Urban,Rural}/images_png (+ masks_png for
# Train and Val). Some copies nest one more level (Train/Train/Urban/...), so the split folders are searched for.
def find_loveda_root():
    if LOVEDA_ROOT:
        return Path(LOVEDA_ROOT)
    for d in sorted(Path('/kaggle/input').rglob('images_png')):
        if d.parent.name in ('Urban', 'Rural') and d.parent.parent.name == 'Train':
            return d.parent.parent.parent
    raise FileNotFoundError('LoveDA not found under /kaggle/input: attach the dataset or set LOVEDA_ROOT')

def split_dirs(root, split):
    """All <split>/{Urban,Rural} folders under root (handles Train/Train/... nesting)."""
    return sorted(d.parent for d in Path(root).rglob('images_png')
                  if d.parent.name in ('Urban', 'Rural') and d.parent.parent.name == split)

def list_pairs(root, split, with_masks=True):
    pairs = []
    for d in split_dirs(root, split):
        for img in sorted((d / 'images_png').glob('*.png')):
            mask = d / 'masks_png' / img.name
            if with_masks and not mask.exists():
                raise FileNotFoundError(f'missing mask for {img}')
            pairs.append((str(img), str(mask) if with_masks else None, d.name))
    return pairs

LOVEDA = find_loveda_root()
train_pairs = list_pairs(LOVEDA, 'Train')
val_pairs = list_pairs(LOVEDA, 'Val')
test_pairs = list_pairs(LOVEDA, 'Test', with_masks=False)
print(f'LoveDA root: {LOVEDA}')
for name, p in (('Train', train_pairs), ('Val', val_pairs), ('Test', test_pairs)):
    print(f'  {name:<6}{len(p):5d}  (Urban {sum(x[2] == "Urban" for x in p)}, Rural {sum(x[2] == "Rural" for x in p)})')
assert (len(train_pairs), len(val_pairs)) == (2522, 1669), 'Unexpected split sizes - check the input dataset'
if PREDICT_TEST and len(test_pairs) != 1796:
    print(f'[WARN] {len(test_pairs)} Test tiles found (expected 1796): Test predictions will be incomplete')
if SMOKE:
    train_pairs, val_pairs, test_pairs = train_pairs[:16], val_pairs[:8], test_pairs[:4]

# Raw mask values: 0 = no-data (ignored), 1..7 = the classes below (LoveDA README). Shifted to 0..6, no-data -> IGNORE.
CLASS_NAMES = ['Background', 'Building', 'Road', 'Water', 'Barren', 'Forest', 'Agriculture']
NUM_CLASSES = len(CLASS_NAMES)
IGNORE = 255                   # no-data pixels and the borders created by the affine augmentation
RAW_TO_CLASS = np.full(256, IGNORE, dtype=np.uint8)
RAW_TO_CLASS[1:8] = np.arange(7)
'''))

LD.append(('code', r'''# Class frequencies on the training split (for the ENet weights), read once from the masks.
import cv2
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

def read_mask(path):
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    assert m is not None and m.ndim == 2, f'unreadable or non-single-channel mask: {path}'
    return RAW_TO_CLASS[m]

def mask_counts(pair):
    m = read_mask(pair[1])
    return np.bincount(m.ravel(), minlength=256)

with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
    raw_counts = sum(tqdm(ex.map(mask_counts, train_pairs), total=len(train_pairs), desc='class counts'))
counts = raw_counts[:NUM_CLASSES]
freq = counts / counts.sum()
print(f'no-data: {100 * raw_counts[IGNORE] / raw_counts.sum():.2f}% of training pixels (ignored)')
for n, f in zip(CLASS_NAMES, freq):
    print(f'  {n:<14}{100 * f:8.3f}%')
'''))

LD.append(('code', patched(WU[4][1], ('on the WildUAV training split', 'on the LoveDA training split'))))

LD.append(('code', r'''from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

class LoveDADataset(Dataset):
    """Reads tiles from disk (1024x1024 PNG decodes fast enough; caching all of them would need ~17 GB of RAM)."""
    def __init__(self, pairs, transform):
        self.pairs, self.transform = pairs, transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path, _ = self.pairs[idx]
        img = cv2.cvtColor(cv2.imread(img_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if img.shape[:2] != IMG_SIZE:
            img = cv2.resize(img, IMG_SIZE[::-1], interpolation=cv2.INTER_AREA)
        if mask_path is None:
            return self.transform(image=img)['image'], idx
        mask = read_mask(mask_path)
        if mask.shape != IMG_SIZE:
            mask = cv2.resize(mask, IMG_SIZE[::-1], interpolation=cv2.INTER_NEAREST)
        aug = self.transform(image=img, mask=mask)
        return aug['image'], aug['mask'].long()

# Same augmentation as Forest Inspection and WildUAV; affine borders are IGNORE.
train_tf = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.Affine(scale=(0.9, 1.1), rotate=(-15, 15),
             translate_percent={'x': (-0.0625, 0.0625), 'y': (-0.0625, 0.0625)},
             p=0.3, border_mode=0, fill=0, fill_mask=IGNORE),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])
test_tf = A.Compose([
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

NUM_WORKERS = min(8, os.cpu_count() or 2)
train_ds = LoveDADataset(train_pairs, train_tf)
val_loader = DataLoader(LoveDADataset(val_pairs, test_tf), batch_size=BATCH_SIZE,
                        shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

def worker_init_fn(worker_id):
    np.random.seed(SEED + worker_id)
    random.seed(SEED + worker_id)
'''))

LD.append(('code', patched(WU[6][1],
                           ('mIoU over all 9 classes including Empty (benchmark protocol)',
                            'mIoU over the 7 LoveDA classes (no-data is IGNORE)'))))

LD.append(('code', r'''# ============================================================
# RESUME — last.pth of an earlier session of this notebook (RESUME_DIR)
# ============================================================
import re, shutil, zipfile

def clean_name(name):
    return re.sub(r' \(\d+\)(?=\.[^.]*$|$)', '', name)       # 'x_last (1).pth' -> 'x_last.pth'

def find_last_pth(root):
    """{RUN}_last.pth under root. Kaggle unpacks .pth files (they are zip archives) when a dataset is created:
    the file then arrives as a folder {RUN}_last/{RUN}_last/{data.pkl, data/0, ..., version}; zip it back."""
    hits = sorted(p for p in Path(root).rglob('*') if p.is_file() and clean_name(p.name) == f'{RUN}_last.pth')
    if hits:
        return hits[0]
    for pkl in sorted(Path(root).rglob('data.pkl')):
        rec, top = pkl.parent, pkl.parent.parent
        if clean_name(rec.name) != f'{RUN}_last' and clean_name(top.name) != f'{RUN}_last':
            continue
        out = OUTPUT_DIR.parent / 'repacked' / f'{RUN}_last.pth'
        out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out, 'w', zipfile.ZIP_STORED) as z:
            for p in sorted(rec.rglob('*')):
                if p.is_file():
                    z.write(p, arcname=p.relative_to(top).as_posix())
        print(f'[RESUME] {top} was unpacked by Kaggle; zipped it back to {out}')
        return out
    return None

resume_state = None
if RESUME_DIR:
    assert Path(RESUME_DIR).exists(), f'RESUME_DIR does not exist: {RESUME_DIR}'
    done = sorted(Path(RESUME_DIR).rglob(f'results_{RUN}.json'))
    if done:
        print(f'[RESUME] {RUN} already finished in {done[0].parent}: copying its results, nothing to train')
        for p in done[0].parent.glob(f'*{RUN}*'):
            if p.suffix in ('.json', '.csv') or p.name.endswith('_test_pred.zip'):
                shutil.copy(p, OUTPUT_DIR / p.name)
    else:
        last = find_last_pth(RESUME_DIR)
        assert last is not None, f'No {RUN}_last.pth (or unpacked folder) under {RESUME_DIR}'
        resume_state = torch.load(last, map_location='cpu', weights_only=False)
        assert resume_state['run_name'] == RUN, f"last.pth belongs to {resume_state['run_name']}, not {RUN}"
        for p in Path(RESUME_DIR).rglob(f'{RUN}_training_log*.csv'):
            shutil.copy(p, OUTPUT_DIR / f'{RUN}_training_log.csv')
            break
        print(f"[RESUME] {last}: continue after epoch {resume_state['epoch']}")
'''))

LD.append(('code', r'''# ============================================================
# TRAIN (one loss) + evaluate the FINAL model on Val
# ============================================================
import csv, json, gc

FINISHED = bool(RESUME_DIR) and resume_state is None       # results copied from an earlier session
run_name = RUN + ('_SMOKE' if SMOKE else '')
log_file = OUTPUT_DIR / f'{run_name}_training_log.csv'

def save_last(epoch):
    torch.save({'run_name': RUN, 'epoch': epoch,
                'model_state_dict': getattr(model, 'module', model).state_dict(),
                'criterion_state_dict': criterion.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'rng': {'torch': torch.get_rng_state(), 'numpy': np.random.get_state(), 'python': random.getstate()}},
               OUTPUT_DIR / f'{run_name}_last.pth')

if not FINISHED:
    seed_everything(SEED)
    model = build_model()
    criterion = build_criterion(LOSS).to(DEVICE)
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(criterion.parameters()),
                                  lr=LR, weight_decay=WEIGHT_DECAY)
    epochs = 2 if SMOKE else EPOCHS
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP and AMP_DTYPE_T == torch.float16)
    start_epoch = 1
    if resume_state is not None:
        getattr(model, 'module', model).load_state_dict(resume_state['model_state_dict'])
        criterion.load_state_dict(resume_state['criterion_state_dict'])
        optimizer.load_state_dict(resume_state['optimizer_state_dict'])
        scheduler.load_state_dict(resume_state['scheduler_state_dict'])
        scaler.load_state_dict(resume_state['scaler_state_dict'])
        torch.set_rng_state(resume_state['rng']['torch'])
        np.random.set_state(resume_state['rng']['numpy'])
        random.setstate(resume_state['rng']['python'])
        start_epoch = resume_state['epoch'] + 1
        del resume_state
    if start_epoch == 1 or not log_file.exists():
        with open(log_file, 'w', newline='') as f:
            csv.writer(f).writerow(['epoch', 'train_loss', 'w_focal', 'w_dice', 'w_ce', 'l_focal', 'l_dice', 'l_ce', 'seconds'])
    print(f'\n===== {run_name} | {type(criterion).__name__} | epochs {start_epoch}..{epochs} =====')
    t_run = time.time()
    epoch_seconds = []
    stopped_early = False
    for epoch in range(start_epoch, epochs + 1):
        if epoch_seconds and (time.time() - SESSION_START) + 1.2 * max(epoch_seconds) > MAX_HOURS * 3600:
            print(f'[TIME LIMIT] stopping before epoch {epoch}. {run_name}_last.pth is saved: commit this version, '
                  'add its output as a dataset, set RESUME_DIR to it and run again.')
            stopped_early = True
            break
        t0 = time.time()
        model.train(); criterion.train()
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
                                  pin_memory=True, drop_last=True, worker_init_fn=worker_init_fn,
                                  generator=torch.Generator().manual_seed(SEED * 1000 + epoch))
        sums = {k: 0.0 for k in ('focal', 'dice', 'ce', 'w_focal', 'w_dice', 'w_ce')}
        total, n, skipped = 0.0, 0, 0
        for imgs, masks in tqdm(train_loader, desc=f'E{epoch}', leave=False):
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda', dtype=AMP_DTYPE_T, enabled=USE_AMP):
                loss, comp = criterion(model(imgs), masks)
            if not torch.isfinite(loss):
                skipped += 1
                if skipped > 20:
                    raise RuntimeError(f'{skipped} non-finite losses in epoch {epoch} of {run_name}')
                continue
            scaler.scale(loss).backward()
            scaler.step(optimizer); scaler.update()
            total += loss.item(); n += 1
            for k in sums:
                sums[k] += comp[k]
        scheduler.step()
        avg = {k: v / max(n, 1) for k, v in sums.items()}
        with open(log_file, 'a', newline='') as f:
            csv.writer(f).writerow([epoch, total / max(n, 1), avg['w_focal'], avg['w_dice'], avg['w_ce'],
                                    avg['focal'], avg['dice'], avg['ce'], round(time.time() - t0)])
        save_last(epoch)
        msg = f'E{epoch:02d} | loss {total / max(n, 1):.4f} | w F/D/CE {avg["w_focal"]:.2f}/{avg["w_dice"]:.2f}/{avg["w_ce"]:.2f} | {time.time() - t0:.0f}s'
        if skipped:
            msg += f' | skipped {skipped}'
        if epoch == start_epoch and DEVICE == 'cuda':
            msg += ' | peak GB ' + '/'.join(f'{torch.cuda.max_memory_allocated(d) / 1e9:.1f}' for d in range(max(N_GPUS, 1)))
        if EVAL_EVERY and epoch % EVAL_EVERY == 0 and epoch < epochs:
            model.eval()
            msg += f' | monitor Val mIoU {metrics_from_cm(confusion(model, val_loader))[0]:.4f}'
        print(msg)
        epoch_seconds.append(time.time() - t0)

    if not stopped_early:
        model.eval(); criterion.eval()
        cm = confusion(model, val_loader)
        miou, iou, rec, prec = metrics_from_cm(cm)
        results = {
            'run_name': run_name, 'dataset': 'LoveDA (Train -> Val)', 'model': MODEL_NAME, 'encoder': ENCODER,
            'loss': LOSS, 'seed': SEED, 'img_size': list(IMG_SIZE), 'epochs': epochs, 'selection': 'final epoch',
            'weight_decay': WEIGHT_DECAY, 'lr': LR, 'amp_dtype': str(AMP_DTYPE_T), 'smoke': SMOKE,
            'gpu': torch.cuda.get_device_name() if DEVICE == 'cuda' else 'cpu', 'n_gpus': N_GPUS,
            'class_weights': dict(zip(CLASS_NAMES, class_weights.cpu().tolist())),
            'loss_weights_final': criterion.get_weights(),
            'test': {'miou': miou,
                     'iou': dict(zip(CLASS_NAMES, iou.tolist())),
                     'recall': dict(zip(CLASS_NAMES, rec.tolist())),
                     'precision': dict(zip(CLASS_NAMES, prec.tolist())),
                     'confusion_matrix': cm.tolist()},
        }
        json.dump(results, open(OUTPUT_DIR / f'results_{run_name}.json', 'w'), indent=2)
        print(f'VAL mIoU (7 classes) {miou:.4f} | {(time.time() - t_run) / 60:.0f} min this session')
        print(f"{'Class':<14}{'IoU':>8}{'Recall':>8}{'Prec':>8}")
        for c, a, b, d in zip(CLASS_NAMES, iou, rec, prec):
            print(f'{c:<14}{a:8.4f}{b:8.4f}{d:8.4f}')
        FINISHED = True
'''))

LD.append(('code', r'''# ============================================================
# TEST predictions for the evaluation server (optional)
# One PNG per Test tile, same file name, pixel value = class id 0..6 (as in the official predict.py).
# CHECK the submission format on the current server before uploading (the README lists Codabench 13030):
# if it expects 1..7, add 1 to `pred` below.
# ============================================================
if PREDICT_TEST and FINISHED and 'model' in globals() and test_pairs:
    pred_dir = OUTPUT_DIR / f'{run_name}_test_pred'
    pred_dir.mkdir(exist_ok=True)
    test_loader = DataLoader(LoveDADataset(test_pairs, test_tf), batch_size=BATCH_SIZE,
                             shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    model.eval()
    with torch.no_grad():
        for imgs, idx in tqdm(test_loader, desc='test'):
            with torch.amp.autocast('cuda', dtype=AMP_DTYPE_T, enabled=USE_AMP):
                pred = model(imgs.to(DEVICE)).argmax(1).cpu().numpy().astype(np.uint8)
            for p, i in zip(pred, idx.tolist()):
                cv2.imwrite(str(pred_dir / Path(test_pairs[i][0]).name), p)
    zip_pred = OUTPUT_DIR / f'{run_name}_test_pred.zip'
    with zipfile.ZipFile(zip_pred, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(pred_dir.glob('*.png')):
            z.write(p, arcname=p.name)
    shutil.rmtree(pred_dir)
    print(f'{zip_pred.name}: {len(test_pairs)} predictions, {zip_pred.stat().st_size / 1e6:.0f} MB')
'''))

LD.append(('code', r'''# ============================================================
# DOWNLOAD — results JSON, training log and Test predictions (last.pth stays in outputs/ for RESUME_DIR)
# ============================================================
WORK_DIR = OUTPUT_DIR.parent
zip_path = WORK_DIR / f'{RUN}_results.zip'
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in OUTPUT_DIR.glob('*'):
        if p.suffix in ('.json', '.csv') or p.name.endswith('_test_pred.zip'):
            z.write(p, arcname=p.name)
print(f'{zip_path.name}: {zip_path.stat().st_size / 1e6:.1f} MB')
os.chdir(WORK_DIR)
try:
    from IPython.display import FileLink, display
    display(FileLink(zip_path.name))
except ImportError:
    print(zip_path)
'''))


def main():
    out_dir = ROOT / 'week10'
    out_dir.mkdir(exist_ok=True)
    for run_id, loss, seed in LOVEDA_RUNS:
        run = f'{run_id}_loveda_unetpp_{loss}_s{seed}'
        cells = list(LD)
        cells[1] = ('code', LD[1][1].format(run=run, loss=loss, seed=seed, resnet_dir=RESNET_DIR))
        title = (f'# {run}\nUNet++ (ResNet50) on LoveDA, loss `{loss}`, seed {seed}. Train on Train, evaluate the final '
                 'model on Val. Generated by `tools/build_loveda_notebooks.py`; edit the generator, not this notebook.')
        nb = nb_json([('markdown', title)] + cells)
        path = out_dir / f'{run}.ipynb'
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding='utf-8')
        print('wrote', path.relative_to(ROOT))


if __name__ == '__main__':
    main()
