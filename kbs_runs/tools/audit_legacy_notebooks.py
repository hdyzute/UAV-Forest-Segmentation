"""Read-only audit of the archived legacy notebooks (../../legacy).

For every notebook, extract from the CODE the experimental configuration (model, encoder, seed, epochs, patience,
lr, weight decay, loss class, split) and from the saved OUTPUTS what actually happened (GPU, epochs logged,
checkpoints loaded for resume / test, test mIoU and per-class IoU, best validation mIoU).
Nothing is modified. Output: a CSV (default ../../docs/audit/legacy_notebooks.csv) and a short console summary.

Usage:  python audit_legacy_notebooks.py [--csv PATH]
"""
import argparse
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEGACY = ROOT / 'legacy'
CLASSES = ['Sky', 'Deciduous_trees', 'Coniferous_trees', 'Fallen_trees', 'Dirt_ground',
           'Ground_vegetation', 'Rocks', 'Building', 'Fence', 'Car']


def first(pattern, text, flags=re.M, default=''):
    m = re.search(pattern, text, flags)
    return m.group(1).strip() if m else default


def all_(pattern, text, flags=re.M):
    return [m.strip() for m in re.findall(pattern, text, flags)]


def audit(path):
    nb = json.loads(path.read_text(encoding='utf-8'))
    code_cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
    src = '\n'.join(''.join(c['source']) for c in code_cells)
    out = '\n'.join(''.join(o.get('text', [])) for c in code_cells for o in c.get('outputs', []) if 'text' in o)
    # strip comments so commented-out alternatives are not picked up
    code = '\n'.join(l.split('#')[0] if not l.lstrip().startswith(('"', "'")) else l for l in src.splitlines())

    rel = path.relative_to(LEGACY).as_posix()
    parts = rel.split('/')
    losses = [l for l in all_(r'criterion\s*=\s*(\w+)\(', code) if l]
    epochs_logged = [int(e) for e in all_(r'Epoch (\d{3})\s*\|', out)]
    test_blocks = re.findall(r'K[ẾE]T QU[ẢA] TEST SET(.*?)mIoU \(10 classes\)\s+([0-9.]+)', out, re.S)
    test_miou = test_blocks[-1][1] if test_blocks else ''
    per_class = {}
    if test_blocks:
        for n in CLASSES:
            m = re.search(rf'{n}\s+([0-9.]+)', test_blocks[-1][0])
            per_class[n] = m.group(1) if m else ''
    resume_from = all_(r'Loading checkpoint:\s*(\S+)', out) + all_(r"^\s*RESUME_(?:CKPT|PATH|FROM)\s*=\s*['\"]([^'\"]+)", code)
    test_ckpt = all_(r"^\s*BEST_CKPT\w*\s*=\s*['\"]?([^'\"\n]+)", code)
    best_val = all_(r'Best val mIoU:\s*([0-9.]+)', out) or all_(r'BEST[^\n]*?mIoU[^\n]*?([0-9]\.[0-9]{4})', out)
    exec_counts = [c.get('execution_count') for c in code_cells]
    return {
        'notebook': rel,
        'regime': parts[0], 'folder_model': parts[1] if len(parts) > 2 else '', 'folder_exp': parts[2] if len(parts) > 3 else '',
        'MODEL_NAME': first(r"^\s*MODEL_NAME\s*=\s*['\"]([\w+]+)", code),
        'ENCODER': first(r"^\s*ENCODER\s*=\s*['\"]([\w-]+)", code),
        'SEED': first(r'^\s*SEED\s*=\s*(\d+)', code),
        'EPOCHS': first(r'^\s*(?:EPOCHS|NUM_EPOCHS)\s*=\s*(\d+)', code),
        'PATIENCE': first(r'^\s*(?:PATIENCE|EARLY_STOP\w*)\s*=\s*(\d+)', code),
        'lr': first(r'\blr\s*=\s*([0-9.e-]+)', code),
        'weight_decay': ';'.join(sorted(set(all_(r'weight_decay\s*=\s*([0-9.e-]+)', code)))),
        'loss_class': ';'.join(dict.fromkeys(losses)),
        'class_weights': 'computed' if 'compute_class_weights(' in code else ('hard-coded' if 'class_weights' in code else 'none'),
        'split_test': first(r"'test'\s*:\s*\[([^\]]*)\]", code).replace("'", '').replace(' ', ''),
        'gpu': first(r'GPU:\s*([^\n]+)', out),
        'n_code_cells': len(code_cells),
        'n_executed': sum(e is not None for e in exec_counts),
        'epochs_logged': f'{min(epochs_logged)}-{max(epochs_logged)}' if epochs_logged else '',
        'early_stop': 'yes' if re.search(r'EARLY STOP|Early stopping|early stop', out, re.I) else '',
        'resume_from': ' | '.join(dict.fromkeys(resume_from)),
        'test_ckpt': ' | '.join(dict.fromkeys(test_ckpt)),
        'loaded_ckpt_miou': ';'.join(all_(r'mIoU record:\s*([0-9.]+)', out)),
        'best_val_miou': best_val[-1] if best_val else '',
        'n_test_blocks': len(test_blocks),
        'test_miou': test_miou,
        **{f'iou_{n}': per_class.get(n, '') for n in CLASSES},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default=str(ROOT / 'docs' / 'audit' / 'legacy_notebooks.csv'))
    args = ap.parse_args()
    rows = [audit(p) for p in sorted(LEGACY.rglob('*.ipynb'))]
    dst = Path(args.csv); dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['notebook']:62s} seed={r['SEED']:>4} ep={r['EPOCHS']:>3} wd={r['weight_decay']:<5} "
              f"loss={r['loss_class']:<22} logged={r['epochs_logged']:<6} test={r['test_miou']:<6} resume={'Y' if r['resume_from'] else '-'}")
    print(f'\n{len(rows)} notebooks -> {dst}')

    # Independent runs cannot share (train loss, val loss, val mIoU) at the same epoch.
    logs = {}
    for p in sorted(LEGACY.rglob('*.ipynb')):
        nb = json.loads(p.read_text(encoding='utf-8'))
        out = '\n'.join(''.join(o.get('text', [])) for c in nb['cells'] if c['cell_type'] == 'code'
                        for o in c.get('outputs', []) if 'text' in o)
        logs[p.relative_to(LEGACY).as_posix()] = {
            int(e): rec for e, *rec in re.findall(
                r'Epoch (\d{3})\s*\|\s*Train:\s*([-0-9.]+)\s*\|\s*Val:\s*([-0-9.]+)\s*\|\s*mIoU:\s*([0-9.]+)', out)}
    print('\nNotebooks sharing identical epoch records (not independent runs):')
    names = list(logs)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            same = [e for e in logs[a] if logs[b].get(e) == logs[a][e]]
            if same:
                print(f'  {a} == {b}: epochs {min(same)}-{max(same)} ({len(same)} identical)')


if __name__ == '__main__':
    main()
