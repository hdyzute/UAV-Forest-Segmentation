"""Read-only check: can every number in the result tables of paper/paper_skeleton.tex be traced to the saved
output of an archived notebook in legacy/?

For each table cell the source notebook is chosen from the experiment mapping (docs/experiments.md) and ALL
values the notebook printed for that quantity are collected (a notebook can print the test mIoU twice: in the
test cell and in the full-metrics cell). Status per cell:
  match        the paper value equals one printed value (to 4 decimals; 1 decimal for miss %)
  near         |difference| <= 0.0002 (rounding)
  MISMATCH     printed values exist, none equals the paper value
  NO OUTPUT    the notebook has no printed value for this quantity
Output: docs/audit/paper_traceability.csv and a console summary. Nothing is modified.
"""
import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEG = ROOT / 'legacy'
TEX = (ROOT / 'paper' / 'paper_skeleton.tex').read_text(encoding='utf-8')
MODELS = ['deeplabv3plus', 'segformer', 'unet', 'unetpp']          # column order of the paper tables
CLASSES = ['Sky', 'Deciduous_trees', 'Coniferous_trees', 'Fallen_trees', 'Dirt_ground',
           'Ground_vegetation', 'Rocks', 'Building', 'Fence', 'Car']

SOURCE = {   # (regime, model, paper exp) -> notebook (relative to legacy/)
    ('sunny', 'deeplabv3plus', 2): 'sunny/deeplabv3plus/exp2/deeplabv3plus-exp2-sunny.ipynb',
    ('sunny', 'deeplabv3plus', 4): 'sunny/deeplabv3plus/exp4/deeplabv3plus-exp4-sunny.ipynb',
    ('sunny', 'segformer', 2): 'sunny/segformer/exp2/segformer-exp2-sunny.ipynb',
    ('sunny', 'segformer', 4): 'sunny/segformer/exp4/segformer-exp4-sunny.ipynb',
    ('sunny', 'unet', 2): 'sunny/unet/exp2/unet-exp2-sunny.ipynb',
    ('sunny', 'unet', 4): 'sunny/unet/exp4/unet-exp4-sunny.ipynb',
    ('sunny', 'unetpp', 2): 'sunny/unetpp/exp2/CEWithWeightsLoss.ipynb',
    ('sunny', 'unetpp', 4): 'sunny/unetpp/exp4/seed123/unetpp-addaptive-123.ipynb',
    ('overcast', 'deeplabv3plus', 2): 'overcast/deeplabv3plus/exp2/deeplabv3-exp2-overcast.ipynb',
    ('overcast', 'deeplabv3plus', 4): 'overcast/deeplabv3plus/exp4/deeplabv3-exp4-overcast.ipynb',
    ('overcast', 'segformer', 2): 'overcast/segformer/exp2/segformer-exp2-overcast.ipynb',
    ('overcast', 'segformer', 4): 'overcast/segformer/exp4/segformer-exp4-overcast.ipynb',
    ('overcast', 'unet', 2): 'overcast/unet/exp2/unet-exp2-overcast.ipynb',
    ('overcast', 'unet', 4): 'overcast/unet/exp4/unet-exp4-overcast.ipynb',
    ('overcast', 'unetpp', 2): 'overcast/unetpp/exp2/unetpp-exp2-overcast.ipynb',
    ('overcast', 'unetpp', 4): 'overcast/unetpp/exp4/unetpp-exp4-overcast.ipynb',
    ('combined', 'deeplabv3plus', 2): 'combined/deeplabv3plus/exp1/deeplabv3plus-exp2.ipynb',
    ('combined', 'deeplabv3plus', 4): 'combined/deeplabv3plus/exp4/deeplabv3plus-exp4-s123.ipynb',
    ('combined', 'segformer', 2): 'combined/segformer/exp1/segformer-exp1.ipynb',
    ('combined', 'segformer', 4): 'combined/segformer/exp4/segformer-exp4-s123.ipynb',
    ('combined', 'unet', 2): 'combined/unet/exp1/unet-exp1.ipynb',
    ('combined', 'unet', 4): 'combined/unet/exp4/unet-exp4-seed123.ipynb',
    ('combined', 'unetpp', 2): 'combined/unetpp/exp1/unetpp-exp1.ipynb',
    ('combined', 'unetpp', 4): 'combined/unetpp/exp4/unetpp-exp4-s123.ipynb',
    ('combined', 'unetpp', 3): 'combined/unetpp/exp3/unetpp-exp3-s123.ipynb',
    ('sunny', 'unetpp', '4-s2025'): 'sunny/unetpp/exp4/seed2025/unetpp-addaptive-2025.ipynb',
    ('sunny', 'unetpp', '4-s42'): 'sunny/unetpp/exp4/seed42/unetpp-addaptive-42.ipynb',
}

_cache = {}


def output(rel):
    if rel not in _cache:
        nb = json.loads((LEG / rel).read_text(encoding='utf-8'))
        _cache[rel] = '\n'.join(''.join(o.get('text', [])) for c in nb['cells'] if c['cell_type'] == 'code'
                                for o in c.get('outputs', []) if 'text' in o)
    return _cache[rel]


def printed(rel, quantity):
    """All values the notebook printed for a quantity: 'miou', 'iou:<Class>', 'recall:<Class>'."""
    o = output(rel)
    if quantity == 'miou':
        vals = (re.findall(r'mIoU \(10 classes\)\s+([0-9.]+)', o) + re.findall(r'^\s*mIoU\s+([0-9.]+)\s*$', o, re.M)
                + re.findall(r'MEAN IoU \(OVERALL\):\s*([0-9.]+)', o)                      # sunny UNet++ notebooks
                + [f'{float(v) / 100:.4f}' for v in re.findall(r'Overall mIoU[^:\n]*:\s*([0-9.]+)%', o)])   # WildUAV, in %
    elif quantity.startswith('iou:'):
        n = quantity[4:]
        blocks = re.findall(r'K[ẾE]T QU[ẢA] TEST SET(.*?)mIoU \(10 classes\)', o, re.S)
        vals = [m.group(1) for b in blocks for m in [re.search(rf'^\s*{n}\s+([0-9.]+)', b, re.M)] if m]
    else:
        n = quantity[7:]
        vals = re.findall(rf'\]\s*{n}\s*\n(?:.*\n){{0,4}}?\s*Recall\s*:\s*([0-9.]+)', o)
    return sorted(set(vals))


def status(paper, vals, tol=0.0002):
    if not vals:
        return 'NO OUTPUT'
    if any(abs(float(v) - paper) < 5e-5 for v in vals):
        return 'match'
    if any(abs(float(v) - paper) <= tol for v in vals):
        return 'near'
    return 'MISMATCH'


def nums(line):
    return [float(x) for x in re.findall(r'(?<![\w.])([01]\.\d{4})', line)]


def table(label):
    s = TEX.index('\\label{' + label + '}')
    return TEX[s:TEX.index('\\end{table', s)]


rows = []


def add(table_name, cell, rel, quantity, paper):
    vals = printed(rel, quantity) if rel else []
    rows.append({'table': table_name, 'cell': cell, 'paper': f'{paper:.4f}', 'notebook': rel or '(none in repository)',
                 'quantity': quantity, 'printed': ' / '.join(vals), 'status': status(paper, vals) if rel else 'NO SOURCE'})


# Table: weather consistency (mIoU)
for line in table('tab:weather_consistency').splitlines():
    regime = {'Sunny-only': 'sunny', 'Overcast-only': 'overcast', 'Combined': 'combined'}.get(line.split('&')[0].strip())
    if regime:
        v = nums(line)
        for j, m in enumerate(MODELS):
            for k, exp in enumerate((2, 4)):
                add('weather_consistency', f'{regime} {m} Exp{exp}', SOURCE[(regime, m, exp)], 'miou', v[2 * j + k])

# Table: per-class IoU (combined regime)
labels = {'Sky': 'Sky', 'Deciduous': 'Deciduous_trees', 'Coniferous': 'Coniferous_trees', 'Fallen trees': 'Fallen_trees',
          'Dirt ground': 'Dirt_ground', 'Ground veg': 'Ground_vegetation', 'Rocks': 'Rocks', 'Building': 'Building',
          'Fence': 'Fence', 'Car': 'Car'}
for line in table('tab:per_class_iou').splitlines():
    cls = labels.get(line.split('&')[0].strip())
    if cls:
        v = nums(line)
        for j, m in enumerate(MODELS):
            for k, exp in enumerate((2, 4)):
                add('per_class_iou', f'{cls} {m} Exp{exp}', SOURCE[('combined', m, exp)], f'iou:{cls}', v[2 * j + k])

# Table: small-object recall (combined regime)
cls = None
for line in table('tab:small_object_tradeoff').splitlines():
    m_ = re.search(r'\{(Fallen trees|Fence|Car|Building)\}', line)
    if m_:
        cls = m_.group(1).replace(' ', '_')
    if 'Recall' in line and cls:
        v = nums(line)
        for j, m in enumerate(MODELS):
            for k, exp in enumerate((2, 4)):
                add('small_object_recall', f'{cls} {m} Exp{exp}', SOURCE[('combined', m, exp)], f'recall:{cls}', v[2 * j + k])

# Values stated in the text
add('text', 'sunny unetpp Exp4 seed 2025', SOURCE[('sunny', 'unetpp', '4-s2025')], 'miou', 0.8365)
add('text', 'sunny unetpp Exp4 seed 42', SOURCE[('sunny', 'unetpp', '4-s42')], 'miou', 0.8230)
add('text', 'combined unetpp Exp3 (fixed 1:1:1)', SOURCE[('combined', 'unetpp', 3)], 'miou', 0.8115)
add('wilduav_transfer', 'Real-only 88.4 / Pretrain+FT 88.6 (%)', 'wilduav_transfer/wilduav_transfer_learning.ipynb', 'miou', 0.886)

dst = ROOT / 'docs' / 'audit' / 'paper_traceability.csv'
dst.parent.mkdir(parents=True, exist_ok=True)
with open(dst, 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

for t in dict.fromkeys(r['table'] for r in rows):
    c = Counter(r['status'] for r in rows if r['table'] == t)
    print(f'{t:22s} ' + ', '.join(f'{k}: {v}' for k, v in sorted(c.items())))
print('\nNot traceable:')
for r in rows:
    if r['status'] not in ('match', 'near'):
        print(f"  [{r['status']}] {r['table']}: {r['cell']} paper={r['paper']} printed={r['printed'] or '-'}  ({r['notebook']})")
print(f'\n{len(rows)} cells -> {dst}')
