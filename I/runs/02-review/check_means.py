"""Check published experiment 1 pleasantness means using the local archive."""
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from audit import rows, require

data = rows('data.zip', 'data/exp1_pleasantness.csv')
require(len(data) == 9963, 'Unexpected row count')
for space, n, expected in [('inner', 45, (3.58, 3.50, 3.41)),
                            ('outer', 36, (3.17, 2.97, 3.00))]:
    for condition, target in zip(('congruent', 'incongruent', 'fixed'), expected):
        block = [r for r in data if r['space'] == space and r['condition'] == condition]
        listeners = {r['participant'] for r in block}
        require(len(listeners) == 41 and len(block) == 41*n, 'Unexpected cell size')
        scores = [[float(r['score']) for r in block if r['participant'] == i] for i in listeners]
        require(all(len(s) == n for s in scores), 'Unbalanced cell')
        value = mean(map(mean, scores))
        print(space, condition, len(block), f'{value:.4f}', target)
        require(round(value, 2) == target, 'Published mean mismatch')
