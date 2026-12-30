"""Freeze I1 groups before fitting. Only the resulting fold is transferred."""
import csv
from audit import ROOT, rows, coords, FOLD, require
out = ROOT/'runs'/'04'
out.mkdir(parents=True,exist_ok=True)
folds = {coords(r):int(FOLD[int(r['stimNum'])-1])+1 for r in rows('stimKey.zip','exp1_stimKey_pleasantness.csv')}
require(len(folds)==81 and all(list(folds.values()).count(i)==9 for i in range(1,10)),'fold size')
with (out/'folds.csv').open('w',newline='') as fp:
    writer = csv.writer(fp)
    writer.writerow(['pc1','pc2','fold'])
    writer.writerows([*k,folds[k]] for k in sorted(folds))
