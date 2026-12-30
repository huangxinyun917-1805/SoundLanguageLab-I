"""Re-run in a temporary folder and independently check split 1 with augmented OLS."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from i4a import OUT, HERE, FIELDS, run, load, require


def read(folder,name):
    with (folder/name).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def check():
    with TemporaryDirectory() as tmp:
        run(Path(tmp))
        for name in ('features.csv','directions.csv','splits.csv','summary.csv'):
            old,new = read(OUT,name),read(Path(tmp),name)
            require(len(old)==len(new),name)
            for a,b in zip(old,new):
                require(a.keys()==b.keys(),name)
                for k in a:
                    if a[k]!=b[k]:
                        np.testing.assert_allclose(float(a[k]),float(b[k]),rtol=1e-8,atol=1e-10)
    results = read(OUT,'directions.csv')
    previous = read(HERE,'directions.csv')
    require(len(results)==len(previous)==200,'direction count')
    for r,s in zip(results,previous):
        for k in ('split','ntrain','ntest','liking_base_mae','spread_base_mae'):
            np.testing.assert_allclose(float(r[k]),float(s[k]),atol=1e-12,rtol=0)
    x,c,_,fold = load()
    z = np.array([[float(r[k]) for k in FIELDS] for r in read(OUT,'features.csv')])
    a,b = np.split(np.random.default_rng(42).permutation(41),[20])
    for result,(tr,te) in zip(results[:2],[(a,b),(b,a)]):
        for target,values in [('liking',lambda y:y.mean(0)),('spread',lambda y:y.std(0,ddof=1))]:
            y = values(x[tr])
            pred = np.full(243,np.nan)
            for f in range(1,10):
                train = fold!=f
                v = np.column_stack((np.eye(3)[c],z/z[train].std(0)))
                v -= v[train].mean(0)
                offset = y[train].mean()
                beta = np.linalg.lstsq(np.vstack((v[train],np.eye(13))),
                                       np.r_[y[train]-offset,np.zeros(13)],rcond=None)[0]
                pred[~train] = offset + v[~train]@beta
            np.testing.assert_allclose(abs(pred-values(x[te])).mean(),
                                       float(result[target+'_model_mae']),rtol=1e-10)
    print('OK: four tables, 200 matched baselines, split 1 both directions and targets')


if __name__=='__main__':
    check()
