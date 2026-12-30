"""Offline checks. --replay also requires the cached data and scientific stack."""
import argparse
from pathlib import Path
import csv
from collections import Counter
import math
import tempfile
from statistics import mean

ROOT = Path(__file__).resolve().parent
R = ROOT/'runs'
P = R/'04'

def read(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))

def check(ok):
    if not ok:
        raise ValueError('verification failed')

def eq(a,b):
    check(math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-11))

def percentile(vals,p):
    v = sorted(vals)
    pos = (len(v)-1)*p
    i = int(pos)
    return v[i]+(v[i+1]-v[i])*(pos-i)

def verify():
    verified = read(R/'03'/'verified_map.csv')
    check(len(verified)==len(set(r['member'] for r in verified))==243)
    check(sum(r['rating_key']!=r['wav_number'] for r in verified)==108)
    check(len(set((r['condition'],r['rating_key']) for r in verified))==243)
    e = read(R/'03'/'evidence.csv')
    check(len(e)==len(set((r['condition'],r['direct_key']) for r in e))==243)
    check([sum(int(r[k]) for r in e) for k in ['direct_ok','alternate_ok']]==[172,243])
    folds = read(P/'folds.csv')
    check(len(set((r['pc1'],r['pc2']) for r in folds))==81)
    check(Counter(int(r['fold']) for r in folds)=={i:9 for i in range(1,10)})
    d,s,q = [read(P/(name+'.csv')) for name in ('directions','splits','summary')]
    check((len(d),len(s),len(q))==(200,100,9))
    for j,row in enumerate(s):
        a,b = d[2*j:2*j+2]
        check(row['split']==a['split']==b['split']==str(j+1))
        check([(r['ntrain'],r['ntest']) for r in (a,b)]==[('20','21'),('21','20')])
        for r in (a,b):
            for t in ['liking','spread']:
                eq(r[t+'_gain'],1-float(r[t+'_model_mae'])/float(r[t+'_base_mae']))
            eq(r['difference'],float(r['liking_gain'])-float(r['spread_gain']))
        for k in set(row)-{'split'}:
            eq(row[k],mean([float(a[k]),float(b[k])]))
    for r in q:
        v = [float(a[r['metric']]) for a in s]
        for key,p in [('p05',.05),('median',.5),('p95',.95)]:
            eq(r[key],percentile(v,p))
        check(r['undefined']=='0' and int(r['positive'])==sum(a>0 for a in v))
    print('Offline checks passed: audit, folds, 200 directions, 100 splits, 9 metrics')

def replay():
    import numpy as np
    import i4
    import audit
    with tempfile.TemporaryDirectory(dir=ROOT/'data') as temp:
        path = Path(temp)
        i4.run(path)
        for name in ['directions','splits','summary']:
            a,b = [read(p/(name+'.csv')) for p in [P,path]]
            check(len(a)==len(b))
            for x,y in zip(a,b):
                for k in x:
                    if k=='metric':
                        check(x[k]==y[k])
                    else:
                        eq(x[k],y[k])
    x,c,z,f = i4.load()
    keys = {audit.coords(r):int(r['stimNum']) for r in audit.rows('stimKey.zip','exp1_stimKey_pleasantness.csv')}
    np.testing.assert_array_equal(f[:81],[audit.FOLD[keys[k]-1]+1 for k in sorted(keys)])
    ids = np.random.default_rng(42).permutation(41)[:20]
    y = np.stack([x[ids].mean(0),x[ids].std(0,ddof=1)],axis=1)
    base,pred = i4.predictions(y,c,z,f)
    for k in range(1,10):
        t = f==k
        dz = (z-z[~t].mean(0))/z[~t].std(0)
        a = np.column_stack([np.eye(3)[c],dz])
        a -= a[~t].mean(0)
        m = y[~t].mean(0)
        beta = np.linalg.lstsq(np.vstack([a[~t],np.eye(8)]),
                               np.vstack([y[~t]-m,np.zeros((8,2))]),rcond=None)[0]
        np.testing.assert_allclose(pred[t],m+a[t]@beta,atol=1e-10,rtol=0)
        for i in np.where(t)[0]:
            np.testing.assert_allclose(base[i],y[~t&(c==c[i])].mean(0),atol=1e-10)
    print('Fresh output matched. I1 folds and independent augmented least squares check passed.')

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--replay',action='store_true')
    verify()
    if parser.parse_args().replay:
        replay()
