"""Locked B model. Run with --out for a separate offline replication."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from audit import ROOT, rows, coords, CONDS, require

HERE = ROOT/'runs'/'04'
TARGETS = ('liking','spread')
METRICS = ('base_mae','model_mae','gain','fixed_rho')
HEADER = [t+'_'+m for t in TARGETS for m in METRICS]+['difference']

def save(path,fields,data):
    with path.open('w',encoding='utf8',newline='') as f:
        w = csv.writer(f)
        w.writerow(fields)
        w.writerows(data)

def load():
    with (HERE/'folds.csv').open() as f:
        mapping = {coords(r):int(r['fold']) for r in csv.DictReader(f)}
    keys = sorted(mapping)
    require(len(keys)==81 and set(mapping.values())==set(range(1,10)),'fold map')
    c = np.repeat(np.arange(3),81)
    p,q = np.tile(np.asarray(keys),(3,1)).T
    features = np.column_stack([p,q,p*p,q*q,p*q])
    folds = np.tile([mapping[k] for k in keys],3)
    x = np.full((41,243),np.nan)
    for r in rows('data.zip','data/exp1_pleasantness.csv'):
        i = int(r['participant'])-1
        j = 81*CONDS.index(r['condition'])+keys.index(coords(r))
        require(0<=i<41 and np.isnan(x[i,j]),'cell')
        x[i,j] = float(r['score'])
    require(((x>=1)&(x<=6)).all(),'missing or invalid')
    return x,c,features,folds

def predictions(y,c,features,folds):
    base,model = np.empty_like(y),np.empty_like(y)
    count = np.zeros(len(y),int)
    for fold in range(1,10):
        t = folds==fold
        require(t.sum()==27 and np.all(t.reshape(3,81)==t[:81]),'coordinate overlap')
        count[t]+=1
        z = (features-features[~t].mean(0))/features[~t].std(0)
        d = np.column_stack([np.ones(len(c)),np.eye(3)[c],z])
        a = d[~t]
        penalty = np.eye(d.shape[1])
        penalty[0,0] = 0
        beta = np.linalg.solve(a.T@a+penalty,a.T@y[~t])
        model[t] = d[t]@beta
        for k in range(3):
            base[t&(c==k)] = y[~t&(c==k)].mean(0)
    require((count==1).all(),'coverage')
    return base,model

def metrics(train,test,c,features,folds):
    def labels(x):
        return np.column_stack([x.mean(0),x.std(0,ddof=1)])
    base,model = predictions(labels(train),c,features,folds)
    truth = labels(test)
    result = []
    for j in range(2):
        b = abs(base[:,j]-truth[:,j]).mean()
        m = abs(model[:,j]-truth[:,j]).mean()
        p = model[c==1,j]
        t = truth[c==1,j]
        rho = spearmanr(p,t).statistic if np.ptp(p) and np.ptp(t) else np.nan
        result += [b,m,1-m/b if b else np.nan,rho]
    return np.array(result+[result[2]-result[6]])

def run(out):
    out.mkdir(parents=True,exist_ok=True)
    x,c,z,folds = load()
    rng = np.random.default_rng(42)
    log,means = [],[]
    for step in range(1,101):
        a,b = np.split(rng.permutation(41),[20])
        require(not set(a)&set(b) and len(set(a)|set(b))==41,'listener overlap')
        pair = []
        for i,j in ((a,b),(b,a)):
            v = metrics(x[i],x[j],c,z,folds)
            log.append([step,len(i),len(j),*v])
            pair.append(v)
        means.append(np.mean(pair,axis=0))
    save(out/'directions.csv',['split','ntrain','ntest',*HEADER],log)
    save(out/'splits.csv',['split',*HEADER],[[i+1,*v] for i,v in enumerate(means)])
    summary = []
    for k,v in zip(HEADER,np.array(means).T):
        ok = np.isfinite(v)
        q = np.quantile(v[ok],[.05,.5,.95]) if ok.any() else [np.nan]*3
        summary.append([k,*q,int((~ok).sum()),int((v>0).sum())])
        print(k,np.round(q,5),'invalid',sum(~ok),'positive',sum(v>0))
    save(out/'summary.csv',['metric','p05','median','p95','undefined','positive'],summary)

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=HERE)
    run(parser.parse_args().out)
