"""Round 02. All joins use table coordinates only. No waveform or stimulus key."""
import csv
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from audit import CONDS, rows, coords, require

OUT = Path(__file__).parent/'runs'/'02'
SEED = 20261230
EDGES = [110,220,440,880]

def load():
    data = rows('data.zip','data/exp1_pleasantness.csv')
    keys = sorted(set(map(coords,data)))
    require(len(keys)==81 and len(data)==9963,'size')
    X = np.full((41,3,81), np.nan)
    F = np.zeros((3,81))
    for r in data:
        i = int(r['participant'])-1
        c,j = CONDS.index(r['condition']),keys.index(coords(r))
        y,f = float(r['score']),float(r['f0'])
        require(0<=i<41 and 1<=y<=6 and np.isnan(X[i,c,j]),'score')
        require(F[c,j] in (0,f) and 0<f<22050,'pitch')
        F[c,j], X[i,c,j] = f,y
    require(np.isfinite(X).all() and np.unique(F[1]).size==1,'incomplete')
    return X,F

def write(name,header,lines):
    with (OUT/(name+'.csv')).open('w',newline='',encoding='utf8') as fp:
        w = csv.writer(fp)
        w.writerow(header.split())
        w.writerows(lines)

def pairgap(x):
    n = len(x)
    w = 2*(2*np.arange(n)-n+1)/(n*(n-1))
    return np.tensordot(w,np.sort(x,axis=0),axes=1)

def standardized(x):
    return (x-x.mean((1,2),keepdims=True))/x.std((1,2),ddof=1,keepdims=True)

def contrast(s,m,f):
    # First axis is condition. Exclude fixed from every pitch comparison.
    result = {}
    for key,idx in [('all',[0,2]),('matched',[0]),('mismatched',[2])]:
        v,p = s[idx],f[idx]
        result[key] = v[p>=440].mean()-v[p<220].mean()
    band = np.digitize(f[[0,2]],EDGES)
    val = s[[0,2]]
    for k in range(5):
        result['band'+str(k)] = val[band==k].mean()-val[band!=k].mean()
    p = np.log2(f/294)
    mid = ((f[[0,2]]>=110)&(f[[0,2]]<880)).all(0)
    def diff(x):
        return x[2]-x[0]
    # Under a quadratic trend b is the local slope at 294 Hz.
    design = np.column_stack([np.ones(81),diff(p),diff(p*p),diff(m),diff((m-3.5)**2)])
    for key,mask,width in [('paired',np.ones(81,bool),3),('adjusted',np.ones(81,bool),5),
                           ('middle',mid,5)]:
        beta,_,rank,_ = np.linalg.lstsq(design[mask,:width],diff(s)[mask],rcond=None)
        require(rank==width,'rank deficient')
        result[key] = beta[1]
        result[key+'_squared'] = beta[2]
    return result

def bootstrap(X,F):
    rng = np.random.default_rng(SEED)
    s,m = X.std(0,ddof=1),X.mean(0)
    base = contrast(s,m,F)
    boot = []
    for _ in range(3000):
        x = X[rng.integers(41,size=41)]
        ids = rng.integers(81,size=81)
        boot.append(list(contrast(x.std(0,ddof=1)[:,ids],x.mean(0)[:,ids],F[:,ids]).values()))
    b = np.asarray(boot)
    require(np.isfinite(b).all(),'empty bootstrap stratum')
    result = np.array(list(base.values()))
    lo,hi = np.quantile(b,[.025,.975],axis=0)
    # Max absolute standardized deviation across the five pre-specified contrasts.
    sd = b[:,3:8].std(0,ddof=1)
    radius = np.quantile(np.max(abs((b[:,3:8]-result[3:8])/sd),axis=1),.95)*sd
    lo[3:8],hi[3:8] = result[3:8]-radius,result[3:8]+radius
    z = standardized(X)
    gap = contrast(pairgap(X),m,F)
    std = contrast(z.std(0,ddof=1),z.mean(0),F)
    write('contrasts','term estimate low high gap standardized',
          zip(base,result,lo,hi,gap.values(),std.values()))
    write('bootstrap',' '.join(base),b)

def split_check(X,F):
    rng = np.random.default_rng(SEED)
    B = np.digitize(F[[0,2]],EDGES)
    Z = standardized(X)
    def half(idx):
        x = X[idx]
        sd = x.std(0,ddof=1)
        bands = np.array([sd[[0,2]][B==k].mean() for k in range(5)])
        m,s = x[:,1].mean(0),sd[1]
        D = np.column_stack([np.ones(81),m,m*m])
        adj = s-D@np.linalg.lstsq(D,s,rcond=None)[0]
        return bands,np.stack([m,s,adj,Z[idx,1].std(0,ddof=1),pairgap(x[:,1])])
    def test(a,b):
        order = np.argsort(a.round(9),axis=1,kind='stable')
        held = np.take_along_axis(b,order,axis=1)
        return held[:,-16:].mean(1)-held[:,:16].mean(1)
    results = []
    for _ in range(1000):
        (u,a),(v,b) = [half(ids) for ids in np.array_split(rng.permutation(41),2)]
        r,t = [rankdata(h.round(9),axis=1)-41 for h in (a,b)]
        rho = (r*t).sum(1)/np.sqrt((r*r).sum(1)*(t*t).sum(1))
        results.append([u.argmin(),v.argmin(),*(rho),*((test(a,b)+test(b,a))/2)])
    names = ['mean','sd','adjusted','standardized','gap']
    header = [p+k for p in ['rho_','held_'] for k in names]
    write('splits','min_a min_b '+' '.join(header),results)
    arr = np.array(results)
    write('fixed_splits','measure p05 median p95',
          zip(header,*np.quantile(arr[:,2:],[.05,.5,.95],axis=0)))
    return arr[:,:2].astype(int)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    X,F = load()
    bootstrap(X,F)
    winners = split_check(X,F)
    B = np.digitize(F[[0,2]],EDGES)
    s,m = X.std(0,ddof=1),X.mean(0)
    lines = []
    for k in range(5):
        mask = B==k
        lines.append([k,mask.sum(),*mask.sum(1),m[[0,2]][mask].mean(),s[[0,2]][mask].mean(),
                      *[s[c][mask[i]].mean() for i,c in enumerate([0,2])],
                      (winners==k).sum(),np.all(winners==k,axis=1).sum()])
    write('bands','band n matched mismatched mean sd match_sd mismatch_sd half_wins both_win',lines)
    write('fixed','measure p10 median p90',zip(['mean','sd'],*np.quantile([m[1],s[1]],[.1,.5,.9],axis=1)))
    print('low high',*[s[[0,2]][i].mean() for i in [B<2,B>2]])
    for name in ['bands','contrasts','fixed','fixed_splits']:
        print((OUT/(name+'.csv')).read_text())

if __name__=='__main__':
    main()
