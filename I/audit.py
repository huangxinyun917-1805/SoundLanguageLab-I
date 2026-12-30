"""I0. Validate all joins, decoded samples and rating cells."""
import csv, hashlib, io, wave, zipfile
import numpy as np
from fetch import ROOT, check

CONDS = ('congruent','fixed','incongruent')
OUT = ROOT/'runs'/'01'
GROUP = np.tile(np.arange(1,82),3)
FOLD = np.tile(np.random.default_rng(42).permutation(81)%9,3)

def require(ok, label):
    if not ok:
        raise ValueError(label)

def rows(file, member):
    with zipfile.ZipFile(check(file)) as z:
        return list(csv.DictReader(io.StringIO(z.read(member).decode('utf-8-sig'))))

def coords(r):
    return float(r['pc1']), float(r['pc2'])

def audit():
    key = rows('stimKey.zip','exp1_stimKey_pleasantness.csv')
    mapping = {coords(r):int(r['stimNum']) for r in key}
    require(len(key)==len(mapping)==81 and set(mapping.values())==set(GROUP),'stimulus map')
    X = np.full((41,243), np.nan)
    f = np.zeros(243)
    ratings = rows('data.zip','data/exp1_pleasantness.csv')
    for r in ratings:
        i = int(r['participant'])-1
        j = 81*CONDS.index(r['condition'])+mapping[coords(r)]-1
        pitch, score = float(r['f0']), float(r['score'])
        require(0<=i<41 and np.isnan(X[i,j]) and 1<=score<=6,'rating')
        require(0<pitch<22050 and f[j] in (0,pitch),'pitch')
        X[i,j], f[j] = score,pitch
    require(np.isfinite(X).all(),'missing cells')
    digests, records = set(), []
    with zipfile.ZipFile(check('sounds.zip')) as z:
        names = [n for n in z.namelist() if '/exp1/pleasantness/' in n and n.endswith('.wav')]
        require(len(names)==len(set(names))==243,'WAV inventory')
        for j,g in enumerate(GROUP):
            c = CONDS[j//81]
            name = f'sounds/exp1/pleasantness/{c}F0/{c}F0_{g}.wav'
            with wave.open(io.BytesIO(z.read(name))) as w:
                require(w.getparams()[:3]==(1,2,44100),name)
                pcm = w.readframes(w.getnframes())
                require(len(pcm)==w.getnframes()*2 and abs(w.getnframes()-22050)<=1,name)
            digest = hashlib.sha256(pcm).hexdigest()
            digests.add(digest)
            y = np.frombuffer(pcm,dtype='<i2')
            # Dominant peak may be a harmonic. Test compatibility, not unique F0.
            spectrum = abs(np.fft.rfft(y*np.hanning(len(y)),n=88200))
            peak = spectrum.argmax()/2
            require(peak>0,name)
            error = abs(peak-max(1,round(peak/f[j]))*f[j])
            records.append([c,g,FOLD[j]+1,name,len(y),digest,f[j],peak,round(error,4),
                            len(X),X[:,j].mean(),X[:,j].std(ddof=1)])
    require(len(digests)==243,'duplicate PCM')
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'inventory.csv').open('w',newline='',encoding='utf8') as fp:
        out = csv.writer(fp)
        out.writerow('condition stimNum fold member frames pcm_sha256 f0_hz peak_hz harmonic_error_hz n mean sd'.split())
        out.writerows(records)
    print('I0',X.shape,len(ratings),len(digests),'frames',set(r[4] for r in records))
    for i,c in enumerate(CONDS):
        p = f[81*i:81*(i+1)]
        err = np.array([r[8] for r in records if r[0]==c])
        print(c,len(set(p)),p.min(),p.max(),'peak error max',err.max(),'over 2 Hz',sum(err>2))
    return X,f

if __name__=='__main__':
    audit()
