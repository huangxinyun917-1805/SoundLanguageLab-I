"""I4A. Verified WAV features, same splits and estimator as I4B."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import wave
import zipfile

import numpy as np
from audit import CONDS, coords, require, rows
from fetch import check
from i4 import HERE, HEADER, load, metrics, save

OUT = HERE.parent / '04a'
MAP = HERE.parent / '03' / 'verified_map.csv'
FIELDS = [k + '_' + s for k in ('rms','centroid_hz','bandwidth_hz','flatness','zcr')
          for s in ('mean','sd')]


def features(data):
    with wave.open(io.BytesIO(data)) as w:
        require(w.getparams()[:4] == (1,2,44100,22051), 'unexpected WAV format')
        x = np.frombuffer(w.readframes(22051),dtype='<i2') / 32768.
    frames = np.lib.stride_tricks.sliding_window_view(x,2048)[::512]
    require(frames.shape == (40,2048), 'frame count')
    mag = np.abs(np.fft.rfft(frames * np.hanning(2049)[:-1]))
    freq = np.fft.rfftfreq(2048,1/44100)
    require(np.all(mag.sum(1)>0), 'silent frame')
    weights = mag / mag.sum(1,keepdims=True)
    center = weights @ freq
    width = np.sqrt((weights * (freq-center[:,None])**2).sum(1))
    a = np.maximum(mag,1e-12)
    flat = np.exp(np.log(a).mean(1)) / a.mean(1)
    rms = np.sqrt((frames**2).mean(1))
    zcr = np.diff(np.signbit(frames),axis=1).mean(1)
    return [v for f in (rms,center,width,flat,zcr) for v in (f.mean(),f.std())]


def design(out, folds):
    key = {coords(r):int(r['stimNum']) for r in
           rows('stimKey.zip','exp1_stimKey_pleasantness.csv')}
    with MAP.open(encoding='utf8') as f:
        items = list(csv.DictReader(f))
    lookup = {(r['condition'],int(r['rating_key'])):r for r in items}
    require(len(key)==81 and len(lookup)==len(items)==len(set(r['sha256'] for r in items))==243,
            'nonunique stimulus')
    table = []
    with zipfile.ZipFile(check('sounds.zip')) as z:
        # i4.load orders labels by condition, then sorted coordinate, not WAV number.
        for c in CONDS:
            for xy in sorted(key):
                r = lookup[c,key[xy]]
                data = z.read(r['member'])
                require(hashlib.sha256(data).hexdigest()==r['sha256'], 'WAV mismatch')
                fold = int(r['fold'])
                require(fold==folds[len(table)], 'fold mismatch')
                table.append([c,key[xy],int(r['wav_number']),fold,*features(data)])
    save(out/'features.csv',['condition','rating_key','wav_number','fold',*FIELDS],table)
    return np.array([r[4:] for r in table])


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    x,c,_,folds = load()
    z = design(out,folds)
    require(z.shape==(243,10) and np.isfinite(z).all() and CONDS[1]=='fixed','design')
    rng = np.random.default_rng(42)
    log, means = [], []
    for step in range(1,101):
        a,b = np.split(rng.permutation(41),[20])
        require(not set(a)&set(b) and len(set(a)|set(b))==41,'listener overlap')
        pair = []
        for train,test in ((a,b),(b,a)):
            v = metrics(x[train],x[test],c,z,folds)
            log.append([step,len(train),len(test),*v])
            pair.append(v)
        means.append(np.mean(pair,axis=0))
    save(out/'directions.csv',['split','ntrain','ntest',*HEADER],log)
    save(out/'splits.csv',['split',*HEADER],[[i+1,*v] for i,v in enumerate(means)])
    summary = []
    for name,v in zip(HEADER,np.array(means).T):
        ok = np.isfinite(v)
        q = np.quantile(v[ok],[.05,.5,.95]) if ok.any() else [np.nan]*3
        summary.append([name,*q,int((~ok).sum()),int((v>0).sum())])
    save(out/'summary.csv',['metric','p05','median','p95','undefined','positive'],summary)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=OUT)
    run(parser.parse_args().out)
