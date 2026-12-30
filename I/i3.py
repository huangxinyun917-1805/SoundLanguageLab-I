"""Audit Zenodo Experiment 1 against the authors' pinned Testable logs."""
import csv
import hashlib
import io
import json
import re
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from fetch import DATA, check

REV = "254cf225ec15446b8ad7b06a76eb27f55617b1f2"
REPO = "Music-Perception-and-Processing/congruency"
OUT = Path(__file__).parent / "runs/03"
COND = ("congruent", "incongruent", "fixed")
NAMES = [f"{c}F0_{n}" for c in COND for n in range(1,82)]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def blob(b):
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def download(url):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=25) as r:
                return r.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2)


def trials(item):
    b = download(f"https://raw.githubusercontent.com/{REPO}/{REV}/{item['path']}")
    require(blob(b) == item["sha"], "log version")
    lines = csv.reader(io.StringIO(b.decode("utf-8-sig")))
    header = next(r for r in lines if "stim1" in r and "response" in r)
    a, b = header.index("stim1"), header.index("response")
    values = {}
    for row in lines:
        if len(row) > max(a,b) and row[a] in NAMES:
            require(row[a] not in values, "duplicate trial")
            values[row[a]] = int(row[b])
    require(len(values) == 243, f"trial count {len(values)}")
    return [values[n] for n in NAMES]


def source():
    tree = DATA / "i3-tree.json"
    cache = DATA / f"i3-{REV}.npy"
    if "--fetch" in sys.argv:
        tree.write_bytes(download(f"https://api.github.com/repos/{REPO}/git/trees/{REV}?recursive=1"))
    meta = json.loads(tree.read_bytes())
    require(meta["sha"] == REV and not meta["truncated"], "repository version")
    files = {r["path"]:r["sha"] for r in meta["tree"]}
    logs = [r for r in meta["tree"] if re.fullmatch("data/original_responses/exp_1/[^/]+[.]csv",r["path"])]
    require(len(logs) == 41, "listener count")
    with zipfile.ZipFile(check("sounds.zip")) as z:
        for name in NAMES:
            tail = "/" + name.split("_")[0] + "/" + name + ".wav"
            wav = z.read("sounds/exp1/pleasantness" + tail)
            require(blob(wav) == files["sounds/exp1/sound_quality_rating" + tail], name)
    if "--fetch" in sys.argv:
        with ThreadPoolExecutor(5) as pool:
            np.save(cache, np.array(list(pool.map(trials, logs)),dtype=int))
    raw = np.load(cache,allow_pickle=False)
    require(raw.shape == (41,243) and raw.min() >= 1 and raw.max() <= 6, "raw scores")
    require(hashlib.sha256(raw.astype("u1").tobytes()).hexdigest() ==
            "08f398c4f679d4c3127e8f91240ce2db83cdaf370b03c9e2ac7254ea0f1eae0d", "cache")
    span = np.ptp(raw,axis=1,keepdims=True)
    require(np.all(span > 0), "constant listener")
    return 1 + 5 * (raw - raw.min(axis=1,keepdims=True)) / span


def unique(left, right):
    same = np.all(np.abs(left[:,None,:] - right[None,:,:]) < 1e-7, axis=2)
    require(np.all(same.sum(1)==1) and np.all(same.sum(0)==1), "ambiguous link")
    return same.argmax(1)


def main():
    from audit import rows, coords, CONDS, FOLD
    raw = source()
    key = {coords(r):int(r["stimNum"]) for r in rows("stimKey.zip","exp1_stimKey_pleasantness.csv")}
    ratings = np.full_like(raw,np.nan)
    for r in rows("data.zip","data/exp1_pleasantness.csv"):
        i = int(r["participant"])-1
        j = 81*COND.index(r["condition"]) + key[coords(r)]-1
        require(np.isnan(ratings[i,j]), "duplicate")
        ratings[i,j] = float(r["score"])
    raw = raw[unique(np.sort(ratings),np.sort(raw))]
    link = unique(ratings.T,raw.T)
    # Independent reconstruction in each disjoint listener subset.
    for group in (slice(0,21),slice(21,None)):
        require(np.array_equal(unique(ratings[group].T,raw[group].T),link), "split mismatch")
    print("matched",ratings.size,"max error",np.abs(ratings-raw[:,link]).max())
    with (OUT.parent/"01/mapping_check.csv").open(encoding="utf8") as f:
        candidate = {(r["condition"],int(r["rating_key"])):int(r["candidate_wav_number"])
                     for r in csv.DictReader(f)}
    buf = io.StringIO()
    writer = csv.writer(buf,lineterminator="\n")
    writer.writerow(["condition","rating_key","wav_number","fold","member","sha256"])
    with zipfile.ZipFile(check("sounds.zip")) as z:
        for i,c in enumerate(CONDS):
            for n in range(1,82):
                idx = link[COND.index(c)*81+n-1]
                wav = int(idx%81)+1
                require(COND[idx//81]==c and wav==candidate[c,n], "candidate discrepancy")
                member = f"sounds/exp1/pleasantness/{c}F0/{NAMES[idx]}.wav"
                writer.writerow([c,n,wav,FOLD[81*i+n-1]+1,member,hashlib.sha256(z.read(member)).hexdigest()])
    OUT.mkdir(exist_ok=True)
    target = OUT/"verified_map.csv"
    if target.exists():
        require(target.read_text(encoding="utf8")==buf.getvalue(),"archived map differs")
    else:
        target.write_bytes(buf.getvalue().encode())
    print("verified",len(link),"changed",int((link!=np.arange(len(link))).sum()))


if __name__ == "__main__":
    main()
