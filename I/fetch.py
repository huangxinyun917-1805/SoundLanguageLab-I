"""Fetch the three pinned Zenodo archives for I0. No extraction."""
from pathlib import Path
from urllib.request import urlopen
from hashlib import md5
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
FILES = {'data.zip':'066fdf153308b39603a0089eeec49cde',
         'stimKey.zip':'dcc354cb5ed378fc0689ad57d21fe94d',
         'sounds.zip':'7b7efd65a8eec36503a5f884fe5fe678'}

def check(name, download=False):
    path = DATA / name
    if not path.exists() and download:
        with urlopen('https://zenodo.org/records/11110480/files/'+name, timeout=120) as response:
            body = response.read()
        if md5(body).hexdigest() != FILES[name]:
            raise ValueError(name)
        path.write_bytes(body)
    if md5(path.read_bytes()).hexdigest() != FILES[name]:
        raise ValueError(f'Archive mismatch {name}')
    return path

if __name__ == '__main__':
    DATA.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        for path in pool.map(lambda name: check(name, True), FILES):
            print(path.name, path.stat().st_size)
