"""Cache an external test set in the same format as the US8K originals cache.

    python src/build_external_cache.py --manifest ../data/external_us8k/manifest.csv \
                                       --cache cache --name external_us8k

Writes
    cache/{name}/orig.npy     float16 [N, 64, 173], like cache/orig/fold{k}.npy
    cache/{name}/index.csv    slice_file_name, classID, class, dataset, source_id, path, sha256
Rows are sorted by slice_file_name, as in the US8K index files. The front end is
src/audio.py unchanged (load -> fix_4s -> logmel). Each WAV is checked against its
SHA-256 from the manifest. Never augmented; for final evaluation only.
"""
import argparse
import csv
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audio import fix_4s, load, logmel   # noqa: E402

COLUMNS = ['slice_file_name', 'classID', 'class', 'dataset', 'source_id', 'path', 'sha256']


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--manifest', required=True)
    p.add_argument('--cache', required=True)
    p.add_argument('--name', default='external_us8k')
    a = p.parse_args(argv)

    root = Path(a.manifest).parent
    with open(a.manifest, newline='') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r['slice_file_name'] = Path(r['path']).name
    rows.sort(key=lambda r: r['slice_file_name'])
    if len({r['slice_file_name'] for r in rows}) != len(rows):
        raise ValueError('file names are not unique')

    x = np.empty((len(rows), 64, 173), dtype=np.float16)
    for i, r in enumerate(rows):
        wav = root / r['path']
        if sha256(wav) != r['sha256']:
            raise ValueError(f'{wav}: SHA-256 differs from the manifest')
        x[i] = logmel(fix_4s(load(wav)))

    out = Path(a.cache) / a.name
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / 'orig.tmp.npy'
    np.save(tmp, x)
    os.replace(tmp, out / 'orig.npy')
    with open(out / 'index.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {out / "orig.npy"} {x.shape} {x.dtype}, range [{x.min()}, {x.max()}] dB, '
          f'and {out / "index.csv"} ({len(rows)} rows)')


if __name__ == '__main__':
    main()
