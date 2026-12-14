"""Re-check the log-mel cache on the machine that will train (NumPy only, no GPU needed).

Run from the repository root after unzipping the cache:
    python src/check_cache.py                     # cache in ./cache
    python src/check_cache.py --cache D:/us8k/cache
    python src/check_cache.py --audio_root D:/UrbanSound8K   # also recompute 5 clips from WAVs

Checks per fold: index columns and sort order; classID agrees with the file name;
orig/pitch/stretch shapes, dtype and finite values; fold sizes equal the official ones;
row order: each clip's stretch-0.93 copy looks more like its own original than like
other clips (catches a shuffled or misaligned array); augmented copies differ from
the original (catches a copy that was never transformed).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from folds import FOLDS, SHAPE, label_from_name  # noqa: E402

OFFICIAL = {1: 873, 2: 888, 3: 925, 4: 990, 5: 936, 6: 823, 7: 838, 8: 806, 9: 816, 10: 837}
COLS = ['slice_file_name', 'classID', 'fsID', 'salience']


def finite(arr, chunk=256):
    return all(np.isfinite(np.asarray(arr[i:i + chunk], dtype=np.float32)).all()
               for i in range(0, len(arr), chunk))


def corr(a, b):
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def check_fold(cache, k, rng, n_probe=40):
    problems = []
    idx = pd.read_csv(os.path.join(cache, 'index', f'fold{k}.csv'))
    n = len(idx)
    if list(idx.columns) != COLS:
        problems.append(f'index columns {list(idx.columns)}')
    if not idx['slice_file_name'].is_monotonic_increasing:
        problems.append('index not sorted by slice_file_name')
    if (idx['classID'].to_numpy() != [label_from_name(s) for s in idx['slice_file_name']]).any():
        problems.append('classID disagrees with file names')
    if n != OFFICIAL[k]:
        problems.append(f'{n} rows, official fold size is {OFFICIAL[k]}')

    arrays = {}
    for kind, shape in [('orig', (n,) + SHAPE), ('pitch', (n, 4) + SHAPE),
                        ('stretch', (n, 4) + SHAPE)]:
        path = os.path.join(cache, kind, f'fold{k}.npy')
        if not os.path.exists(path):
            problems.append(f'{kind} MISSING')
            continue
        arr = np.load(path, mmap_mode='r')
        if arr.shape != shape:
            problems.append(f'{kind} shape {arr.shape}, expected {shape}')
            continue
        if arr.dtype != np.float16:
            problems.append(f'{kind} dtype {arr.dtype}')
        if not finite(arr):
            problems.append(f'{kind} has NaN or inf')
        arrays[kind] = arr

    if len(arrays) == 3:
        orig, pitch, stretch = arrays['orig'], arrays['pitch'], arrays['stretch']
        probe = rng.choice(n, size=min(n_probe, n), replace=False)
        # subtract the fold's average spectrogram, so shared structure does not count
        M = np.asarray(orig[np.sort(probe)], dtype=np.float32).mean(axis=0)
        own = [corr(orig[i] - M, stretch[i, 1] - M) for i in probe]   # rate 0.93
        other = [corr(orig[i] - M, stretch[(i + 1 + rng.integers(n - 1)) % n, 1] - M)
                 for i in probe]
        if np.mean(own) <= np.mean(other) + 0.2:
            problems.append(f'row order suspicious: own-copy corr {np.mean(own):.2f} vs '
                            f'other-clip corr {np.mean(other):.2f}')
        same = [np.array_equal(orig[i], pitch[i, s]) for i in probe[:10] for s in range(4)]
        same += [np.array_equal(orig[i], stretch[i, s]) for i in probe[:10] for s in range(4)]
        if any(same):
            problems.append(f'{sum(same)} augmented copies identical to their original')
        print(f'fold {k:2d}: {n} rows  row-order corr own {np.mean(own):.2f} '
              f'vs other {np.mean(other):.2f}  ' + ('OK' if not problems else
                                                     'FAIL ' + '; '.join(problems)))
    else:
        print(f'fold {k:2d}: FAIL ' + '; '.join(problems))
    return not problems, n


def recompute(cache, audio_root, n=5, seed=0):
    """Rebuild a few spectrograms from the WAVs with audio.py and compare with the cache."""
    from audio import fix_4s, load, logmel
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n):
        k = int(rng.integers(1, 11))
        idx = pd.read_csv(os.path.join(cache, 'index', f'fold{k}.csv'))
        i = int(rng.integers(len(idx)))
        name = idx.at[i, 'slice_file_name']
        fresh = logmel(fix_4s(load(os.path.join(audio_root, 'audio', f'fold{k}', name))))
        cached = np.load(os.path.join(cache, 'orig', f'fold{k}.npy'), mmap_mode='r')[i]
        diff = float(np.abs(fresh.astype(np.float32) - np.asarray(cached, np.float32)).max())
        worst = max(worst, diff)
        print(f'  fold {k} row {i} {name}: max difference {diff:.3f} dB')
    ok = worst < 1.0
    print('RECOMPUTE OK' if ok else f'RECOMPUTE FAILED: up to {worst:.2f} dB difference')
    return ok


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cache', default='cache')
    p.add_argument('--audio_root', help='extracted UrbanSound8K folder, to recompute 5 clips')
    a = p.parse_args(argv)
    rng = np.random.default_rng(0)
    results = [check_fold(a.cache, k, rng) for k in FOLDS]
    ok = all(r[0] for r in results)
    total = sum(r[1] for r in results)
    print(f'TOTAL: {total} clips (expected 8732)')
    ok = ok and total == 8732
    if a.audio_root:
        ok = recompute(a.cache, a.audio_root) and ok
    print('CACHE OK' if ok else 'CACHE CHECK FAILED: do not train, tell the team')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
