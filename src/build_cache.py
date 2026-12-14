"""Originals cache, checks, per-class plot and dataset statistics.

For each fold k:
    cache/orig/fold{k}.npy     float16 [N_k, 64, 173] = logmel(fix_4s(load(wav)))
    cache/index/fold{k}.csv    slice_file_name, classID, fsID, salience (same row order)
Rows are the fold's metadata rows sorted by slice_file_name. Every other cache
(pitch, stretch, mfcc) must follow the row order in cache/index/fold{k}.csv.

Usage in Colab (after the setup notebook has run):
    !python src/build_cache.py                    # build all missing folds
    !python src/build_cache.py --folds 1 2 3      # only some folds
    !python src/build_cache.py --check --plot     # checks + one spectrogram per class
    !python src/build_cache.py --stats            # dataset statistics for the report

Folds already saved are skipped, so a Colab disconnect costs one fold at most.
Files that fail to load are left out of both the array and the index, and are
listed in cache/index/failed_fold{k}.csv.
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from audio import load, fix_4s, logmel

DRIVE = '/content/drive/MyDrive/csci494'
AUDIO_ROOT = '/content/UrbanSound8K'
N_CLIPS = 8732
SHAPE = (64, 173)
INDEX_COLS = ['slice_file_name', 'classID', 'fsID', 'salience']
CLASSES = ['air_conditioner', 'car_horn', 'children_playing', 'dog_bark', 'drilling',
           'engine_idling', 'gun_shot', 'jackhammer', 'siren', 'street_music']


# ---------- shared helpers (augment.py and svm_baseline.py import these) ----------

def read_metadata(audio_root):
    meta = pd.read_csv(os.path.join(audio_root, 'metadata', 'UrbanSound8K.csv'))
    if len(meta) != N_CLIPS or sorted(meta['fold'].unique()) != list(range(1, 11)):
        raise ValueError(f'metadata has {len(meta)} rows, folds {sorted(meta["fold"].unique())}; '
                         f'expected {N_CLIPS} rows and folds 1-10')
    return meta


def fold_rows(meta, k):
    """The fold's metadata rows sorted by slice_file_name (the cache row order)."""
    return meta[meta['fold'] == k].sort_values('slice_file_name').reset_index(drop=True)


def wav_path(audio_root, k, name):
    return os.path.join(audio_root, 'audio', f'fold{k}', name)


def read_index(cache, k):
    return pd.read_csv(os.path.join(cache, 'index', f'fold{k}.csv'))


def save_npy_atomic(path, arr):
    """Write to a temp file, then rename, so a half-written file never looks finished."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        np.save(f, arr)
    os.replace(tmp, path)


# ---------- originals cache ----------

def _orig_one(path):
    try:
        return logmel(fix_4s(load(path))), None
    except Exception as e:  # report, never skip silently
        return None, f'{type(e).__name__}: {e}'


def build_fold(meta, k, audio_root, cache, workers):
    out_npy = os.path.join(cache, 'orig', f'fold{k}.npy')
    out_idx = os.path.join(cache, 'index', f'fold{k}.csv')
    if os.path.exists(out_npy) and os.path.exists(out_idx):
        print(f'fold {k}: done, skipping')
        return

    rows = fold_rows(meta, k)
    paths = [wav_path(audio_root, k, n) for n in rows['slice_file_name']]
    t0 = time.time()
    with Pool(workers) as pool:
        results = pool.map(_orig_one, paths, chunksize=8)

    keep, specs, failed = [], [], []
    for i, (spec, err) in enumerate(results):
        if err is None:
            keep.append(i)
            specs.append(spec)
        else:
            failed.append({'fold': k, 'slice_file_name': rows.at[i, 'slice_file_name'],
                           'error': err})

    arr = np.stack(specs)
    assert arr.shape == (len(keep),) + SHAPE, arr.shape
    os.makedirs(os.path.dirname(out_idx), exist_ok=True)
    fail_csv = os.path.join(cache, 'index', f'failed_fold{k}.csv')
    if failed:
        pd.DataFrame(failed).to_csv(fail_csv, index=False)
        print(f'fold {k}: WARNING {len(failed)} file(s) failed to load, listed in {fail_csv}.')
    elif os.path.exists(fail_csv):
        os.remove(fail_csv)
    save_npy_atomic(out_npy, arr)
    # index last: a fold counts as done only when both files exist
    rows.loc[keep, INDEX_COLS].to_csv(out_idx, index=False)
    print(f'fold {k}: {arr.shape} saved in {time.time() - t0:.0f} s')


# ---------- checks ----------

def check(cache, folds):
    """Section 5, D1 step 5. Returns True when everything passes."""
    ok, total, failed_total = True, 0, 0
    for k in folds:
        try:
            idx = read_index(cache, k)
            arr = np.load(os.path.join(cache, 'orig', f'fold{k}.npy'), mmap_mode='r')
        except FileNotFoundError as e:
            print(f'fold {k}: MISSING {e.filename}')
            ok = False
            continue
        problems = []
        if list(idx.columns) != INDEX_COLS:
            problems.append(f'index columns {list(idx.columns)}')
        if arr.shape != (len(idx),) + SHAPE:
            problems.append(f'array {arr.shape} vs index {len(idx)} rows')
        if arr.dtype != np.float16:
            problems.append(f'dtype {arr.dtype}')
        if not np.isfinite(np.asarray(arr, dtype=np.float32)).all():
            problems.append('NaN or inf values')
        if not idx['slice_file_name'].is_monotonic_increasing:
            problems.append('rows not sorted by slice_file_name')
        if not idx['classID'].between(0, 9).all():
            problems.append('classID outside 0-9')
        fail_csv = os.path.join(cache, 'index', f'failed_fold{k}.csv')
        n_failed = len(pd.read_csv(fail_csv)) if os.path.exists(fail_csv) else 0
        failed_total += n_failed
        total += len(idx)
        status = 'OK' if not problems else 'FAIL ' + '; '.join(problems)
        print(f'fold {k}: {len(idx)} rows, {n_failed} failed to load  {status}')
        ok = ok and not problems
    if sorted(folds) == list(range(1, 11)):
        if total + failed_total != N_CLIPS:
            print(f'TOTAL: {total} rows + {failed_total} failed != {N_CLIPS}')
            ok = False
        else:
            print(f'TOTAL: {total} rows cached, {failed_total} failed (sum {N_CLIPS})')
    print('ALL CHECKS PASSED' if ok else 'CHECKS FAILED')
    return ok


def plot_per_class(cache, figures, folds):
    """One spectrogram per class (first clip of that class found in the cache)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import librosa.display
    from audio import SR

    fig, axes = plt.subplots(2, 5, figsize=(20, 7), sharex=True, sharey=True)
    found = {}
    for k in folds:
        idx = read_index(cache, k)
        arr = np.load(os.path.join(cache, 'orig', f'fold{k}.npy'), mmap_mode='r')
        for c in range(10):
            if c not in found:
                hits = np.flatnonzero(idx['classID'].values == c)
                if len(hits):
                    found[c] = (np.asarray(arr[hits[0]], dtype=np.float32),
                                idx.at[hits[0], 'slice_file_name'])
        if len(found) == 10:
            break
    for c, ax in enumerate(axes.flat):
        if c in found:
            spec, name = found[c]
            librosa.display.specshow(spec, sr=SR, hop_length=512, x_axis='time',
                                     y_axis='mel', ax=ax)
            ax.set_title(f'{c} {CLASSES[c]}\n{name}', fontsize=11)
    fig.tight_layout()
    os.makedirs(figures, exist_ok=True)
    out = os.path.join(figures, 'spectrogram_per_class.png')
    fig.savefig(out, dpi=200)
    print(f'saved {out}')


# ---------- dataset statistics (D1 step 6) ----------

def _info_one(path):
    import soundfile as sf
    try:
        i = sf.info(path)
        return i.samplerate, i.channels, i.duration, i.subtype
    except Exception as e:
        return None, None, None, f'ERROR {type(e).__name__}: {e}'


def dataset_stats(meta, audio_root, figures, workers):
    paths = [wav_path(audio_root, k, n) for k, n in zip(meta['fold'], meta['slice_file_name'])]
    with Pool(workers) as pool:
        info = pool.map(_info_one, paths, chunksize=32)
    df = meta.copy()
    df[['samplerate', 'channels', 'duration', 'subtype']] = pd.DataFrame(info, index=df.index)
    df['salience'] = df['salience'].map({1: 'foreground', 2: 'background'})

    out = os.path.join(figures, 'stats')
    os.makedirs(out, exist_ok=True)
    tables = {
        'clips_per_class_per_fold': pd.crosstab(df['class'], df['fold'], margins=True),
        'sample_rates': df['samplerate'].value_counts().sort_index().rename('clips'),
        'channels': df['channels'].value_counts().sort_index().rename('clips'),
        'bit_depth': df['subtype'].value_counts().rename('clips'),
        'durations_per_class': df.groupby('class')['duration'].describe()
                                 [['mean', 'min', '50%', 'max']].round(2),
        'salience_per_class': pd.crosstab(df['class'], df['salience'], margins=True),
    }
    df['under_4s'] = df['duration'] < 4.0
    tables['clips_under_4s_per_class'] = pd.crosstab(df['class'], df['under_4s'], margins=True)
    for name, t in tables.items():
        t.to_csv(os.path.join(out, f'{name}.csv'))
        print(f'\n== {name} ==\n{t}')
    df.to_csv(os.path.join(out, 'per_clip_info.csv'), index=False)
    print(f'\nsaved tables to {out}')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--audio_root', default=AUDIO_ROOT,
                   help='extracted UrbanSound8K folder (has audio/ and metadata/)')
    p.add_argument('--cache', default=os.path.join(DRIVE, 'cache'))
    p.add_argument('--figures', default=os.path.join(DRIVE, 'figures'))
    p.add_argument('--folds', type=int, nargs='+', default=list(range(1, 11)))
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--check', action='store_true', help='only run the checks')
    p.add_argument('--plot', action='store_true', help='only plot one spectrogram per class')
    p.add_argument('--stats', action='store_true', help='only compute dataset statistics')
    a = p.parse_args(argv)

    if a.check or a.plot or a.stats:
        ok = True
        if a.check:
            ok = check(a.cache, a.folds)
        if a.plot:
            plot_per_class(a.cache, a.figures, a.folds)
        if a.stats:
            dataset_stats(read_metadata(a.audio_root), a.audio_root, a.figures, a.workers)
        return 0 if ok else 1

    meta = read_metadata(a.audio_root)
    for k in a.folds:
        build_fold(meta, k, a.audio_root, a.cache, a.workers)
    return 0 if check(a.cache, a.folds) else 1


if __name__ == '__main__':
    sys.exit(main())
