"""Loading the log-mel cache by fold, the fold rotation, and normalisation statistics.

NumPy only (no PyTorch), so check_cache.py and the analysis can use it too.

Cache layout (written by build_cache.py and augment.py):
    cache/index/fold{k}.csv     slice_file_name, classID, fsID, salience (row order)
    cache/orig/fold{k}.npy      float16 [N_k, 64, 173]
    cache/pitch/fold{k}.npy     float16 [N_k, 4, 64, 173]   steps -2, -1, +1, +2
    cache/stretch/fold{k}.npy   float16 [N_k, 4, 64, 173]   rates 0.81, 0.93, 1.07, 1.23
Row i of every array is the clip in row i of the index file.
"""
import os

import numpy as np
import pandas as pd

SHAPE = (64, 173)
FOLDS = list(range(1, 11))
# Single-clip training conditions -> which cached augmented copies may replace an original clip.
AUGMENTATIONS = {
    'core':         [],                    # original clips only (the baseline)
    'pitch':        ['pitch'],             # + pitch shift
    'stretch':      ['stretch'],           # + time stretch
    'pitchStretch': ['pitch', 'stretch'],  # + pitch OR stretch (one kind per swap)
}
# Mixture training conditions -> number of clips summed in one mixture.
MIX_CLASSES ={**{f'mix{k}': k for k in range(2, 11)}, 'mix2Aug': 2, 'mix2Gaussian': 2}
# Loss control: core data (original clips only) trained with BCEWithLogitsLoss and
# one-hot float targets, like the mix conditions. core vs coreBCE isolates the loss,
# coreBCE vs mix* isolates the data.
BCE_CONTROLS = {'coreBCE'}


def load_mixes(cache, condition, train_folds):
    """Only open the mixture partitions selected for training by split()."""
    features, targets = [], []
    for k in train_folds:
        directory = os.path.join(cache, condition, f'fold{k}')
        x = np.load(os.path.join(directory, 'logmel.npy'), mmap_mode='r')
        y = np.load(os.path.join(directory, 'targets.npy'))
        if (x.shape != (len(y), *SHAPE) or x.dtype != np.float16 or
                y.shape != (len(x), 10) or not len(y) or y.dtype != np.uint8 or
                np.any(y > 1) or not np.all(y.sum(axis=1) == MIX_CLASSES[condition])):
            raise ValueError(f'{directory}: incompatible mixture features or targets')
        features.append(x)
        targets.append(y)
    return np.concatenate(features), np.concatenate(targets)


def split(test_fold):
    """Test fold k, validation fold k+1 (10 -> 1), the other 8 folds train."""
    val_fold = test_fold % 10 + 1
    train = [k for k in FOLDS if k not in (test_fold, val_fold)]
    return train, val_fold


def label_from_name(name):
    """slice_file_name is [fsID]-[classID]-[occurrenceID]-[sliceID].wav."""
    return int(name.split('-')[1])


def load_fold(cache, k, kinds=(), mmap=False):
    """Returns (orig, labels, {kind: variants}) for one fold, with shape checks."""
    idx = pd.read_csv(os.path.join(cache, 'index', f'fold{k}.csv'))
    labels = idx['classID'].to_numpy(dtype=np.int64)
    from_name = np.array([label_from_name(n) for n in idx['slice_file_name']])
    if not (labels == from_name).all():
        raise ValueError(f'fold {k}: classID column disagrees with file names')
    mode = 'r' if mmap else None
    orig = np.load(os.path.join(cache, 'orig', f'fold{k}.npy'), mmap_mode=mode)
    if orig.shape != (len(idx),) + SHAPE:
        raise ValueError(f'fold {k}: orig {orig.shape}, index has {len(idx)} rows')
    variants = {}
    for kind in kinds:
        v = np.load(os.path.join(cache, kind, f'fold{k}.npy'), mmap_mode=mode)
        if v.shape != (len(idx), 4) + SHAPE:
            raise ValueError(f'fold {k}: {kind} {v.shape}, index has {len(idx)} rows')
        variants[kind] = v
    return orig, labels, variants


def load_folds(cache, folds, kinds=()):
    """Concatenates several folds, keeping the same row order in every array."""
    parts = [load_fold(cache, k, kinds) for k in folds]
    orig = np.concatenate([p[0] for p in parts])
    labels = np.concatenate([p[1] for p in parts])
    variants = {kind: np.concatenate([p[2][kind] for p in parts]) for kind in kinds}
    return orig, labels, variants


def norm_stats(orig, chunk=512):
    """Mean and std per mel band over all clips and frames of the TRAINING originals.

    Returns float32 arrays of shape (64, 1), ready to broadcast over time.
    Accumulated in float64 and in chunks, so float16 input is safe and memory stays small.
    """
    n_bands = orig.shape[1]
    s = np.zeros(n_bands)
    s2 = np.zeros(n_bands)
    count = 0
    for i in range(0, len(orig), chunk):
        x = np.asarray(orig[i:i + chunk], dtype=np.float64)
        s += x.sum(axis=(0, 2))
        s2 += (x ** 2).sum(axis=(0, 2))
        count += x.shape[0] * x.shape[2]
    mean = s / count
    std = np.sqrt(np.maximum(s2 / count - mean ** 2, 1e-12))
    return mean.astype(np.float32)[:, None], std.astype(np.float32)[:, None]
