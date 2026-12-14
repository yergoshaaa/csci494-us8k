"""E1: RBF-SVM reference on MFCC mean+std features, same 10-fold rotation as the CNN.

    python src/svm_baseline.py --audio_root /path/to/UrbanSound8K/audio
    python src/svm_baseline.py --audio_root ... --test_fold 3      # one fold

Step 1 (once): 20 MFCCs per frame from the full clip (mono, 22,050 Hz, no padding:
silence would distort the averages), mean and std over time -> 40 numbers per clip,
saved to cache/mfcc/fold{k}.npy in the row order of cache/index/fold{k}.csv.
Step 2 (per test fold k): validation fold k+1, 8 training folds; StandardScaler fit
on the training folds only; C chosen from C_GRID by validation macro-F1; refit on the
training folds; predict the test fold once; write results/SVM/fold{k}.json.
Finished folds are skipped.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, os.path.dirname(__file__))
from folds import FOLDS, split  # noqa: E402
from metrics import compute, macro_f1  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
N_MFCC = 20
C_GRID = [1, 10, 100]


def mfcc_features(path):
    import librosa
    from audio import SR, load
    y = load(path)
    m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC)
    return np.concatenate([m.mean(axis=1), m.std(axis=1)]).astype(np.float32)


def build_features(cache, audio_root):
    out_dir = cache / 'mfcc'
    out_dir.mkdir(parents=True, exist_ok=True)
    for k in FOLDS:
        out = out_dir / f'fold{k}.npy'
        if out.exists():
            continue
        if audio_root is None:
            raise SystemExit(f'{out} is missing: pass --audio_root to compute MFCCs')
        idx = pd.read_csv(cache / 'index' / f'fold{k}.csv')
        X = np.stack([mfcc_features(audio_root / f'fold{k}' / f) for f in idx['slice_file_name']])
        if not np.isfinite(X).all():
            raise ValueError(f'fold {k}: NaN or inf in MFCC features')
        np.save(out, X)
        print(f'fold {k}: MFCC features {X.shape}')


def load_fold(cache, k):
    X = np.load(cache / 'mfcc' / f'fold{k}.npy')
    y = pd.read_csv(cache / 'index' / f'fold{k}.csv')['classID'].to_numpy(dtype=np.int64)
    if len(X) != len(y):
        raise ValueError(f'fold {k}: {len(X)} feature rows, {len(y)} index rows')
    return X, y


def load_folds(cache, folds):
    parts = [load_fold(cache, k) for k in folds]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def git_state():
    try:
        commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT,
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'],
                               cwd=ROOT, capture_output=True, text=True,
                               check=True).stdout.strip() != ''
        return commit, dirty
    except Exception:
        return 'unknown', True


def run_fold(cache, out_root, test_fold):
    res_path = out_root / 'results' / 'SVM' / f'fold{test_fold}.json'
    if res_path.exists():
        print(f'SVM fold {test_fold}: done')
        return json.loads(res_path.read_text())
    t0 = time.time()
    train_folds, val_fold = split(test_fold)
    X_tr, y_tr = load_folds(cache, train_folds)
    X_va, y_va = load_fold(cache, val_fold)
    X_te, y_te = load_fold(cache, test_fold)

    scaler = StandardScaler().fit(X_tr)                       # training folds only
    X_tr, X_va, X_te = scaler.transform(X_tr), scaler.transform(X_va), scaler.transform(X_te)

    val_scores = {}
    for c in C_GRID:                                          # C chosen on validation only
        clf = SVC(kernel='rbf', gamma='scale', C=c).fit(X_tr, y_tr)
        val_scores[c] = macro_f1(y_va, clf.predict(X_va))
    best_c = max(C_GRID, key=lambda c: val_scores[c])         # ties -> smaller C

    clf = SVC(kernel='rbf', gamma='scale', C=best_c).fit(X_tr, y_tr)
    m = compute(y_te, clf.predict(X_te))                      # the test fold, once

    commit, dirty = git_state()
    result = {
        'condition': 'SVM', 'test_fold': test_fold, 'val_fold': val_fold,
        'train_folds': train_folds, 'pilot': False, 'git_commit': commit, 'git_dirty': dirty,
        'features': f'MFCC {N_MFCC} mean+std', 'C_grid': C_GRID, 'C': best_c,
        'val_macro_f1_by_C': {str(c): round(s, 5) for c, s in val_scores.items()},
        'val_macro_f1': round(val_scores[best_c], 5),
        'epochs': None, 'best_epoch': None, 'val_curve': [],
        'n_train': len(y_tr), 'n_val': len(y_va), 'n_test': len(y_te),
        'test_accuracy': round(m['accuracy'], 5), 'test_macro_f1': round(m['macro_f1'], 5),
        'per_class_f1': [round(v, 5) for v in m['per_class_f1']],
        'confusion_matrix': m['confusion_matrix'],
        'train_minutes': round((time.time() - t0) / 60, 2),
        'finished_at': datetime.now().isoformat(timespec='seconds'),
    }
    res_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = res_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, indent=1))
    tmp.replace(res_path)
    print(f'SVM fold {test_fold}: C={best_c} val macro-F1 {val_scores[best_c]:.3f} '
          f'-> test acc {m["accuracy"]:.3f}, macro-F1 {m["macro_f1"]:.3f}')
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--audio_root', help='UrbanSound8K/audio (needed only to build MFCCs)')
    p.add_argument('--cache', help='cache folder (default: paths.cache in config.yaml)')
    p.add_argument('--out', help='where results/ goes (default: repo root)')
    p.add_argument('--test_fold', type=int, nargs='+', default=FOLDS, choices=FOLDS)
    a = p.parse_args(argv)
    with open(ROOT / 'config.yaml') as f:
        cfg = yaml.safe_load(f)
    cache = Path(a.cache) if a.cache else ROOT / cfg['paths']['cache']
    out_root = Path(a.out) if a.out else ROOT
    build_features(cache, Path(a.audio_root) if a.audio_root else None)
    for k in a.test_fold:
        run_fold(cache, out_root, k)


if __name__ == '__main__':
    main()
