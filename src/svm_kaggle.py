"""Evaluate the planned MFCC + RBF-SVM reference on the ten official folds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import librosa
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from audio import SR, load
from build_cache import INDEX_COLS, N_CLIPS, fold_rows, save_npy_atomic
from folds import FOLDS, split
from metrics import compute, macro_f1


ROOT = Path(__file__).resolve().parents[1]
N_MFCC = 20
C_GRID = (1, 10, 100)


def extract_mfcc(path):
    y = load(path)
    coefficients = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC)
    return np.concatenate((coefficients.mean(axis=1), coefficients.std(axis=1)))


def extract_folds(metadata, audio_dir, cache, expected, workers):
    meta = pd.read_csv(metadata)
    if (len(meta) != N_CLIPS or sorted(meta['fold'].unique()) != FOLDS
            or meta['slice_file_name'].duplicated().any()):
        raise ValueError('Expected 8,732 unique clips in the ten official folds')
    indexes = {k: fold_rows(meta, k)[INDEX_COLS] for k in FOLDS}
    for k, rows in indexes.items():
        normalized = rows.to_csv(index=False, lineterminator='\n').encode('utf-8')
        name = f'index/fold{k}.csv'
        if hashlib.sha256(normalized).hexdigest() != expected[name]['sha256']:
            raise ValueError(f'{name} differs from the verified CNN cache index')
    features = {}
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
        for k, rows in indexes.items():
            start = time.perf_counter()
            paths = [audio_dir / f'fold{k}' / name for name in rows['slice_file_name']]
            # Initialize librosa and the resampler before the concurrent reads.
            first = extract_mfcc(paths[0])
            x = np.stack([first, *pool.map(extract_mfcc, paths[1:])])
            if x.shape != (len(rows), 2 * N_MFCC) or not np.isfinite(x).all():
                raise ValueError(f'fold {k}: invalid MFCC feature matrix')
            save_npy_atomic(str(cache / 'mfcc' / f'fold{k}.npy'), x)
            features[k] = x, rows['classID'].to_numpy()
            print(f'Extracted fold {k}: {len(rows)} clips in {time.perf_counter() - start:.1f}s')
    return features


def evaluate_fold(features, k):
    train, val = split(k)
    x_train = np.concatenate([features[j][0] for j in train])
    y_train = np.concatenate([features[j][1] for j in train])
    x_val, y_val = features[val]
    start = time.perf_counter()
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_val = scaler.transform(x_val)
    scores = {}
    for c in C_GRID:
        model = SVC(C=c, kernel='rbf', gamma='scale').fit(x_train, y_train)
        scores[c] = macro_f1(y_val, model.predict(x_val))
    # The grid is ascending, so tied validation scores select the smallest C.
    best_c = max(C_GRID, key=scores.__getitem__)
    model = SVC(C=best_c, kernel='rbf', gamma='scale').fit(x_train, y_train)
    train_minutes = (time.perf_counter() - start) / 60
    x_test, y_test = features[k]
    test = compute(y_test, model.predict(scaler.transform(x_test)))
    return {
        'condition': 'SVM', 'test_fold': k, 'val_fold': val, 'train_folds': train,
        'pilot': False, 'device': 'cpu', 'n_train': len(y_train), 'n_val': len(y_val),
        'n_test': len(y_test), 'best_c': best_c, 'val_macro_f1': scores[best_c],
        'val_macro_f1_by_c': scores, 'train_minutes': train_minutes,
        'test_accuracy': test['accuracy'], 'test_macro_f1': test['macro_f1'],
        'per_class_f1': test['per_class_f1'], 'confusion_matrix': test['confusion_matrix'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata', required=True, type=Path)
    parser.add_argument('--audio-dir', required=True, type=Path, help='Directory containing fold1–fold10')
    parser.add_argument('--cache', type=Path, default=ROOT / 'cache')
    parser.add_argument('--out', type=Path, default=ROOT / 'results' / 'SVM')
    parser.add_argument('--cnn-manifest', type=Path,
                        default=ROOT / 'results' / 'cnnStudyKaggle' / 'manifest.json')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    expected = json.loads(args.cnn_manifest.read_text(encoding='utf-8'))['cache_files']
    features = extract_folds(args.metadata, args.audio_dir, args.cache, expected, args.workers)
    args.out.mkdir(parents=True, exist_ok=True)
    for k in FOLDS:
        result = evaluate_fold(features, k)
        path = args.out / f'fold{k}.json'
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        temporary.replace(path)
        print(f'Fold {k}: C={result["best_c"]}, accuracy={result["test_accuracy"]:.4f}, '
              f'macro-F1={result["test_macro_f1"]:.4f}')


if __name__ == '__main__':
    main()
