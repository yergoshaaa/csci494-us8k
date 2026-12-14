"""SOTA reference: frozen PANNs CNN14 embeddings + logistic regression, official 10 folds.

Copy this file to src/panns_probe.py. Run from the repository root.

Step 1, embeddings (GPU, once, about 10-20 min for 8,732 clips):
    python src/panns_probe.py embed --audio_root data/UrbanSound8K
Step 2, linear probe (CPU, a few minutes):
    python src/panns_probe.py probe
Self-test without GPU, PANNs or audio (about 30 s):
    python src/panns_probe.py selftest

What it does
- Embedding: each clip is loaded mono at 32 kHz (the rate CNN14 was trained on),
  center-cropped or zero-padded to 4 s with the same rule as fix_4s, and passed
  through the frozen CNN14 (AudioSet-pretrained). The 2048-dim embedding is saved
  per fold in the row order of cache/index/fold{k}.csv:
      cache/panns/fold{k}.npy   float32 [N_k, 2048]
- Probe: for test fold k, validation fold k+1 (10 -> 1), the other 8 folds train
  (folds.split, the same rotation as the CNN). StandardScaler is fitted on the
  training folds only. C of a multinomial logistic regression is chosen from
  C_GRID on validation macro-F1; that model then predicts the test fold once.
- Output, same keys as the CNN results so aggregate.py can read it:
      results/PANNs/fold{k}.json   (+ per-clip predictions for the salience analysis)

Caveats for the report: frozen embeddings + a linear model are a lower bound of what
a pretrained model can do (no fine-tuning). AudioSet is from YouTube and UrbanSound8K
from Freesound, so overlap is unlikely but not checked.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from folds import FOLDS, split  # noqa: E402
from metrics import compute, macro_f1  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PANNS_SR = 32000
N32 = PANNS_SR * 4
EMB_DIM = 2048
C_GRID = [0.01, 0.1, 1.0, 10.0]


def fix_4s_32k(y):
    """Same rule as audio.fix_4s, at 32 kHz: center-crop long clips, center-pad short ones."""
    if len(y) >= N32:
        s = (len(y) - N32) // 2
        return y[s:s + N32]
    pad = N32 - len(y)
    return np.pad(y, (pad // 2, pad - pad // 2))


def read_index(cache, k):
    return pd.read_csv(os.path.join(cache, 'index', f'fold{k}.csv'))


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


# ---------------------------------------------------------------- embeddings

def make_panns_embedder(device):
    import torch
    from panns_inference import AudioTagging
    at = AudioTagging(checkpoint_path=None, device=device)

    def embed(batch):                       # batch: float32 [B, 128000]
        with torch.no_grad():
            _, emb = at.inference(batch)
        return np.asarray(emb, dtype=np.float32)
    return embed


def embed_all(cache, audio_root, embed, batch_size=32, folds=FOLDS, loader=None):
    if loader is None:
        import librosa
        def loader(path):
            y, _ = librosa.load(path, sr=PANNS_SR, mono=True)
            return y
    out_dir = os.path.join(cache, 'panns')
    os.makedirs(out_dir, exist_ok=True)
    for k in folds:
        out = os.path.join(out_dir, f'fold{k}.npy')
        if os.path.exists(out):
            print(f'fold {k}: done, skipping')
            continue
        idx = read_index(cache, k)
        t0 = time.time()
        parts = []
        names = list(idx['slice_file_name'])
        for i in range(0, len(names), batch_size):
            wav = np.stack([fix_4s_32k(loader(os.path.join(audio_root, 'audio', f'fold{k}', n)))
                            for n in names[i:i + batch_size]]).astype(np.float32)
            parts.append(embed(wav))
        emb = np.concatenate(parts)
        assert emb.shape == (len(idx), EMB_DIM), emb.shape
        assert np.isfinite(emb).all(), f'fold {k}: NaN or inf in embeddings'
        tmp = out + '.tmp'
        with open(tmp, 'wb') as f:
            np.save(f, emb)
        os.replace(tmp, out)
        print(f'fold {k}: {emb.shape} saved in {time.time() - t0:.0f} s')


# ---------------------------------------------------------------- linear probe

def load_emb(cache, folds):
    xs, ys, names, sal = [], [], [], []
    for k in folds:
        idx = read_index(cache, k)
        x = np.load(os.path.join(cache, 'panns', f'fold{k}.npy'))
        if x.shape != (len(idx), EMB_DIM):
            raise ValueError(f'fold {k}: embeddings {x.shape}, index has {len(idx)} rows')
        xs.append(x)
        ys.append(idx['classID'].to_numpy())
        names += list(idx['slice_file_name'])
        sal += list(idx['salience'])
    return np.concatenate(xs), np.concatenate(ys), names, sal


def probe_fold(cache, test_fold, out_root, c_grid=C_GRID, log=print):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    res_path = out_root / 'results' / 'PANNs' / f'fold{test_fold}.json'
    if res_path.exists():
        log(f'PANNs fold {test_fold}: done, skipping')
        return json.loads(res_path.read_text())
    t0 = time.time()
    train_folds, val_fold = split(test_fold)
    x_tr, y_tr, _, _ = load_emb(cache, train_folds)
    x_va, y_va, _, _ = load_emb(cache, [val_fold])
    scaler = StandardScaler().fit(x_tr)            # training folds only
    x_tr, x_va = scaler.transform(x_tr), scaler.transform(x_va)

    val_scores, best = {}, None
    for c in c_grid:
        clf = LogisticRegression(C=c, max_iter=3000).fit(x_tr, y_tr)
        f1 = macro_f1(y_va, clf.predict(x_va))
        val_scores[str(c)] = round(f1, 5)
        if best is None or f1 > best[1]:
            best = (c, f1, clf)
    c, val_f1, clf = best

    x_te, y_te, names, sal = load_emb(cache, [test_fold])   # touched once, here
    pred = clf.predict(scaler.transform(x_te))
    m = compute(y_te, pred)
    commit, dirty = git_state()
    result = {
        'condition': 'PANNs', 'model': 'PANNs CNN14 (AudioSet), frozen + logistic regression',
        'test_fold': test_fold, 'val_fold': val_fold, 'train_folds': train_folds,
        'git_commit': commit, 'git_dirty': dirty,
        'C_grid': c_grid, 'val_macro_f1_per_C': val_scores, 'chosen_C': c,
        'val_macro_f1': round(val_f1, 5),
        'n_train': int(len(y_tr)), 'n_val': int(len(y_va)), 'n_test': int(len(y_te)),
        'test_accuracy': round(m['accuracy'], 5), 'test_macro_f1': round(m['macro_f1'], 5),
        'per_class_f1': [round(v, 5) for v in m['per_class_f1']],
        'confusion_matrix': m['confusion_matrix'],
        'predictions': {'slice_file_name': names, 'true': [int(v) for v in y_te],
                        'pred': [int(v) for v in pred], 'salience': [int(v) for v in sal]},
        'minutes': round((time.time() - t0) / 60, 2),
        'finished_at': datetime.datetime.now().isoformat(timespec='seconds'),
    }
    res_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = res_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, indent=1))
    os.replace(tmp, res_path)
    log(f'PANNs fold {test_fold}: C={c}, val macro-F1 {val_f1:.4f}, '
        f'TEST macro-F1 {m["macro_f1"]:.4f}, accuracy {m["accuracy"]:.4f}')
    return result


def summary(results):
    f1 = np.array([r['test_macro_f1'] for r in results])
    acc = np.array([r['test_accuracy'] for r in results])
    print(f'PANNs over {len(results)} folds: macro-F1 {f1.mean():.3f} ± {f1.std(ddof=1):.3f}, '
          f'accuracy {acc.mean():.3f} ± {acc.std(ddof=1):.3f}')


# ---------------------------------------------------------------- self-test

def selftest():
    """Fake 10-fold cache + fake embedder: checks shapes, rotation, files. No GPU, no audio."""
    import tempfile
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(10, EMB_DIM))
    with tempfile.TemporaryDirectory() as tmp:
        cache = os.path.join(tmp, 'cache')
        os.makedirs(os.path.join(cache, 'index'))
        lookup = {}
        for k in FOLDS:
            names = sorted(f'{1000 * k + i}-{i % 10}-0-0.wav' for i in range(40))
            labels = [int(n.split('-')[1]) for n in names]
            pd.DataFrame({'slice_file_name': names, 'classID': labels, 'fsID': 1,
                          'salience': [1 + i % 2 for i in range(40)]}
                         ).to_csv(os.path.join(cache, 'index', f'fold{k}.csv'), index=False)
            for n, c in zip(names, labels):
                lookup[n] = c
        assert len(fix_4s_32k(np.ones(10))) == N32 and len(fix_4s_32k(np.ones(N32 + 7))) == N32

        # fake "audio": the class id encoded in the first sample; fake embedder maps it to a center
        loader = lambda path: np.full(1000, lookup[os.path.basename(path)], dtype=np.float32)
        embed = lambda b: (centers[np.round(b[:, N32 // 2]).astype(int)] +
                           rng.normal(scale=0.5, size=(len(b), EMB_DIM))).astype(np.float32)
        embed_all(cache, '/nonexistent', embed, batch_size=16, loader=loader)
        out = Path(tmp)
        rs = [probe_fold(cache, k, out, c_grid=[0.1, 1.0], log=lambda *a: None) for k in FOLDS]
        assert all(r['val_fold'] == r['test_fold'] % 10 + 1 for r in rs)
        assert all(len(r['per_class_f1']) == 10 and len(r['predictions']['pred']) == 40 for r in rs)
        assert np.mean([r['test_macro_f1'] for r in rs]) > 0.9, 'probe failed on separable data'
        assert (out / 'results' / 'PANNs' / 'fold10.json').exists()
        summary(rs)
    print('SELFTEST PASSED')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('step', choices=['embed', 'probe', 'selftest'])
    p.add_argument('--cache', default=str(ROOT / 'cache'))
    p.add_argument('--audio_root', default=str(ROOT / 'data' / 'UrbanSound8K'),
                   help='extracted UrbanSound8K folder (contains audio/fold1 ... fold10)')
    p.add_argument('--out', default=str(ROOT), help='results/PANNs/ goes under this folder')
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--cpu', action='store_true')
    a = p.parse_args(argv)

    if a.step == 'selftest':
        selftest()
        return 0
    if a.step == 'embed':
        import torch
        device = 'cuda' if torch.cuda.is_available() and not a.cpu else 'cpu'
        print(f'device: {device}')
        embed_all(a.cache, a.audio_root, make_panns_embedder(device), a.batch_size)
        return 0
    results = [probe_fold(a.cache, k, Path(a.out)) for k in FOLDS]
    summary(results)
    return 0


if __name__ == '__main__':
    sys.exit(main())
