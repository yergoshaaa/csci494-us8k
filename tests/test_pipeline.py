"""Smoke test for the Model and Evaluation code, on a small FAKE cache (about 1 minute).

    python tests/test_pipeline.py

Checks: fold rotation, metrics on a hand-computed toy example, normalisation stats,
cache loading and label checks, and (if PyTorch is installed) model shapes and
parameter count, the swap policy, and a 2-epoch run of conditions core, pitch, stretch
and pitchStretch on fake data, including the results file. Never touches the real cache or results.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from folds import load_fold, load_folds, norm_stats, split  # noqa: E402
from metrics import compute  # noqa: E402

PASSED = []


def ok(name):
    PASSED.append(name)
    print(f'  ok  {name}')


def make_fake_cache(root, per_fold=30, seed=0):
    """Same layout and dtypes as the log-mel cache, tiny, with a learnable class pattern."""
    rng = np.random.default_rng(seed)
    patterns = rng.normal(-40, 12, size=(10, 64, 173))
    for kind in ['index', 'orig', 'pitch', 'stretch']:
        os.makedirs(os.path.join(root, kind), exist_ok=True)
    for k in range(1, 11):
        labels = np.arange(per_fold) % 10
        names = sorted(f'{100000 + 1000 * k + i}-{c}-0-0.wav' for i, c in enumerate(labels))
        labels = np.array([int(n.split('-')[1]) for n in names])
        orig = patterns[labels] + rng.normal(0, 6, size=(per_fold, 64, 173))
        var = orig[:, None] + rng.normal(0, 3, size=(per_fold, 4, 64, 173))
        pd.DataFrame({'slice_file_name': names, 'classID': labels,
                      'fsID': [int(n.split('-')[0]) for n in names], 'salience': 1}
                     ).to_csv(os.path.join(root, 'index', f'fold{k}.csv'), index=False)
        np.save(os.path.join(root, 'orig', f'fold{k}.npy'), orig.astype(np.float16))
        np.save(os.path.join(root, 'pitch', f'fold{k}.npy'), var.astype(np.float16))
        np.save(os.path.join(root, 'stretch', f'fold{k}.npy'),
                (var + 1.0).astype(np.float16))


def test_numpy_parts(cache):
    assert split(1) == ([3, 4, 5, 6, 7, 8, 9, 10], 2)
    assert split(10) == ([2, 3, 4, 5, 6, 7, 8, 9], 1)
    for k in range(1, 11):
        tr, v = split(k)
        assert len(tr) == 8 and k not in tr and v not in tr and v != k
    ok('fold rotation: test k, validation k+1 (10 -> 1), 8 training folds')

    m = compute([0, 0, 1, 1, 2], [0, 1, 1, 1, 2], n_classes=3)
    assert abs(m['accuracy'] - 0.8) < 1e-9
    assert np.allclose(m['per_class_f1'], [2 / 3, 0.8, 1.0])
    assert abs(m['macro_f1'] - (2 / 3 + 0.8 + 1.0) / 3) < 1e-9
    assert m['confusion_matrix'] == [[1, 1, 0], [0, 2, 0], [0, 0, 1]]
    ok('metrics toy example: accuracy 0.8, F1 0.667/0.8/1.0, macro-F1 0.822')

    m = compute([0, 0, 0], [0, 0, 0])
    assert m['macro_f1'] < 1 and len(m['per_class_f1']) == 10
    ok('metrics: absent classes count as F1 0 (10 classes always reported)')

    orig, y, var = load_fold(cache, 1, ['pitch', 'stretch'])
    assert orig.shape == (30, 64, 173) and var['pitch'].shape == (30, 4, 64, 173)
    o2, y2, v2 = load_folds(cache, [3, 4], ['pitch'])
    assert len(o2) == len(y2) == len(v2['pitch']) == 60
    ok('cache loading keeps rows aligned across orig, labels and variants')

    mean, std = norm_stats(orig)
    x = np.asarray(orig, dtype=np.float64)
    assert mean.shape == (64, 1) and np.allclose(mean[:, 0], x.mean(axis=(0, 2)), atol=1e-3)
    assert np.allclose(std[:, 0], x.std(axis=(0, 2)), atol=1e-3)
    ok('normalisation stats: per mel band mean and std, shape (64, 1)')

    bad = os.path.join(cache, 'index', 'fold2.csv')
    df = pd.read_csv(bad)
    df.loc[0, 'classID'] = (df.loc[0, 'classID'] + 1) % 10
    df.to_csv(bad, index=False)
    try:
        load_fold(cache, 2)
        raise AssertionError('wrong label not detected')
    except ValueError:
        pass
    df.loc[0, 'classID'] = int(df.loc[0, 'slice_file_name'].split('-')[1])
    df.to_csv(bad, index=False)
    ok('a classID that disagrees with the file name is refused')


def test_torch_parts(cache, out):
    import torch
    from data import TrainSet
    from model import SmallCNN, n_params
    import train

    model = SmallCNN()
    assert model(torch.randn(8, 1, 64, 173)).shape == (8, 10)
    assert n_params(model) == 98922, n_params(model)
    ok('model: [8, 1, 64, 173] -> [8, 10], 98,922 parameters')

    orig, y, var = load_fold(cache, 1, ['pitch', 'stretch'])
    mean, std = norm_stats(orig)
    big_o = np.repeat(orig, 40, axis=0)
    big_v = np.repeat(var['pitch'], 40, axis=0)
    big_y = np.repeat(y, 40)
    for p, lo, hi in [(0.0, 0, 0), (1.0, 1, 1), (0.5, 0.45, 0.55)]:
        ds = TrainSet(big_o, big_y, [big_v], mean, std, p, seed=1)
        for i in range(len(ds)):
            ds[i]
        share = ds.n_swapped / len(ds)
        assert lo <= share <= hi, (p, share)
    ds = TrainSet(orig, y, [], mean, std, 0.5, seed=1)
    x0, _ = ds[0]
    assert ds.n_swapped == 0 and x0.shape == (1, 64, 173)
    expected = (torch.from_numpy(orig[0].astype(np.float32)) - torch.from_numpy(mean)) / \
        torch.from_numpy(std)
    assert torch.allclose(x0[0], expected)
    ok('swap policy: share swapped = 0 / 1 / about 0.5; core never swaps; normalised input')

    cfg = train.load_config()
    for cond in ['core', 'pitch', 'stretch', 'pitchStretch']:
        train.run(cond, 1, cfg, cache, out, epochs=2, pilot=False,
                  device=torch.device('cpu'), log=lambda *a: None)
        r = json.loads((out / 'results' / cond / 'fold1.json').read_text())
        assert r['val_fold'] == 2 and len(r['val_curve']) == 2
        assert len(r['per_class_f1']) == 10 and len(r['confusion_matrix']) == 10
        assert sum(map(sum, r['confusion_matrix'])) == 30
        assert (out / 'checkpoints' / cond / 'fold1.pt').exists()
        assert (r['swap_share_curve'][0] == 0) == (cond == 'core')
    ok('train.run: core, pitch, stretch, pitchStretch on fake fold 1 write results and checkpoints')

    train.run('core', 1, cfg, cache, out, epochs=2, pilot=True, device=torch.device('cpu'),
              log=lambda *a: None)
    r = json.loads((out / 'results' / 'pilot' / 'core_fold1.json').read_text())
    assert 'test_macro_f1' not in r and r['pilot']
    ok('pilot: validation curve saved, no test score computed')


def main():
    with tempfile.TemporaryDirectory() as tmp:
        cache = os.path.join(tmp, 'cache')
        make_fake_cache(cache)
        print('NumPy parts')
        test_numpy_parts(cache)
        try:
            import torch  # noqa: F401
        except ImportError:
            print('PyTorch not installed: model, swap policy and training tests SKIPPED')
            return 1
        print('PyTorch parts')
        test_torch_parts(cache, Path(tmp) / 'out')
    print(f'ALL {len(PASSED)} TESTS PASSED')
    return 0


if __name__ == '__main__':
    sys.exit(main())
