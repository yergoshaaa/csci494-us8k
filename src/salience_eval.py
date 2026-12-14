"""Accuracy on foreground (salience 1) and background (salience 2) test clips.

    python src/salience_eval.py                          # all CNN conditions
    python src/salience_eval.py --conditions core mix2   # only some of them

UrbanSound8K marks each clip as foreground (salience 1) or background (salience 2,
the sound is mixed with other sounds). Our hypothesis is that training on mixtures
helps most on background clips. train.py saves only fold-level metrics, so this
script re-creates the per-clip test predictions from the saved checkpoints. Nothing
is trained or tuned here.

For every condition X and test fold k it:
  1. loads checkpoints/X/fold{k}.pt (the best-validation weights);
  2. normalises the test fold with the mean/std of the 8 training folds, as train.py does;
  3. predicts the class with the highest output (argmax), as train.py does;
  4. checks that the accuracy equals test_accuracy in results/X/fold{k}.json;
  5. writes the per-clip predictions to results/predictions/X/fold{k}.json.
Prints mean ± sample std over the 10 folds and writes results/salience_summary.csv.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import eval_tensor                       # noqa: E402
from folds import FOLDS, load_folds, norm_stats, split   # noqa: E402
from model import SmallCNN                         # noqa: E402
from train import predict                          # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
CHECKPOINTS = ROOT / 'checkpoints'
BASELINE = 'core'
CONDITIONS = ['core', 'coreBCE', 'pitch', 'stretch', 'pitchStretch', 'mix2', 'mix2Aug', 'mix3', 'mix2Gaussian']


def predict_test_fold(cache, condition, k, device):
    """Per-clip predictions of the saved model for test fold k, checked against its results file."""
    train_folds, _ = split(k)
    train_orig, _, _ = load_folds(cache, train_folds)
    mean, std = norm_stats(train_orig)             # training folds of this run only
    test_orig, test_y, _ = load_folds(cache, [k])

    model = SmallCNN().to(device)
    model.load_state_dict(torch.load(CHECKPOINTS / condition / f'fold{k}.pt',
                                     map_location=device))
    pred = predict(model, eval_tensor(test_orig, mean, std), device)

    saved = json.loads((RESULTS / condition / f'fold{k}.json').read_text())
    accuracy = float((pred == test_y).mean())
    if abs(accuracy - saved['test_accuracy']) > 1e-5:
        raise ValueError(f'{condition} fold {k}: accuracy {accuracy:.5f} differs from the '
                         f'saved {saved["test_accuracy"]} (wrong checkpoint or normalisation?)')

    index = pd.read_csv(os.path.join(cache, 'index', f'fold{k}.csv'))
    return pd.DataFrame({'slice_file_name': index['slice_file_name'], 'true': test_y,
                         'pred': pred, 'salience': index['salience']})


def fold_scores(clips):
    """Accuracy on all clips, on foreground (salience 1) and on background (salience 2) clips."""
    correct = clips['true'] == clips['pred']
    return {'accuracy': correct.mean(),
            'acc_salience1': correct[clips['salience'] == 1].mean(),
            'acc_salience2': correct[clips['salience'] == 2].mean()}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--conditions', nargs='+', default=CONDITIONS)
    p.add_argument('--cache', default=str(ROOT / 'cache'))
    a = p.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    rows = []
    for condition in a.conditions:
        for k in FOLDS:
            clips = predict_test_fold(a.cache, condition, k, device)
            out = RESULTS / 'predictions' / condition / f'fold{k}.json'
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({'condition': condition, 'test_fold': k,
                                       **{c: clips[c].tolist() for c in clips}}))
            rows.append({'condition': condition, 'fold': k, **fold_scores(clips)})
        print(f'{condition}: 10 folds re-predicted, accuracy matches the results files')

    per_fold = pd.DataFrame(rows)
    per_fold.to_csv(RESULTS / 'salience_summary.csv', index=False)

    print(f'\nMean ± sample std over 10 folds ({device})')
    print(f'{"condition":14s} {"accuracy":>15s} {"salience 1":>15s} {"salience 2":>15s}')
    for condition, g in per_fold.groupby('condition', sort=False):
        cells = [f'{g[c].mean():.3f} ± {g[c].std(ddof=1):.3f}'
                 for c in ('accuracy', 'acc_salience1', 'acc_salience2')]
        print(f'{condition:14s} ' + ' '.join(f'{c:>15s}' for c in cells))

    if BASELINE in a.conditions:
        base = per_fold[per_fold.condition == BASELINE].set_index('fold')
        print(f'\nChange vs {BASELINE} (mean over folds, folds improved)')
        for condition, g in per_fold.groupby('condition', sort=False):
            if condition == BASELINE:
                continue
            cols = ['acc_salience1', 'acc_salience2']
            d = g.set_index('fold')[cols] - base[cols]
            print(f'{condition:14s} '
                  f'salience 1: {d.acc_salience1.mean():+.3f} ({(d.acc_salience1 > 0).sum()}/10)   '
                  f'salience 2: {d.acc_salience2.mean():+.3f} ({(d.acc_salience2 > 0).sum()}/10)')


if __name__ == '__main__':
    main()
