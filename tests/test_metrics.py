"""E1: tests for metrics.py, and a consistency check of every real results file.

    python tests/test_metrics.py

Part 1 checks compute() against hand calculations. Part 2 re-derives accuracy,
macro-F1 and per-class F1 from the confusion matrix saved in each results/X/fold{k}.json
and checks the run bookkeeping (fold rotation, fold sizes, one commit per condition, equal epochs,
best checkpoint = best validation epoch; AST runs share one code version).
Never writes anything.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from folds import split  # noqa: E402
from metrics import compute, macro_f1  # noqa: E402

# clips per fold in UrbanSound8K (sum 8,732)
FOLD_SIZES = {1: 873, 2: 888, 3: 925, 4: 990, 5: 936, 6: 823, 7: 838, 8: 806, 9: 816, 10: 837}
TOL = 1e-4   # results files round to 5 decimals
REFERENCES = {'SVM', 'PANNs', 'AST'}   # non-CNN models, not held to the CNN checks below

PASSED = []


def ok(name):
    PASSED.append(name)
    print(f'  ok  {name}')


# ---------- Part 1: compute() on hand-worked examples ----------

def test_toy_example():
    # class 0: TP=1 FP=0 FN=1 -> P=1.0   R=0.5 -> F1=0.667
    # class 1: TP=2 FP=1 FN=0 -> P=0.667 R=1.0 -> F1=0.8
    # class 2: TP=1 FP=0 FN=0 -> F1=1.0;  macro-F1 = 2.467 / 3 = 0.822
    m = compute([0, 0, 1, 1, 2], [0, 1, 1, 1, 2], n_classes=3)
    assert abs(m['accuracy'] - 0.8) < 1e-9
    assert [round(f, 3) for f in m['per_class_f1']] == [0.667, 0.8, 1.0]
    assert round(m['macro_f1'], 3) == 0.822
    assert m['confusion_matrix'] == [[1, 1, 0], [0, 2, 0], [0, 0, 1]]
    ok('toy example: accuracy 0.8, F1 0.667/0.8/1.0, macro-F1 0.822, confusion matrix')


def test_rows_are_true_class():
    # one clip of class 0 predicted as 2: must land in row 0, column 2
    m = compute([0], [2], n_classes=3)
    assert m['confusion_matrix'][0][2] == 1 and m['confusion_matrix'][2][0] == 0
    ok('confusion matrix rows = true class, columns = predicted')


def test_absent_class_counts_as_zero():
    m = compute([0, 1], [0, 1], n_classes=3)
    assert m['per_class_f1'] == [1.0, 1.0, 0.0]
    assert abs(m['macro_f1'] - 2 / 3) < 1e-9
    ok('a class never seen gets F1 0 and still counts in macro-F1')


def test_macro_differs_from_accuracy_when_unbalanced():
    # 9 clips of class 0, 1 of class 1; predict all 0: accuracy 0.9, macro-F1 much lower
    m = compute([0] * 9 + [1], [0] * 10, n_classes=2)
    assert abs(m['accuracy'] - 0.9) < 1e-9
    assert abs(m['macro_f1'] - (18 / 19) / 2) < 1e-9   # F1 class 0 = 18/19, class 1 = 0
    ok('unbalanced: accuracy 0.9 but macro-F1 0.474 (why we report macro-F1)')


def test_helper_and_types():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 10, 500), rng.integers(0, 10, 500)
    m = compute(y, p)
    assert abs(macro_f1(y, p) - m['macro_f1']) < 1e-12
    assert len(m['per_class_f1']) == 10 and np.array(m['confusion_matrix']).shape == (10, 10)
    json.dumps(m)   # numpy ints and floats would fail here
    ok('macro_f1() equals compute()["macro_f1"]; output is JSON-serialisable')


# ---------- Part 2: the real results files ----------

def f1_from_confusion(cm):
    cm = np.asarray(cm, dtype=float)
    tp = np.diag(cm)
    pred, true = cm.sum(axis=0), cm.sum(axis=1)
    denom = pred + true
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)


def load_runs():
    runs = []
    for p in sorted((ROOT / 'results').glob('*/fold*.json')):
        runs.append((p.relative_to(ROOT), json.loads(p.read_text())))
    return runs


def test_results_files():
    runs = load_runs()
    if not runs:
        print('  --  no results/X/fold*.json found, skipping Part 2')
        return
    by_cond = {}
    for path, r in runs:
        by_cond.setdefault(r['condition'], {})[r['test_fold']] = (path, r)
    for cond, folds in sorted(by_cond.items()):
        assert sorted(folds) == list(range(1, 11)), f'{cond}: folds {sorted(folds)}'
    ok(f'every condition has all 10 folds: {", ".join(sorted(by_cond))}')

    for path, r in runs:
        k = r['test_fold']
        assert path.name == f'fold{k}.json' and path.parent.name == r['condition'], path
        train, val = split(k)
        assert r['val_fold'] == val, f'{path}: val_fold {r["val_fold"]}, expected {val}'
        if 'train_folds' in r:
            assert sorted(r['train_folds']) == train, f'{path}: train_folds'
        cm = np.array(r['confusion_matrix'])
        assert cm.shape == (10, 10) and (cm >= 0).all(), f'{path}: confusion shape'
        assert cm.sum() == FOLD_SIZES[k], f'{path}: {cm.sum()} test clips, fold has {FOLD_SIZES[k]}'
        if 'n_test' in r:
            assert r['n_test'] == cm.sum(), f'{path}: n_test'
    ok('file names, fold rotation and test-fold sizes (sum of each confusion matrix) match')

    for path, r in runs:
        cm = np.array(r['confusion_matrix'])
        f1 = f1_from_confusion(cm)
        acc = np.trace(cm) / cm.sum()
        assert abs(acc - r['test_accuracy']) < TOL, f'{path}: accuracy {acc:.5f} vs {r["test_accuracy"]}'
        assert abs(f1.mean() - r['test_macro_f1']) < TOL, f'{path}: macro-F1 {f1.mean():.5f}'
        assert np.allclose(f1, r['per_class_f1'], atol=TOL), f'{path}: per-class F1'
        # and via compute(), by expanding the matrix back into label lists
        y_true = np.repeat(np.arange(10), cm.sum(axis=1))
        y_pred = np.concatenate([np.repeat(np.arange(10), row) for row in cm])
        assert abs(compute(y_true, y_pred)['macro_f1'] - r['test_macro_f1']) < TOL, path
    ok('accuracy, macro-F1 and per-class F1 re-derived from every confusion matrix')

    cnn = [(p, r) for p, r in runs if r['condition'] not in REFERENCES]
    for cond in sorted({r['condition'] for _, r in cnn}):
        commits = {r['git_commit'] for _, r in cnn if r['condition'] == cond}
        assert len(commits) == 1, f'{cond}: folds were trained on different commits {commits}'
    assert not any(r.get('git_dirty') for _, r in cnn), 'a CNN run was made from a dirty tree'
    assert not any(r.get('pilot') for _, r in cnn), 'a pilot run is among the main results'
    epochs = {r['epochs'] for _, r in cnn}
    assert len(epochs) == 1, f'CNN runs use different epoch counts: {epochs}'
    all_commits = sorted({r['git_commit'] for _, r in cnn})
    ok(f'all {len(cnn)} CNN runs: one commit per condition ({", ".join(all_commits)}), '
       f'clean tree, {epochs.pop()} epochs, no pilot')

    for path, r in cnn:
        curve = r['val_curve']
        assert len(curve) == r['epochs'], f'{path}: val_curve length'
        best = int(np.argmax(curve)) + 1
        assert r['best_epoch'] == best, f'{path}: best_epoch {r["best_epoch"]}, argmax {best}'
        if 'val_macro_f1' in r:
            assert abs(curve[best - 1] - r['val_macro_f1']) < TOL, f'{path}: val_macro_f1'
    ok('tested checkpoint = epoch with best validation macro-F1, in every CNN run')

    seeds = [(r['seed'], r['test_fold']) for _, r in cnn if 'seed' in r]
    assert all(s == 1000 + k for s, k in seeds), 'seed != 1000 + test fold'
    ok('seeds = 1000 + test fold')

    # Fine-tuned AST: its own code version and epoch budget, same selection rule and seeds.
    tuned = [(p, r) for p, r in runs if r['condition'] == 'AST']
    if not tuned:
        return
    sources = {r['source_sha256'] for _, r in tuned}
    assert len(sources) == 1, f'AST runs mix code versions: {sources}'
    assert len({r['epochs'] for _, r in tuned}) == 1, 'AST runs use different epoch counts'
    assert not any(r.get('pilot') for _, r in tuned), 'an AST smoke run is among the results'
    for path, r in tuned:
        curve = r['val_curve']
        assert len(curve) == r['epochs'], f'{path}: val_curve length'
        best = int(np.argmax(curve)) + 1
        assert r['best_epoch'] == best, f'{path}: best_epoch {r["best_epoch"]}, argmax {best}'
        assert abs(curve[best - 1] - r['val_macro_f1']) < TOL, f'{path}: val_macro_f1'
        assert r['seed'] == 1000 + r['test_fold'], f'{path}: seed'
    ok(f'all {len(tuned)} AST runs: one code version, equal epochs, best validation epoch tested')


if __name__ == '__main__':
    print('metrics.py')
    test_toy_example()
    test_rows_are_true_class()
    test_absent_class_counts_as_zero()
    test_macro_differs_from_accuracy_when_unbalanced()
    test_helper_and_types()
    print('results files')
    test_results_files()
    print(f'ALL {len(PASSED)} CHECKS PASSED')
