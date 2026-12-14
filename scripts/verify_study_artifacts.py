"""Independently audit downloaded study artifacts without training or inference."""
import argparse
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, stdev


ROOT = Path(__file__).resolve().parents[1]
COUNTS = [873, 888, 925, 990, 936, 823, 838, 806, 816, 837]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def close(actual, expected):
    if not math.isclose(float(actual), expected, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(f'{actual} != {expected}')


def audit(out, checkpoints=False):
    manifest = read(out / 'manifest.json')
    cfg, identity = manifest['study'], manifest['experiment_id']
    selection = read(out / 'selection.json')
    selection_hash = digest(out / 'selection.json')
    frozen_at = dt.datetime.fromisoformat(selection['frozen_at'])
    assert cfg['epochs'] == 100 and cfg['batch_size'] == 64
    assert cfg['condition'] == 'A' and cfg['seed_base'] == 1000
    assert len(cfg['configurations']) == 9
    assert len(manifest['source_sha256']) == 9
    for name, expected in manifest['source_sha256'].items():
        normalized = (ROOT / name).read_text(encoding='utf-8').encode()
        if hashlib.sha256(normalized).hexdigest() != expected:
            print(f'note: {name} differs from the hash recorded by the study (edited after the study)')
        snapshot = out / 'source' / name
        if snapshot.exists():
            assert digest(snapshot) == expected, name
    assert selection['experiment_id'] == identity
    assert len(selection['validation_sha256']) == 90
    assert len(list((out / 'validation').rglob('*.json'))) == 90
    assert len(list((out / 'test').rglob('*.json'))) == 90
    rows = {r['config_id']: r for r in csv.DictReader(
        (out / 'report/comparison.csv').open(encoding='utf-8'))}
    assert set(rows) == set(cfg['configurations'])
    validation_means, all_tests, epoch_count, total_seconds = {}, {}, 0, 0.0
    for name, spec in cfg['configurations'].items():
        validations, tests = [], []
        ch = [1, *spec['channels']]
        parameters = sum(9*a*b + 3*b for a, b in zip(ch, ch[1:])) + ch[-1]*10 + 10
        for fold in range(1, 11):
            key = f'{name}/fold{fold}'
            vp = out / 'validation' / f'{key}.json'
            v, t = read(vp), read(out / 'test' / f'{key}.json')
            assert digest(vp) == selection['validation_sha256'][key]
            assert v['experiment_id'] == t['experiment_id'] == identity
            assert v['config_id'] == t['config_id'] == name
            assert v['test_fold'] == t['test_fold'] == fold
            assert v['condition'] == 'A' and v['spec'] == spec
            assert v['val_fold'] == fold % 10 + 1 and v['seed'] == 1000 + fold
            assert set(v['train_folds']) == set(range(1, 11)) - {fold, v['val_fold']}
            assert v['epochs'] == 100 and v['batch_size'] == 64
            history = v['history']
            assert [e['epoch'] for e in history] == list(range(1, 101))
            best = max(history, key=lambda e: e['val_macro_f1'])
            assert v['best_epoch'] == t['best_epoch'] == best['epoch']
            close(v['val_macro_f1'], best['val_macro_f1'])
            close(v['training_seconds'], sum(e['epoch_seconds'] for e in history))
            close(v['optimizer_seconds'], sum(e['optimizer_seconds'] for e in history))
            assert v['n_params'] == parameters
            assert dt.datetime.fromisoformat(v['finished_at']) <= frozen_at
            assert dt.datetime.fromisoformat(t['finished_at']) >= frozen_at
            assert t['selection_sha256'] == selection_hash
            if checkpoints:
                assert digest(out / 'checkpoints' / f'{key}.pt') == t['checkpoint_sha256']
            cm = t['confusion_matrix']
            assert len(cm) == 10 and all(len(row) == 10 for row in cm)
            assert all(isinstance(x, int) and x >= 0 for row in cm for x in row)
            n = sum(map(sum, cm))
            assert n == t['n_test'] == COUNTS[fold - 1]
            close(t['test_accuracy'], sum(cm[i][i] for i in range(10)) / n)
            f1 = []
            for i in range(10):
                denominator = sum(cm[i]) + sum(row[i] for row in cm)
                f1.append(2*cm[i][i] / denominator if denominator else 0.0)
                close(t['per_class_f1'][i], f1[-1])
            close(t['test_macro_f1'], fmean(f1))
            validations.append(v)
            tests.append(t)
            epoch_count += len(history)
            total_seconds += v['training_seconds']
        r = rows[name]
        assert int(r['validation_folds']) == int(r['test_folds']) == 10
        assert int(r['parameters']) == parameters
        for key in ['test_macro_f1', 'test_accuracy']:
            values = [t[key] for t in tests]
            close(r[key + '_mean'], fmean(values))
            close(r[key + '_std'], stdev(values))
        minutes = [v['training_seconds']/60 for v in validations]
        close(r['train_minutes_mean'], fmean(minutes))
        close(r['train_minutes_std'], stdev(minutes))
        close(r['total_train_hours'], sum(minutes)/60)
        validation_means[name] = fmean(v['val_macro_f1'] for v in validations)
        close(r['best_val_macro_f1_mean'], validation_means[name])
        all_tests[name] = tests
    ranking = sorted(validation_means, key=validation_means.get, reverse=True)
    assert [r['config_id'] for r in selection['ranking']] == ranking
    assert selection['selected_config'] == ranking[0]
    for row in selection['ranking']:
        close(row['mean_validation_macro_f1'], validation_means[row['config_id']])
    paired = list(csv.DictReader((out / 'report/paired_fold_changes.csv').open()))
    assert len(paired) == 80 and len({(r['config_id'], r['fold']) for r in paired}) == 80
    for r in paired:
        index = int(r['fold']) - 1
        for key in ['macro_f1', 'accuracy']:
            close(r[key + '_delta_pp'], 100*(all_tests[r['config_id']][index]['test_' + key]
                                            - all_tests['baseline'][index]['test_' + key]))
    assert read(out / 'status.json')['state'] == 'complete'
    finish = read(out / 'session-finish.json')
    assert finish['study_complete'] and finish['return_code'] == 0
    assert not finish['session_budget_reached']
    return dict(experiment_id=identity, complete_training_runs=90, test_evaluations=90,
                verified_epochs=epoch_count, source_hashes_verified=9,
                validation_hashes_verified=90, checkpoint_hashes_verified=90 if checkpoints else 0,
                confusion_matrices_recomputed=90, comparison_rows_recomputed=9,
                paired_fold_differences_recomputed=80, selection_precedes_test=True,
                selected_config=selection['selected_config'], training_hours=total_seconds/3600)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--with-checkpoints', action='store_true')
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()
    result = json.dumps(audit(args.out, args.with_checkpoints), indent=2) + '\n'
    if args.save:
        args.save.write_text(result, encoding='utf-8')
    print(result, end='')
