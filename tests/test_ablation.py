"""Protocol, leakage, resume and aggregation checks, using isolated fake data."""
import copy
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tests'))
import ablation as study
from ablation_report import comparison_rows, make_report
from model import SmallCNN, n_params
from test_pipeline import make_fake_cache

torch.set_num_threads(1)


def silent(*args, **kwargs):
    pass


def small_config(epochs=3):
    cfg = study.load_study()
    cfg['epochs'] = epochs  # Internal unit tests only. The real CLI enforces 100.
    return cfg


def fake_manifest():
    return {'experiment_id': 'isolated-synthetic-test', 'source_sha256': {},
            'environment': {'platform': 'synthetic', 'python': 'test',
                            'packages': {'torch': torch.__version__},
                            'device': 'cpu', 'threads': 1}}


def test_grid_and_baseline_equivalence():
    cfg = study.load_study()
    assert len(cfg['configurations']) == 9
    expected_counts = {'baseline': 98922, 'depth3': 24170, 'depth5': 395882,
                       'widthHalf': 25274, 'widthDouble': 391370}
    for name, spec in cfg['configurations'].items():
        model = SmallCNN(channels=spec['channels'], dropout=spec['dropout']).eval()
        assert model(torch.randn(2, 1, 64, 173)).shape == (2, 10)
        if name in expected_counts:
            assert n_params(model) == expected_counts[name]
    # The parameter names and exact default computation remain backward compatible.
    model = SmallCNN().eval()
    x = torch.randn(2, 1, 64, 173)
    assert torch.equal(model(x), model.head(model.features(x).mean((2, 3))))
    assert model.dropout.p == 0
    for bad in [[], [0], [16] * 7]:
        with pytest.raises(ValueError):
            SmallCNN(channels=bad)
    with pytest.raises(ValueError):
        SmallCNN(dropout=1)


def test_dropout_acts_on_pooled_classifier_input():
    model = SmallCNN(dropout=0.5).train()
    captured = {}
    handle = model.head.register_forward_pre_hook(
        lambda module, args: captured.update(classifier_input=args[0].detach().clone()))
    model(torch.randn(8, 1, 64, 173))
    handle.remove()
    x = captured['classifier_input']
    assert x.shape == (8, 128)
    assert 0.35 < (x == 0).float().mean().item() < 0.65


def test_config_rejects_protocol_or_factor_drift(tmp_path):
    import yaml
    cfg = study.load_study()
    cfg['configurations']['dropout02']['lr'] = 0.01
    path = tmp_path / 'bad.yaml'
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    with pytest.raises(ValueError, match='one-factor'):
        study.load_study(path)
    cfg = study.load_study()
    cfg['epochs'] = 2
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    with pytest.raises(ValueError, match='frozen'):
        study.load_study(path)


def test_exact_epoch_resume_with_dropout_and_no_test_load(tmp_path):
    cache = tmp_path / 'cache'
    make_fake_cache(cache, per_fold=10)
    cfg, manifest = small_config(), fake_manifest()
    original_loader = study.load_folds
    seen = []

    def guarded(cache, folds, *args, **kwargs):
        assert 1 not in folds, 'training loaded held-out test fold'
        seen.extend(folds)
        return original_loader(cache, folds, *args, **kwargs)

    complete, resumed = tmp_path / 'full', tmp_path / 'resumed'
    with patch.object(study, 'load_folds', side_effect=guarded):
        full = study.train_one('dropout05', 1, cfg, cache, complete, manifest,
                               torch.device('cpu'), log=silent)
        assert study.train_one('dropout05', 1, cfg, cache, resumed, manifest,
                               torch.device('cpu'), epoch_limit=1, log=silent) is None
        assert not study.paths(resumed, 'dropout05', 1)['validation'].exists()
        again = study.train_one('dropout05', 1, cfg, cache, resumed, manifest,
                                torch.device('cpu'), log=silent)
    assert set(seen) == set(range(2, 11))
    for a, b in zip(full['history'], again['history']):
        for key in ['online_train_loss', 'train_loss', 'train_accuracy', 'train_macro_f1',
                    'val_loss', 'val_accuracy', 'val_macro_f1']:
            assert a[key] == b[key], (key, a[key], b[key])
    assert full['best_epoch'] == again['best_epoch']
    assert full['val_macro_f1'] == again['val_macro_f1']
    a = torch.load(study.paths(complete, 'dropout05', 1)['checkpoint'], weights_only=False)
    b = torch.load(study.paths(resumed, 'dropout05', 1)['checkpoint'], weights_only=False)
    assert all(torch.equal(a['model'][key], b['model'][key]) for key in a['model'])
    # Existing completed runs skip without touching data.
    with patch.object(study, 'load_folds', side_effect=AssertionError('unexpected load')):
        assert study.train_one('dropout05', 1, cfg, cache, resumed, manifest,
                               torch.device('cpu'), log=silent) == again


def write_fake_validations(out, cfg, manifest):
    for name, spec in cfg['configurations'].items():
        for fold in range(1, 11):
            # The LR setting wins on validation, independently of any test score.
            f1 = 0.6 + (0.05 if name == 'lr0001' else 0) + fold/1000
            history = [dict(epoch=e, online_train_loss=1/e, optimizer_seconds=1.,
                            epoch_seconds=2., train_loss=1/e, val_loss=1.1/e,
                            train_accuracy=0.8, val_accuracy=0.7,
                            train_macro_f1=0.8, val_macro_f1=f1)
                       for e in range(1, cfg['epochs']+1)]
            r = dict(experiment_id=manifest['experiment_id'], config_id=name, condition='A',
                     spec=spec, test_fold=fold, val_fold=study.split(fold)[1],
                     train_folds=study.split(fold)[0], seed=cfg['seed_base']+fold,
                     epochs=cfg['epochs'], batch_size=cfg['batch_size'], best_epoch=1,
                     val_macro_f1=f1, history=history, n_params=n_params(
                         SmallCNN(channels=spec['channels'], dropout=spec['dropout'])),
                     training_seconds=120+fold, optimizer_seconds=60.)
            study.write_json_atomic(study.paths(out, name, fold)['validation'], r)


def test_selection_requires_90_validation_jobs_and_freezes_before_test(tmp_path):
    cfg, manifest = small_config(2), fake_manifest()
    with pytest.raises(ValueError, match='missing'):
        study.freeze_selection(tmp_path, cfg, manifest)
    assert not (tmp_path / 'selection.json').exists()
    write_fake_validations(tmp_path, cfg, manifest)
    selection = study.freeze_selection(tmp_path, cfg, manifest)
    assert selection['selected_config'] == 'lr0001'
    assert len(selection['validation_sha256']) == 90
    assert study.freeze_selection(tmp_path, cfg, manifest) == selection
    path = study.paths(tmp_path, 'baseline', 1)['validation']
    r = study.read_json(path)
    r['history'][1]['val_macro_f1'] = 0.99
    r.update(val_macro_f1=0.99, best_epoch=2)
    study.write_json_atomic(path, r)
    with pytest.raises(ValueError, match='selection has changed'):
        study.freeze_selection(tmp_path, cfg, manifest)


def test_test_stage_requires_frozen_selection_and_skips_completed(tmp_path):
    cfg, manifest = small_config(2), fake_manifest()
    with pytest.raises(ValueError, match='frozen'):
        study.test_one('baseline', 1, cfg, tmp_path, tmp_path, manifest, {}, torch.device('cpu'))
    write_fake_validations(tmp_path, cfg, manifest)
    selection = study.freeze_selection(tmp_path, cfg, manifest)
    cache = tmp_path / 'cache'
    make_fake_cache(cache, per_fold=10)
    path = study.paths(tmp_path, 'baseline', 1)['checkpoint']
    study.save_torch_atomic(path, dict(experiment_id=manifest['experiment_id'],
                           config_id='baseline', fold=1, best_epoch=1,
                           history=[{}, {}], best_model=SmallCNN().state_dict(),
                           normalization_mean=np.zeros((64, 1), np.float32),
                           normalization_std=np.ones((64, 1), np.float32)))
    r = study.test_one('baseline', 1, cfg, cache, tmp_path, manifest, selection,
                       torch.device('cpu'))
    assert r['n_test'] == 10 and sum(map(sum, r['confusion_matrix'])) == 10
    with patch.object(study, 'load_folds', side_effect=AssertionError('test predicted twice')):
        assert study.test_one('baseline', 1, cfg, cache, tmp_path, manifest, selection,
                              torch.device('cpu')) == r


def test_aggregation_uses_all_ten_folds_and_sample_sd(tmp_path):
    cfg, manifest = small_config(2), fake_manifest()
    write_fake_validations(tmp_path, cfg, manifest)
    selection = study.freeze_selection(tmp_path, cfg, manifest)
    for name in cfg['configurations']:
        for fold in range(1, 11):
            study.write_json_atomic(study.paths(tmp_path, name, fold)['test'],
                                    dict(experiment_id=manifest['experiment_id'], config_id=name,
                                         test_fold=fold, test_accuracy=0.5+fold/100,
                                         test_macro_f1=0.4+fold/100))
    rows = make_report(tmp_path, cfg, manifest)
    baseline = rows[0]
    assert baseline['test_macro_f1_mean'] == pytest.approx(0.455)
    assert baseline['test_macro_f1_std'] == pytest.approx(np.std(np.arange(1, 11)/100, ddof=1))
    assert baseline['train_val_accuracy_gap_at_best_mean'] == pytest.approx(0.1)
    report = (tmp_path / 'report' / 'REPORT.md').read_text(encoding='utf-8')
    assert '90/90 trained' in report and 'lr0001' in report
    assert (tmp_path / 'report' / 'training_validation_curves.png').stat().st_size > 1000
    partial = {name: {} for name in cfg['configurations']}
    partial['baseline'] = {1: dict(test_accuracy=0.99, test_macro_f1=0.99)}
    empty = {name: {} for name in cfg['configurations']}
    assert comparison_rows(cfg, empty, partial)[0]['test_macro_f1_mean'] is None


def test_source_freeze_detects_changes():
    with pytest.raises(ValueError, match='source changed'):
        study.assert_source({'source_sha256': {'src/model.py': 'not-the-current-hash'}})
