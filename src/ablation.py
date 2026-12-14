"""Resumable, validation-first condition-A study. Run: python src/ablation.py all.

Training never loads the held-out test array. Selection must be frozen from all
90 validation results before test evaluation. Outputs are isolated from results/A.
"""
import argparse
import copy
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from data import TrainSet, eval_tensor
from folds import FOLDS, load_fold, load_folds, norm_stats, split
from metrics import compute
from model import SmallCNN, n_params
from train import git_state, seed_everything, write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_COUNTS = [873, 888, 925, 990, 936, 823, 838, 806, 816, 837]
SOURCE_FILES = ['src/ablation.py', 'src/ablation_report.py', 'src/model.py',
                'src/data.py', 'src/folds.py', 'src/metrics.py', 'src/train.py',
                'src/audio.py', 'requirements-lock.txt']
EXPECTED = {
    'baseline': ('baseline', [16, 32, 64, 128], 0.0, 0.001),
    'depth3': ('depth', [16, 32, 64], 0.0, 0.001),
    'depth5': ('depth', [16, 32, 64, 128, 256], 0.0, 0.001),
    'widthHalf': ('width', [8, 16, 32, 64], 0.0, 0.001),
    'widthDouble': ('width', [32, 64, 128, 256], 0.0, 0.001),
    'dropout02': ('dropout', [16, 32, 64, 128], 0.2, 0.001),
    'dropout05': ('dropout', [16, 32, 64, 128], 0.5, 0.001),
    'lr0001': ('learning_rate', [16, 32, 64, 128], 0.0, 0.0001),
    'lr01': ('learning_rate', [16, 32, 64, 128], 0.0, 0.01),
}


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_study(path=ROOT / 'ablation.yaml'):
    cfg = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    fixed = {'condition': 'A', 'epochs': 100, 'batch_size': 64, 'seed_base': 1000,
             'optimizer': 'adam', 'sample_rate': 22050, 'duration_s': 4,
             'n_mels': 64, 'n_fft': 1024, 'hop_length': 512, 'input_shape': [64, 173]}
    if any(cfg.get(k) != v for k, v in fixed.items()):
        raise ValueError('study must preserve the frozen condition-A training/preprocessing protocol')
    specs = cfg['configurations']
    if list(specs) != list(EXPECTED):
        raise ValueError('expected exactly the nine preregistered configurations, in order')
    for name, (factor, channels, dropout, lr) in EXPECTED.items():
        if specs[name] != dict(factor=factor, channels=channels, dropout=dropout, lr=lr):
            raise ValueError(f'{name}: specification differs from the one-factor-at-a-time plan')
    return cfg


def inspect_cache(cache):
    """Verify originals only, and hash original bytes and their indexes."""
    records, names, source_folds = {}, set(), {}
    reference = cache / 'reference' / 'urbansound8k_index_1.0.json'
    official = None
    if reference.exists():
        if hashlib.md5(reference.read_bytes()).hexdigest() != '1c4940e08c1305c49b592f3d9c103e6f':
            raise ValueError('soundata reference index checksum mismatch')
        official = read_json(reference)['clips']
        records['reference/urbansound8k_index_1.0.json'] = {
            'sha256': file_hash(reference), 'bytes': reference.stat().st_size}
    for k, count in zip(FOLDS, OFFICIAL_COUNTS):
        orig, labels, _ = load_fold(cache, k, mmap=True)
        idx_path = cache / 'index' / f'fold{k}.csv'
        idx = pd.read_csv(idx_path)
        if list(idx.columns) != ['slice_file_name', 'classID', 'fsID', 'salience']:
            raise ValueError(f'fold {k}: unexpected index columns')
        if len(labels) != count or orig.dtype != np.float16:
            raise ValueError(f'fold {k}: expected {count} float16 clips')
        if not idx.slice_file_name.is_monotonic_increasing or idx.slice_file_name.duplicated().any():
            raise ValueError(f'fold {k}: index must be sorted and unique')
        if not idx.classID.between(0, 9).all() or not np.isfinite(orig).all():
            raise ValueError(f'fold {k}: invalid labels or nonfinite original data')
        if names.intersection(idx.slice_file_name):
            raise ValueError('a clip appears in multiple folds')
        names.update(idx.slice_file_name)
        for name, source in zip(idx.slice_file_name, idx.fsID):
            if official is not None and official[name[:-4]]['audio'][0] != f'audio/fold{k}/{name}':
                raise ValueError(f'{name}: cache assignment differs from official reference fold')
            if int(name.split('-')[0]) != int(source):
                raise ValueError(f'fold {k}: fsID disagrees with clip name')
            # Official folds have five recordings with different classes in
            # different folds. Preserve these predefined splits; do not repartition.
            group = (int(source), int(name.split('-')[1]))
            if group in source_folds and source_folds[group] != k:
                raise ValueError(f'source/class group {group} crosses folds')
            source_folds[group] = k
        for kind, suffix in [('orig', 'npy'), ('index', 'csv')]:
            rel = f'{kind}/fold{k}.{suffix}'
            path = cache / rel
            records[rel] = {'sha256': file_hash(path), 'bytes': path.stat().st_size}
    return records


def environment(device, threads):
    packages = {p: importlib.metadata.version(p) for p in
                ['torch', 'numpy', 'pandas', 'scikit-learn', 'PyYAML', 'matplotlib']}
    processor = platform.processor()
    if platform.system() == 'Windows':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            processor = winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
    return {'platform': platform.platform(), 'machine': platform.machine(),
            'processor': processor, 'logical_cpus': os.cpu_count(),
            'python': platform.python_version(), 'packages': packages,
            'device': str(device), 'threads': threads, 'interop_threads': 1,
            'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
            'cuda': torch.version.cuda, 'precision': 'float32',
            'memory_format': 'channels_last',
            'train_metrics': 'full original training set in eval mode each epoch',
            'eval_batch_size': 64, 'num_workers': 0}


def ensure_manifest(out, cfg, cache, device, threads):
    source = {name: file_hash(ROOT / name) for name in SOURCE_FILES}
    core = {'schema_version': 1, 'study': cfg, 'source_sha256': source,
            'cache_files': inspect_cache(cache), 'environment': environment(device, threads)}
    identity = digest(core)
    path = out / 'manifest.json'
    if path.exists():
        existing = read_json(path)
        if existing['experiment_id'] != identity:
            raise ValueError('frozen source/data/protocol/environment changed; use a fresh --out')
        return existing
    out.mkdir(parents=True, exist_ok=True)
    for name in SOURCE_FILES:
        dest = out / 'source' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    (out / 'source' / 'ablation.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    commit, dirty = git_state()
    manifest = dict(core, experiment_id=identity, created_at=utc_now(),
                    git_commit=commit, git_dirty=dirty,
                    note='Uncommitted source is identified by SHA-256 and copied into source/.')
    write_json_atomic(path, manifest)
    return manifest


def assert_source(manifest):
    for name, expected in manifest['source_sha256'].items():
        if file_hash(ROOT / name) != expected:
            raise ValueError(f'frozen source changed during experiment: {name}')


def paths(out, config_id, fold):
    stem = f'{config_id}/fold{fold}'
    return {key: out / folder / (stem + suffix) for key, folder, suffix in
            [('validation', 'validation', '.json'), ('checkpoint', 'checkpoints', '.pt'),
             ('test', 'test', '.json')]}


def save_torch_atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def random_state(generator):
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(), 'shuffle': generator.get_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_random(state, generator):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    generator.set_state(state['shuffle'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


@torch.no_grad()
def evaluate(model, x, y, device, batch=64):
    """Consistent eval mode and full ten-class metrics, including cross-entropy."""
    model.eval()
    preds, total = [], 0.0
    for i in range(0, len(y), batch):
        logits = model(x[i:i + batch].to(device, memory_format=torch.channels_last))
        target = torch.as_tensor(y[i:i + batch], dtype=torch.long, device=device)
        total += torch.nn.functional.cross_entropy(logits, target, reduction='sum').item()
        preds.extend(logits.argmax(1).cpu().tolist())
    result = compute(y, preds)
    result['loss'] = total / len(y)
    return result


def train_one(config_id, fold, cfg, cache, out, manifest, device,
              *, epoch_limit=None, log=print):
    """epoch_limit is only for isolated synthetic integration tests, not the CLI."""
    assert_source(manifest)
    spec = cfg['configurations'][config_id]
    p = paths(out, config_id, fold)
    if p['validation'].exists():
        result = read_json(p['validation'])
        if (result['experiment_id'] != manifest['experiment_id']
                or result['epochs'] != cfg['epochs'] or not p['checkpoint'].exists()):
            raise ValueError('finished run does not match manifest or checkpoint is missing')
        log(f'{config_id} fold {fold}: complete; skipping', flush=True)
        return result

    train_folds, val_fold = split(fold)
    seed = cfg['seed_base'] + fold
    orig, train_y, _ = load_folds(cache, train_folds)  # Never load test data here.
    val_orig, val_y, _ = load_folds(cache, [val_fold])
    mean, std = norm_stats(orig)
    dataset = TrainSet(orig, train_y, [], mean, std, 0.0, seed=seed + 7919)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=cfg['batch_size'], shuffle=True,
                        generator=generator, num_workers=0)
    x_train, x_val = eval_tensor(orig, mean, std), eval_tensor(val_orig, mean, std)
    seed_everything(seed)
    model = SmallCNN(channels=spec['channels'], dropout=spec['dropout']).to(
        device, memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=spec['lr'])
    history, best_f1, best_epoch, best_state = [], -1.0, 0, None
    training_seconds = 0.0
    if p['checkpoint'].exists():
        saved = torch.load(p['checkpoint'], map_location='cpu', weights_only=False)
        if saved['experiment_id'] != manifest['experiment_id']:
            raise ValueError('checkpoint belongs to another experiment')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        # PyTorch moves Adam state to the parameter device when loading.
        history = saved['history']
        best_f1, best_epoch, best_state = saved['best_f1'], saved['best_epoch'], saved['best_model']
        training_seconds = saved['training_seconds']
        restore_random(saved['rng'], generator)
        log(f'{config_id} fold {fold}: resuming after epoch {len(history)}', flush=True)
    log(f'{config_id} fold {fold}: train={train_folds}, val={val_fold}, seed={seed}, '
        f'channels={spec["channels"]}, dropout={spec["dropout"]}, lr={spec["lr"]}, '
        f'{n_params(model):,} params, {device}', flush=True)

    budget = cfg['epochs']
    stop = min(budget, epoch_limit) if epoch_limit is not None else budget
    for epoch in range(len(history) + 1, stop + 1):
        synchronize(device)
        start = time.perf_counter()
        model.train()
        online_loss, total = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device, memory_format=torch.channels_last), yb.to(device)
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(xb), yb)
            if not torch.isfinite(loss):
                raise RuntimeError(f'{config_id} fold {fold} epoch {epoch}: nonfinite loss')
            loss.backward()
            optimizer.step()
            online_loss += loss.item() * len(yb)
            total += len(yb)
        synchronize(device)
        update_seconds = time.perf_counter() - start
        tr = evaluate(model, x_train, train_y, device)
        va = evaluate(model, x_val, val_y, device)
        synchronize(device)
        seconds = time.perf_counter() - start
        training_seconds += seconds
        row = {'epoch': epoch, 'online_train_loss': online_loss / total,
               'optimizer_seconds': update_seconds, 'epoch_seconds': seconds}
        for prefix, result in [('train', tr), ('val', va)]:
            for metric in ['loss', 'accuracy', 'macro_f1']:
                row[f'{prefix}_{metric}'] = result[metric]
        history.append(row)
        if va['macro_f1'] > best_f1:
            best_f1, best_epoch, best_state = va['macro_f1'], epoch, cpu_state(model)
        saved = {'experiment_id': manifest['experiment_id'], 'config_id': config_id,
                 'fold': fold, 'model': cpu_state(model), 'optimizer': optimizer.state_dict(),
                 'best_model': best_state, 'best_f1': best_f1, 'best_epoch': best_epoch,
                 'history': history, 'training_seconds': training_seconds,
                 'rng': random_state(generator), 'normalization_mean': mean,
                 'normalization_std': std}
        save_torch_atomic(p['checkpoint'], saved)
        write_json_atomic(out / 'progress' / config_id / f'fold{fold}.json',
                          {'experiment_id': manifest['experiment_id'], 'config_id': config_id,
                           'test_fold': fold, 'epochs_completed': epoch, 'history': history})
        write_json_atomic(out / 'status.json',
                          {'state': 'training', 'config_id': config_id, 'fold': fold,
                           'epoch': epoch, 'epochs': budget, 'best_epoch': best_epoch,
                           'best_validation_macro_f1': best_f1,
                           'updated_at': utc_now(), 'epoch_seconds': seconds,
                           'latest_metrics': row})
        log(f'  epoch {epoch:3}/{budget}: train loss={tr["loss"]:.4f}, '
            f'acc={tr["accuracy"]:.4f}, F1={tr["macro_f1"]:.4f}; '
            f'val loss={va["loss"]:.4f}, acc={va["accuracy"]:.4f}, '
            f'F1={va["macro_f1"]:.4f}; best={best_f1:.4f}@{best_epoch}; {seconds:.1f}s',
            flush=True)
        if epoch == 1 or epoch % 10 == 0 or epoch == budget:
            from ablation_report import plot_progress
            plot_progress(out, config_id, fold, history, budget)
    if len(history) != budget:
        return None
    result = {'experiment_id': manifest['experiment_id'], 'config_id': config_id,
              'condition': 'A', 'spec': spec, 'test_fold': fold, 'val_fold': val_fold,
              'train_folds': train_folds, 'seed': seed, 'epochs': budget,
              'batch_size': cfg['batch_size'], 'n_train': len(train_y), 'n_val': len(val_y),
              'n_params': n_params(model), 'best_epoch': best_epoch,
              'val_macro_f1': best_f1, 'history': history,
              'training_seconds': training_seconds,
              'optimizer_seconds': sum(r['optimizer_seconds'] for r in history),
              'timing_definition': 'sum of epoch train + train-eval + validation seconds; '
                                   'excludes data loading, checkpoint I/O, pauses and test',
              'finished_at': utc_now()}
    write_json_atomic(p['validation'], result)
    return result


def validation_results(out, cfg, manifest):
    runs = []
    for name in cfg['configurations']:
        for fold in FOLDS:
            path = paths(out, name, fold)['validation']
            if not path.exists():
                raise ValueError(f'cannot select/evaluate: missing {name} validation fold {fold}')
            run = read_json(path)
            if (run['experiment_id'] != manifest['experiment_id'] or run['condition'] != 'A'
                    or run['config_id'] != name or run['test_fold'] != fold
                    or run['epochs'] != cfg['epochs'] or len(run['history']) != cfg['epochs']
                    or run['seed'] != cfg['seed_base'] + fold
                    or run['spec'] != cfg['configurations'][name]
                    or run['batch_size'] != cfg['batch_size']
                    or (run['train_folds'], run['val_fold']) != split(fold)):
                raise ValueError(f'{path}: incompatible or incomplete validation result')
            f1 = [r['val_macro_f1'] for r in run['history']]
            if (run['val_macro_f1'] != max(f1) or run['best_epoch'] != f1.index(max(f1)) + 1):
                raise ValueError(f'{path}: invalid best checkpoint selection')
            if any(k.startswith('test_') and k != 'test_fold' for k in run):
                raise ValueError('test metrics found in validation-stage data')
            runs.append(run)
    return runs


def freeze_selection(out, cfg, manifest):
    runs = validation_results(out, cfg, manifest)
    hashes = {f'{r["config_id"]}/fold{r["test_fold"]}':
              file_hash(paths(out, r['config_id'], r['test_fold'])['validation']) for r in runs}
    ranking = [{'config_id': name, 'mean_validation_macro_f1':
                float(np.mean([r['val_macro_f1'] for r in runs if r['config_id'] == name]))}
               for name in cfg['configurations']]
    ranking.sort(key=lambda r: -r['mean_validation_macro_f1'])  # stable tie: registry order
    body = {'experiment_id': manifest['experiment_id'], 'criterion':
            'mean best validation macro-F1 over all ten folds; ties use registry order',
            'selected_config': ranking[0]['config_id'], 'ranking': ranking,
            'validation_sha256': hashes}
    path = out / 'selection.json'
    if path.exists():
        existing = read_json(path)
        if any(existing[k] != v for k, v in body.items()):
            raise ValueError('frozen validation selection has changed; refusing test evaluation')
        return existing
    if any((out / 'test').rglob('*.json')):
        raise ValueError('test results already exist without a frozen selection')
    selection = dict(body, frozen_at=utc_now())
    write_json_atomic(path, selection)
    return selection


def test_one(config_id, fold, cfg, cache, out, manifest, selection, device):
    assert_source(manifest)
    selection_path = out / 'selection.json'
    if not selection_path.exists() or read_json(selection_path) != selection:
        raise ValueError('test evaluation requires a matching frozen validation selection')
    p = paths(out, config_id, fold)
    key = f'{config_id}/fold{fold}'
    if file_hash(p['validation']) != selection['validation_sha256'][key]:
        raise ValueError('validation result changed after configuration selection')
    if p['test'].exists():
        result = read_json(p['test'])
        if (result['experiment_id'] != manifest['experiment_id']
                or result['selection_sha256'] != file_hash(selection_path)):
            raise ValueError('test result provenance mismatch')
        return result
    saved = torch.load(p['checkpoint'], map_location='cpu', weights_only=False)
    val = read_json(p['validation'])
    if (saved['experiment_id'] != manifest['experiment_id']
            or saved['best_epoch'] != val['best_epoch'] or saved['fold'] != fold
            or saved['config_id'] != config_id or len(saved['history']) != cfg['epochs']):
        raise ValueError('best checkpoint does not match completed validation run')
    spec = cfg['configurations'][config_id]
    model = SmallCNN(channels=spec['channels'], dropout=spec['dropout']).to(
        device, memory_format=torch.channels_last)
    model.load_state_dict(saved['best_model'])
    # First and only test prediction pass for this completed configuration/fold.
    test_orig, test_y, _ = load_folds(cache, [fold])
    x = eval_tensor(test_orig, saved['normalization_mean'], saved['normalization_std'])
    synchronize(device)
    start = time.perf_counter()
    metrics = evaluate(model, x, test_y, device)
    synchronize(device)
    result = {'experiment_id': manifest['experiment_id'], 'config_id': config_id,
              'test_fold': fold, 'n_test': len(test_y), 'best_epoch': val['best_epoch'],
              'selection_sha256': file_hash(selection_path),
              'checkpoint_sha256': file_hash(p['checkpoint']),
              'test_seconds': time.perf_counter() - start,
              'test_accuracy': metrics['accuracy'], 'test_macro_f1': metrics['macro_f1'],
              'test_loss': metrics['loss'], 'per_class_f1': metrics['per_class_f1'],
              'confusion_matrix': metrics['confusion_matrix'], 'finished_at': utc_now()}
    write_json_atomic(p['test'], result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['all', 'train', 'select', 'evaluate', 'report'])
    parser.add_argument('--cache', type=Path, default=ROOT / 'cache')
    parser.add_argument('--out', type=Path, default=ROOT / 'experiments' / 'cnnStudy')
    parser.add_argument('--config', type=Path, default=ROOT / 'ablation.yaml')
    parser.add_argument('--configs', nargs='+', choices=list(EXPECTED))
    parser.add_argument('--folds', nargs='+', type=int, choices=FOLDS)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error('--threads must be positive')
    if args.stage != 'train' and (args.configs or args.folds):
        parser.error('subsets are only for train; select/evaluate/report always check all 90 runs')
    cfg = load_study(args.config)
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available()
                          else 'cpu' if args.device == 'auto' else args.device)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # filelock is a PyTorch dependency. The OS lock is released on a crash.
    from filelock import FileLock
    from ablation_report import make_report
    with FileLock(str(out / 'study.lock'), timeout=0):
        manifest = ensure_manifest(out, cfg, args.cache.resolve(), device, args.threads)
        try:
            if args.stage in ['all', 'train']:
                # Rotate configs within each fold so initial timings cover all architectures.
                for fold in args.folds or FOLDS:
                    for name in args.configs or cfg['configurations']:
                        train_one(name, fold, cfg, args.cache, out, manifest, device)
                        make_report(out, cfg, manifest)
            if args.stage in ['all', 'select', 'evaluate']:
                selection = freeze_selection(out, cfg, manifest)
                print(f'Frozen validation choice: {selection["selected_config"]}', flush=True)
            if args.stage in ['all', 'evaluate']:
                for name in cfg['configurations']:
                    for fold in FOLDS:
                        test_one(name, fold, cfg, args.cache, out, manifest, selection, device)
                write_json_atomic(out / 'status.json',
                                  {'state': 'complete', 'training_runs': 90, 'test_runs': 90,
                                   'updated_at': utc_now()})
            make_report(out, cfg, manifest)
        except BaseException as error:
            write_json_atomic(out / 'last_error.json',
                              {'type': type(error).__name__, 'message': str(error),
                               'at': utc_now()})
            raise
    return 0


if __name__ == '__main__':
    sys.exit(main())
