"""Runner: train one condition on one test fold and write its results file.

Usage, from the repository root:
    python src/train.py --overfit                          # sanity check on 64 real clips
    python src/train.py --pilot --condition core --test_fold 1    # pilot: no test scores
    python src/train.py --condition core pitch stretch --test_fold 1 2 3 4 5 6 7 8 9 10   # main runs

Per run (condition X, test fold k):
    validation fold = k % 10 + 1, the other 8 folds train;
    seed = seed_base + k for weights, batch order and swaps;
    fixed number of epochs (config.yaml), no early stopping;
    after each epoch: macro-F1 on the validation fold; keep the best weights;
    at the end: the best weights predict the test fold ONCE.
Writes results/X/fold{k}.json and checkpoints/X/fold{k}.pt. A run whose results
file exists is skipped, so a crash or disconnect never costs finished runs.
"""
import argparse
import copy
import datetime
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from data import MixTrainSet, TrainSet, eval_tensor
from folds import AUGMENTATIONS, BCE_CONTROLS, MIX_CLASSES, load_folds, load_mixes, norm_stats, split
from metrics import compute, macro_f1
from model import SmallCNN, n_params

ROOT = Path(__file__).resolve().parents[1]


def load_config():
    with open(ROOT / 'config.yaml') as f:
        return yaml.safe_load(f)


def git_state():
    """Short commit hash and whether tracked files have uncommitted changes."""
    try:
        commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT,
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'],
                               cwd=ROOT, capture_output=True, text=True,
                               check=True).stdout.strip() != ''
        return commit, dirty
    except Exception:
        return 'unknown', True


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def predict(model, x, device, batch=256):
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        out.append(model(x[i:i + batch].to(device)).argmax(dim=1).cpu())
    return torch.cat(out).numpy()


def write_json_atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def run(condition, test_fold, cfg, cache, out_root, epochs, pilot, device, log=print):
    tag = 'pilot' if pilot else condition
    res_path = out_root / 'results' / tag / (f'{condition}_fold{test_fold}.json' if pilot
                                             else f'fold{test_fold}.json')
    if res_path.exists():
        log(f'{condition} fold {test_fold}: done, skipping ({res_path})')
        return json.loads(res_path.read_text())

    train_folds, val_fold = split(test_fold)
    is_mix = condition in MIX_CLASSES
    is_bce_control = condition in BCE_CONTROLS
    use_bce = is_mix or is_bce_control
    kinds = [] if (is_mix or is_bce_control) else AUGMENTATIONS[condition]
    seed = cfg['seed_base'] + test_fold
    t_start = time.time()

    # data: training originals (+ variants), validation and test originals only
    tr_orig, tr_y, tr_var = load_folds(cache, train_folds, kinds)
    va_orig, va_y, _ = load_folds(cache, [val_fold])
    mean, std = norm_stats(tr_orig)          # from the 8 training folds of THIS run only
    if is_mix:
        mix_x, mix_y = load_mixes(cache, condition, train_folds)
        train_set = MixTrainSet(tr_orig, tr_y, mix_x, mix_y, mean, std,
                                cfg['swap_prob'], seed=seed + 7919)
    elif is_bce_control:                     # originals only, float one-hot targets, never swaps
        train_set = MixTrainSet(tr_orig, tr_y, np.zeros((0,) + tr_orig.shape[1:], np.float16),
                                np.zeros((0, 10), np.uint8), mean, std, 0.0, seed=seed + 7919)
    else:
        train_set = TrainSet(tr_orig, tr_y, [tr_var[k] for k in kinds], mean, std,
                             cfg['swap_prob'], seed=seed + 7919)
    shuffle_gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_set, batch_size=cfg['batch_size'], shuffle=True,
                        generator=shuffle_gen, num_workers=0)
    x_val = eval_tensor(va_orig, mean, std)

    seed_everything(seed)                    # same initial weights in every condition
    model = SmallCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    loss_fn = nn.BCEWithLogitsLoss() if use_bce else nn.CrossEntropyLoss()

    log(f'{condition} fold {test_fold}: train folds {train_folds}, val fold {val_fold}, '
        f'{len(tr_y)} train clips, {len(va_y)} val clips, variants {condition if is_mix else kinds}, '
        f'{epochs} epochs, {len(loader)} batches/epoch, {n_params(model)} params, {device}')

    best_f1, best_epoch, best_state = -1.0, 0, None
    val_curve, loss_curve, swap_share = [], [], []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        train_set.n_swapped = 0
        total, n = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
            n += len(yb)
        f1 = macro_f1(va_y, predict(model, x_val, device))
        val_curve.append(round(f1, 5))
        loss_curve.append(round(total / n, 5))
        swap_share.append(round(train_set.n_swapped / len(train_set), 4))
        if f1 > best_f1:
            best_f1, best_epoch = f1, epoch
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
        log(f'  epoch {epoch:3d}  loss {total / n:.4f}  val macro-F1 {f1:.4f}  '
            f'(best {best_f1:.4f} @ {best_epoch})  swapped {swap_share[-1]:.0%}  '
            f'{time.time() - t0:.1f} s')

    ckpt = out_root / 'checkpoints' / tag / res_path.with_suffix('.pt').name
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, ckpt)
    model.load_state_dict(best_state)

    commit, dirty = git_state()
    result = {
        'condition': condition, 'test_fold': test_fold, 'val_fold': val_fold,
        'train_folds': train_folds, 'pilot': pilot,
        'git_commit': commit, 'git_dirty': dirty,
        'seed': seed, 'epochs': epochs, 'batch_size': cfg['batch_size'], 'lr': cfg['lr'],
        'swap_prob': cfg['swap_prob'] if kinds or is_mix else 0.0,
        'n_train': int(len(tr_y)), 'n_val': int(len(va_y)), 'n_params': n_params(model),
        'best_epoch': best_epoch, 'val_macro_f1': round(best_f1, 5),
        'val_curve': val_curve, 'train_loss_curve': loss_curve,
        'swap_share_curve': swap_share,
        'device': torch.cuda.get_device_name(0) if device.type == 'cuda' else str(device),
        'torch_version': torch.__version__,
    }
    if is_mix:
        result.update(loss='BCEWithLogitsLoss', n_train_mixes=len(mix_y))
    elif is_bce_control:
        result.update(loss='BCEWithLogitsLoss', n_train_mixes=0)
    if not pilot:                            # the test fold is touched once, here
        te_orig, te_y, _ = load_folds(cache, [test_fold])
        m = compute(te_y, predict(model, eval_tensor(te_orig, mean, std), device))
        result.update({'n_test': int(len(te_y)), 'test_accuracy': round(m['accuracy'], 5),
                       'test_macro_f1': round(m['macro_f1'], 5),
                       'per_class_f1': [round(v, 5) for v in m['per_class_f1']],
                       'confusion_matrix': m['confusion_matrix']})
        log(f'{condition} fold {test_fold}: TEST macro-F1 {m["macro_f1"]:.4f}, '
            f'accuracy {m["accuracy"]:.4f} (best val epoch {best_epoch})')
    result['train_minutes'] = round((time.time() - t_start) / 60, 2)
    result['finished_at'] = datetime.datetime.now().isoformat(timespec='seconds')
    write_json_atomic(res_path, result)
    log(f'saved {res_path}')
    return result


def overfit_check(cfg, cache, device, n=64, steps=200):
    """Can the model memorise 64 real training clips? If not, labels or the loop are broken."""
    train_folds, _ = split(1)
    orig, y, _ = load_folds(cache, train_folds[:1])
    rng = np.random.default_rng(0)
    pick = rng.choice(len(y), size=n, replace=False)
    mean, std = norm_stats(orig)
    x = eval_tensor(orig[pick], mean, std).to(device)
    yt = torch.from_numpy(y[pick]).to(device)
    seed_everything(0)
    model = SmallCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    loss_fn = nn.CrossEntropyLoss()
    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(x), yt)
        loss.backward()
        opt.step()
        if step % 50 == 0:
            acc = (predict(model, x.cpu(), device) == y[pick]).mean()
            print(f'  step {step}: loss {loss.item():.4f}, train accuracy {acc:.2%}')
    acc = (predict(model, x.cpu(), device) == y[pick]).mean()
    print('OVERFIT CHECK PASSED' if acc >= 0.95 else
          f'OVERFIT CHECK FAILED: only {acc:.0%} of 64 clips memorised')
    return acc >= 0.95


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--condition', nargs='+', choices=[*AUGMENTATIONS, *MIX_CLASSES, *BCE_CONTROLS], default=['core'])
    p.add_argument('--test_fold', type=int, nargs='+', default=[1])
    p.add_argument('--pilot', action='store_true',
                   help='pilot_epochs from config, validation only, never touches the test fold')
    p.add_argument('--overfit', action='store_true', help='only run the overfit check')
    p.add_argument('--cache', help='cache folder (default: paths.cache in config.yaml)')
    p.add_argument('--out', help='where results/ and checkpoints/ go (default: repo root)')
    p.add_argument('--epochs', type=int, help='override; only allowed with --pilot')
    p.add_argument('--allow_dirty', action='store_true',
                   help='allow main runs with uncommitted code changes (do not use for real runs)')
    p.add_argument('--cpu', action='store_true')
    a = p.parse_args(argv)

    cfg = load_config()
    cache = Path(a.cache) if a.cache else ROOT / cfg['paths']['cache']
    out_root = Path(a.out) if a.out else ROOT
    device = torch.device('cuda' if torch.cuda.is_available() and not a.cpu else 'cpu')
    if device.type == 'cpu':
        print('WARNING: no GPU found, training on CPU will be slow')

    if a.overfit:
        return 0 if overfit_check(cfg, cache, device) else 1

    if a.pilot:
        epochs = a.epochs or cfg['pilot_epochs']
    else:
        if a.epochs:
            sys.exit('--epochs is only for --pilot; main runs use epochs from config.yaml')
        if cfg['epochs'] is None:
            sys.exit('epochs is not set in config.yaml yet: run the pilot first')
        epochs = cfg['epochs']
        commit, dirty = git_state()
        if dirty and not a.allow_dirty:
            sys.exit(f'uncommitted changes to tracked files (commit {commit}). Main runs must '
                     f'use a clean, committed version: commit or stash first.')

    for cond in a.condition:
        for k in a.test_fold:
            run(cond, k, cfg, cache, out_root, epochs, a.pilot, device)
    return 0


if __name__ == '__main__':
    sys.exit(main())
