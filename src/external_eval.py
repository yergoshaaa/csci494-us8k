"""Validation: score the trained fold models on an external test set (final check only).

    python src/external_eval.py \
        --manifest ../data/external_us8k/manifest.csv \
        --checkpoints ../data/us8k_model_outputs_v1.0-frozen/checkpoints \
        --cache cache --results results --conditions core pitch stretch --out results/external

For every condition X and fold model k (checkpoints/X/fold{k}.pt):
  1. Sanity check: re-score the US8K test fold k with the checkpoint and compare with
     results/X/fold{k}.json. A mismatch means a wrong checkpoint or wrong normalisation.
  2. External set: log-mel through src/audio.py (load -> fix_4s -> logmel), normalised
     with the mean/std of model k's 8 training folds (as in training), top-1 over all
     10 outputs. Accuracy, macro-F1, per-class F1, hits and the confusion matrix.

Writes results/external/X/fold{k}.json (with per-clip predictions and probabilities),
summary.csv (one row per run) and summary.md (mean ± sample std over the 10 fold
models, paired differences against each --pair_against condition (default: the first
condition), the US8K re-scoring check, per-class F1, per-source accuracy, pooled
confusion matrices). Nothing here is tuned on the external set.
Wording rule: describe differences and how many folds improved; never "significant".

All nine conditions, mixes compared with coreBCE (same loss) as well as with core:

    python src/external_eval.py --cpu --manifest ../data/external_us8k/manifest.csv \
        --checkpoints checkpoints --cache cache --results results --out results/external \
        --conditions core coreBCE pitch stretch pitchStretch mix2 mix2Aug mix3 mix2Gaussian \
        --pair_against core coreBCE

Add --summary_only to rebuild summary.csv / summary.md from the saved fold JSONs in
--out without scoring any model (no checkpoints or cache needed).
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audio import fix_4s, load, logmel            # noqa: E402
from data import eval_tensor                       # noqa: E402
from folds import FOLDS, load_folds, norm_stats, split  # noqa: E402
from metrics import N_CLASSES, compute             # noqa: E402
from model import SmallCNN                         # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['air_conditioner', 'car_horn', 'children_playing', 'dog_bark', 'drilling',
           'engine_idling', 'gun_shot', 'jackhammer', 'siren', 'street_music']
# Re-scoring on another GPU can flip a near-tie: allow at most this many correct-clip
# differences from the stored US8K test accuracy before calling a checkpoint wrong.
MAX_CLIP_DIFF = 1


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return 'unknown'


def read_manifest(path):
    """Rows of manifest.csv, checking each WAV against its SHA-256."""
    root = Path(path).parent
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        wav = root / r['path']
        if sha256(wav) != r['sha256']:
            raise ValueError(f'{wav}: SHA-256 differs from the manifest')
        if CLASSES[int(r['classID'])] != r['class']:
            raise ValueError(f'{wav}: classID {r["classID"]} does not match {r["class"]}')
    return root, rows


def external_features(root, rows, cache_file):
    """float16 [N, 64, 173], the same front end as the US8K cache. Cached on disk."""
    key = hashlib.sha256(''.join(r['sha256'] for r in rows).encode()).hexdigest()[:16]
    if cache_file.exists():
        saved = np.load(cache_file, allow_pickle=False)
        if str(saved['key']) == key:
            return saved['x']
    x = np.stack([logmel(fix_4s(load(root / r['path']))) for r in rows])
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_file, x=x, key=np.array(key))
    return x


@torch.no_grad()
def predict_proba(model, x, device, batch=256):
    model.eval()
    out = [torch.softmax(model(x[i:i + batch].to(device)), dim=1).cpu()
           for i in range(0, len(x), batch)]
    return torch.cat(out).numpy()


def load_model(path, device):
    model = SmallCNN()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.to(device)


def mean_sd(values):
    v = np.asarray(values, dtype=float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def pct(m, s):
    return f'{100 * m:.2f} ± {100 * s:.2f}'


def subset_scores(y, pred, mask):
    """Accuracy, macro-F1 and balanced accuracy on a subset, over the classes it contains
    (a subset without some classes must not be scored as F1 = 0 on them)."""
    import warnings
    from sklearn.metrics import f1_score, recall_score
    yt, yp = y[mask], pred[mask]
    present = sorted(set(yt.tolist()))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')        # predictions outside the subset's classes
        return ((yt == yp).mean(),
                f1_score(yt, yp, labels=present, average='macro', zero_division=0),
                recall_score(yt, yp, labels=present, average='macro', zero_division=0))


# label_basis values from the manifest grouped by how the label was obtained
VERIFIED = {'FSD50K human label', 'ESC-50 class', 'official event intervals'}


def label_basis_table(runs, rows, conditions, y):
    basis = np.array([row.get('label_basis', '') for row in rows])
    if not basis.any():
        return []
    subsets = [('all clips', np.ones(len(rows), bool))]
    subsets.append(('verified labels (FSD50K, ESC-50, MAVD)', np.isin(basis, list(VERIFIED))))
    subsets.append(('weak labels (source title)', basis == 'source title (weak label)'))
    subsets += [(b, basis == b) for b in sorted(set(basis))
                if b not in VERIFIED and b != 'source title (weak label)']
    subsets += [(f'  of which {b}', basis == b) for b in sorted(VERIFIED & set(basis))]
    L = ['## By label basis (mean ± SD over 10 fold models, %)', '',
         'Macro-F1 and balanced accuracy (mean recall) use only the classes present in the '
         'subset. In a subset with one to three classes precision is close to 1 by '
         'construction, so read accuracy / balanced accuracy there, not macro-F1.', '',
         '| Subset | Clips | Classes | ' + ' | '.join(
             f'{c} acc | {c} macro-F1 | {c} bal. acc' for c in conditions) + ' |',
         '|---|---:|---:|' + '---:|' * (3 * len(conditions))]
    for name, mask in subsets:
        if not mask.any():
            continue
        cells = []
        for c in conditions:
            s = np.array([subset_scores(y, np.array(runs[c][k]['predictions']), mask)
                          for k in FOLDS])
            cells += [pct(*mean_sd(s[:, i])) for i in range(3)]
        L.append(f'| {name} | {mask.sum()} | {len(set(y[mask].tolist()))} | '
                 + ' | '.join(cells) + ' |')
    return L + ['']


def paired_table(runs, conditions, base):
    """Paired differences c − base on the same fold k, on US8K and on the external set."""
    L = [f'## Paired differences against {base} (same fold k)', '',
         '| Comparison | Set | Mean Δ macro-F1 (pp) | Folds improved | Mean Δ accuracy (pp) |',
         '|---|---|---:|---:|---:|']
    for c in conditions:
        if c == base:
            continue
        for name, f1k, acck in [('US8K', 'us8k_test_macro_f1', 'us8k_test_accuracy'),
                                ('External', 'macro_f1', 'accuracy')]:
            d = np.array([runs[c][k][f1k] - runs[base][k][f1k] for k in FOLDS])
            da = np.array([runs[c][k][acck] - runs[base][k][acck] for k in FOLDS])
            L.append(f'| {c} − {base} | {name} | {100 * d.mean():+.2f} | '
                     f'{(d > 0).sum()} of 10 (ties {(d == 0).sum()}) | {100 * da.mean():+.2f} |')
    return L + ['']


def check_table(runs, conditions):
    """Runs whose US8K re-scoring differs from the stored test result by any clip."""
    off = [(c, k, runs[c][k]) for c in conditions for k in FOLDS
           if runs[c][k]['us8k_check_clip_diff'] > 0]
    n = len(conditions) * len(FOLDS)
    L = ['## US8K re-scoring check', '',
         f'Each checkpoint re-scores its own US8K test fold before the external set. '
         f'{n - len(off)} of {n} runs reproduce the stored test accuracy exactly; '
         f'the tolerance is {MAX_CLIP_DIFF} clip.', '']
    if off:
        L += ['| Run | Clip difference | Stored accuracy | Re-scored accuracy | Passed |',
              '|---|---:|---:|---:|---|']
        L += [f'| {c} fold {k} | {r["us8k_check_clip_diff"]} | {r["us8k_test_accuracy"]:.5f} '
              f'| {r["us8k_recomputed_accuracy"]:.5f} | {"yes" if r["us8k_check_passed"] else "no"} |'
              for c, k, r in off]
        L += ['', 'A difference of a few clips comes from near-ties between the top two '
              'classes, which can flip between the GPU used for training and the device '
              'used here. A wrong checkpoint or wrong normalisation shifts dozens of clips.', '']
    return L


def write_summary(out, runs, rows, conditions, pair_against=None):
    with open(out / 'summary.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['condition', 'model', 'fold', 'seed', 'us8k_accuracy', 'us8k_macro_f1',
                    'ext_accuracy', 'ext_macro_f1', 'ext_hits', 'git_commit_train',
                    'git_commit_eval'])
        for c in conditions:
            for k in FOLDS:
                r = runs[c][k]
                w.writerow([c, 'SmallCNN', k, r['seed'], r['us8k_test_accuracy'],
                            r['us8k_test_macro_f1'], r['accuracy'], r['macro_f1'],
                            r['hits'], r['git_commit_train'], r['git_commit_eval']])

    sources = sorted({row['dataset'] for row in rows})
    src = np.array([row['dataset'] for row in rows])
    y = np.array([int(row['classID']) for row in rows])
    groups = {row.get('source_group') or row['path'] for row in rows}
    L = ['# External validation: US8K fold models on external_us8k', '',
         f'Manifest SHA-256 `{runs[conditions[0]][FOLDS[0]]["manifest_sha256"]}`.', '',
         f'{len(rows)} clips from {len(groups)} source recordings, {N_CLASSES} classes. '
         'Every condition is scored by its 10 fold '
         'models; mean ± sample SD over those 10 models. Top-1 over all 10 outputs. '
         'Class support is reported below. Differences are descriptive, '
         'not significance tests (the fold models share training data).', '',
         '## Main table', '',
         '| Condition | US8K accuracy % | US8K macro-F1 % | External accuracy % | '
         f'External macro-F1 % | External hits (of {len(rows)}, mean) | Ensemble accuracy % | '
         'Ensemble macro-F1 % |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    ens = {}
    for c in conditions:
        rs = [runs[c][k] for k in FOLDS]
        prob = np.mean([np.array(r['probabilities']) for r in rs], axis=0)
        ens[c] = compute(y, prob.argmax(1))
        L.append(f'| {c} | {pct(*mean_sd([r["us8k_test_accuracy"] for r in rs]))} | '
                 f'{pct(*mean_sd([r["us8k_test_macro_f1"] for r in rs]))} | '
                 f'{pct(*mean_sd([r["accuracy"] for r in rs]))} | '
                 f'{pct(*mean_sd([r["macro_f1"] for r in rs]))} | '
                 f'{np.mean([r["hits"] for r in rs]):.1f} | '
                 f'{100 * ens[c]["accuracy"]:.2f} | {100 * ens[c]["macro_f1"]:.2f} |')
    L += ['', 'Ensemble = mean softmax of the 10 fold models (secondary; not used to choose '
          'anything).', '']

    if len(conditions) > 1:
        for base in pair_against or conditions[:1]:
            L += paired_table(runs, conditions, base)
    L += check_table(runs, conditions)

    L += ['## Per-class F1 on the external set (mean over 10 fold models, %)', '',
          '| Class | Clips | ' + ' | '.join(conditions) + ' |', '|---|---:|' + '---:|' * len(conditions)]
    for j, name in enumerate(CLASSES):
        L.append(f'| {name} | {int((y == j).sum())} | ' + ' | '.join(
            f'{100 * np.mean([runs[c][k]["per_class_f1"][j] for k in FOLDS]):.1f}'
            for c in conditions) + ' |')
    L += [''] + label_basis_table(runs, rows, conditions, y)
    L += ['## External accuracy by source collection (mean over 10 fold models, %)', '',
          '| Source | Clips | ' + ' | '.join(conditions) + ' |',
          '|---|---:|' + '---:|' * len(conditions)]
    for s in sources:
        mask = src == s
        cells = []
        for c in conditions:
            accs = [(np.array(runs[c][k]['predictions'])[mask] == y[mask]).mean() for k in FOLDS]
            cells.append(f'{100 * np.mean(accs):.1f}')
        L.append(f'| {s} | {mask.sum()} | ' + ' | '.join(cells) + ' |')
    L.append('')

    for c in conditions:
        cm = np.sum([runs[c][k]['confusion_matrix'] for k in FOLDS], axis=0)
        L += [f'## Pooled confusion matrix, condition {c} (sum over 10 fold models; '
              'rows = true, columns = predicted; counts pooled across folds)', '',
              '| true \\ pred | ' + ' | '.join(str(j) for j in range(N_CLASSES)) + ' |',
              '|---|' + '---:|' * N_CLASSES]
        for i, name in enumerate(CLASSES):
            L.append(f'| {i} {name} | ' + ' | '.join(str(v) for v in cm[i]) + ' |')
        L.append('')
    (out / 'summary.md').write_text('\n'.join(L))
    return '\n'.join(L)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--manifest', required=True)
    p.add_argument('--checkpoints', help='folder with X/fold{k}.pt (not needed with --summary_only)')
    p.add_argument('--cache', default=str(ROOT / 'cache'), help='US8K cache (orig + index)')
    p.add_argument('--results', default=str(ROOT / 'results'),
                   help='folder with the stored X/fold{k}.json of the same runs')
    p.add_argument('--conditions', nargs='+', default=['core', 'pitch', 'stretch'])
    p.add_argument('--pair_against', nargs='+',
                   help='conditions to compute paired differences against (default: the first)')
    p.add_argument('--out', default=str(ROOT / 'results' / 'external'))
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--summary_only', action='store_true',
                   help='rebuild summary.csv / summary.md from the fold JSONs already in --out')
    a = p.parse_args(argv)
    for c in a.pair_against or []:
        if c not in a.conditions:
            p.error(f'--pair_against {c} is not in --conditions')
    if not a.summary_only and not a.checkpoints:
        p.error('--checkpoints is required unless --summary_only is given')

    out = Path(a.out)
    root, rows = read_manifest(a.manifest)
    if a.summary_only:
        runs = {c: {k: json.loads((out / c / f'fold{k}.json').read_text()) for k in FOLDS}
                for c in a.conditions}
        print(write_summary(out, runs, rows, a.conditions, a.pair_against))
        return 0

    device = torch.device('cuda' if torch.cuda.is_available() and not a.cpu else 'cpu')
    y_ext = np.array([int(r['classID']) for r in rows])
    x_ext = external_features(root, rows, out / 'features.npz')
    manifest_sha = sha256(a.manifest)
    commit = git_commit()
    print(f'external set: {len(rows)} clips, features {x_ext.shape}, device {device}')

    runs, failures = {}, []
    for k in FOLDS:
        train_folds, _ = split(k)
        mean, std = norm_stats(load_folds(a.cache, train_folds)[0])
        te_orig, te_y, _ = load_folds(a.cache, [k])
        x_te, x_x = eval_tensor(te_orig, mean, std), eval_tensor(x_ext, mean, std)
        for c in a.conditions:
            ckpt = Path(a.checkpoints) / c / f'fold{k}.pt'
            stored = json.loads((Path(a.results) / c / f'fold{k}.json').read_text())
            model = load_model(ckpt, device)

            us8k = compute(te_y, predict_proba(model, x_te, device).argmax(1))
            d_acc = abs(us8k['accuracy'] - stored['test_accuracy'])
            d_f1 = abs(us8k['macro_f1'] - stored['test_macro_f1'])
            d_clips = abs(round(us8k['accuracy'] * len(te_y))
                          - round(stored['test_accuracy'] * len(te_y)))
            ok = d_clips <= MAX_CLIP_DIFF
            if not ok:
                failures.append(f'{c} fold {k}: {d_clips} clips differ, accuracy Δ {d_acc:.4f}, '
                                f'macro-F1 Δ {d_f1:.4f}')

            prob = predict_proba(model, x_x, device)
            pred = prob.argmax(1)
            m = compute(y_ext, pred)
            res = {
                'condition': c, 'model': 'SmallCNN', 'test_fold': k,
                'train_folds': train_folds, 'seed': stored['seed'],
                'git_commit_train': stored['git_commit'], 'git_commit_eval': commit,
                'checkpoint_sha256': sha256(ckpt), 'manifest_sha256': manifest_sha,
                'us8k_test_accuracy': stored['test_accuracy'],
                'us8k_test_macro_f1': stored['test_macro_f1'],
                'us8k_recomputed_accuracy': round(us8k['accuracy'], 5),
                'us8k_recomputed_macro_f1': round(us8k['macro_f1'], 5),
                'us8k_check_clip_diff': d_clips, 'us8k_check_passed': ok,
                'n': len(rows), 'accuracy': round(m['accuracy'], 5),
                'macro_f1': round(m['macro_f1'], 5),
                'per_class_f1': [round(v, 5) for v in m['per_class_f1']],
                'hits': int((pred == y_ext).sum()),
                'per_class_hits': [int(((pred == y_ext) & (y_ext == j)).sum())
                                   for j in range(N_CLASSES)],
                'confusion_matrix': m['confusion_matrix'],
                'paths': [r['path'] for r in rows],
                'predictions': pred.tolist(),
                'probabilities': np.round(prob, 5).tolist(),
            }
            dst = out / c / f'fold{k}.json'
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix('.tmp')
            tmp.write_text(json.dumps(res, indent=1))
            os.replace(tmp, dst)
            runs.setdefault(c, {})[k] = res
            print(f'{c} fold {k:2d}: US8K check {"ok" if ok else "MISMATCH"} ({d_clips} clip diff) '
                  f'(acc {us8k["accuracy"]:.4f} vs {stored["test_accuracy"]:.4f})  '
                  f'external acc {m["accuracy"]:.4f}  macro-F1 {m["macro_f1"]:.4f}  '
                  f'hits {res["hits"]}/{len(rows)}')

    print(write_summary(out, runs, rows, a.conditions, a.pair_against))
    if failures:
        print('\nUS8K CHECK FAILED for:\n  ' + '\n  '.join(failures))
        return 1
    print(f'\nUS8K check passed for all {len(a.conditions) * len(FOLDS)} checkpoints.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
