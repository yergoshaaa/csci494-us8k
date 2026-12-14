"""Comparison tables and curves from measured ablation runs only."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from model import SmallCNN, n_params

GROUPS = {'Depth': ['depth3', 'baseline', 'depth5'],
          'Width': ['widthHalf', 'baseline', 'widthDouble'],
          'Dropout': ['baseline', 'dropout02', 'dropout05'],
          'Learning rate': ['lr0001', 'baseline', 'lr01']}
COLORS = ['#0072B2', '#D55E00', '#009E73']
CONSISTENT_FOLDS = 8  # Descriptive threshold fixed before new test scores.


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_csv(path, rows):
    if rows:
        with open(path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def stats(values):
    return float(np.mean(values)), float(np.std(values, ddof=1))


def fmt(mean, std, scale=1):
    return 'pending' if mean is None else f'{mean * scale:.2f} ± {std * scale:.2f}'


def collect(out, cfg, manifest):
    validations, tests = {}, {}
    if any((out / 'test').rglob('*.json')) and not (out / 'selection.json').exists():
        raise ValueError('test scores cannot be reported before validation selection is frozen')
    for name in cfg['configurations']:
        validations[name], tests[name] = {}, {}
        for fold in range(1, 11):
            for folder, destination in [('validation', validations), ('test', tests)]:
                path = out / folder / name / f'fold{fold}.json'
                if path.exists():
                    r = read(path)
                    if (r['experiment_id'] != manifest['experiment_id']
                            or r['config_id'] != name or r['test_fold'] != fold):
                        raise ValueError(f'{path}: provenance mismatch')
                    if folder == 'validation' and (
                            r['epochs'] != cfg['epochs'] or len(r['history']) != cfg['epochs']):
                        raise ValueError(f'{path}: incomplete training history')
                    destination[name][fold] = r
    return validations, tests


def comparison_rows(cfg, validations, tests):
    rows = []
    for name, spec in cfg['configurations'].items():
        train, test = list(validations[name].values()), list(tests[name].values())
        row = dict(config_id=name, factor=spec['factor'], channels=json.dumps(spec['channels']),
                   blocks=len(spec['channels']), dropout=spec['dropout'], lr=spec['lr'],
                   parameters=n_params(SmallCNN(channels=spec['channels'], dropout=spec['dropout'])),
                   validation_folds=len(train), test_folds=len(test))
        for key in ['test_macro_f1_mean', 'test_macro_f1_std', 'test_accuracy_mean',
                    'test_accuracy_std', 'best_val_macro_f1_mean', 'best_val_macro_f1_std',
                    'train_minutes_mean', 'train_minutes_std', 'total_train_hours',
                    'optimizer_minutes_mean', 'train_val_f1_gap_at_best_mean',
                    'train_val_accuracy_gap_at_best_mean', 'best_epoch_mean']:
            row[key] = None
        if len(train) == 10:
            for metric, key, scale in [('val_macro_f1', 'best_val_macro_f1', 1),
                                      ('training_seconds', 'train_minutes', 60)]:
                row[key + '_mean'], row[key + '_std'] = stats([r[metric] / scale for r in train])
            row['total_train_hours'] = sum(r['training_seconds'] for r in train) / 3600
            row['optimizer_minutes_mean'] = float(np.mean([r['optimizer_seconds']/60 for r in train]))
            best = [r['history'][r['best_epoch'] - 1] for r in train]
            for metric, key in [('macro_f1', 'f1'), ('accuracy', 'accuracy')]:
                row[f'train_val_{key}_gap_at_best_mean'] = float(np.mean(
                    [r[f'train_{metric}'] - r[f'val_{metric}'] for r in best]))
            row['best_epoch_mean'] = float(np.mean([r['best_epoch'] for r in train]))
        if len(test) == 10:
            for metric in ['test_macro_f1', 'test_accuracy']:
                row[metric + '_mean'], row[metric + '_std'] = stats([r[metric] for r in test])
        rows.append(row)
    return rows


def paired_rows(tests, cfg):
    rows = []
    for name in cfg['configurations']:
        if name == 'baseline':
            continue
        for fold in sorted(set(tests[name]) & set(tests['baseline'])):
            r, b = tests[name][fold], tests['baseline'][fold]
            rows.append(dict(config_id=name, fold=fold,
                             macro_f1_delta_pp=100*(r['test_macro_f1']-b['test_macro_f1']),
                             accuracy_delta_pp=100*(r['test_accuracy']-b['test_accuracy'])))
    return rows


def plot_progress(out, config_id, fold, history, budget):
    """Live curves for an unfinished job, kept separate from fold-mean figures."""
    report = out / 'report'
    report.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), layout='constrained')
    epochs = [r['epoch'] for r in history]
    for ax, key, label in zip(axes, ['loss', 'accuracy', 'macro_f1'],
                              ['Cross-entropy loss', 'Accuracy', 'Macro-F1']):
        for mode, color in [('train', COLORS[0]), ('val', COLORS[1])]:
            ax.plot(epochs, [r[f'{mode}_{key}'] for r in history],
                    '.-', label=mode, color=color, markersize=2)
        ax.set(xlabel='Epoch', ylabel=label, xlim=(1, budget))
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle(f'{config_id}, fold {fold}: {len(history)}/{budget} epochs '
                 '(training/validation only; not a final fold comparison)')
    fig.savefig(report / f'live_{config_id}_fold{fold}.png', dpi=160)
    plt.close(fig)


def plot_curves(report, cfg, validations):
    if not any(validations.values()):
        return
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(4, 3, figsize=(17, 16), layout='constrained')
    metrics = [('loss', 'Cross-entropy'), ('accuracy', 'Accuracy'), ('macro_f1', 'Macro-F1')]
    for i, (group, names) in enumerate(GROUPS.items()):
        for j, (metric, label) in enumerate(metrics):
            ax = axes[i, j]
            for name, color in zip(names, COLORS):
                runs = list(validations[name].values())
                if not runs:
                    continue
                x = np.arange(1, cfg['epochs'] + 1)
                for mode, style in [('train', '--'), ('val', '-')]:
                    v = np.array([[r[f'{mode}_{metric}'] for r in run['history']] for run in runs])
                    mean = v.mean(0)
                    std = v.std(0, ddof=1) if len(runs) > 1 else np.zeros_like(mean)
                    ax.plot(x, mean, color=color, linestyle=style,
                            label=f'{name} {mode} (n={len(runs)})', linewidth=1.2)
                    if mode == 'val':
                        ax.fill_between(x, mean-std, mean+std, color=color, alpha=0.08)
            ax.set(title=f'{group}: {label}', xlabel='Epoch', ylabel=label)
            ax.grid(alpha=0.2)
            if j == 0 and ax.lines:
                ax.legend(fontsize=7)
    fig.suptitle('Condition A: full training/validation evaluation every epoch\n'
                 'Dashed: training; solid: validation; shading: ±1 sample SD', fontsize=14)
    for suffix in ['png', 'pdf']:
        fig.savefig(report / f'training_validation_curves.{suffix}', dpi=170)
    plt.close(fig)
    for name, folds in validations.items():
        runs = list(folds.values())
        if not runs:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), layout='constrained')
        for ax, (metric, label) in zip(axes, metrics):
            x = np.arange(1, cfg['epochs'] + 1)
            for mode, color in [('train', COLORS[0]), ('val', COLORS[1])]:
                v = np.array([[r[f'{mode}_{metric}'] for r in run['history']] for run in runs])
                for curve in v:
                    ax.plot(x, curve, color=color, alpha=0.1, linewidth=0.6)
                ax.plot(x, v.mean(0), color=color, label=mode, linewidth=2)
            ax.set(xlabel='Epoch', ylabel=label)
            ax.grid(alpha=0.2)
            ax.legend()
        fig.suptitle(f'{name}: {len(runs)}/10 folds; faint lines are individual folds')
        fig.savefig(report / f'curves_{name}.png', dpi=160)
        plt.close(fig)


def plot_paired(report, paired, rows):
    if not paired:
        return
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), layout='constrained')
    for ax, name in zip(axes.flat, [r['config_id'] for r in rows if r['config_id'] != 'baseline']):
        p = [r for r in paired if r['config_id'] == name]
        ax.axhline(0, color='black', linewidth=0.8)
        ax.plot([r['fold'] for r in p], [r['macro_f1_delta_pp'] for r in p],
                'o-', color=COLORS[0], label='Macro-F1')
        ax.plot([r['fold'] for r in p], [r['accuracy_delta_pp'] for r in p],
                's--', color=COLORS[1], label='Accuracy')
        ax.set(title=name, xlabel='Held-out fold', ylabel='Change vs baseline (pp)',
               xticks=range(1, 11))
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(report / 'paired_fold_changes.png', dpi=180)
    plt.close(fig)
    complete = [r for r in rows if r['test_macro_f1_mean'] is not None
                and r['train_minutes_mean'] is not None]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
    for r in complete:
        for ax, key, label in zip(axes, ['parameters', 'train_minutes_mean'],
                                 ['Trainable parameters', 'Mean minutes per 100-epoch run']):
            ax.scatter(r[key], 100*r['test_macro_f1_mean'])
            ax.annotate(r['config_id'], (r[key], 100*r['test_macro_f1_mean']),
                        xytext=(4, 4), textcoords='offset points', fontsize=8)
            ax.set(xlabel=label, ylabel='Mean test macro-F1 (%)')
            ax.grid(alpha=0.2)
    axes[0].set_xscale('log')
    fig.savefig(report / 'size_time_tradeoff.png', dpi=180)
    plt.close(fig)


def interpretation(rows, paired, selection):
    by_id = {r['config_id']: r for r in rows}
    base, lines = by_id['baseline'], []
    if selection:
        lines.append(f'The configuration selected using validation only is '
                     f'**{selection["selected_config"]}**. Test scores do not change that choice.')
    if any(r['test_folds'] != 10 for r in rows):
        return lines + ['The 90-run study is incomplete. Improvements and final '
                        'cost/performance recommendations cannot be concluded yet.']
    for name, row in by_id.items():
        if name == 'baseline':
            continue
        p = [r for r in paired if r['config_id'] == name]
        f1 = float(np.mean([r['macro_f1_delta_pp'] for r in p]))
        acc = float(np.mean([r['accuracy_delta_pp'] for r in p]))
        wins = sum(r['macro_f1_delta_pp'] > 0 for r in p)
        aw = sum(r['accuracy_delta_pp'] > 0 for r in p)
        size, cost = row['parameters']/base['parameters'], row['train_minutes_mean']/base['train_minutes_mean']
        phrase = 'meets' if f1 > 0 and wins >= CONSISTENT_FOLDS else 'does not meet'
        lines.append(f'**{name}**: macro-F1 {f1:+.2f} pp ({wins}/10 folds improve), '
                     f'accuracy {acc:+.2f} pp ({aw}/10 improve), {size:.2f}× parameters, '
                     f'{cost:.2f}× training time. This {phrase} the predeclared descriptive '
                     'consistency rule: positive mean F1 change and at least 8/10 fold improvements.')
    chosen = selection['selected_config']
    if chosen == 'baseline':
        lines.append('Validation retained the baseline. Selecting a larger or slower '
                     'alternative is not justified by the validation selection rule.')
    else:
        r = by_id[chosen]
        gain = 100*(r['test_macro_f1_mean']-base['test_macro_f1_mean'])
        wins = sum(p['macro_f1_delta_pp'] > 0 for p in paired if p['config_id'] == chosen)
        size, cost = r['parameters']/base['parameters'], r['train_minutes_mean']/base['train_minutes_mean']
        if gain > 0 and wins >= CONSISTENT_FOLDS:
            lines.append(f'The validation choice {chosen} gives a consistent {gain:.2f} pp '
                         f'test macro-F1 gain for {size:.2f}× parameters and {cost:.2f}× time. '
                         + ('It is the preferred trade-off without added measured size or cost.'
                            if size <= 1 and cost <= 1 else
                            'The gain supports the change when this explicit cost is acceptable; '
                            'the experiment does not establish a deployment cost threshold.'))
        else:
            lines.append(f'The validation choice {chosen} lacks a consistent test gain '
                         f'({gain:+.2f} pp, {wins}/10 folds). Additional size or training '
                         'cost is not supported by consistent held-out improvement.')
    return lines


def make_report(out, cfg, manifest):
    out = Path(out)
    report = out / 'report'
    report.mkdir(parents=True, exist_ok=True)
    validations, tests = collect(out, cfg, manifest)
    rows = comparison_rows(cfg, validations, tests)
    paired = paired_rows(tests, cfg)
    selection = read(out / 'selection.json') if (out / 'selection.json').exists() else None
    write_csv(report / 'comparison.csv', rows)
    write_csv(report / 'paired_fold_changes.csv', paired)
    folds, histories = [], []
    for name, runs in validations.items():
        for fold, r in runs.items():
            te = tests[name].get(fold, {})
            folds.append(dict(config_id=name, fold=fold, val_fold=r['val_fold'], seed=r['seed'],
                              best_epoch=r['best_epoch'], best_validation_macro_f1=r['val_macro_f1'],
                              test_macro_f1=te.get('test_macro_f1'), test_accuracy=te.get('test_accuracy'),
                              parameters=r['n_params'], training_minutes=r['training_seconds']/60,
                              optimizer_minutes=r['optimizer_seconds']/60))
            histories += [dict(config_id=name, fold=fold, **h) for h in r['history']]
    write_csv(report / 'per_fold.csv', folds)
    write_csv(report / 'epoch_metrics.csv', histories)
    plot_curves(report, cfg, validations)
    plot_paired(report, paired, rows)
    nv, nt = sum(map(len, validations.values())), sum(map(len, tests.values()))
    text = ['# UrbanSound8K CNN architecture and training study', '',
            f'Status: **{nv}/90 trained runs; {nt}/90 test evaluations**. '
            'Every performance value comes from completed measured runs.', '',
            'Condition A, original audio only. 100 epochs, batch 64, Adam; seed 1000 + '
            'test fold. Test fold k, validation k%10+1, other eight folds train. '
            'Normalization uses training originals only. Best validation macro-F1 '
            'selects the checkpoint; ties keep the earliest epoch. Configuration '
            'selection is frozen from validation before test evaluation.', '',
            'The shared baseline appears once. Depth adds/removes the final block. '
            'Dropout is after global average pooling, before the classifier.', '',
            '| Configuration | Channels | Dropout | LR | Parameters | Test macro-F1 (%) | '
            'Test accuracy (%) | Minutes/run | Hours/10 folds | Folds trained/tested |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for r in rows:
        hours = 'pending' if r['total_train_hours'] is None else f'{r["total_train_hours"]:.2f}'
        text.append(f'| {r["config_id"]} | {r["channels"]} | {r["dropout"]} | {r["lr"]} | '
                    f'{r["parameters"]:,} | {fmt(r["test_macro_f1_mean"], r["test_macro_f1_std"], 100)} | '
                    f'{fmt(r["test_accuracy_mean"], r["test_accuracy_std"], 100)} | '
                    f'{fmt(r["train_minutes_mean"], r["train_minutes_std"])} | {hours} | '
                    f'{r["validation_folds"]}/10; {r["test_folds"]}/10 |')
    text += ['', 'Values are unweighted mean ± sample SD (ddof=1) across all ten folds. '
             'Incomplete rows stay pending. Measured training time includes optimizer '
             'steps and full training/validation diagnostics each epoch; it excludes '
             'loading, checkpoint I/O, interruptions and test evaluation. Pure optimizer '
             'time is also in comparison.csv. Compare runs on the same hardware/software.', '',
             '## Convergence and overfitting', '',
             'Loss, accuracy and macro-F1 are saved every epoch. Both training and '
             'validation metrics use eval mode on originals, matching BatchNorm/dropout '
             'behavior. Diverging losses or increasing metric gaps indicate overfitting. '
             'Online optimizer loss is recorded separately.', '']
    if nv:
        text += ['![Training and validation curves](training_validation_curves.png)', '',
                 'Dashed: train. Solid: validation. Shading: ±1 sample SD across '
                 'available folds. Partial curves are labeled with their fold count.', '']
    for r in rows:
        runs = list(validations[r['config_id']].values())
        if len(runs) == 10:
            last = [run['history'][-1] for run in runs]
            best = [run['history'][run['best_epoch']-1] for run in runs]
            rises = sum(a['val_loss'] > b['val_loss'] for a, b in zip(last, best))
            text.append(f'- {r["config_id"]}: mean best epoch {r["best_epoch_mean"]:.1f}, '
                        f'train−val F1 gap at checkpoint '
                        f'{100*r["train_val_f1_gap_at_best_mean"]:.2f} pp. '
                        f'Final validation loss exceeds its best-F1-epoch value in {rises}/10 folds.')
    text += ['', '## Fold consistency and cost', '']
    text += [p + '\n' for p in interpretation(rows, paired, selection)]
    if paired:
        text += ['![Paired fold changes](paired_fold_changes.png)', '',
                 '![Size and training cost](size_time_tradeoff.png)', '']
    env = manifest['environment']
    text += ['## Reproducibility and limits', '',
             f'Experiment identity: {manifest["experiment_id"]}. '
             f'{env["platform"]}; Python {env["python"]}; PyTorch {env["packages"]["torch"]}; '
             f'device {env["device"]}; {env.get("processor", "CPU")}; '
             f'{env["threads"]} CPU threads. Source snapshots, '
             'cache hashes, dependency versions, checkpoints and epoch histories are saved. '
             'Historical RTX 5080 baseline results stay separate from the current study.', '',
             'The fixed rotating validation protocol follows the project. Folds share '
             'training data and use one matched seed per fold; comparisons are descriptive, '
             'not independent significance tests. This is not nested cross-validation: '
             'the global validation-selected winner does not have an independent nested '
             'estimate of model-selection performance. Test scores compare the '
             'preregistered grid; settings are not retuned after viewing them.', '',
             'Five source recording IDs appear under different class labels in '
             'different predefined folds: 77751, 106905, 132016, 176638, 180937. '
             'The assignments match the soundata reference index and are preserved. '
             'Do not claim complete recording-ID separation.', '',
             'Dataset fold guidance: [UrbanSound8K authors](https://urbansounddataset.weebly.com/urbansound8k.html).', '']
    (report / 'REPORT.md').write_text('\n'.join(text), encoding='utf-8')
    return rows
