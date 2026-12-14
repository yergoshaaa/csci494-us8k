"""Turn results/{condition}/fold{k}.json into tables and figures, with one command.

    python src/aggregate.py --results results_fake --out figures_fake     # week 1, fake data
    python src/aggregate.py --results /content/drive/MyDrive/csci494/results \
                            --out /content/drive/MyDrive/csci494/figures  # real runs

Wording rule: describe differences and how many folds improved; never "significant".
"""
import argparse, glob, json, os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CLASSES = ['air_conditioner', 'car_horn', 'children_playing', 'dog_bark', 'drilling',
           'engine_idling', 'gun_shot', 'jackhammer', 'siren', 'street_music']
BASELINE = 'core'   # every other CNN condition is compared with this one, fold by fold
REFERENCES = ('SVM', 'PANNs', 'AST')   # shown in the main table, not in the CNN comparisons
# condition: (label on figures and tables, colour). The dict order is the table order.
CONDITIONS = {
    'core':         ('core (original clips)', '#6b7280'),
    'pitch':        ('+ pitch', '#2563eb'),
    'stretch':      ('+ stretch', '#d97706'),
    'pitchStretch': ('+ pitch or stretch', '#059669'),
    'coreBCE':      ('core, BCE loss (loss control)', '#374151'),
    'mix2':         ('+ 2-clip mixes', '#7c3aed'),
    'mix2Aug':      ('+ 2-clip mixes, pitch/stretch', '#db2777'),
    'mix3':         ('+ 3-clip mixes', '#0891b2'),
    'mix2Gaussian': ('+ 2-clip mixes + noise', '#65a30d'),
    'SVM':          ('SVM (MFCC)', '#9ca3af'),
    'PANNs':        ('PANNs CNN14 + LR (pretrained reference)', '#111827'),
    'AST':          ('AST, AudioSet-pretrained, fine-tuned', '#b91c1c'),
}
ORDER = list(CONDITIONS)
LABEL = {c: label for c, (label, _) in CONDITIONS.items()}
COLOR = {c: color for c, (_, color) in CONDITIONS.items()}

plt.rcParams.update({'font.size': 14, 'axes.titlesize': 16, 'axes.labelsize': 14,
                     'savefig.dpi': 200, 'savefig.bbox': 'tight'})


def load_results(root):
    runs = {}
    for p in glob.glob(f'{root}/*/fold*.json'):
        with open(p) as f:
            r = json.load(f)
        if r.get('pilot'):
            continue                      # pilot runs never enter the results
        runs.setdefault(r['condition'], {})[r['test_fold']] = r
    conds = [c for c in ORDER if c in runs] + sorted(set(runs) - set(ORDER))
    for c in conds:
        missing = sorted(set(range(1, 11)) - set(runs[c]))
        if missing:
            print(f'WARNING: {c} is missing folds {missing}; never report a subset of folds')
        if c in REFERENCES:
            continue
        commits = {r['git_commit'] for r in runs[c].values()}
        if len(commits) > 1:
            print(f'WARNING: {c} mixes git commits {commits}')
    return {c: runs[c] for c in conds}


def compared_conditions(runs):
    """CNN conditions to compare with the baseline, in table order (references are not compared)."""
    if BASELINE not in runs:
        return []
    return [c for c in runs if c != BASELINE and c not in REFERENCES]


def fold_frame(runs):
    rows = [{'condition': c, 'fold': k, 'accuracy': r['test_accuracy'], 'macro_f1': r['test_macro_f1']}
            for c, folds in runs.items() for k, r in folds.items()]
    return pd.DataFrame(rows).sort_values(['condition', 'fold'])


def main_table(df, out):
    g = df.groupby('condition')[['accuracy', 'macro_f1']].agg(['mean', 'std'])
    g = g.reindex([c for c in ORDER if c in g.index] + [c for c in g.index if c not in ORDER])
    t = pd.DataFrame({
        'Condition': [LABEL.get(c, c) for c in g.index],
        'Folds': df.groupby('condition').size().reindex(g.index).values,
        'Accuracy': [f'{m:.3f} ± {s:.3f}' for m, s in g['accuracy'].values],
        'Macro-F1': [f'{m:.3f} ± {s:.3f}' for m, s in g['macro_f1'].values],
    })
    t.to_csv(f'{out}/main_table.csv', index=False)
    with open(f'{out}/main_table.md', 'w', encoding='utf-8') as f:
        f.write(t.to_markdown(index=False) if _has_tabulate() else t.to_string(index=False))
    print('\nMain table (mean ± std over folds)\n' + t.to_string(index=False))


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def paired_diffs(df, runs, out):
    wide = df.pivot(index='fold', columns='condition', values='macro_f1')
    others = compared_conditions(runs)
    if not others:
        return
    diffs = pd.DataFrame({f'{c}-{BASELINE}': wide[c] - wide[BASELINE] for c in others})
    diffs.to_csv(f'{out}/paired_diffs.csv')
    print(f'\nPer-fold macro-F1 difference vs {BASELINE}')
    print(diffs.round(3).to_string())
    for c in others:
        d = diffs[f'{c}-{BASELINE}'].dropna()
        print(f'{c}-{BASELINE}: mean {d.mean():+.3f}, improved on {(d > 0).sum()} of {len(d)} folds')

    fig, axes = plt.subplots(1, len(others), figsize=(5.5 * len(others), 5.5), sharey=True, squeeze=False)
    for ax, c in zip(axes[0], others):
        d = diffs[f'{c}-{BASELINE}'].dropna()
        for k in d.index:
            up = d[k] > 0
            ax.plot([0, 1], [wide.loc[k, BASELINE], wide.loc[k, c]], '-o' if up else '--o',
                    color=COLOR.get(c) if up else '#9ca3af', alpha=.9, lw=2 if up else 1.5,
                    label=(f'better than {BASELINE}' if up else f'worse than {BASELINE}'))
        h, l = ax.get_legend_handles_labels()
        uniq = dict(zip(l, h))
        ax.legend(uniq.values(), uniq.keys(), loc='lower center', fontsize=12)
        ax.set_xticks([0, 1], [LABEL[BASELINE], LABEL.get(c, c)])
        ax.set_xlim(-.3, 1.3)
        ax.set_title(f'{c} improved on {(d > 0).sum()} of {len(d)} folds')
        ax.grid(axis='y', alpha=.3)
    axes[0][0].set_ylabel('Test macro-F1 (one line per fold)')
    fig.savefig(f'{out}/paired_folds.png')
    plt.close(fig)


def per_class(runs, out):
    pc = pd.DataFrame({c: np.mean([r['per_class_f1'] for r in folds.values()], axis=0)
                       for c, folds in runs.items()}, index=CLASSES)
    pc.round(3).to_csv(f'{out}/per_class_f1.csv')
    others = compared_conditions(runs)
    if not others:
        return
    delta = pd.DataFrame({c: pc[c] - pc[BASELINE] for c in others})
    y = np.arange(len(CLASSES))
    h = .8 / len(others)
    fig, ax = plt.subplots(figsize=(9, 7))
    for i, c in enumerate(others):
        ax.barh(y + (i - (len(others) - 1) / 2) * h, delta[c], h, color=COLOR.get(c), label=f'{c} − {BASELINE}')
    ax.set_yticks(y, CLASSES)
    ax.invert_yaxis()
    ax.axvline(0, color='black', lw=1)
    ax.set_xlabel(f'Change in mean F1 vs {BASELINE} (over 10 folds)')
    ax.set_title('Per-class F1 change')
    ax.legend(loc='lower left')
    ax.grid(axis='x', alpha=.3)
    fig.savefig(f'{out}/per_class_delta.png')
    plt.close(fig)


def row_norm_confusion(folds):
    cm = np.sum([np.array(r['confusion_matrix']) for r in folds.values()], axis=0).astype(float)
    return cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)


def confusion_diff(runs, out):
    others = compared_conditions(runs)
    if not others:
        return
    base = row_norm_confusion(runs[BASELINE])
    diffs = {c: row_norm_confusion(runs[c]) - base for c in others}
    lim = max(np.abs(d).max() for d in diffs.values())
    fig, axes = plt.subplots(1, len(others), figsize=(9.5 * len(others), 8.5), squeeze=False,
                             layout='constrained')
    lines = []
    for ax, c in zip(axes[0], others):
        d = diffs[c]
        im = ax.imshow(d, cmap='RdBu_r', vmin=-lim, vmax=lim)
        ax.set_xticks(range(10), CLASSES, rotation=60, ha='right')
        ax.set_yticks(range(10), CLASSES)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        ax.set_title(f'{c} − {BASELINE}: share of true class predicted as column')
        for i in range(10):
            for j in range(10):
                if abs(d[i, j]) >= .01:
                    ax.text(j, i, f'{d[i, j] * 100:+.0f}', ha='center', va='center', fontsize=9)
        # off-diagonal pairs with the biggest change
        off = [(abs(d[i, j]), i, j) for i in range(10) for j in range(10) if i != j]
        lines.append(f'{c} - {BASELINE}, largest confusion changes (percentage points of true class):')
        for _, i, j in sorted(off, reverse=True)[:3]:
            lines.append(f'  {CLASSES[i]} -> {CLASSES[j]}: {d[i, j] * 100:+.1f}')
    fig.colorbar(im, ax=axes[0].tolist(), shrink=.8, label='change in row share (red = more often)')
    fig.savefig(f'{out}/confusion_diff.png')
    plt.close(fig)
    with open(f'{out}/confusion_top_pairs.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n' + '\n'.join(lines))


def val_curves(runs, out):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    drew = False
    for c, folds in runs.items():
        curves = [r['val_curve'] for r in folds.values() if r.get('val_curve')]
        if not curves:
            continue
        n = min(len(v) for v in curves)
        arr = np.array([v[:n] for v in curves])
        x = np.arange(1, n + 1)
        m, s = arr.mean(0), arr.std(0)
        ax.plot(x, m, color=COLOR.get(c), label=LABEL.get(c, c), lw=2)
        ax.fill_between(x, m - s, m + s, color=COLOR.get(c), alpha=.15)
        drew = True
    if not drew:
        plt.close(fig)
        return
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Validation macro-F1 (mean ± std over folds)')
    ax.set_title('Validation curves')
    ax.legend()
    ax.grid(alpha=.3)
    fig.savefig(f'{out}/val_curves.png')
    plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results')
    ap.add_argument('--out', default='figures')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = load_results(a.results)
    assert runs, f'no results files under {a.results}/'
    df = fold_frame(runs)
    df.to_csv(f'{a.out}/per_fold.csv', index=False)
    main_table(df, a.out)
    paired_diffs(df, runs, a.out)
    per_class(runs, a.out)
    confusion_diff(runs, a.out)
    val_curves(runs, a.out)
    print(f'\nSaved tables and figures to {a.out}/')
