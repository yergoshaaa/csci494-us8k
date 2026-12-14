"""Report tables and figures for the external validation (run after src/external_eval.py).

    python src/external_report.py --results results/external --out figures/external

Reads only the saved fold JSONs (per-clip predictions and probabilities) and summary.md,
so it needs no audio, cache, checkpoints or GPU. Every condition is compared with
coreBCE, the loss-matched control of the mix conditions (same BCE loss, original clips).

Writes, into --out:
  external_table.md / .csv      one row per condition: US8K and external scores, and the
                                external gain over coreBCE measured five ways
  paired_us8k_vs_external.png   per-fold macro-F1 difference vs coreBCE, US8K vs external
  per_class_delta_external.png  per-class F1 change vs coreBCE on the external set
  car_horn_precision_recall.png car_horn precision and recall per condition (pooled)
  clip_flips.png                clips fixed / broken vs coreBCE (majority vote of 10 models)
  hard_clips.png, hard_clips.txt clips that all 90 models get wrong, by class, and their paths

Wording rule (as in aggregate.py): describe differences and fold counts; never "significant".
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

CLASSES = ['air_conditioner', 'car_horn', 'children_playing', 'dog_bark', 'drilling',
           'engine_idling', 'gun_shot', 'jackhammer', 'siren', 'street_music']
CAR_HORN = CLASSES.index('car_horn')
BASE = 'coreBCE'
CONDITIONS = ['core', 'coreBCE', 'pitch', 'stretch', 'pitchStretch',
              'mix2', 'mix2Aug', 'mix3', 'mix2Gaussian']
COMPARED = [c for c in CONDITIONS if c != BASE]
VERIFIED = 'verified labels (FSD50K, ESC-50, MAVD)'

SURFACE, INK, MUTED, GRID = '#fcfcfb', '#1f1f1e', '#6b6a63', '#e4e3df'
BLUE, ORANGE, LIGHT_BLUE, DARK_BLUE, RED = '#2a78d6', '#eb6834', '#86b6ef', '#1c5cab', '#e34948'
DIV = LinearSegmentedColormap.from_list('div_red_blue', [
    '#a8201f', '#e34948', '#f3b0ad', '#f0efec', '#9ec5f4', '#3987e5', '#104281'])

plt.rcParams.update({'font.size': 13, 'axes.titlesize': 14, 'axes.labelsize': 13,
                     'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE,
                     'savefig.facecolor': SURFACE, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
                     'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': GRID,
                     'xtick.color': MUTED, 'ytick.color': INK,
                     'axes.spines.top': False, 'axes.spines.right': False})


def load(results):
    runs = {}
    for c in CONDITIONS:
        files = [results / c / f'fold{k}.json' for k in range(1, 11)]
        missing = [f.name for f in files if not f.exists()]
        if missing:
            raise SystemExit(f'{c}: missing {missing}; never report a subset of folds')
        runs[c] = [json.loads(f.read_text()) for f in files]
    paths = runs[BASE][0]['paths']
    for c in CONDITIONS:
        if any(r['paths'] != paths for r in runs[c]):
            raise SystemExit(f'{c}: clip order differs from {BASE}')
    y = np.array([CLASSES.index(p.split('/')[1]) for p in paths])
    return runs, paths, y


def verified_macro_f1(results):
    """Macro-F1 (%) on the verified-label subset, from the label-basis table of summary.md.
    The label basis lives in the external manifest, which is not in Git; external_eval.py
    already scored the subset, so its table is the source here."""
    text = (results / 'summary.md').read_text().split('## By label basis')[1].split('\n## ')[0]
    for line in text.splitlines():
        cells = [x.strip() for x in line.strip('|').split('|')]
        if cells[0] == VERIFIED:
            vals = [float(v.split('±')[0]) for v in cells[3:]]
            return {c: vals[3 * i + 1] for i, c in enumerate(CONDITIONS)}
    raise SystemExit(f'no "{VERIFIED}" row in {results / "summary.md"}')


def class_f1(cm):
    cm = np.asarray(cm, float)
    tp, pred, true = cm.diagonal(), cm.sum(0), cm.sum(1)
    p = np.divide(tp, pred, out=np.zeros(10), where=pred > 0)
    r = np.divide(tp, true, out=np.zeros(10), where=true > 0)
    return np.divide(2 * p * r, p + r, out=np.zeros(10), where=p + r > 0), p, r


def scores(runs, y):
    """Everything the tables and figures need, per condition."""
    out = {}
    for c, rs in runs.items():
        probs = np.stack([np.array(r['probabilities']) for r in rs])          # [10, N, 10]
        preds = np.stack([np.array(r['predictions']) for r in rs])            # [10, N]
        vote = np.array([np.bincount(col, minlength=10).argmax() for col in preds.T])
        ens = np.zeros((10, 10), int)
        np.add.at(ens, (y, probs.mean(0).argmax(1)), 1)
        pooled = np.sum([r['confusion_matrix'] for r in rs], axis=0)
        _, prec, rec = class_f1(pooled)
        out[c] = {
            'us8k_f1': np.array([r['us8k_test_macro_f1'] for r in rs]) * 100,
            'ext_acc': np.array([r['accuracy'] for r in rs]) * 100,
            'ext_f1': np.array([r['macro_f1'] for r in rs]) * 100,
            'ext_bal': np.array([np.mean(np.diag(r['confusion_matrix'])
                                         / np.sum(r['confusion_matrix'], 1)) for r in rs]) * 100,
            'class_f1': np.mean([r['per_class_f1'] for r in rs], axis=0) * 100,
            'ens_f1': class_f1(ens)[0].mean() * 100,
            'precision': prec, 'recall': rec, 'n_pred': pooled.sum(0),
            'wrong': preds != y, 'vote_right': vote == y,
        }
    return out


def write_table(S, verified, out):
    b = S[BASE]
    header = ['condition', 'us8k_macro_f1', 'ext_accuracy', 'ext_macro_f1', 'ext_balanced_acc',
              'd_macro_f1', 'folds_better', 'd_balanced_acc', 'd_macro_f1_without_car_horn',
              'd_macro_f1_verified', 'd_ensemble_macro_f1', 'clips_fixed', 'clips_broken']
    rows = []
    for c in CONDITIONS:
        s = S[c]
        d = s['ext_f1'] - b['ext_f1']
        no_horn = np.delete(s['class_f1'] - b['class_f1'], CAR_HORN).sum() / 10
        fixed = int((s['vote_right'] & ~b['vote_right']).sum())
        broken = int((~s['vote_right'] & b['vote_right']).sum())
        rows.append([c, s['us8k_f1'], s['ext_acc'], s['ext_f1'], s['ext_bal'],
                     d.mean(), int((d > 0).sum()), (s['ext_bal'] - b['ext_bal']).mean(), no_horn,
                     verified[c] - verified[BASE], s['ens_f1'] - b['ens_f1'], fixed, broken])

    with open(out / 'external_table.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header + ['us8k_macro_f1_sd', 'ext_accuracy_sd', 'ext_macro_f1_sd', 'ext_balanced_acc_sd'])
        for r in rows:
            w.writerow([r[0]] + [round(float(np.mean(v)), 2) for v in r[1:5]]
                       + [round(float(v), 2) if isinstance(v, float) else v for v in r[5:]]
                       + [round(float(np.std(v, ddof=1)), 2) for v in r[1:5]])

    ms = lambda v: f'{np.mean(v):.1f} ± {np.std(v, ddof=1):.1f}'
    sg = lambda v: '—' if v == 0 else f'{v:+.2f}'
    lines = [
        '# External validation: report table',
        '',
        f'Generated by `python src/external_report.py` from `results/external/`. '
        f'Scores in %, mean ± sample SD over the 10 fold models. Δ columns are changes vs '
        f'`{BASE}` in percentage points (same loss as the mix conditions, original clips only). '
        f'Folds better = fold models (same test fold k) above `{BASE}`. '
        f'"Without car_horn" removes that class from the macro-F1 difference. "Verified" uses '
        f'the 596 clips with human-checked labels (FSD50K, ESC-50, MAVD). "Ensemble" averages '
        f'the probabilities of the 10 fold models. Fixed / broken compare the majority vote of '
        f'the 10 fold models with that of `{BASE}`, clip by clip, out of 2,011.',
        '',
        '| Condition | US8K macro-F1 | Ext. accuracy | Ext. macro-F1 | Ext. balanced acc. '
        '| Δ macro-F1 (folds better) | Δ balanced acc. | Δ without car_horn | Δ verified '
        '| Δ ensemble | Clips fixed / broken |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in rows:
        base = r[0] == BASE
        lines.append(f'| {r[0]}{" (reference)" if base else ""} | {ms(r[1])} | {ms(r[2])} | '
                     f'{ms(r[3])} | {ms(r[4])} | '
                     + (' — | — | — | — | — | — |' if base else
                        f'{r[5]:+.2f} ({r[6]}/10) | {sg(r[7])} | {sg(r[8])} | {sg(r[9])} | '
                        f'{sg(r[10])} | {r[11]} / {r[12]} |'))
    lines += ['', 'A gain is robust only if all five external Δ columns are positive: this holds '
              'for ' + ', '.join(f'`{r[0]}`' for r in rows
                                 if r[0] != BASE and min(r[5], r[7], r[8], r[9], r[10]) > 0) + '.']
    (out / 'external_table.md').write_text('\n'.join(lines) + '\n')
    return rows


def fig_paired(S, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, key, title in [(axes[0], 'us8k_f1', 'US8K test folds'),
                           (axes[1], 'ext_f1', 'External set (2,011 clips)')]:
        for i, c in enumerate(COMPARED):
            d = S[c][key] - S[BASE][key]
            ax.scatter(d, np.full(10, i), s=38, color=LIGHT_BLUE, edgecolor=SURFACE, lw=1, zorder=3)
            ax.plot([d.mean()] * 2, [i - 0.3, i + 0.3], color=DARK_BLUE, lw=3, zorder=4)
            ax.text(8.6, i, f'{d.mean():+.1f} ({(d > 0).sum()}/10)', va='center', fontsize=11)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_xlim(-15.5, 8)
        ax.grid(axis='x', color=GRID, lw=0.8)
        ax.set_title(title, loc='left')
        ax.set_xlabel(f'Macro-F1 difference vs {BASE} (pp), one dot per fold model')
    axes[0].set_yticks(range(len(COMPARED)), COMPARED)
    axes[0].invert_yaxis()
    fig.suptitle('Mixes lose on clean US8K but gain slightly on external recordings '
                 '(bar = mean; label = mean and folds better)', x=0.01, ha='left', fontsize=13)
    fig.tight_layout()
    fig.savefig(out / 'paired_us8k_vs_external.png')
    plt.close(fig)


def fig_per_class(S, out, support):
    delta = np.array([S[c]['class_f1'] - S[BASE]['class_f1'] for c in COMPARED])
    fig, ax = plt.subplots(figsize=(13, 5.4))
    im = ax.imshow(delta, cmap=DIV, norm=TwoSlopeNorm(0, -8, 8), aspect='auto')
    for i in range(delta.shape[0]):
        for j in range(10):
            if abs(delta[i, j]) >= 3:
                ax.text(j, i, f'{delta[i, j]:+.1f}', ha='center', va='center', fontsize=10,
                        color=SURFACE if abs(delta[i, j]) >= 5.5 else INK)
    ax.set_xticks(range(10), [f'{n}\n({s})' for n, s in zip(CLASSES, support)],
                  rotation=35, ha='right', fontsize=11)
    ax.set_yticks(range(len(COMPARED)), COMPARED)
    ax.set_title(f'Per-class F1 change vs {BASE} on the external set (pp; class size in brackets; '
                 f'values shown where |Δ| ≥ 3)', loc='left')
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, label='Δ F1 (pp)')
    fig.tight_layout()
    fig.savefig(out / 'per_class_delta_external.png')
    plt.close(fig)


def fig_car_horn(S, out):
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, c in enumerate(CONDITIONS):
        p, r = S[c]['precision'][CAR_HORN], S[c]['recall'][CAR_HORN]
        ax.plot([p, r], [i, i], color=GRID, lw=2, zorder=1)
        ax.scatter([p], [i], s=70, color=BLUE, edgecolor=SURFACE, lw=1.5, zorder=3,
                   label='precision' if i == 0 else None)
        ax.scatter([r], [i], s=70, color=ORANGE, edgecolor=SURFACE, lw=1.5, zorder=3,
                   label='recall' if i == 0 else None)
        ax.text(0.715, i, f'predicted {S[c]["n_pred"][CAR_HORN]}×', va='center', fontsize=10,
                color=MUTED)
    ax.set_yticks(range(len(CONDITIONS)), CONDITIONS)
    ax.get_yticklabels()[CONDITIONS.index(BASE)].set_fontweight('bold')
    ax.invert_yaxis()
    ax.set_xlim(0.3, 0.7)
    ax.grid(axis='x', color=GRID, lw=0.8)
    ax.set_xlabel('car_horn on the external set, pooled over 10 fold models (117 clips × 10)')
    ax.set_title('Mix models find more car horns but raise more false alarms', loc='left')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out / 'car_horn_precision_recall.png')
    plt.close(fig)


def fig_flips(rows, out):
    rows = [r for r in rows if r[0] != BASE]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for i, r in enumerate(rows):
        ax.barh(i, r[11], color=BLUE, height=0.6)
        ax.barh(i, -r[12], color=RED, height=0.6)
        ax.text(r[11] + 3, i, str(r[11]), va='center', fontsize=10)
        ax.text(-r[12] - 3, i, str(r[12]), va='center', ha='right', fontsize=10)
        ax.text(150, i, f'net {r[11] - r[12]:+d}', va='center', fontsize=11)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(-140, 175)
    ax.set_xticks([-120, -80, -40, 0, 40, 80, 120], ['120', '80', '40', '0', '40', '80', '120'])
    ax.grid(axis='x', color=GRID, lw=0.8)
    ax.set_xlabel(f'← broken ({BASE} right, condition wrong)      '
                  f'fixed (condition right, {BASE} wrong) →')
    ax.set_title(f'Clips fixed and broken vs {BASE} (majority vote of 10 fold models, '
                 f'2,011 clips)', loc='left')
    fig.tight_layout()
    fig.savefig(out / 'clip_flips.png')
    plt.close(fig)


def fig_hard(runs, S, y, paths, out, support):
    never = np.all([S[c]['wrong'].all(0) for c in CONDITIONS], axis=0)
    counts = np.bincount(y[never], minlength=10)
    # what the core models usually predict for those clips
    core_wrong_pred = {}
    for k in range(10):
        idx = np.where(never & (y == k))[0]
        if len(idx):
            p = np.concatenate([np.array(r['predictions'])[idx] for r in runs['core']])
            core_wrong_pred[k] = CLASSES[np.bincount(p, minlength=10).argmax()]
    order = [k for k in np.argsort(-counts) if counts[k] > 0]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.barh(range(len(order)), counts[order], color=BLUE, height=0.6)
    for i, k in enumerate(order):
        ax.text(counts[k] + 1.5, i, f'{counts[k]} of {support[k]} ({100 * counts[k] / support[k]:.0f}%)'
                f' · mostly called {core_wrong_pred[k]}', va='center', fontsize=10)
    ax.set_yticks(range(len(order)), [CLASSES[k] for k in order])
    ax.invert_yaxis()
    ax.set_xlim(0, counts.max() * 2.1)
    ax.grid(axis='x', color=GRID, lw=0.8)
    ax.set_xlabel('External clips wrong for all 90 models (9 conditions × 10 folds)')
    ax.set_title(f'{never.sum()} clips ({100 * never.mean():.0f}%) are wrong for every model: '
                 f'candidates for a listening check', loc='left')
    fig.tight_layout()
    fig.savefig(out / 'hard_clips.png')
    plt.close(fig)
    (out / 'hard_clips.txt').write_text(
        '# External clips that all 90 models (9 conditions x 10 folds) misclassify.\n'
        '# Path relative to the external_us8k folder; the folder name is the label.\n'
        + '\n'.join(paths[i] for i in np.where(never)[0]) + '\n')
    return int(never.sum())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', default='results/external')
    p.add_argument('--out', default='figures/external')
    a = p.parse_args(argv)
    results, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    runs, paths, y = load(results)
    support = np.bincount(y, minlength=10)
    S = scores(runs, y)
    rows = write_table(S, verified_macro_f1(results), out)
    fig_paired(S, out)
    fig_per_class(S, out, support)
    fig_car_horn(S, out)
    fig_flips(rows, out)
    n_hard = fig_hard(runs, S, y, paths, out, support)
    print((out / 'external_table.md').read_text())
    print(f'{n_hard} clips wrong for all 90 models; figures written to {out}/')


if __name__ == '__main__':
    main()
