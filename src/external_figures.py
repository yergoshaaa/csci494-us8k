"""Figures for the external validation (run after src/external_eval.py).

    python src/external_figures.py \
        --features results/external/features.npz \
        --manifest ../data/external_us8k/manifest.csv \
        --cache cache --results results/external --out figures/external

Writes, into --out:
  spectrograms_us8k_vs_external.png   3 US8K and 3 external log-mel clips per class
  mel_profile_us8k_vs_external.png    mean dB per mel band per class, US8K vs external
  confusion_external.png              pooled confusion (10 fold models), core / pitch / stretch
  confusion_external_diff.png         pitch − core and stretch − core on the same pooled counts
Needs only NumPy, pandas and matplotlib (the features come from external_eval.py).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from folds import FOLDS, load_fold     # noqa: E402

CLASSES = ['air_conditioner', 'car_horn', 'children_playing', 'dog_bark', 'drilling',
           'engine_idling', 'gun_shot', 'jackhammer', 'siren', 'street_music']
SURFACE, INK, MUTED, GRID = '#fcfcfb', '#1f1f1e', '#6b6a63', '#e4e3df'
BLUE, ORANGE = '#2a78d6', '#eb6834'
SEQ = LinearSegmentedColormap.from_list('seq_blue', [
    SURFACE, '#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b'])
DIV = LinearSegmentedColormap.from_list('div_blue_red', [
    '#104281', '#3987e5', '#9ec5f4', '#f0efec', '#f3b0ad', '#e34948', '#a8201f'])
SR, HOP = 22050, 512

plt.rcParams.update({'font.size': 11, 'axes.titlesize': 12, 'axes.labelsize': 11,
                     'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE,
                     'savefig.facecolor': SURFACE, 'savefig.dpi': 200,
                     'savefig.bbox': 'tight', 'text.color': INK, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.edgecolor': GRID})


def read_manifest(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def load_us8k(cache):
    xs, ys = [], []
    for k in FOLDS:
        x, y, _ = load_fold(cache, k, mmap=True)
        xs.append(x)
        ys.append(y)
    return xs, ys


def pick_external(rows, cls, n, rng):
    """n clips of a class, preferring different source collections."""
    idx = [i for i, r in enumerate(rows) if int(r['classID']) == cls]
    rng.shuffle(idx)
    chosen, seen = [], set()
    for i in idx:                          # first pass: one per source
        if rows[i]['dataset'] not in seen:
            chosen.append(i)
            seen.add(rows[i]['dataset'])
        if len(chosen) == n:
            return chosen
    return chosen + [i for i in idx if i not in chosen][:n - len(chosen)]


def spectrogram_grid(out, x_ext, rows, us_x, us_y, n=3, seed=0):
    rng = np.random.default_rng(seed)
    t_max = 173 * HOP / SR
    fig, axes = plt.subplots(len(CLASSES), 2 * n, figsize=(2.1 * 2 * n, 1.25 * len(CLASSES)),
                             sharex=True, sharey=True)
    im = None
    for c, name in enumerate(CLASSES):
        folds = rng.choice(FOLDS, size=n, replace=False)
        us = []
        for k in folds:
            cand = np.flatnonzero(us_y[k - 1] == c)
            j = rng.choice(cand)
            us.append((np.asarray(us_x[k - 1][j], dtype=np.float32), f'US8K fold {k}'))
        ext = [(x_ext[i].astype(np.float32), rows[i]['dataset'].replace('WavCaps-', ''))
               for i in pick_external(rows, c, n, rng)]
        for j, (spec, label) in enumerate(us + ext):
            ax = axes[c, j]
            im = ax.imshow(spec, origin='lower', aspect='auto', cmap=SEQ, vmin=-80, vmax=0,
                           extent=[0, t_max, 0, 64], interpolation='nearest')
            ax.set_title(label, fontsize=8, color=MUTED, pad=2)
            ax.tick_params(labelsize=7, length=2)
            for s in ax.spines.values():
                s.set_visible(False)
        axes[c, 0].set_ylabel(name.replace('_', '\n'), fontsize=9, rotation=0, ha='right',
                              va='center', labelpad=8)
    for ax in axes[-1]:
        ax.set_xlabel('time, s', fontsize=8)
    fig.subplots_adjust(wspace=0.08, hspace=0.45, top=0.93)
    fig.text(0.31, 0.95, 'UrbanSound8K (training domain)', ha='center', fontsize=13)
    fig.text(0.72, 0.95, 'External set (external_us8k)', ha='center', fontsize=13)
    fig.suptitle('Log-mel spectrograms, 64 mel bands × 4 s, dB re clip max', y=0.975,
                 fontsize=11, color=MUTED)
    for c in range(len(CLASSES)):         # a gap between the two domains
        for j in range(n, 2 * n):
            p = axes[c, j].get_position()
            axes[c, j].set_position([p.x0 + 0.015, p.y0, p.width, p.height])
    cb = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.02)
    cb.set_label('dB', fontsize=9)
    cb.outline.set_visible(False)
    fig.savefig(out / 'spectrograms_us8k_vs_external.png')
    plt.close(fig)


def mel_profiles(out, x_ext, rows, us_x, us_y):
    y_ext = np.array([int(r['classID']) for r in rows])
    fig, axes = plt.subplots(2, 5, figsize=(16, 6.2), sharex=True, sharey=True)
    for c, (ax, name) in enumerate(zip(axes.flat, CLASSES)):
        us = np.concatenate([np.asarray(x[y == c], dtype=np.float32).mean(axis=2)
                             for x, y in zip(us_x, us_y)])          # [n_clips, 64]
        ext = x_ext[y_ext == c].astype(np.float32).mean(axis=2)
        bands = np.arange(64)
        for prof, color, label in [(us, BLUE, f'US8K (n={len(us)})'),
                                   (ext, ORANGE, f'external (n={len(ext)})')]:
            m = prof.mean(0)
            lo, hi = np.percentile(prof, [25, 75], axis=0)
            ax.fill_between(bands, lo, hi, color=color, alpha=0.15, linewidth=0)
            ax.plot(bands, m, color=color, linewidth=2, label=label)
        ax.set_title(name, loc='left')
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.legend(fontsize=8, frameon=False, loc='lower left')
    for ax in axes[-1]:
        ax.set_xlabel('mel band (low → high frequency)')
    for ax in axes[:, 0]:
        ax.set_ylabel('mean dB over time')
    fig.suptitle('Average spectrum per class: US8K vs external '
                 '(line = mean, band = 25–75th percentile of clips)', x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(out / 'mel_profile_us8k_vs_external.png')
    plt.close(fig)


def pooled(results, cond):
    files = sorted((Path(results) / cond).glob('fold*.json'))
    cms = [json.loads(p.read_text())['confusion_matrix'] for p in files]
    if len(cms) != 10:
        raise ValueError(f'{cond}: expected 10 fold results, found {len(cms)}')
    return np.sum(cms, axis=0)


def label_axes(ax, left):
    short = [f'{i} {n}' for i, n in enumerate(CLASSES)]
    ax.set_xticks(range(10), [str(i) for i in range(10)])
    ax.set_yticks(range(10), short if left else [])
    ax.set_xlabel('predicted class')
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def confusion_figures(out, results, conds):
    cms = {c: pooled(results, c) for c in conds}
    fig, axes = plt.subplots(1, len(conds), figsize=(5.2 * len(conds) + 1.5, 5.4))
    for j, (ax, c) in enumerate(zip(np.atleast_1d(axes), conds)):
        cm = cms[c]
        pct = 100 * cm / cm.sum(1, keepdims=True)
        im = ax.imshow(pct, cmap=SEQ, vmin=0, vmax=100)
        for (i, k), v in np.ndenumerate(cm):
            if v:
                ax.text(k, i, str(v), ha='center', va='center', fontsize=8,
                        color='white' if pct[i, k] > 55 else INK)
        acc = np.trace(cm) / cm.sum()
        ax.set_title(f'{c}: accuracy {100 * acc:.1f}%', loc='left')
        label_axes(ax, j == 0)
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    cb.set_label('% of clips of the true class across the 10 fold models')
    cb.outline.set_visible(False)
    fig.suptitle('External set: pooled confusion matrices (numbers = counts)',
                 x=0.01, ha='left')
    fig.savefig(out / 'confusion_external.png')
    plt.close(fig)

    others = [c for c in conds if c != conds[0]]
    if not others:
        return
    diffs = {c: cms[c] - cms[conds[0]] for c in others}
    lim = max(1, max(np.abs(d).max() for d in diffs.values()))
    fig, axes = plt.subplots(1, len(others), figsize=(5.2 * len(others) + 1.5, 5.4))
    for j, (ax, c) in enumerate(zip(np.atleast_1d(axes), others)):
        d = diffs[c]
        # colour by effect, not by sign: a gain on the diagonal and a loss off it are
        # both improvements (blue); the numbers keep the raw signed count change
        effect = np.where(np.eye(10, dtype=bool), -d, d)
        im = ax.imshow(effect, cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim))
        for (i, k), v in np.ndenumerate(d):
            if v:
                ax.text(k, i, f'{v:+d}', ha='center', va='center', fontsize=8,
                        color='white' if abs(v) > 0.6 * lim else INK)
        for i in range(10):
            ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False,
                                       edgecolor=MUTED, linewidth=0.8))
        ax.set_title(f'{c} − {conds[0]}', loc='left')
        label_axes(ax, j == 0)
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    cb.set_ticks([-lim, 0, lim], labels=['better', 'no change', 'worse'])
    cb.outline.set_visible(False)
    fig.suptitle(f'External set: change in pooled confusion vs {conds[0]} '
                 '(numbers = change in count; outlined = correct predictions)',
                 x=0.01, ha='left')
    fig.savefig(out / 'confusion_external_diff.png')
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--features', required=True, help='features.npz from external_eval.py')
    p.add_argument('--manifest', required=True)
    p.add_argument('--cache', required=True, help='US8K cache (orig + index)')
    p.add_argument('--results', required=True, help='results/external from external_eval.py')
    p.add_argument('--conditions', nargs='+', default=['core', 'pitch', 'stretch'])
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_manifest(a.manifest)
    x_ext = np.load(a.features)['x']
    if len(x_ext) != len(rows):
        raise ValueError('features and manifest have different lengths')
    us_x, us_y = load_us8k(a.cache)
    spectrogram_grid(out, x_ext, rows, us_x, us_y)
    mel_profiles(out, x_ext, rows, us_x, us_y)
    confusion_figures(out, a.results, a.conditions)
    print('wrote', ', '.join(sorted(q.name for q in out.glob('*.png'))))


if __name__ == '__main__':
    main()
