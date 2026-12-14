"""Plot test macro-F1 of every model, mean ± 1 SD over the ten folds.

    python scripts/plot_overview.py          # writes figures/macro_f1_overview.png

Reads only results/<condition>/fold{k}.json, so it needs no audio, cache or GPU.
"""
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS = [  # (results folder, label, colour)
    ('SVM', 'SVM (MFCC)', '#8a8f98'),
    ('mix2Gaussian', 'mix2Gaussian', '#5aa02c'),
    ('stretch', 'stretch', '#e07b00'),
    ('mix2', 'mix2', '#7c3aed'),
    ('mix2Aug', 'mix2Aug', '#db2777'),
    ('core', 'core (baseline)', '#555b66'),
    ('mix3', 'mix3', '#0e9bb5'),
    ('pitch', 'pitch', '#2f6fdb'),
    ('pitchStretch', 'pitchStretch', '#0f9d58'),
    ('coreBCE', 'coreBCE (loss control)', '#2b3240'),
    ('PANNs', 'PANNs CNN14 + LR', '#111111'),
    ('AST', 'AST (fine-tuned)', '#d62728'),
]


def fold_scores(name):
    return [json.loads((ROOT / f'results/{name}/fold{k}.json').read_text())['test_macro_f1']
            for k in range(1, 11)]


def main():
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    core_mean = statistics.mean(fold_scores('core'))
    ax.axhspan(len(MODELS) - 2.5, len(MODELS) - 0.4, color='#fde8e8', zorder=0)
    ax.text(0.596, len(MODELS) - 1.5, 'pretrained on AudioSet', color='#d62728',
            fontsize=8, style='italic', va='center')
    for y, (name, label, colour) in enumerate(MODELS):
        scores = fold_scores(name)
        mean, sd = statistics.mean(scores), statistics.stdev(scores)
        ax.errorbar(mean, y, xerr=sd, fmt='o', color=colour, capsize=3, markersize=6)
        bold = name in ('AST',)
        ax.text(mean + sd + 0.006, y, f'{mean:.3f}', va='center', fontsize=8,
                fontweight='bold' if bold else 'normal')
    ax.axvline(core_mean, color='#555b66', linestyle='--', linewidth=0.8)
    ax.set_yticks(range(len(MODELS)), [label for _, label, _ in MODELS], fontsize=9)
    ax.set_xlim(0.59, 0.95)
    ax.set_ylim(-0.6, len(MODELS) - 0.4)
    ax.set_xlabel('Test macro-F1, mean of 10 folds (bar = ±1 SD)')
    ax.grid(axis='x', alpha=0.3)
    fig.tight_layout()
    out = ROOT / 'figures/macro_f1_overview.png'
    fig.savefig(out, dpi=200)
    print(f'saved {out}')


if __name__ == '__main__':
    main()
