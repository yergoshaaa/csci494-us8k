"""Plot the pilot's validation curve and suggest the fixed epoch count.

    python src/pilot_plot.py                      # reads results/pilot/core_fold1.json

Rule: smooth the validation macro-F1 with a
5-epoch moving average, find the epoch where it peaks, and round UP to a multiple of 10.
Uses the validation fold only; no test score exists for the pilot.
"""
import argparse
import json
import math
import os
import sys

import numpy as np


def suggest(val_curve, window=5):
    v = np.asarray(val_curve, dtype=float)
    if len(v) < window:
        return len(v), int(np.argmax(v)) + 1
    smooth = np.convolve(v, np.ones(window) / window, mode='valid')
    peak = int(np.argmax(smooth)) + window   # last epoch inside the best window
    return int(math.ceil(peak / 10) * 10), peak


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--result', default=os.path.join('results', 'pilot', 'core_fold1.json'))
    p.add_argument('--out', default=os.path.join('figures', 'pilot_curve.png'))
    a = p.parse_args(argv)
    r = json.load(open(a.result))
    epochs, peak = suggest(r['val_curve'])

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x = np.arange(1, len(r['val_curve']) + 1)
    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    ax1.plot(x, r['val_curve'], color='tab:blue', label='validation macro-F1')
    ax1.set_xlabel('epoch')
    ax1.set_ylabel('validation macro-F1 (fold %d)' % r['val_fold'])
    ax1.axvline(epochs, color='gray', linestyle='--', label=f'chosen: {epochs} epochs')
    ax2 = ax1.twinx()
    ax2.plot(x, r['train_loss_curve'], color='tab:orange', alpha=0.6, label='training loss')
    ax2.set_ylabel('training loss')
    fig.legend(loc='upper center', ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    fig.savefig(a.out, dpi=200)
    print(f'smoothed validation macro-F1 peaks at epoch {peak}; '
          f'suggested fixed epoch count: {epochs}')
    print(f'saved {a.out}. Put "epochs: {epochs}" in config.yaml, '
          f'then commit and tag v1.0-frozen.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
