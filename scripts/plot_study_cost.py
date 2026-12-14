"""Redraw the final cost figure with separated labels; metrics are unchanged."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter


def main(report):
    rows = list(csv.DictReader((report / 'comparison.csv').open(encoding='utf-8')))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
    offsets = {'depth3': (7, -15), 'widthHalf': (7, 10),
               'depth5': (7, -16), 'widthDouble': (7, 12)}
    for index, (ax, key, label) in enumerate(zip(
            axes, ['parameters', 'train_minutes_mean'],
            ['Trainable parameters', 'Mean minutes per 100-epoch run'])):
        for row in rows:
            xy = float(row[key]), 100*float(row['test_macro_f1_mean'])
            name = row['config_id']
            ax.scatter(*xy, s=35)
            offset = offsets.get(name, (7, 5))
            if index == 1 and name in ['depth5', 'widthDouble']:
                offset = (-65, -16) if name == 'widthDouble' else (7, 5)
            ax.annotate(name, xy, xytext=offset, textcoords='offset points',
                        fontsize=9, arrowprops={'arrowstyle': '-', 'color': '0.6', 'lw': 0.6})
        ax.set(xlabel=label, ylabel='Mean test macro-F1 (%)')
        ax.margins(x=0.16, y=0.14)
        ax.grid(alpha=0.2)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_xscale('log')
    axes[0].set_xticks([25000, 100000, 400000], ['25,000', '100,000', '400,000'])
    axes[0].xaxis.set_minor_formatter(NullFormatter())
    fig.suptitle('Condition A: model size and measured training cost\n'
                 'Ten-fold means; fold variability is reported in the comparison table')
    fig.savefig(report / 'size_time_tradeoff.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    main(parser.parse_args().report)
