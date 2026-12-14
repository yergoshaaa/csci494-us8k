"""Audit generated mixtures and draw the data-preparation figures."""
import argparse
import itertools
import json
import math
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf

from audio import N, SR, fix_4s, load, logmel
from build_cache import CLASSES, read_index, wav_path
from build_mixes import apply_transform
from folds import FOLDS, MIX_CLASSES, SHAPE, split


def check_audio_origin(cache, audio_root, kind, fold, row, saved):
    """Replay one deterministic mixture per fold independently from its manifest."""
    if kind == 'mix2Gaussian':
        clean, _ = sf.read(cache / 'mix2' / f'fold{fold}' / 'audio' / row.file)
        # A common peak gain is applied after adding noise. Fit that gain before
        # measuring SNR. With 88,200 white-noise samples the sampling error is small.
        signal = clean * (np.dot(clean, saved) / np.dot(clean, clean))
        measured = 10 * np.log10(np.sum(signal**2) / np.sum((saved - signal)**2))
        if abs(measured - row.snr_db) > 0.3:
            raise ValueError(f'{row.file}: measured SNR {measured:.2f} vs {row.snr_db} dB')
        return
    mixed = np.zeros(N, dtype=np.float64)
    for j in range(1, MIX_CLASSES[kind]+1):
        full = load(wav_path(audio_root, fold, row[f'source{j}']))
        wave = fix_4s(apply_transform(full, row[f'transform{j}'])).astype(np.float64)
        mixed += wave * 10**(row[f'gain{j}_db']/20) / np.sqrt(np.mean(wave**2))
    expected = mixed * (0.95 / np.max(np.abs(mixed))) * (32767/32768)
    if not np.allclose(expected, saved, atol=1/32768, rtol=0):
        raise ValueError(f'{row.file}: WAV differs from source waveform sum')


def verify(cache, kind, audio_root):
    base = cache / kind
    n = MIX_CLASSES[kind]
    counts = np.zeros((10, 10), dtype=int)
    indexes = [read_index(cache, k).assign(fold=k) for k in FOLDS]
    sources = pd.concat(indexes).set_index('slice_file_name')
    if not sources.index.is_unique:
        raise ValueError('The official cache indexes contain duplicate clip names')
    multi_fold = set(sources.groupby('fsID')['fold'].nunique().loc[lambda x: x > 1].index)
    per_fold = {}
    seen_sources = set()
    positives = np.zeros(len(CLASSES), dtype=int)
    for k in FOLDS:
        directory = base / f'fold{k}'
        manifest = pd.read_csv(directory / 'manifest.csv')
        settings = json.loads((directory / 'settings.json').read_text())
        targets = np.load(directory / 'targets.npy')
        x = np.load(directory / 'logmel.npy', mmap_mode='r')
        expected = settings['per_group'] * math.comb(10, n)
        if (settings['kind'] != kind or settings['fold'] != k or len(manifest) != expected
                or settings['rows'] != expected or settings['classes'] != CLASSES
                or x.shape != (expected, *SHAPE) or x.dtype != np.float16 or not np.isfinite(x).all()
                or targets.dtype != np.uint8 or targets.shape != (expected, 10)
                or not np.all(manifest['fold'] == k) or not manifest.file.is_unique):
            raise ValueError(f'{directory}: invalid cache layout or non-finite features')
        labels = np.zeros_like(targets)
        group_counts = Counter()
        source_ids = []
        groups = manifest[[f'class{j}' for j in range(1, n+1)]].to_numpy()
        for i, group in enumerate(groups):
            if len(set(group)) != n or list(sorted(group)) != list(group):
                raise ValueError(f'{directory}: invalid class combination at row {i}')
            group_counts[tuple(group)] += 1
            labels[i, group] = 1
            for a, b in itertools.combinations(group, 2):
                counts[a, b] += 1
                counts[b, a] += 1
        for j in range(1, n+1):
            original = sources.loc[manifest[f'source{j}']]
            if (not np.all(original.fold == k) or np.any(original.fsID.isin(multi_fold))
                    or not np.array_equal(original.classID, manifest[f'class{j}'])
                    or not manifest[f'gain{j}_db'].between(-6, 6).all()):
                raise ValueError(f'{directory}: invalid source or gain for component {j}')
            source_ids.append(original.fsID.to_numpy())
            seen_sources.update(original.index)
        if (len(group_counts) != math.comb(10, n) or set(group_counts.values()) != {settings['per_group']}
                or not np.array_equal(targets, labels)
                or any(np.any(a == b) for a, b in itertools.combinations(source_ids, 2))):
            raise ValueError(f'{directory}: class balance, target, or recording identity mismatch')
        if kind in ('mix2Aug', 'mix2Gaussian'):
            clean = pd.read_csv(cache / 'mix2' / directory.name / 'manifest.csv')
            fields = [c for c in clean.columns if kind == 'mix2Gaussian' or not c.startswith('transform')]
            if not clean[fields].equals(manifest[fields]):
                raise ValueError(f'{directory}: source identities or gains differ from clean pairs')
            if kind == 'mix2Gaussian' and not manifest.snr_db.between(10, 20).all():
                raise ValueError(f'{directory}: unexpected noise level')
        files = {p.name for p in (directory / 'audio').glob('*.wav')}
        if files != set(manifest.file):
            raise ValueError(f'{directory}: WAV inventory mismatch')
        # Read every WAV header and independently reconstruct three cached rows per fold.
        for i, name in enumerate(manifest.file):
            path = directory / 'audio' / name
            info = sf.info(path)
            if (info.frames, info.samplerate, info.channels, info.subtype) != (N, SR, 1, 'PCM_16'):
                raise ValueError(f'Invalid WAV format: {path}')
            if i in (0, expected // 2, expected - 1):
                y, _ = sf.read(path, dtype='float32')
                if not np.array_equal(x[i], logmel(y)):
                    raise ValueError(f'WAV and features differ: {path}')
                if i == 0:
                    check_audio_origin(cache, audio_root, kind, k, manifest.iloc[i], y)
        per_fold[k] = expected
        positives += targets.sum(axis=0, dtype=np.int64)
    rotations = {}
    for k in FOLDS:
        train, val = split(k)
        rotations[k] = dict(train_folds=train, validation_fold=val, test_fold=k,
                            available_train_mixes=sum(per_fold[f] for f in train))
    report = dict(dataset=kind, rows=sum(per_fold.values()), per_fold=per_fold,
                  positive_labels_per_class=dict(zip(CLASSES, positives.tolist())),
                  unique_source_clips=len(seen_sources), excluded_cross_fold_recordings=sorted(multi_fold),
                  checked_wav_headers=sum(per_fold.values()), wav_to_feature_replays=3*len(FOLDS),
                  source_or_snr_replays=len(FOLDS), classes=CLASSES, rotations=rotations)
    (base / 'audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    pd.DataFrame(counts, index=CLASSES, columns=CLASSES).to_csv(base / 'class_pair_counts.csv')
    return counts, report


def plot_balance(base, counts):
    fig, ax = plt.subplots(figsize=(9.5, 7.5), layout='constrained')
    ax.imshow(counts, cmap='Blues', vmin=0, vmax=counts.max())
    ax.set(xticks=range(10), yticks=range(10), xticklabels=CLASSES, yticklabels=CLASSES,
           title=f'{base.name} | Class co-occurrences across 10 cache partitions')
    plt.setp(ax.get_xticklabels(), rotation=40, ha='right')
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(counts[i, j]), ha='center', va='center',
                    color='white' if counts[i, j] else '#475569')
    fig.savefig(base / 'class_pair_balance.png', dpi=160)
    plt.close(fig)


def plot_example(cache, kind, audio_root):
    directory = cache / kind / 'fold1'
    manifest = pd.read_csv(directory / 'manifest.csv')
    n = MIX_CLASSES[kind]
    rows = manifest[(manifest.class1 == 3) & (manifest.class2 == 8)]
    row = (rows if len(rows) else manifest).iloc[0]
    panels = []
    for j in range(1, n+1):
        source = load(wav_path(audio_root, 1, row[f'source{j}']))
        source = fix_4s(apply_transform(source, row[f'transform{j}']))
        db = row[f'gain{j}_db']
        panels.append((f'{CLASSES[row[f"class{j}"]]} ({db:+.1f} dB)', logmel(source)))
    panels.append(('Waveform mixture', np.load(directory / 'logmel.npy', mmap_mode='r')[row.name]))
    cols = min(3, len(panels))
    fig, axes = plt.subplots(math.ceil(len(panels)/cols), cols, figsize=(4*cols, 3.2*math.ceil(len(panels)/cols)),
                             squeeze=False, layout='constrained')
    for ax, (title, spec) in zip(axes.flat, panels):
        im = ax.imshow(spec, origin='lower', aspect='auto', cmap='magma', vmin=-80, vmax=0,
                       extent=[-256/SR, 172.5*512/SR, 0.5, 64.5], interpolation='nearest')
        ax.set(title=title, xlabel='Time (s)', ylabel='Mel band', xlim=(0, 4))
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    fig.colorbar(im, ax=list(axes.flat)[:len(panels)], label='dB relative to clip peak')
    fig.savefig(directory.parent / 'waveform_example.png', dpi=150)
    plt.close(fig)
    return directory / 'audio' / row.file


def plot_pairs(base):
    """One actual example of every unordered pair, on a shared colour scale."""
    directory = base / 'fold1'
    manifest = pd.read_csv(directory / 'manifest.csv')
    first = manifest.drop_duplicates(['class1', 'class2']).sort_values(['class1', 'class2'])
    specs = np.load(directory / 'logmel.npy', mmap_mode='r')
    fig, axes = plt.subplots(9, 5, figsize=(14, 16), layout='constrained')
    fig.suptitle(f'{base.name} | All 45 class pairs | 4 s per panel')
    for ax, row in zip(axes.flat, first.itertuples()):
        im = ax.imshow(specs[row.Index], origin='lower', aspect='auto', cmap='magma',
                       vmin=-80, vmax=0, interpolation='nearest')
        title = f'{CLASSES[row.class1]} + {CLASSES[row.class2]}'.replace('_', ' ')
        ax.set(title=title, xticks=[], yticks=[])
        ax.title.set_fontsize(9)
    fig.colorbar(im, ax=list(axes.flat), orientation='horizontal', shrink=0.5,
                 label='dB relative to clip peak')
    fig.savefig(base / 'all_45_pairs.png', dpi=140)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, default=Path('cache'))
    p.add_argument('--audio-root', type=Path, default=Path('data/UrbanSound8K'))
    p.add_argument('--kind', choices=MIX_CLASSES, default='mix2')
    a = p.parse_args()
    counts, report = verify(a.cache, a.kind, a.audio_root)
    plot_balance(a.cache / a.kind, counts)
    example = plot_example(a.cache, a.kind, a.audio_root)
    if MIX_CLASSES[a.kind] == 2:
        plot_pairs(a.cache / a.kind)
    print(f'{a.kind}: verified {report["rows"]} mixtures across 10 folds. Example: {example}')
