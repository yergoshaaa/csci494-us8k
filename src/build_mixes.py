"""Build fold-local UrbanSound8K waveform mixtures and their log-Mel caches."""
import argparse
import csv
import itertools
import json
import math
import os
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from audio import SR, fix_4s, load, logmel
from augment import PITCH, STRETCH
from build_cache import CLASSES, read_metadata, wav_path
from folds import FOLDS, MIX_CLASSES, SHAPE


VERSION = 1


def rms(y):
    return float(np.sqrt(np.mean(np.square(y, dtype=np.float64))))


def combine(waves, levels_db):
    """Set relative full-clip RMS levels, then apply one peak-safe gain to the sum."""
    weights = np.power(10.0, np.asarray(levels_db) / 20) / [rms(y) for y in waves]
    mixed = sum(y * np.float32(w) for y, w in zip(waves, weights))
    peak = np.max(np.abs(mixed))
    if not np.isfinite(peak) or peak == 0:
        raise ValueError('The mixed signal has no finite, nonzero peak')
    return mixed * np.float32(0.95 / peak)


def apply_transform(full, transform):
    if transform == 'original':
        return full
    kind, value = transform.split(':')
    if kind == 'pitch':
        return librosa.effects.pitch_shift(full, sr=SR, n_steps=int(value))
    if kind == 'stretch':
        return librosa.effects.time_stretch(full, rate=float(value))
    raise ValueError(f'Unknown source transform: {transform}')


def write_example(directory, name, y):
    pcm = np.rint(np.clip(y, -1, 1) * 32767).astype(np.int16)
    sf.write(directory / 'audio' / name, pcm, SR, subtype='PCM_16')
    return logmel(pcm.astype(np.float32) / 32768)


def source_pool(rows, audio_root, fold, augmented, seed):
    """Use identical source pools for clean and transformed mixes."""
    pools = [[] for _ in CLASSES]
    waves, transforms = {}, {}
    for row in rows.itertuples():
        name = row.slice_file_name
        full = load(wav_path(audio_root, fold, name))
        wave = fix_4s(full)
        if not np.isfinite(wave).all():
            raise ValueError(f'Non-finite source: {name}')
        if not np.any(wave):
            continue
        transform = 'original'
        if augmented:
            # Stable per source, independent of labels, pair, and order of processing.
            rng = np.random.default_rng([seed, fold, *map(int, Path(name).stem.split('-'))])
            idx = int(rng.integers(len(PITCH) + len(STRETCH)))
            if idx < len(PITCH):
                transform = f'pitch:{PITCH[idx]}'
            else:
                transform = f'stretch:{STRETCH[idx - len(PITCH)]}'
            wave = fix_4s(apply_transform(full, transform))
            if not np.any(wave) or not np.isfinite(wave).all():
                raise ValueError(f'Invalid transformed source: {name}, {transform}')
        pools[row.classID].append(name)
        waves[name] = wave
        transforms[name] = transform
    if any(not pool for pool in pools):
        raise ValueError(f'Fold {fold} has an empty class after source filtering')
    return pools, waves, transforms


def clean_rows(kind, fold, per_group, seed, pools, waves, transforms):
    n = MIX_CLASSES[kind]
    rng = np.random.default_rng([seed, fold, n])
    for group in itertools.combinations(range(len(CLASSES)), n):
        selected = set()
        for index in range(per_group):
            for _ in range(10000):
                names = tuple(rng.choice(pools[c]) for c in group)
                if names not in selected and len({s.split('-')[0] for s in names}) == n:
                    break
            else:
                raise ValueError(f'Not enough distinct source combinations: fold {fold}, {group}')
            selected.add(names)
            levels = [0.0, *rng.uniform(-6, 6, size=n-1).round(6).tolist()]
            if n > 2:
                rng.shuffle(levels)  # Rotate the reference so class order does not determine loudness.
            row = {'file': f'fold{fold}_{"-".join(map(str, group))}_{index:04}.wav',
                   'fold': fold}
            for j, (c, name, level) in enumerate(zip(group, names, levels), start=1):
                row.update({f'class{j}': c, f'source{j}': name, f'gain{j}_db': level,
                            f'transform{j}': transforms[name]})
            yield row, group, combine([waves[name] for name in names], levels)


def noisy_rows(clean, seed, fold):
    rng = np.random.default_rng([seed, fold, 308])
    with (clean / 'manifest.csv').open(newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            y, sr = sf.read(clean / 'audio' / row['file'], dtype='float32')
            if sr != SR:
                raise ValueError(f'Unexpected sample rate for {row["file"]}')
            snr = round(float(rng.uniform(10, 20)), 6)
            noise = rng.standard_normal(len(y), dtype=np.float32)
            y += noise * np.float32(rms(y) / (rms(noise) * 10 ** (snr / 20)))
            row['snr_db'] = snr
            yield row, (int(row['class1']), int(row['class2'])), y * (0.95 / np.max(np.abs(y)))


def completed_fold(dest, settings):
    if not dest.is_dir():
        return False
    if json.loads((dest / 'settings.json').read_text(encoding='utf-8')) != settings:
        raise ValueError(f'{dest} already contains a different configuration')
    return True


def build_fold(kind, fold, per_group, seed, cache, audio_root, eligible):
    parent = cache / kind
    parent.mkdir(parents=True, exist_ok=True)
    dest = parent / f'fold{fold}'
    count = math.comb(len(CLASSES), MIX_CLASSES[kind]) * per_group
    settings = dict(version=VERSION, kind=kind, fold=fold, per_group=per_group, seed=seed,
                    rows=count, classes=CLASSES)
    if completed_fold(dest, settings):
        return
    if kind == 'mix2Gaussian':
        clean = cache / 'mix2' / dest.name
        base = json.loads((clean / 'settings.json').read_text())
        if base != dict(settings, kind='mix2'):
            raise ValueError(f'Build matching clean mix2 first: {clean}')
        stream = noisy_rows(clean, seed, fold)
    else:
        rows = eligible[eligible.fold == fold].sort_values('slice_file_name')
        pools, waves, transforms = source_pool(rows, audio_root, fold, kind == 'mix2Aug', seed)
        stream = clean_rows(kind, fold, per_group, seed, pools, waves, transforms)

    # Publish a complete folder in one rename. Keep temporary files on the same volume.
    with tempfile.TemporaryDirectory(dir=parent) as temp:
        staging = Path(temp) / 'fold'
        (staging / 'audio').mkdir(parents=True)
        specs = np.empty((count, *SHAPE), dtype=np.float16)
        targets = np.zeros((count, len(CLASSES)), dtype=np.uint8)
        written = 0
        with (staging / 'manifest.csv').open('w', newline='', encoding='utf-8') as manifest:
            for i, (row, group, y) in enumerate(stream):
                if i == 0:
                    writer = csv.DictWriter(manifest, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                specs[i] = write_example(staging, row['file'], y)
                targets[i, list(group)] = 1
                written += 1
        if written != count or not np.isfinite(specs).all():
            raise ValueError(f'Invalid cache in {staging}: wrote {written}/{count} rows')
        np.save(staging / 'logmel.npy', specs)
        np.save(staging / 'targets.npy', targets)
        (staging / 'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
        try:
            os.rename(staging, dest)
        except OSError:
            # A concurrent builder can publish the identical fold first.
            if not completed_fold(dest, settings):
                raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audio-root', type=Path, default=Path('data/UrbanSound8K'))
    p.add_argument('--cache', type=Path, default=Path('cache'))
    p.add_argument('--kind', choices=MIX_CLASSES, default='mix2')
    p.add_argument('--folds', nargs='+', type=int, choices=FOLDS, default=FOLDS)
    p.add_argument('--per-group', type=int, help='examples per class combination per fold')
    p.add_argument('--seed', type=int, default=20261120)
    args = p.parse_args()
    per_group = args.per_group
    if per_group is None:
        per_group = max(1, round(900 / math.comb(len(CLASSES), MIX_CLASSES[args.kind])))
    if per_group < 1 or args.seed < 0:
        p.error('per-group must be positive and seed non-negative')
    eligible = None
    if args.kind != 'mix2Gaussian':
        meta = read_metadata(args.audio_root)
        # The official index has five recordings split across folds under different labels.
        eligible = meta[meta.groupby('fsID')['fold'].transform('nunique') == 1]
    for fold in args.folds:
        build_fold(args.kind, fold, per_group, args.seed, args.cache, args.audio_root, eligible)
        print(f'{args.kind} fold {fold} ready', flush=True)


if __name__ == '__main__':
    main()
