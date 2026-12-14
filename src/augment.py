"""Pitch-shift and time-stretch caches, timing, listening check, before/after figure.

Order per variant:
    load (mono, 22,050 Hz) -> transform the FULL clip -> fix_4s -> logmel
For each fold k, in the row order of cache/index/fold{k}.csv:
    cache/pitch/fold{k}.npy     float16 [N_k, 4, 64, 173]   (PITCH steps, in order)
    cache/stretch/fold{k}.npy   float16 [N_k, 4, 64, 173]   (STRETCH rates, in order)

Usage in Colab (after the setup notebook has run and D1's index files exist):
    !python src/augment.py --time 20                 # time 20 clips first, post the result
    !python src/augment.py --folds 1 2 3 4 5         # D1's session
    !python src/augment.py --folds 6 7 8 9 10        # D2's session
    !python src/augment.py --kinds pitch --folds 1   # only one kind
    !python src/augment.py --check                   # shapes, NaN/inf, row counts
    !python src/augment.py --listening               # WAVs to figures/listening/
    !python src/augment.py --figure                  # before/after spectrogram figure

Folds already saved are skipped, so a Colab disconnect costs one fold at most.
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import librosa

from audio import SR, load, fix_4s, logmel
from build_cache import (AUDIO_ROOT, CLASSES, DRIVE, SHAPE, fold_rows, read_index,
                         read_metadata, save_npy_atomic, wav_path)

PITCH = [-2, -1, 1, 2]              # semitones, Salamon & Bello PS1
STRETCH = [0.81, 0.93, 1.07, 1.23]  # rates, Salamon & Bello TS (rate > 1 = faster/shorter)
KINDS = ['pitch', 'stretch']


def pitch_variants(y):
    return np.stack([logmel(fix_4s(librosa.effects.pitch_shift(y, sr=SR, n_steps=s)))
                     for s in PITCH])


def stretch_variants(y):
    return np.stack([logmel(fix_4s(librosa.effects.time_stretch(y, rate=r)))
                     for r in STRETCH])


VARIANTS = {'pitch': pitch_variants, 'stretch': stretch_variants}


def _variants_one(job):
    path, kinds = job
    y = load(path)  # load once, transform the full clip for every kind
    return {kind: VARIANTS[kind](y) for kind in kinds}


def out_path(cache, kind, k):
    return os.path.join(cache, kind, f'fold{k}.npy')


def build_fold(k, kinds, audio_root, cache, workers):
    todo = [kind for kind in kinds if not os.path.exists(out_path(cache, kind, k))]
    if not todo:
        print(f'fold {k}: {", ".join(kinds)} done, skipping')
        return
    idx = read_index(cache, k)  # D1's row order; failed files are already left out
    jobs = [(wav_path(audio_root, k, n), todo) for n in idx['slice_file_name']]
    t0 = time.time()
    with Pool(workers) as pool:
        results = pool.map(_variants_one, jobs, chunksize=4)
    for kind in todo:
        arr = np.stack([r[kind] for r in results])
        assert arr.shape == (len(idx), 4) + SHAPE, arr.shape
        save_npy_atomic(out_path(cache, kind, k), arr)
        print(f'fold {k}: {kind} {arr.shape} saved')
    print(f'fold {k}: {len(idx)} clips in {time.time() - t0:.0f} s')


def check(cache, kinds, folds):
    ok = True
    for k in folds:
        n = len(read_index(cache, k))
        for kind in kinds:
            path = out_path(cache, kind, k)
            if not os.path.exists(path):
                print(f'fold {k} {kind}: MISSING')
                ok = False
                continue
            arr = np.load(path, mmap_mode='r')
            problems = []
            if arr.shape != (n, 4) + SHAPE:
                problems.append(f'shape {arr.shape}, index has {n} rows')
            if arr.dtype != np.float16:
                problems.append(f'dtype {arr.dtype}')
            if not np.isfinite(np.asarray(arr, dtype=np.float32)).all():
                problems.append('NaN or inf values')
            print(f'fold {k} {kind}: {arr.shape}  ' +
                  ('OK' if not problems else 'FAIL ' + '; '.join(problems)))
            ok = ok and not problems
    print('ALL CHECKS PASSED' if ok else 'CHECKS FAILED')
    return ok


def time_clips(n, audio_root, cache):
    """Time n clips of fold 1, one process, both kinds; estimate the full build."""
    idx = read_index(cache, 1).head(n)
    times = []
    for name in idx['slice_file_name']:
        t0 = time.time()
        _variants_one((wav_path(audio_root, 1, name), KINDS))
        times.append(time.time() - t0)
    per_clip = float(np.mean(times))
    print(f'{n} clips: {per_clip:.2f} s per clip (pitch + stretch, 1 process), '
          f'min {min(times):.2f}, max {max(times):.2f}')
    print(f'estimate for all 8,732 clips with Pool(2): about '
          f'{8732 * per_clip / 2 / 3600:.1f} h of Colab time, split over two sessions')


def listening(audio_root, figures, seed=0, per_class=2):
    """For each class, 2 clips (fixed seed): original + 8 variants as 4 s WAVs."""
    import soundfile as sf
    meta = read_metadata(audio_root)
    rng = np.random.default_rng(seed)
    out = os.path.join(figures, 'listening')
    os.makedirs(out, exist_ok=True)
    for c in range(10):
        rows = meta[meta['classID'] == c].sort_values('slice_file_name')
        for i in rng.choice(len(rows), size=per_class, replace=False):
            r = rows.iloc[i]
            y = load(wav_path(audio_root, r['fold'], r['slice_file_name']))
            stem = os.path.join(out, f'{c}_{CLASSES[c]}_{r["slice_file_name"][:-4]}')
            # what the model sees: every version after fix_4s
            sf.write(f'{stem}_orig.wav', fix_4s(y), SR)
            for s in PITCH:
                sf.write(f'{stem}_pitch{s:+d}.wav',
                         fix_4s(librosa.effects.pitch_shift(y, sr=SR, n_steps=s)), SR)
            for rate in STRETCH:
                sf.write(f'{stem}_stretch{rate:.2f}.wav',
                         fix_4s(librosa.effects.time_stretch(y, rate=rate)), SR)
            print(f'saved {stem}_*.wav  (fold {r["fold"]}, length {len(y) / SR:.2f} s)')
    print(f'listen to {out} and note: does the label still sound right, '
          f'does cropping cut the event (gun_shot, car_horn, dog_bark)?')


def before_after(audio_root, figures, clip=None):
    """One clip: original vs pitch +2 vs stretch 0.81 (the slide figure)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import librosa.display
    meta = read_metadata(audio_root)
    if clip is None:  # default: first dog_bark clip of fold 1
        clip = fold_rows(meta, 1).query('classID == 3').iloc[0]['slice_file_name']
    r = meta[meta['slice_file_name'] == clip].iloc[0]
    y = load(wav_path(audio_root, r['fold'], clip))
    panels = [('original', logmel(fix_4s(y))),
              ('pitch +2 semitones', logmel(fix_4s(librosa.effects.pitch_shift(y, sr=SR, n_steps=2)))),
              ('time stretch x0.81', logmel(fix_4s(librosa.effects.time_stretch(y, rate=0.81))))]
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5), sharey=True)
    for ax, (title, spec) in zip(axes, panels):
        img = librosa.display.specshow(spec.astype(np.float32), sr=SR, hop_length=512,
                                       x_axis='time', y_axis='mel', ax=ax)
        ax.set_title(title, fontsize=14)
    fig.colorbar(img, ax=axes, format='%+2.0f dB')
    fig.suptitle(f'{CLASSES[r["classID"]]} ({clip})', fontsize=14)
    os.makedirs(figures, exist_ok=True)
    out = os.path.join(figures, 'before_after_augmentation.png')
    fig.savefig(out, dpi=200, bbox_inches='tight')
    print(f'saved {out}')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--audio_root', default=AUDIO_ROOT)
    p.add_argument('--cache', default=os.path.join(DRIVE, 'cache'))
    p.add_argument('--figures', default=os.path.join(DRIVE, 'figures'))
    p.add_argument('--folds', type=int, nargs='+', default=list(range(1, 11)))
    p.add_argument('--kinds', nargs='+', choices=KINDS, default=KINDS)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--time', type=int, metavar='N', help='only time N clips of fold 1')
    p.add_argument('--check', action='store_true', help='only run the checks')
    p.add_argument('--listening', action='store_true', help='only write listening-check WAVs')
    p.add_argument('--figure', action='store_true', help='only make the before/after figure')
    p.add_argument('--clip', help='slice_file_name for --figure (default: a dog_bark clip)')
    a = p.parse_args(argv)

    if a.time or a.check or a.listening or a.figure:
        ok = True
        if a.time:
            time_clips(a.time, a.audio_root, a.cache)
        if a.check:
            ok = check(a.cache, a.kinds, a.folds)
        if a.listening:
            listening(a.audio_root, a.figures)
        if a.figure:
            before_after(a.audio_root, a.figures, a.clip)
        return 0 if ok else 1

    for k in a.folds:
        build_fold(k, a.kinds, a.audio_root, a.cache, a.workers)
    return 0 if check(a.cache, a.kinds, a.folds) else 1


if __name__ == '__main__':
    sys.exit(main())
