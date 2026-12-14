import csv
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from audio import N, SR, logmel
from build_mixes import build_fold, clean_rows, combine, rms
from data import MixTrainSet
from folds import load_mixes


def test_relative_rms_and_balanced_groups():
    a = np.array([0.2, 0, 0, 0], np.float32)
    b = np.array([0, 0, 0.8, 0], np.float32)
    y = combine([a, b], [0, -6])
    assert np.isclose(20*np.log10(rms(y[2:])/rms(y[:2])), -6)
    assert np.isclose(np.max(np.abs(y)), 0.95)
    pools = [[f'{100*c+i}-{c}-0-0.wav' for i in range(4)] for c in range(10)]
    waves = {name: a for group in pools for name in group}
    transforms = dict.fromkeys(waves, 'original')
    stream = list(clean_rows('mix2', 1, 2, 4, pools, waves, transforms))
    assert len(stream) == 90
    assert {group for _, group, _ in stream} == set(combinations(range(10), 2))
    assert len({(row['source1'], row['source2']) for row, _, _ in stream}) == 90
    triples = list(clean_rows('mix3', 1, 1, 4, pools, waves, transforms))
    assert len(triples) == 120
    assert {next(j for j in (1, 2, 3) if row[f'gain{j}_db'] == 0)
            for row, _, _ in triples} == {1, 2, 3}


def test_real_wav_cache_and_noise(tmp_path, monkeypatch):
    pool = [[f'{c}-{c}-0-0.wav'] for c in range(10)]
    times = np.arange(N, dtype=np.float32) / SR
    waves = {names[0]: np.sin(2*np.pi*(200+80*c)*times) for c, names in enumerate(pool)}
    monkeypatch.setattr('build_mixes.source_pool', lambda *a: (pool, waves, dict.fromkeys(waves, 'original')))
    rename = os.rename

    def another_worker_finishes_first(staging, dest):
        rename(staging, dest)
        raise FileExistsError(dest)

    monkeypatch.setattr('build_mixes.os.rename', another_worker_finishes_first)
    import pandas as pd
    rows = pd.DataFrame(columns=['fold', 'slice_file_name'])
    for kind in ('mix2', 'mix2Gaussian'):
        build_fold(kind, 1, 1, 42, tmp_path, tmp_path, rows)
        directory = tmp_path / kind / 'fold1'
        x, y = load_mixes(tmp_path, kind, [1])
        with (directory/'manifest.csv').open() as f:
            manifest = list(csv.DictReader(f))
        example, sr = sf.read(directory/'audio'/manifest[0]['file'], dtype='float32')
        assert sr == SR and example.shape == (N,)
        assert np.array_equal(x[0], logmel(example))
        assert np.flatnonzero(y[0]).tolist() == [0, 1]
        if kind == 'mix2':
            clean = example
            source_rows = manifest
        else:
            assert all({k: row[k] for k in orig} == orig for row, orig in zip(manifest, source_rows))
            assert not np.array_equal(clean, example)
        for swap in (0, 1):
            ds = MixTrainSet(x[:4], np.arange(4), x, y, np.zeros((64, 1), np.float32),
                             np.ones((64, 1), np.float32), swap, 4)
            feature, target = ds[0]
            assert len(ds) == 4 and feature.shape == (1, 64, 173)
            assert target.sum() == (2 if swap else 1)
            assert torch.isfinite(torch.nn.functional.binary_cross_entropy_with_logits(torch.zeros(10), target))
