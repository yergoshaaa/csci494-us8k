"""Tests for src/ast_finetune.py on a tiny randomly initialised AST: no download, CPU only.

    python -m pytest tests/test_ast.py

Checks the 4 s crop/pad, the AST feature shape, the position-embedding crop, SpecAugment,
a 2-epoch run on a fake feature cache (results file and resume), and that the Kaggle
notebook embeds the current sources.
"""
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import ast_finetune as af  # noqa: E402


def test_fix_length_centres_crop_and_pad():
    y = np.arange(10, dtype=np.float32)
    assert af.fix_length(y, 4).tolist() == [3, 4, 5, 6]
    padded = af.fix_length(np.ones(3, dtype=np.float32), 8)
    assert padded.tolist() == [0, 0, 1, 1, 1, 0, 0, 0]


def test_features_have_model_shape():
    pytest.importorskip('transformers')
    rng = np.random.default_rng(0)
    waves = [rng.normal(0, 0.1, af.N_SAMPLES).astype(np.float32) for _ in range(2)]
    x = af.extract(waves, af.feature_extractor())
    assert x.shape == (2, af.MAX_FRAMES, af.N_MELS) and x.dtype == np.float16
    assert np.isfinite(x).all()


def tiny_config(**kw):
    from transformers import ASTConfig
    base = dict(hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                intermediate_size=64, num_mel_bins=af.N_MELS, max_length=1024,
                num_labels=10)
    base.update(kw)
    return ASTConfig(**base)


def test_crop_time_positions_keeps_centre_window():
    torch = pytest.importorskip('torch')
    from transformers import ASTForAudioClassification
    torch.manual_seed(0)
    model = ASTForAudioClassification(tiny_config())
    old = model.audio_spectrogram_transformer.embeddings.position_embeddings.detach().clone()
    f, t_old = af.patch_grid(model.config, 1024)
    assert (f, t_old) == (12, 101)
    af.crop_time_positions(model, af.MAX_FRAMES)
    new = model.audio_spectrogram_transformer.embeddings.position_embeddings
    _, t_new = af.patch_grid(model.config, af.MAX_FRAMES)
    assert t_new == 39 and model.config.max_length == af.MAX_FRAMES
    assert new.shape == (1, 2 + f * t_new, 32)
    assert torch.equal(new[:, :2], old[:, :2])
    start = (t_old - t_new) // 2
    grid = old[:, 2:].reshape(1, f, t_old, 32)[:, :, start:start + t_new]
    assert torch.equal(new[:, 2:], grid.reshape(1, f * t_new, 32))
    logits = model(input_values=torch.zeros(2, af.MAX_FRAMES, af.N_MELS)).logits
    assert logits.shape == (2, 10)
    with pytest.raises(ValueError):
        af.crop_time_positions(model, 2000)


def test_patch_order_is_frequency_major():
    """The crop assumes token index = f * t_patches + t; check it against the real layer."""
    torch = pytest.importorskip('torch')
    from transformers import ASTForAudioClassification
    model = ASTForAudioClassification(tiny_config(max_length=af.MAX_FRAMES))
    patch = model.audio_spectrogram_transformer.embeddings.patch_embeddings
    f, t = af.patch_grid(model.config, af.MAX_FRAMES)
    x = torch.zeros(1, af.MAX_FRAMES, af.N_MELS)
    x[0, 0:16, 30:46] = 1.0                   # time patch 0, frequency patch 3
    with torch.no_grad():
        tokens = patch(x) - patch(torch.zeros_like(x))
    changed = tokens.abs().sum(-1)[0].nonzero().flatten().tolist()
    assert 3 * t + 0 in changed and tokens.shape[1] == f * t


def test_spec_augment_masks_bands():
    torch = pytest.importorskip('torch')
    x = torch.ones(8, 400, 128)
    gen = torch.Generator().manual_seed(0)
    y = af.spec_augment(x, 24, 48, gen)
    assert y.shape == x.shape and torch.equal(x, torch.ones_like(x))
    for clip in y:
        zero_bins = (clip == 0).all(dim=0).sum().item()
        zero_frames = (clip == 0).all(dim=1).sum().item()
        assert zero_bins <= 24 and zero_frames <= 48
    assert torch.equal(af.spec_augment(x, 0, 0, gen), x)


def make_fake_ast_cache(root, per_fold=20, seed=0):
    rng = np.random.default_rng(seed)
    patterns = rng.normal(0, 1, size=(10, af.MAX_FRAMES, af.N_MELS))
    (root / 'index').mkdir(parents=True)
    (root / 'ast').mkdir()
    for k in range(1, 11):
        labels = np.arange(per_fold) % 10
        names = sorted(f'{100000 + 1000 * k + i}-{c}-0-0.wav' for i, c in enumerate(labels))
        labels = np.array([int(n.split('-')[1]) for n in names])
        x = patterns[labels] + rng.normal(0, 0.5, size=(per_fold, af.MAX_FRAMES, af.N_MELS))
        pd.DataFrame({'slice_file_name': names, 'classID': labels,
                      'fsID': [int(n.split('-')[0]) for n in names], 'salience': 1}
                     ).to_csv(root / 'index' / f'fold{k}.csv', index=False)
        np.save(root / 'ast' / f'fold{k}.npy', x.astype(np.float16))


def test_run_fold_writes_results_and_resumes(tmp_path):
    torch = pytest.importorskip('torch')
    from transformers import ASTForAudioClassification
    cache = tmp_path / 'cache'
    make_fake_ast_cache(cache)
    args = af.parser().parse_args(['train', '--epochs', '2', '--batch_size', '8',
                                   '--lr', '1e-3'])
    args.limit = None

    def tiny():
        return af.crop_time_positions(ASTForAudioClassification(tiny_config()), af.MAX_FRAMES)

    r = af.run_fold(3, cache, tmp_path, args, torch.device('cpu'), model_fn=tiny,
                    log=lambda *_: None)
    path = tmp_path / 'results' / 'AST' / 'fold3.json'
    saved = json.loads(path.read_text())
    assert saved == json.loads(json.dumps(r))
    assert saved['val_fold'] == 4 and saved['train_folds'] == [1, 2, 5, 6, 7, 8, 9, 10]
    assert saved['seed'] == 1003 and saved['n_train'] == 160 and saved['n_test'] == 20
    assert len(saved['val_curve']) == 2
    assert saved['best_epoch'] == int(np.argmax(saved['val_curve'])) + 1
    assert np.array(saved['confusion_matrix']).sum() == 20 and not saved['pilot']
    calls = []
    af.run_fold(3, cache, tmp_path, args, torch.device('cpu'),
                model_fn=lambda: calls.append(1), log=lambda *_: None)
    assert calls == []                        # finished folds are skipped

    args.limit = 12                           # smoke runs never land in results/
    smoke = af.run_fold(5, cache, tmp_path, args, torch.device('cpu'), model_fn=tiny,
                        log=lambda *_: None)
    assert smoke['pilot'] and smoke['n_train'] == 12
    assert (tmp_path / 'results_smoke' / 'AST' / 'fold5.json').exists()
    assert not (tmp_path / 'results' / 'AST' / 'fold5.json').exists()


def test_notebook_embeds_current_sources():
    nb = json.loads((ROOT / 'notebooks/UrbanSound8K_AST_Kaggle.ipynb').read_text(encoding='utf-8'))
    setup = ''.join(next(c['source'] for c in nb['cells'] if c.get('id') == 'ast-setup'))
    tree = ast.parse(setup)
    sources = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                   and getattr(n.targets[0], 'id', None) == 'SOURCES')
    for name, text in sources.items():
        if name.startswith('src/'):
            assert text == (ROOT / name).read_text(encoding='utf-8'), (
                f'{name} changed: run python scripts/generate_kaggle_ast_notebook.py')
