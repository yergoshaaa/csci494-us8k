"""Fine-tune the AudioSet-pretrained Audio Spectrogram Transformer (AST) on UrbanSound8K.

Two steps, from the repository root:
    python src/ast_finetune.py features --metadata /path/UrbanSound8K.csv --audio_dir /path/audio
    python src/ast_finetune.py train --test_fold 1 2 3 4 5 6 7 8 9 10

Quick check on a few clips (writes under <out>/results_smoke/, never results/):
    python src/ast_finetune.py train --test_fold 1 --limit 64 --epochs 1

Front end: mono 16 kHz audio, centre-cropped/padded to 4 s, then the AST feature
extractor (128 Kaldi mel bins, 10 ms hop, AudioSet normalisation), padded to 400
frames. The pretrained model was trained on 1024 frames (10 s), so its time
position embeddings are centre-cropped to the 39 time patches of 4 s, as in the
original AST code for ESC-50. Fewer tokens make every step about 2.5x faster.

Protocol (same as train.py): test fold k, validation fold k % 10 + 1, the other
8 folds train; seed = seed_base + k; a fixed number of epochs, no early stopping;
macro-F1 on the validation fold after each epoch; the best weights predict the
test fold ONCE. Writes results/AST/fold{k}.json. A fold whose results file exists
is skipped, so a disconnect never costs finished folds.
"""
import argparse
import copy
import datetime
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from folds import FOLDS, label_from_name, split
from metrics import compute, macro_f1

ROOT = Path(__file__).resolve().parents[1]
CONDITION = 'AST'
CHECKPOINT = 'MIT/ast-finetuned-audioset-10-10-0.4593'
SR = 16000
N_SAMPLES = 4 * SR           # 64,000 samples = 4 s
MAX_FRAMES = 400             # 398 Kaldi frames for 4 s, padded to a multiple of the stride
N_MELS = 128
SEED_BASE = 1000             # config.yaml seed_base: seed for a run = 1000 + test fold
CLASSES = ['air_conditioner', 'car_horn', 'children_playing', 'dog_bark', 'drilling',
           'engine_idling', 'gun_shot', 'jackhammer', 'siren', 'street_music']
INDEX_COLS = ['slice_file_name', 'classID', 'fsID', 'salience']
N_CLIPS = 8732


def source_sha256():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def write_json_atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=1), encoding='utf-8')
    os.replace(tmp, path)


def save_npy_atomic(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with open(tmp, 'wb') as f:
        np.save(f, arr)
    os.replace(tmp, path)


# ---------------------------------------------------------------- features

def fix_length(y, n=N_SAMPLES):
    """Centre-crop long clips, centre-pad short ones with silence (same rule as audio.fix_4s)."""
    if len(y) >= n:
        s = (len(y) - n) // 2
        return y[s:s + n]
    pad = n - len(y)
    return np.pad(y, (pad // 2, pad - pad // 2))


def load_16k(path):
    import librosa
    y, _ = librosa.load(path, sr=SR, mono=True)
    return fix_length(y).astype(np.float32)


def feature_extractor(max_frames=MAX_FRAMES):
    """AST's own front end; its defaults are the AudioSet checkpoint's (no download)."""
    from transformers import ASTFeatureExtractor
    return ASTFeatureExtractor(max_length=max_frames)


def extract(waves, fe):
    """List of 16 kHz waveforms -> float16 [N, MAX_FRAMES, 128] model inputs."""
    x = fe(list(waves), sampling_rate=SR, return_tensors='np')['input_values']
    return np.asarray(x, dtype=np.float16)


def fold_rows(meta, k):
    """The fold's metadata rows sorted by slice_file_name (the CNN cache row order)."""
    return meta[meta['fold'] == k].sort_values('slice_file_name').reset_index(drop=True)


def build_features(metadata, audio_dir, cache, workers=4, expected_index=None, log=print):
    """Writes cache/index/fold{k}.csv and cache/ast/fold{k}.npy; skips finished folds."""
    meta = pd.read_csv(metadata)
    if len(meta) != N_CLIPS or sorted(meta['fold'].unique()) != FOLDS:
        raise ValueError(f'expected {N_CLIPS} clips in folds 1-10, got {len(meta)}')
    fe = feature_extractor()
    for k in FOLDS:
        rows = fold_rows(meta, k)[INDEX_COLS]
        if expected_index is not None:       # same clips and row order as the CNN cache
            text = rows.to_csv(index=False, lineterminator='\n').encode('utf-8')
            if hashlib.sha256(text).hexdigest() != expected_index[f'index/fold{k}.csv']['sha256']:
                raise ValueError(f'fold {k}: index differs from the verified CNN cache index')
        out = cache / 'ast' / f'fold{k}.npy'
        if out.exists():
            log(f'fold {k}: features exist, skipping')
            continue
        t0 = time.time()
        paths = [audio_dir / f'fold{k}' / name for name in rows['slice_file_name']]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            waves = list(pool.map(load_16k, paths))
        x = np.concatenate([extract(waves[i:i + 256], fe) for i in range(0, len(waves), 256)])
        if x.shape != (len(rows), MAX_FRAMES, N_MELS) or not np.isfinite(x).all():
            raise ValueError(f'fold {k}: bad feature array {x.shape}')
        (cache / 'index').mkdir(parents=True, exist_ok=True)
        rows.to_csv(cache / 'index' / f'fold{k}.csv', index=False, lineterminator='\n')
        save_npy_atomic(out, x)
        log(f'fold {k}: {x.shape} in {time.time() - t0:.0f} s')


def load_ast_fold(cache, k):
    idx = pd.read_csv(cache / 'index' / f'fold{k}.csv')
    y = idx['classID'].to_numpy(dtype=np.int64)
    if not (y == np.array([label_from_name(n) for n in idx['slice_file_name']])).all():
        raise ValueError(f'fold {k}: classID column disagrees with file names')
    x = np.load(cache / 'ast' / f'fold{k}.npy')
    if x.shape[0] != len(idx) or x.shape[2] != N_MELS:
        raise ValueError(f'fold {k}: features {x.shape}, index has {len(idx)} rows')
    return x, y


def load_ast_folds(cache, folds):
    parts = [load_ast_fold(cache, k) for k in folds]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


# ---------------------------------------------------------------- model

def patch_grid(config, frames):
    """(frequency patches, time patches) for an input of `frames` frames."""
    f = (config.num_mel_bins - config.patch_size) // config.frequency_stride + 1
    t = (frames - config.patch_size) // config.time_stride + 1
    return f, t


def crop_time_positions(model, frames):
    """Keep the centre `frames`-long window of the pretrained time position embeddings.

    Patch tokens are ordered frequency-major (Conv2d output [B, D, f, t] flattened),
    after two special tokens (CLS and distillation)."""
    import torch
    cfg = model.config
    emb = model.audio_spectrogram_transformer.embeddings
    f, t_old = patch_grid(cfg, cfg.max_length)
    _, t_new = patch_grid(cfg, frames)
    if t_new > t_old:
        raise ValueError(f'{frames} frames need {t_new} time patches, model has {t_old}')
    pos = emb.position_embeddings.data
    if pos.shape[1] != 2 + f * t_old:
        raise ValueError(f'unexpected position embedding shape {tuple(pos.shape)}')
    d = pos.shape[2]
    start = (t_old - t_new) // 2
    grid = pos[:, 2:].reshape(1, f, t_old, d)[:, :, start:start + t_new]
    new = torch.cat([pos[:, :2], grid.reshape(1, f * t_new, d)], dim=1)
    emb.position_embeddings = torch.nn.Parameter(new.contiguous())
    cfg.max_length = frames
    return model


def build_model(checkpoint=CHECKPOINT, frames=MAX_FRAMES, n_classes=len(CLASSES)):
    from transformers import ASTForAudioClassification
    from transformers.utils import logging as hf_logging
    level = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()          # the new 10-class head is expected
    try:
        model = ASTForAudioClassification.from_pretrained(
            checkpoint, num_labels=n_classes, ignore_mismatched_sizes=True,
            id2label=dict(enumerate(CLASSES)), label2id={c: i for i, c in enumerate(CLASSES)})
    finally:
        hf_logging.set_verbosity(level)
    return crop_time_positions(model, frames)


def spec_augment(x, freq_mask, time_mask, gen):
    """SpecAugment on a batch [B, T, F]: one frequency and one time band per clip set to 0
    (the normalised mean). Widths are uniform in [0, max]."""
    import torch
    b, t, f = x.shape
    for size, width_max, dim in ((f, freq_mask, 2), (t, time_mask, 1)):
        if width_max <= 0:
            continue
        w = torch.randint(0, width_max + 1, (b,), generator=gen)
        s = (torch.rand(b, generator=gen) * (size - w + 1)).long()
        pos = torch.arange(size)
        band = (pos[None] >= s[:, None]) & (pos[None] < (s + w)[:, None])   # [B, size]
        band = band.to(x.device)
        x = x.masked_fill(band[:, None, :] if dim == 2 else band[:, :, None], 0.0)
    return x


def seed_everything(seed):
    import random
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def predict(model, x, device, amp, batch=64):
    import torch
    model.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(np.asarray(x[i:i + batch], dtype=np.float32)).to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                out.append(model(input_values=xb).logits.argmax(dim=1).cpu())
    return torch.cat(out).numpy()


def subsample(x, y, n, seed):
    if n is None or n >= len(y):
        return x, y
    pick = np.sort(np.random.default_rng(seed).choice(len(y), size=n, replace=False))
    return x[pick], y[pick]


def run_fold(k, cache, out_root, a, device, model_fn=None, log=print):
    """Train on the 8 training folds of test fold k and write its results file."""
    import torch
    smoke = a.limit is not None
    res_path = out_root / ('results_smoke' if smoke else 'results') / CONDITION / f'fold{k}.json'
    if res_path.exists():
        log(f'{CONDITION} fold {k}: done, skipping ({res_path})')
        return json.loads(res_path.read_text())

    train_folds, val_fold = split(k)
    seed = SEED_BASE + k
    t_start = time.time()
    x_tr, y_tr = subsample(*load_ast_folds(cache, train_folds), a.limit, seed)
    x_va, y_va = subsample(*load_ast_fold(cache, val_fold), a.limit, seed + 1)
    if x_tr.shape[1] != a.frames:
        raise ValueError(f'cache has {x_tr.shape[1]} frames, --frames is {a.frames}')

    seed_everything(seed)
    model = (model_fn() if model_fn else build_model(a.model, a.frames)).to(device)
    head = [p for n, p in model.named_parameters() if n.startswith('classifier.')]
    body = [p for n, p in model.named_parameters() if not n.startswith('classifier.')]
    opt = torch.optim.AdamW([{'params': body, 'lr': a.lr},
                             {'params': head, 'lr': a.lr * a.head_lr_mult}],
                            weight_decay=a.weight_decay)
    steps_per_epoch = math.ceil(len(y_tr) / a.batch_size)
    total = a.epochs * steps_per_epoch
    warm = max(1, int(a.warmup * total))

    def lr_factor(step):                     # linear warm-up, then cosine decay to 0
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    amp = device.type == 'cuda' and not a.no_amp
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    loss_fn = torch.nn.CrossEntropyLoss()
    order_rng = np.random.default_rng(seed)
    aug_gen = torch.Generator().manual_seed(seed + 7919)
    n_params = sum(p.numel() for p in model.parameters())

    log(f'{CONDITION} fold {k}: train folds {train_folds}, val fold {val_fold}, '
        f'{len(y_tr)} train clips, {len(y_va)} val clips, {a.epochs} epochs, '
        f'{steps_per_epoch} steps/epoch, batch {a.batch_size}, {n_params / 1e6:.1f}M params, '
        f'{device}{" fp16" if amp else ""}')

    best_f1, best_epoch, best_state = -1.0, 0, None
    val_curve, val_acc_curve, loss_curve, epoch_seconds = [], [], [], []
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        perm = order_rng.permutation(len(y_tr))
        run_loss, seen = 0.0, 0
        for i in range(0, len(perm), a.batch_size):
            idx = np.sort(perm[i:i + a.batch_size])
            xb = torch.from_numpy(np.asarray(x_tr[idx], dtype=np.float32))
            xb = spec_augment(xb, a.freq_mask, a.time_mask, aug_gen).to(device)
            yb = torch.from_numpy(y_tr[idx]).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                loss = loss_fn(model(input_values=xb).logits.float(), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item() * len(idx)
            seen += len(idx)
        pred = predict(model, x_va, device, amp)
        f1 = macro_f1(y_va, pred)
        val_curve.append(round(f1, 5))
        val_acc_curve.append(round(float((pred == y_va).mean()), 5))
        loss_curve.append(round(run_loss / seen, 5))
        epoch_seconds.append(round(time.time() - t0, 1))
        if f1 > best_f1:
            best_f1, best_epoch = f1, epoch
            best_state = copy.deepcopy({n: v.detach().cpu() for n, v in model.state_dict().items()})
        log(f'  epoch {epoch}/{a.epochs}  loss {loss_curve[-1]:.4f}  val macro-F1 {f1:.4f}  '
            f'val acc {val_acc_curve[-1]:.4f}  (best {best_f1:.4f} @ {best_epoch})  '
            f'{epoch_seconds[-1]:.0f} s')

    model.load_state_dict(best_state)
    if a.save_checkpoint:
        ckpt = out_root / 'checkpoints' / CONDITION / f'fold{k}.pt'
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, ckpt)

    import transformers
    result = {
        'condition': CONDITION, 'test_fold': k, 'val_fold': val_fold,
        'train_folds': train_folds, 'pilot': smoke,
        'model': a.model, 'frames': a.frames, 'source_sha256': source_sha256(),
        'seed': seed, 'epochs': a.epochs, 'batch_size': a.batch_size, 'lr': a.lr,
        'head_lr': a.lr * a.head_lr_mult, 'weight_decay': a.weight_decay,
        'warmup': a.warmup, 'freq_mask': a.freq_mask, 'time_mask': a.time_mask, 'amp': amp,
        'n_train': int(len(y_tr)), 'n_val': int(len(y_va)), 'n_params': int(n_params),
        'best_epoch': best_epoch, 'val_macro_f1': round(best_f1, 5),
        'val_curve': val_curve, 'val_accuracy_curve': val_acc_curve,
        'train_loss_curve': loss_curve, 'epoch_seconds': epoch_seconds,
        'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else str(device),
        'torch_version': torch.__version__, 'transformers_version': transformers.__version__,
    }
    x_te, y_te = subsample(*load_ast_fold(cache, k), a.limit, seed + 2)
    m = compute(y_te, predict(model, x_te, device, amp))          # the test fold, once
    result.update({'n_test': int(len(y_te)), 'test_accuracy': round(m['accuracy'], 5),
                   'test_macro_f1': round(m['macro_f1'], 5),
                   'per_class_f1': [round(v, 5) for v in m['per_class_f1']],
                   'confusion_matrix': m['confusion_matrix'],
                   'train_minutes': round((time.time() - t_start) / 60, 2),
                   'finished_at': datetime.datetime.now().isoformat(timespec='seconds')})
    write_json_atomic(res_path, result)
    log(f'{CONDITION} fold {k}: TEST macro-F1 {m["macro_f1"]:.4f}, accuracy {m["accuracy"]:.4f} '
        f'(best val epoch {best_epoch}), {result["train_minutes"]:.1f} min -> {res_path}')
    del model, opt, best_state
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('features', help='build the 16 kHz AST feature cache')
    f.add_argument('--metadata', type=Path, required=True, help='UrbanSound8K.csv')
    f.add_argument('--audio_dir', type=Path, required=True, help='folder holding fold1..fold10')
    f.add_argument('--cache', type=Path, default=ROOT / 'cache_ast')
    f.add_argument('--workers', type=int, default=4)
    f.add_argument('--cnn_manifest', type=Path,
                   help='manifest.json whose cache_files hold the verified CNN index hashes')

    t = sub.add_parser('train', help='fine-tune and test on the given test folds')
    t.add_argument('--test_fold', type=int, nargs='+', default=FOLDS)
    t.add_argument('--cache', type=Path, default=ROOT / 'cache_ast')
    t.add_argument('--out', type=Path, default=ROOT, help='results/ goes here')
    t.add_argument('--model', default=CHECKPOINT, help='Hugging Face id or local folder')
    t.add_argument('--frames', type=int, default=MAX_FRAMES)
    t.add_argument('--epochs', type=int, default=5)
    t.add_argument('--batch_size', type=int, default=16)
    t.add_argument('--lr', type=float, default=5e-5)
    t.add_argument('--head_lr_mult', type=float, default=10.0,
                   help='the new classifier head learns this many times faster')
    t.add_argument('--weight_decay', type=float, default=0.01)
    t.add_argument('--warmup', type=float, default=0.1, help='share of steps for warm-up')
    t.add_argument('--freq_mask', type=int, default=24, help='max SpecAugment band (mel bins)')
    t.add_argument('--time_mask', type=int, default=48, help='max SpecAugment band (frames)')
    t.add_argument('--limit', type=int,
                   help='smoke test: at most this many clips per split, results_smoke/')
    t.add_argument('--save_checkpoint', action='store_true', help='about 350 MB per fold')
    t.add_argument('--no_amp', action='store_true', help='train in float32 on the GPU')
    t.add_argument('--cpu', action='store_true')
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    if a.cmd == 'features':
        expected = None
        if a.cnn_manifest:
            expected = json.loads(a.cnn_manifest.read_text(encoding='utf-8'))['cache_files']
        build_features(a.metadata, a.audio_dir, a.cache, a.workers, expected)
        return 0

    import torch
    device = torch.device('cuda' if torch.cuda.is_available() and not a.cpu else 'cpu')
    if device.type == 'cpu':
        print('WARNING: no GPU found; fine-tuning AST on CPU is only for --limit smoke tests')
    for k in a.test_fold:
        run_fold(k, a.cache, a.out, a, device)
    return 0


if __name__ == '__main__':
    sys.exit(main())
