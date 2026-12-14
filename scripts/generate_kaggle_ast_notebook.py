"""Export the AST fine-tuning study as a self-contained Kaggle GPU notebook.

    python scripts/generate_kaggle_ast_notebook.py

Rerun after any change to src/ast_finetune.py, src/folds.py or src/metrics.py;
tests/test_ast.py fails while the notebook embeds stale sources.
"""
import hashlib
import json

from generate_kaggle_notebook import ROOT, cell


def main():
    manifest = json.loads((ROOT / 'results/cnnStudyKaggle/manifest.json').read_text())
    indexes = {path: record for path, record in manifest['cache_files'].items()
               if path.startswith('index/')}
    files = {f'src/{name}': (ROOT / 'src' / name).read_text(encoding='utf-8')
             for name in ('ast_finetune.py', 'folds.py', 'metrics.py')}
    files['cnn-indexes.json'] = json.dumps({'cache_files': indexes}, indent=2)
    hashes = {path: hashlib.sha256(source.encode()).hexdigest() for path, source in files.items()}

    title = """# UrbanSound8K: fine-tuned Audio Spectrogram Transformer (AST)

**Before running:** attach the [UrbanSound8K dataset](https://www.kaggle.com/datasets/chrisfilo/urbansound8k)
(version 1), set Accelerator to **GPU T4 x2**, and turn **Internet on**. Internet
downloads the pretrained checkpoint `MIT/ast-finetuned-audioset-10-10-0.4593` (about 350 MB).
Then use **Save Version → Save & Run All** for a background run that keeps going
after you close the browser.

**Model:** AST pretrained on AudioSet. Its 527-class head is replaced by a new 10-class
head, and the whole network is fine-tuned. Input is mono 16 kHz audio, centre-cropped or
padded to 4 s, as 128-bin Kaldi log-mel frames: 400 frames, 10 ms hop, AudioSet
normalisation. The pretrained time position embeddings are centre-cropped from
10 s to 4 s, which makes each step about 2.5x faster than padding to 10 s.

**Training:** AdamW with linear warm-up and then cosine decay. The new head uses a
10x learning rate. Training uses fp16 autocast and one SpecAugment frequency band
and one time band per clip.

**Protocol (same as the CNN study):** test fold k, validation fold k+1 (10 wraps to 1),
and the other 8 folds train. Seed = 1000 + k. Epochs are fixed and validation macro-F1
is checked after each one. The best-validation weights predict the test fold once.
With two GPUs, two folds train at the same time: odd folds on GPU 0, even folds on GPU 1.
Finished folds are skipped on a rerun.

**Outputs:** `results/AST/fold{k}.json` (same fields as `results/A/`), training logs,
and `UrbanSound8K_AST_results.zip` at the top of `/kaggle/working`. Copy the JSON files
into the repository's `results/AST/`, then run `python src/aggregate.py`.
"""
    params = """# Edit here; the defaults are the planned run. Each epoch's time is printed in the logs.
EPOCHS = 5
BATCH_SIZE = 16
LR = 5e-5
TEST_FOLDS = list(range(1, 11))
"""
    setup = f'SOURCES = {files!r}\nSOURCE_SHA256 = {hashes!r}\n' + """import importlib.metadata
import json
import os
import platform
from pathlib import Path
import subprocess
import sys

import torch

WORK = Path('/kaggle/working')
ROOT = Path('/tmp/us8k-ast')            # code
CACHE = Path('/tmp/us8k-ast-cache')     # features (~0.9 GB), rebuilt in minutes if missing
OUT = WORK / 'results/AST'
LOGS = WORK / 'logs/AST'
CHECKPOINT = 'MIT/ast-finetuned-audioset-10-10-0.4593'
for path in (OUT, LOGS):
    path.mkdir(parents=True, exist_ok=True)
for name, source in SOURCES.items():
    path = ROOT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding='utf-8')

datasets = [path for path in (Path('/kaggle/input/datasets/chrisfilo/urbansound8k'),
                             Path('/kaggle/input/urbansound8k')) if path.is_dir()]
if len(datasets) != 1:
    raise RuntimeError('Attach exactly one copy of the chrisfilo/urbansound8k dataset.')
metadata, = datasets[0].rglob('UrbanSound8K.csv')
fold1, = (path for path in datasets[0].rglob('fold1') if path.is_dir())
N_GPUS = torch.cuda.device_count()
if N_GPUS == 0:
    raise RuntimeError('No GPU found: set Accelerator to GPU T4 x2.')

# Download the checkpoint once here, so the two training processes read the local cache.
from transformers import ASTForAudioClassification
ASTForAudioClassification.from_pretrained(CHECKPOINT)

packages = {name: importlib.metadata.version(name) for name in
            ('torch', 'transformers', 'librosa', 'numpy', 'pandas', 'scikit-learn', 'soundfile')}
provenance = {
    'dataset': 'chrisfilo/urbansound8k/1', 'dataset_path': str(datasets[0]),
    'checkpoint': CHECKPOINT, 'source_sha256': SOURCE_SHA256,
    'gpus': [torch.cuda.get_device_name(i) for i in range(N_GPUS)],
    'params': {'epochs': EPOCHS, 'batch_size': BATCH_SIZE, 'lr': LR, 'test_folds': TEST_FOLDS},
    'python': platform.python_version(), 'platform': platform.platform(), 'packages': packages,
}
(OUT.parent / 'AST_manifest.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
print(json.dumps(provenance, indent=2))
"""
    features = """# About 5-10 minutes on Kaggle's CPUs; finished folds are skipped.
subprocess.run([
    sys.executable, '-u', str(ROOT / 'src/ast_finetune.py'), 'features',
    '--metadata', str(metadata), '--audio_dir', str(fold1.parent), '--cache', str(CACHE),
    '--cnn_manifest', str(ROOT / 'cnn-indexes.json'),
    '--workers', str(min(4, len(os.sched_getaffinity(0)))),
], check=True)
"""
    train = """import time

groups = [TEST_FOLDS[i::min(N_GPUS, 2)] for i in range(min(N_GPUS, 2))]
workers = []
for gpu, folds in enumerate(groups):
    log_path = LOGS / f'gpu{gpu}.log'
    command = [sys.executable, '-u', str(ROOT / 'src/ast_finetune.py'), 'train',
               '--cache', str(CACHE), '--out', str(WORK), '--epochs', str(EPOCHS),
               '--batch_size', str(BATCH_SIZE), '--lr', str(LR),
               '--test_fold', *map(str, folds)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM='false')
    log = open(log_path, 'a', encoding='utf-8')
    workers.append((gpu, log_path, log, subprocess.Popen(
        command, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT)))
    print(f'GPU {gpu}: test folds {folds}, log {log_path}')

started, seen = time.monotonic(), {gpu: 0 for gpu, *_ in workers}
while True:
    finished = all(proc.poll() is not None for *_, proc in workers)
    for gpu, log_path, _, _ in workers:
        lines = log_path.read_text(encoding='utf-8', errors='replace').splitlines()
        for line in lines[seen[gpu]:]:
            print(f'[GPU {gpu}] {line}', flush=True)
        seen[gpu] = len(lines)
    if finished:
        break
    time.sleep(30)
for gpu, _, log, proc in workers:
    log.close()
print(f'Training wall time: {(time.monotonic() - started) / 3600:.2f} h')
failed = [gpu for gpu, *_, proc in workers if proc.returncode != 0]
if failed:
    raise RuntimeError(f'Training on GPU {failed} failed; see the log lines above.')
"""
    report = """from statistics import mean, stdev
import zipfile

done = sorted(OUT.glob('fold*.json'), key=lambda p: int(p.stem[4:]))
folds = [json.loads(p.read_text()) for p in done]
print(f'{"fold":>4} {"best ep":>7} {"val F1":>7} {"test acc":>8} {"test F1":>8} {"min":>6}')
for r in folds:
    print(f'{r["test_fold"]:>4} {r["best_epoch"]:>7} {r["val_macro_f1"]:>7.4f} '
          f'{r["test_accuracy"]:>8.4f} {r["test_macro_f1"]:>8.4f} {r["train_minutes"]:>6.1f}')
summary = {'folds': [r['test_fold'] for r in folds],
           'gpu_minutes': round(sum(r['train_minutes'] for r in folds), 1)}
if len(folds) >= 2:
    for metric in ('test_accuracy', 'test_macro_f1'):
        values = [r[metric] for r in folds]
        summary[metric] = {'mean': mean(values), 'sample_sd': stdev(values)}
if len(folds) < 10:
    print(f'WARNING: only {len(folds)} of 10 folds finished; never report a subset of folds.')
(OUT.parent / 'AST_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2))
with zipfile.ZipFile(WORK / 'UrbanSound8K_AST_results.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
    for path in [*done, *LOGS.glob('*.log'), OUT.parent / 'AST_manifest.json',
                 OUT.parent / 'AST_summary.json']:
        archive.write(path, path.relative_to(WORK))
print('Saved', WORK / 'UrbanSound8K_AST_results.zip')
"""
    notebook = {
        'cells': [cell('markdown', title, 'ast-protocol'), cell('code', params, 'ast-params'),
                  cell('code', setup, 'ast-setup'), cell('code', features, 'ast-features'),
                  cell('code', train, 'ast-train'), cell('code', report, 'ast-report')],
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python'},
            'kaggle': {'accelerator': 'gpu', 'isInternetEnabled': True},
        },
        'nbformat': 4, 'nbformat_minor': 5,
    }
    (ROOT / 'notebooks/UrbanSound8K_AST_Kaggle.ipynb').write_text(
        json.dumps(notebook, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
