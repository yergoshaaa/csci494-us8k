"""Export the SVM reference as a self-contained Kaggle CPU notebook."""
import hashlib
import json

from generate_kaggle_notebook import ROOT, cell


def main():
    manifest = json.loads((ROOT / 'results/cnnStudyKaggle/manifest.json').read_text())
    indexes = {path: record for path, record in manifest['cache_files'].items()
               if path.startswith('index/')}
    # Keep the entrypoint path from the recorded Kaggle v1 run in the export.
    files = {'src/svm_baseline.py': (ROOT / 'src/svm_kaggle.py').read_text(encoding='utf-8')}
    for name in ('audio.py', 'build_cache.py', 'folds.py', 'metrics.py'):
        path = f'src/{name}'
        files[path] = (ROOT / path).read_text(encoding='utf-8')
    files['cnn-indexes.json'] = json.dumps({'cache_files': indexes}, indent=2)
    hashes = {path: hashlib.sha256(source.encode()).hexdigest() for path, source in files.items()}
    title = """# UrbanSound8K MFCC + RBF-SVM

Attach the [UrbanSound8K dataset](https://www.kaggle.com/datasets/chrisfilo/urbansound8k)
version 1. Set Accelerator to **None** and use **Save Version → Save & Run All**.

Each clip yields 40 features from the mean and standard deviation of 20 MFCCs
computed on mono 22,050 Hz audio without padding. Each split uses eight training
folds, the next fold for validation (10 wraps to 1), and one test fold. The scaler
is fitted on training only, then C is selected from {1, 10, 100} by validation
macro-F1. The selected SVM is refitted on the same eight folds.
"""
    setup = f'SOURCES = {files!r}\nSOURCE_SHA256 = {hashes!r}\n' + """import importlib.metadata
import json
import os
import platform
from pathlib import Path
import subprocess
import sys

WORK = Path('/kaggle/working')
ROOT = Path('/tmp/urbansound8k-svm')
OUT = WORK / 'results/SVM'
OUT.mkdir(parents=True, exist_ok=True)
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
packages = {name: importlib.metadata.version(name) for name in
            ('librosa', 'numpy', 'pandas', 'scikit-learn', 'scipy', 'soundfile',
             'soxr', 'threadpoolctl')}
workers = min(4, len(os.sched_getaffinity(0)))
provenance = {
    'dataset': 'chrisfilo/urbansound8k/1',
    'dataset_path': str(datasets[0]), 'metadata_path': str(metadata),
    'source_sha256': SOURCE_SHA256, 'workers': workers, 'python': platform.python_version(),
    'platform': platform.platform(), 'packages': packages, 'device': 'cpu',
}
(OUT / 'manifest.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
print(json.dumps(provenance, indent=2))
env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
subprocess.run([
    sys.executable, '-u', str(ROOT / 'src/svm_baseline.py'),
    '--metadata', str(metadata), '--audio-dir', str(fold1.parent),
    '--cache', str(WORK / 'cache'), '--out', str(OUT),
    '--cnn-manifest', str(ROOT / 'cnn-indexes.json'), '--workers', str(workers),
], check=True, env=env)
"""
    report = """from statistics import mean, stdev
import zipfile

folds = [json.loads((OUT / f'fold{k}.json').read_text()) for k in range(1, 11)]
summary = {'folds': len(folds), 'clips': sum(fold['n_test'] for fold in folds)}
for metric in ('test_accuracy', 'test_macro_f1'):
    values = [fold[metric] for fold in folds]
    summary[metric] = {'mean': mean(values), 'sample_sd': stdev(values)}
summary['selected_c_by_fold'] = [fold['best_c'] for fold in folds]
(OUT / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2))
with zipfile.ZipFile(WORK / 'UrbanSound8K_SVM_results.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
    for path in sorted([*OUT.glob('*.json'), *(WORK / 'cache/mfcc').glob('fold*.npy')]):
        archive.write(path, path.relative_to(WORK))
"""
    notebook = {
        'cells': [cell('markdown', title, 'svm-protocol'), cell('code', setup, 'svm-run'),
                  cell('code', report, 'svm-report')],
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'kaggle': {'accelerator': 'none', 'isInternetEnabled': False},
        },
        'nbformat': 4, 'nbformat_minor': 5,
    }
    (ROOT / 'notebooks/UrbanSound8K_SVM_Kaggle.ipynb').write_text(
        json.dumps(notebook, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
