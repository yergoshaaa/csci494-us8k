"""Build a self-contained Colab notebook from the reviewed local study source."""
import ast
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ablation import SOURCE_FILES


def cell(kind, text, cell_id):
    result = {'cell_type': kind, 'metadata': {'id': cell_id},
              'source': text.splitlines(keepends=True)}
    if kind == 'code':
        ast.parse(text)
        result.update(execution_count=None, outputs=[])
    return result


def main():
    sources = {name: (ROOT / name).read_text(encoding='utf-8') for name in
               [*SOURCE_FILES, 'ablation.yaml', 'config.yaml']}
    frozen = json.loads((ROOT / 'results/cnnStudyKaggle/manifest.json').read_text())
    for name in SOURCE_FILES:
        if hashlib.sha256(sources[name].encode()).hexdigest() != frozen['source_sha256'][name]:
            print(f'note: {name} differs from the hash recorded by the study (edited after the study)')
    downloads = json.loads((ROOT / 'notebooks/cache_sources.json').read_text())
    hashes = {entry['path']: frozen['cache_files'][entry['path']]['sha256']
              for entry in downloads['files']}
    source_code = (
        '#@title Restore the reviewed local experiment code (no Git commit/push needed)\n'
        f'SOURCES = {sources!r}\n'
        'for name, content in SOURCES.items():\n'
        '    destination = ROOT / name\n'
        '    destination.parent.mkdir(parents=True, exist_ok=True)\n'
        '    destination.write_text(content, encoding="utf-8")\n'
        'print(f"Restored {len(SOURCES)} reviewed source/config files into {ROOT}")\n')
    data_code = (
        '#@title Copy/verify the original-audio cache from your Drive\n'
        f'DOWNLOADS = {downloads["files"]!r}\n'
        f'EXPECTED_SHA256 = {hashes!r}\n' + '''
import hashlib, shutil, urllib.request

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

CACHE = ROOT / "cache"
# Build the cache with src/build_cache.py and upload its orig/ and index/ folders here.
CACHE_SOURCE = Path("/content/drive/MyDrive/csci494/cache")
for item in DOWNLOADS:
    destination = CACHE / item["path"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and sha256(destination) == EXPECTED_SHA256[item["path"]]:
        print("verified", item["path"])
        continue
    temporary = destination.with_suffix(destination.suffix + ".part")
    source = CACHE_SOURCE / item["path"]
    if not source.exists():
        raise FileNotFoundError(f"Missing {source}; build the cache with src/build_cache.py first.")
    shutil.copyfile(source, temporary)
    if sha256(temporary) != EXPECTED_SHA256[item["path"]]:
        raise RuntimeError(f"Cache checksum mismatch: {item['path']}")
    temporary.replace(destination)
    print("copied and verified", item["path"])
reference = CACHE / "reference" / "urbansound8k_index_1.0.json"
reference.parent.mkdir(parents=True, exist_ok=True)
if not reference.exists():
    urllib.request.urlretrieve(
        "https://zenodo.org/records/11176928/files/urbansound8k_index_1.0.json?download=1",
        reference)
assert hashlib.md5(reference.read_bytes()).hexdigest() == "1c4940e08c1305c49b592f3d9c103e6f"
print("Original cache matches the local project's SHA-256 hashes.")
''')
    cells = [
        cell('markdown', '''# UrbanSound8K: CNN depth, width, dropout and learning rate

Nine configurations, condition A only, all ten official folds, 100 epochs each.
Use Runtime → Change runtime type → T4 GPU before running all cells.

Every epoch saves **training and validation loss, accuracy and macro-F1**. These
curves are useful for judging convergence and overfitting. Training/validation
metrics both use eval mode. Checkpoint selection uses validation macro-F1.
All 90 training jobs finish before validation configuration selection is frozen;
only then are held-out test folds evaluated. No remote test suite is run.

Outputs/checkpoints persist in **My Drive/UrbanSound8K_CNN_Study/cnnStudyColab**.
Rerun the same cells after a disconnection to resume. The runner checks frozen
source, data and environment fingerprints; use the same GPU/runtime environment.
The CPU trial and historical RTX 5080 results are separate from this GPU study.
''', 'study-intro'),
        cell('code', '''#@title 1. Require a GPU and install only missing runtime dependencies
import importlib.util, os, subprocess, sys
from pathlib import Path
import torch
if not torch.cuda.is_available():
    raise RuntimeError("Select Runtime > Change runtime type > T4 GPU, reconnect, then rerun.")
print("GPU:", torch.cuda.get_device_name(0), "| PyTorch:", torch.__version__)
ROOT = Path("/content/us8kCnnStudy")
ROOT.mkdir(parents=True, exist_ok=True)
os.environ["PIP_CACHE_DIR"] = str(ROOT / ".downloads/pip-cache")
os.environ["MPLCONFIGDIR"] = str(ROOT / ".tmp/matplotlib")
packages = {"numpy": "numpy", "pandas": "pandas", "sklearn": "scikit-learn",
            "matplotlib": "matplotlib", "yaml": "PyYAML", "filelock": "filelock"}
missing = [package for module, package in packages.items() if importlib.util.find_spec(module) is None]
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", *missing], check=True)
print("Using this runtime's GPU-enabled PyTorch; it is not replaced by a CPU wheel.")
''', 'study-gpu'),
        cell('code', '''#@title 2. Mount Drive so completed epochs survive a Colab disconnection
from google.colab import drive
drive.mount("/content/drive")
PERSISTENT = Path("/content/drive/MyDrive/UrbanSound8K_CNN_Study")
PERSISTENT.mkdir(parents=True, exist_ok=True)
OUT = PERSISTENT / "cnnStudyColab"
OUT.mkdir(parents=True, exist_ok=True)
print("Persistent study output:", OUT)
''', 'study-drive'),
        cell('code', source_code, 'study-source'),
        cell('code', data_code, 'study-data'),
        cell('code', '''#@title 5. Run all 90 jobs; resume from completed epochs automatically
import re
os.chdir(ROOT)
with open(OUT / "environment-colab.txt", "w") as f:
    subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f, check=True)
command = [sys.executable, "-u", "src/ablation.py", "all", "--cache", str(CACHE),
           "--out", str(OUT), "--threads", "2", "--device", "cuda"]
print("Running:", " ".join(command), flush=True)
print("All epoch metrics are saved. Console shows epoch 1 and every 10 epochs.", flush=True)
job = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, bufsize=1)
try:
    with open(OUT / "colab-training.log", "a", buffering=1) as log:
        for line in job.stdout:
            log.write(line)
            match = re.match(r"\\s*epoch\\s+(\\d+)/", line)
            if match is None or int(match.group(1)) == 1 or int(match.group(1)) % 10 == 0:
                print(line, end="", flush=True)
    if job.wait() != 0:
        raise RuntimeError(f"Study exited with code {job.returncode}; see the saved log.")
except KeyboardInterrupt:
    job.terminate()
    job.wait(timeout=30)
    raise
print("All 90 training and 90 test runs completed; report:", OUT / "report/REPORT.md")
''', 'study-run'),
        cell('code', '''#@title 6. Display the final report and package the measured results
from IPython.display import Markdown, Image, display
import zipfile
display(Markdown((OUT / "report/REPORT.md").read_text()))
display(Image(filename=str(OUT / "report/training_validation_curves.png")))
archive = PERSISTENT / "UrbanSound8K_CNN_Study_results.zip"
with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for path in OUT.rglob("*"):
        if path.is_file() and "checkpoints" not in path.relative_to(OUT).parts and path.suffix != ".tmp":
            z.write(path, path.relative_to(OUT))
print("Results archive:", archive)
print("Full model/Adam checkpoints are preserved separately in", OUT / "checkpoints")
''', 'study-report'),
    ]
    notebook = {'cells': cells, 'metadata': {
        'colab': {'provenance': [], 'name': 'UrbanSound8K_CNN_Study.ipynb'},
        'accelerator': 'GPU', 'gpuClass': 'standard',
        'kernelspec': {'display_name': 'Python 3', 'name': 'python3'},
        'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
    dest = ROOT / 'notebooks' / 'UrbanSound8K_CNN_Study.ipynb'
    dest.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding='utf-8')
    # A plain bootstrap alternative can be pasted into the existing blank notebook.
    bootstrap = '\n\n'.join(''.join(c['source']) for c in cells if c['cell_type'] == 'code')
    ast.parse(bootstrap)
    (ROOT / 'notebooks' / 'colab_bootstrap.py').write_text(bootstrap, encoding='utf-8')
    print(f'{dest}: {len(cells)} cells, {dest.stat().st_size:,} bytes; all code cells parse.')


if __name__ == '__main__':
    main()
