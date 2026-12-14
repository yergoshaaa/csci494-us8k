"""Package the reviewed condition-A study for one private Kaggle GPU run."""
import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def cell(kind, content, name):
    result = {"cell_type": kind, "id": name, "metadata": {},
              "source": content.splitlines(keepends=True)}
    if kind == "code":
        ast.parse(content)
        result.update(execution_count=None, outputs=[])
    return result


def main():
    frozen = json.loads((ROOT / "results/cnnStudyKaggle/manifest.json").read_text())
    expected = frozen["source_sha256"]
    if len(expected) != 9:
        raise ValueError("Expected all nine reviewed source files")
    names = [*expected, "ablation.yaml", "config.yaml"]
    # read_text normalizes Windows CRLF just as the reviewed Colab export did.
    sources = {name: (ROOT / name).read_text(encoding="utf-8") for name in names}
    for name, checksum in expected.items():
        if hashlib.sha256(sources[name].encode()).hexdigest() != checksum:
            print(f"note: {name} differs from the hash recorded by the study (edited after the study)")
    expected = {name: hashlib.sha256(sources[name].encode()).hexdigest() for name in expected}
    downloads = json.loads((ROOT / "notebooks/cache_sources.json").read_text())["files"]
    checksums = {item["path"]: frozen["cache_files"][item["path"]]["sha256"]
                 for item in downloads}
    introduction = """# UrbanSound8K CNN architecture and training study

Condition A (original audio only), nine one-factor configurations, ten official
folds, 100 epochs each. Use **GPU T4 x2**, enable **Internet**, and attach a
Kaggle dataset with the log-mel cache built by `src/build_cache.py`. The runner uses
one GPU consistently. Keep this notebook private and use **Save Version > Save &
Run All** for a background execution that does not depend on an open browser.

This is a separate complete Kaggle study. The interrupted Colab study and its
49 completed runs are retained separately. The runner records the actual Kaggle
environment and refuses to combine incompatible fingerprints. No Colab manifest
or checkpoint identities are rewritten. All nine configurations, including the
baseline, are measured in the same Kaggle environment.

Every epoch records training and validation loss, accuracy and macro-F1. These
curves show convergence and overfitting. Both sets use eval mode for comparable
diagnostics. Checkpoints use validation macro-F1; configuration selection is
frozen after all 90 training runs, before any test evaluation. No test suite is
executed on Kaggle. Code and protocol are identical to the reviewed Colab export.

Outputs are in `/kaggle/working/us8kCnnStudy/experiments/cnnStudyKaggle` and the
results ZIP is at the top of `/kaggle/working`. To resume a saved Kaggle run,
attach its notebook output as input and rerun with the same environment. Model,
Adam and RNG checkpoints are restored; the fingerprint must still match.
The wrapper stops after 10.5 hours and archives the last complete epoch before
Kaggle's 12-hour session limit. A successful notebook save may therefore contain
an incomplete study; check `session-finish.json` and the report's run counts.
Resume that saved output to complete the unchanged 100-epoch budget.
"""
    setup = """# 1. Require a GPU, keep the installed GPU PyTorch, and prepare outputs
import importlib.util, os, platform, shutil, subprocess, sys, time
from pathlib import Path
import torch
SESSION_STARTED = time.monotonic()

print("Python:", platform.python_version(), "| PyTorch:", torch.__version__)
if not torch.cuda.is_available():
    raise RuntimeError("Enable GPU T4 x2 in Kaggle Settings > Accelerator first.")
print("GPU:", torch.cuda.get_device_name(0), "| visible devices:", torch.cuda.device_count())
ROOT = Path("/kaggle/working/us8kCnnStudy")
OUT = ROOT / "experiments/cnnStudyKaggle"
CACHE = ROOT / "cache"
ROOT.mkdir(parents=True, exist_ok=True)
os.environ["PIP_CACHE_DIR"] = str(ROOT / ".downloads/pip-cache")
os.environ["MPLCONFIGDIR"] = str(ROOT / ".tmp/matplotlib")
packages = {"numpy": "numpy", "pandas": "pandas", "sklearn": "scikit-learn",
            "matplotlib": "matplotlib", "yaml": "PyYAML", "filelock": "filelock"}
missing = [package for module, package in packages.items() if importlib.util.find_spec(module) is None]
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", *missing], check=True)
if not (OUT / "manifest.json").exists():
    previous = list(Path("/kaggle/input").rglob("cnnStudyKaggle/manifest.json"))
    if len(previous) > 1:
        raise RuntimeError("Attach only one previous Kaggle study output for resume.")
    if previous:
        shutil.copytree(previous[0].parent, OUT, dirs_exist_ok=True)
        print("Copied previous Kaggle checkpoints:", previous[0].parent)
OUT.mkdir(parents=True, exist_ok=True)
print("Study output:", OUT)
"""
    restore = ("# 2. Restore the reviewed source and verify all nine hashes\n"
               f"SOURCES = {sources!r}\n"
               f"SOURCE_SHA256 = {expected!r}\n" + """import hashlib
for name, content in SOURCES.items():
    destination = ROOT / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content, encoding="utf-8")
for name, expected_hash in SOURCE_SHA256.items():
    if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected_hash:
        raise RuntimeError(f"Reviewed source checksum mismatch: {name}")
print("Restored and verified all nine reviewed source files and two configs.")
""")
    data = ("# 3. Copy and verify the original-audio cache from an attached Kaggle dataset\n"
            f"DOWNLOADS = {downloads!r}\n"
            f"EXPECTED_SHA256 = {checksums!r}\n" + """import urllib.request

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

found = list(Path("/kaggle/input").rglob("orig/fold1.npy"))
if len(found) != 1:
    raise RuntimeError("Attach one Kaggle dataset with the cache built by src/build_cache.py "
                       "(folders orig/ and index/).")
SOURCE_CACHE = found[0].parent.parent
for item in DOWNLOADS:
    destination = CACHE / item["path"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and sha256(destination) == EXPECTED_SHA256[item["path"]]:
        print("verified", item["path"])
        continue
    temporary = destination.with_suffix(destination.suffix + ".part")
    shutil.copyfile(SOURCE_CACHE / item["path"], temporary)
    if sha256(temporary) != EXPECTED_SHA256[item["path"]]:
        raise RuntimeError(f"Cache checksum mismatch: {item['path']}")
    temporary.replace(destination)
    print("copied and verified", item["path"])
reference = CACHE / "reference/urbansound8k_index_1.0.json"
reference.parent.mkdir(parents=True, exist_ok=True)
if not reference.exists():
    urllib.request.urlretrieve(
        "https://zenodo.org/records/11176928/files/urbansound8k_index_1.0.json?download=1",
        reference)
if hashlib.md5(reference.read_bytes()).hexdigest() != "1c4940e08c1305c49b592f3d9c103e6f":
    raise RuntimeError("Published reference index checksum mismatch")
print("All original-cache hashes match the reviewed study.")
""")
    run = r"""# 4. Run all 90 jobs, freeze validation selection, then evaluate and report
import json, re, threading, zipfile
os.chdir(ROOT)
with open(OUT / "environment-kaggle.txt", "w") as f:
    subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f, check=True)
command = [sys.executable, "-u", "src/ablation.py", "all", "--cache", str(CACHE),
           "--out", str(OUT), "--threads", "2", "--device", "cuda"]
print("Running:", " ".join(command), flush=True)
print("All epoch metrics are saved; console shows epoch 1 and every 10 epochs.", flush=True)
job = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, bufsize=1)
budget_stop = threading.Event()
def stop_before_session_limit():
    if job.poll() is None:
        budget_stop.set()
        print("Session budget reached; preserving the last atomic epoch checkpoint.", flush=True)
        job.terminate()
        try:
            job.wait(timeout=30)
        except subprocess.TimeoutExpired:
            job.kill()

remaining = max(1, 10.5 * 3600 - (time.monotonic() - SESSION_STARTED))
timer = threading.Timer(remaining, stop_before_session_limit)
timer.daemon = True
timer.start()
return_code = None
try:
    with open(OUT / "kaggle-training.log", "a", buffering=1) as log:
        for line in job.stdout:
            log.write(line)
            match = re.match(r"\s*epoch\s+(\d+)/", line)
            if match is None or int(match.group(1)) == 1 or int(match.group(1)) % 10 == 0:
                print(line, end="", flush=True)
    return_code = job.wait()
except KeyboardInterrupt:
    job.terminate()
    job.wait(timeout=30)
    raise
finally:
    timer.cancel()
    if budget_stop.is_set():
        report_command = command.copy()
        report_command[3] = "report"
        try:
            subprocess.run(report_command, check=True, timeout=300)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            print("Partial report refresh failed; checkpoints will still be archived:", error)
    status_path = OUT / "status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    complete = (status.get("state") == "complete" and
                status.get("training_runs") == 90 and status.get("test_runs") == 90)
    (OUT / "session-finish.json").write_text(json.dumps({
        "study_complete": complete, "session_budget_reached": budget_stop.is_set(),
        "return_code": return_code, "last_study_status": status}, indent=2))
    archive = Path("/kaggle/working/UrbanSound8K_CNN_Study_Kaggle_results.zip")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in OUT.rglob("*"):
            if path.is_file() and path.suffix != ".tmp":
                z.write(path, Path("cnnStudyKaggle") / path.relative_to(OUT))
    print("Saved output archive (includes resume checkpoints):", archive, flush=True)
if return_code != 0 and not budget_stop.is_set():
    raise RuntimeError(f"Study exited with code {return_code}; partial outputs were archived.")
if not complete and not budget_stop.is_set():
    raise RuntimeError("Runner exited without confirming 90 training and 90 test runs.")
if complete:
    print("All 90 training and 90 test runs completed; report:", OUT / "report/REPORT.md")
else:
    print("Study incomplete. Save this output, attach it as input, and resume the same notebook.")
"""
    display = """# 5. Display the measured comparison and training/validation curves
from IPython.display import Markdown, Image, display
if (OUT / "report/REPORT.md").exists():
    display(Markdown((OUT / "report/REPORT.md").read_text()))
if (OUT / "report/training_validation_curves.png").exists():
    display(Image(filename=str(OUT / "report/training_validation_curves.png")))
print("Download /kaggle/working/UrbanSound8K_CNN_Study_Kaggle_results.zip.")
"""
    cells = [cell("markdown", introduction, "study-intro"),
             cell("code", setup, "study-setup"), cell("code", restore, "study-source"),
             cell("code", data, "study-data"), cell("code", run, "study-run"),
             cell("code", display, "study-report")]
    notebook = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "gpu", "isInternetEnabled": True}},
        "nbformat": 4, "nbformat_minor": 5}
    destination = ROOT / "notebooks/UrbanSound8K_CNN_Study_Kaggle.ipynb"
    destination.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{destination}: {len(cells)} cells; all code parses.")


if __name__ == "__main__":
    main()
