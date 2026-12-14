"""Exercise the notebook supervisor locally with a tiny subprocess, never a GPU."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("outcome", ["complete", "budget", "failure"])
def test_supervisor_archives_completion_timeout_and_failure(tmp_path, outcome):
    notebook = json.loads((ROOT / "notebooks/UrbanSound8K_CNN_Study_Kaggle.ipynb").read_text())
    source = "".join(next(c["source"] for c in notebook["cells"] if c["id"] == "study-run"))
    tree = ast.parse(source)
    out = tmp_path / "results"
    out.mkdir()
    child = tmp_path / "child.py"
    child.write_text(
        "import json, sys, time\nfrom pathlib import Path\n"
        f"out = Path({str(out)!r})\n"
        "if sys.argv[1] == 'report':\n"
        "    (out / 'report-refreshed.txt').write_text('partial')\n"
        "    sys.exit(0)\n"
        "(out / 'checkpoint.pt').write_bytes(b'last complete epoch')\n"
        f"status = {({'state': 'complete', 'training_runs': 90, 'test_runs': 90} if outcome == 'complete' else {'state': 'training', 'epoch': 1})!r}\n"
        "(out / 'status.json').write_text(json.dumps(status))\n"
        "print('epoch 1/100: stub only', flush=True)\n"
        + ("time.sleep(30)\n" if outcome == "budget" else "")
        + ("sys.exit(3)\n" if outcome == "failure" else "")
    )
    archive = tmp_path / "outputs.zip"
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == "command":
                node.value = ast.parse(repr([sys.executable, "-u", str(child), "all"]), mode="eval").body
            elif node.targets[0].id == "archive":
                node.value = ast.parse(f"Path({str(archive)!r})", mode="eval").body
    ast.fix_missing_locations(tree)
    environment = dict(ROOT=tmp_path, OUT=out, CACHE=tmp_path / "cache", Path=Path,
                       os=os, subprocess=subprocess, sys=sys, time=time,
                       SESSION_STARTED=time.monotonic() - (10.5 * 3600 if outcome == "budget" else 0))
    previous_cwd = Path.cwd()
    try:
        if outcome == "failure":
            with pytest.raises(RuntimeError, match="exited with code 3"):
                exec(compile(tree, "kaggle-supervisor", "exec"), environment)
        else:
            exec(compile(tree, "kaggle-supervisor", "exec"), environment)
    finally:
        os.chdir(previous_cwd)
    with zipfile.ZipFile(archive) as saved:
        assert saved.read("cnnStudyKaggle/checkpoint.pt") == b"last complete epoch"
        finish = json.loads(saved.read("cnnStudyKaggle/session-finish.json"))
        assert finish["study_complete"] == (outcome == "complete")
        assert finish["session_budget_reached"] == (outcome == "budget")
        if outcome == "budget":
            assert saved.read("cnnStudyKaggle/report-refreshed.txt") == b"partial"
