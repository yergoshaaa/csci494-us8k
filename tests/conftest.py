"""Allow the original script-style smoke checks to run under pytest too."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_pipeline import make_fake_cache


@pytest.fixture
def cache(tmp_path):
    path = tmp_path / 'cache'
    make_fake_cache(path)
    return str(path)


@pytest.fixture
def out(tmp_path):
    return tmp_path / 'out'
