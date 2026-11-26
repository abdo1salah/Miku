"""Test isolation: never touch the user's real config, data, or secrets."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

_TEST_ROOT = Path(tempfile.mkdtemp(prefix="miku-tests-"))
os.environ["MIKU_CONFIG_DIR"] = str(_TEST_ROOT / "config")
os.environ["MIKU_DATA_DIR"] = str(_TEST_ROOT / "data")
os.environ["MIKU_SKIP_LEGACY_MIGRATION"] = "1"


def pytest_sessionfinish(session, exitstatus) -> None:
    shutil.rmtree(_TEST_ROOT, ignore_errors=True)
