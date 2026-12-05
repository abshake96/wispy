"""Filesystem locations: config + logs, dev vs bundled."""

from __future__ import annotations

import sys
from pathlib import Path

APP_NAME = "Wispy"

# True when running inside a packaged .app (Nuitka standalone bundle or similar).
IS_BUNDLE = ".app/" in str(Path(sys.executable))

CONFIG_DIR = Path.home() / "Library" / "Application Support" / APP_NAME / "config"
LOG_DIR = Path.home() / "Library" / "Logs" / APP_NAME