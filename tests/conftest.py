"""Shared fixtures: an isolated CONFIG_DIR so tests never touch the real one."""

from __future__ import annotations

import pytest

from wispy import paths


@pytest.fixture
def config_dir(tmp_path, monkeypatch):
    """Point paths.CONFIG_DIR at a temp dir for the duration of a test."""
    cfg = tmp_path / "config"
    monkeypatch.setattr(paths, "CONFIG_DIR", cfg)
    yield cfg