"""Unit tests for omlx_manager with mocked HTTP (no server needed)."""

from __future__ import annotations

import subprocess

import httpx
import pytest
from conftest import mock_omlx_http

from wispy import config, omlx_api, omlx_manager


@pytest.fixture
def manager(monkeypatch, config_dir):
    m = omlx_manager.OmlxManager()
    monkeypatch.delenv("OMLX_API_KEY", raising=False)
    # Neutralize the real API-key lookup (env/config/settings.json)
    monkeypatch.setattr(omlx_api, "api_key", lambda: "fake-key")
    return m


# --- server detection ---------------------------------------------------------

def _raise(exc):
    def handler(req):
        raise exc
    return handler


def _resp(status: int, payload: dict) -> httpx.Response:
    return httpx.Response(status, json=payload)


def test_ping_server_running(monkeypatch, manager):
    mock_omlx_http(monkeypatch, lambda req: _resp(200, {}))
    assert manager._ping_server() is True


def test_ping_server_401_counts_as_running(monkeypatch, manager):
    mock_omlx_http(monkeypatch, lambda req: _resp(401, {"error": "bad key"}))
    assert manager._ping_server() is True


def test_ping_server_connection_refused(monkeypatch, manager):
    mock_omlx_http(monkeypatch, _raise(httpx.ConnectError("refused")))
    assert manager._ping_server() is False


def test_ping_server_500_is_not_running(monkeypatch, manager):
    mock_omlx_http(monkeypatch, lambda req: _resp(500, {"error": "boom"}))
    assert manager._ping_server() is False


# --- CLI discovery -------------------------------------------------------------

def test_find_cli_checks_known_locations(monkeypatch, manager, tmp_path):
    """Exercise the real candidate search: a fake CLI in ~/.omlx/bin wins
    when `which` finds nothing."""
    import os
    import shutil
    from pathlib import Path

    fake_home = tmp_path / "home"
    cli_dir = fake_home / ".omlx" / "bin"
    cli_dir.mkdir(parents=True)
    fake_cli = cli_dir / "omlx"
    fake_cli.write_text("#!/bin/sh\n")
    fake_cli.chmod(0o755)

    monkeypatch.setattr(Path, "home", lambda: fake_home)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    # The real /Applications fallback must not leak into the test
    monkeypatch.setattr(os.path, "isfile", lambda p: str(p) == str(fake_cli))
    monkeypatch.setattr(os, "access", lambda p, mode: True)

    assert manager._find_cli() == str(fake_cli)


def test_find_cli_none_when_nothing_installed(monkeypatch, manager, tmp_path):
    import os
    import shutil
    from pathlib import Path

    monkeypatch.setattr(Path, "home", lambda: tmp_path / "empty-home")
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setattr(os.path, "isfile", lambda p: False)
    assert manager._find_cli() is None


# --- status composition ---------------------------------------------------------

def test_compose_message_not_installed(manager):
    manager._status.server_running = False
    manager._status.cli_available = False
    assert "not found" in manager._compose_message().lower()


def test_compose_message_installed_not_running(manager):
    manager._status.server_running = False
    manager._status.cli_available = True
    assert "not running" in manager._compose_message()


def test_compose_message_ready(manager):
    manager._status.server_running = True
    manager._status.model_ready = True
    assert manager._compose_message() == "Ready"


def test_compose_message_downloading(manager):
    manager._status.server_running = True
    manager._status.model_ready = False
    manager._status.model_downloading = True
    manager._status.model_progress = 0.42
    assert "42%" in manager._compose_message()


# --- ensure_server ----------------------------------------------------------------

def test_ensure_server_already_running(manager, monkeypatch):
    monkeypatch.setattr(manager, "_ping_server", lambda: True)
    assert manager.ensure_server() is True


def test_ensure_server_starts_via_cli(manager, monkeypatch, tmp_path):
    fake_cli = tmp_path / "omlx"
    fake_cli.write_text("#!/bin/sh\n")
    fake_cli.chmod(0o755)

    monkeypatch.setattr(manager, "_ping_server", lambda: False)
    monkeypatch.setattr(manager, "_find_cli", lambda: str(fake_cli))
    manager._status.cli_available = True

    started = []
    monkeypatch.setattr(manager, "_wait_for_server",
                        lambda on_status=None: started.append(1) or True)
    monkeypatch.setattr(subprocess, "run",
                        lambda *a, **kw: subprocess.CompletedProcess(a, 0))
    assert manager.ensure_server() is True
    assert started


def test_ensure_server_no_cli_fails(manager, monkeypatch):
    monkeypatch.setattr(manager, "_ping_server", lambda: False)
    manager._status.cli_available = False
    assert manager.ensure_server() is False


# --- model availability -------------------------------------------------------------

def test_check_model_available_true(monkeypatch, manager):
    mock_omlx_http(monkeypatch,
                   lambda req: _resp(200, {"models": [{"id": omlx_manager.DEFAULT_MODEL_ID}]}))
    assert manager._check_model_available() is True


def test_check_model_available_false(monkeypatch, manager):
    mock_omlx_http(monkeypatch,
                   lambda req: _resp(200, {"models": [{"id": "some-other-model"}]}))
    assert manager._check_model_available() is False


def test_check_model_available_http_error(monkeypatch, manager):
    mock_omlx_http(monkeypatch, _raise(httpx.ConnectError("boom")))
    assert manager._check_model_available() is False


# --- pip install gating -------------------------------------------------------------

def test_can_install_via_pip_on_this_machine():
    # dev machine is arm64 macOS with Python 3.12
    import platform
    import sys
    m = omlx_manager.OmlxManager()
    expected = (platform.system() == "Darwin" and platform.machine() == "arm64"
                and (3, 11) <= sys.version_info[:2] <= (3, 13))
    assert m.can_install_via_pip() == expected


def test_default_model_repo_matches_default_model_id():
    """The HF repo and served model id must not diverge — repo is derived
    from the id, so this guards against someone re-hardcoding one side."""
    assert omlx_manager.DEFAULT_MODEL_REPO == f"mlx-community/{omlx_manager.DEFAULT_MODEL_ID}"
    assert omlx_manager.DEFAULT_MODEL_ID == config.DEFAULT_TRANSCRIBE_MODEL