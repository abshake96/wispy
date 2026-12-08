"""Shared fixtures and helpers for the test suite."""

from __future__ import annotations

import urllib.error

import pytest

from wispy import paths


@pytest.fixture
def config_dir(tmp_path, monkeypatch):
    """Point paths.CONFIG_DIR at a temp dir for the duration of a test."""
    cfg = tmp_path / "config"
    monkeypatch.setattr(paths, "CONFIG_DIR", cfg)
    yield cfg


class FakeHTTPError(urllib.error.HTTPError):
    """Stand-in for an HTTPError with a given status code."""

    def __init__(self, code, body: bytes = b""):
        super().__init__("http://x", code, "err", {}, None)
        self._body = body

    def read(self):
        return self._body


class FakeResponse:
    """Minimal stand-in for the object urlopen() returns."""

    def __init__(self, body: bytes = b"", status: int = 200):
        self._body = body
        self.status = status

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def patch_urlopen(monkeypatch, handler):
    """Replace urllib.request.urlopen with `handler(req)` for one test.

    Returns the list of captured Request objects.
    """
    import urllib.request
    calls = []

    def fake_urlopen(req, timeout=None):
        calls.append(req)
        return handler(req)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    return calls