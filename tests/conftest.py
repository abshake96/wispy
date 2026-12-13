"""Shared fixtures and helpers for the test suite."""

from __future__ import annotations

import httpx
import pytest

from wispy import paths


@pytest.fixture
def config_dir(tmp_path, monkeypatch):
    """Point paths.CONFIG_DIR at a temp dir for the duration of a test."""
    cfg = tmp_path / "config"
    monkeypatch.setattr(paths, "CONFIG_DIR", cfg)
    yield cfg


def mock_omlx_http(monkeypatch, handler):
    """Route every omlx_api HTTP call through ``handler`` — no server needed.

    ``handler`` receives the outgoing ``httpx.Request`` and returns an
    ``httpx.Response``, or raises an httpx transport error (e.g.
    ``httpx.ConnectError``) to simulate a down server. Returns the list of
    captured requests, so tests can assert on method, URL, headers, and body.

    Only the socket is faked (httpx.MockTransport): the module's real httpx
    code path runs.
    """
    from wispy import omlx_api

    calls: list[httpx.Request] = []

    def _transport(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return handler(request)

    client = httpx.Client(transport=httpx.MockTransport(_transport))
    monkeypatch.setattr(omlx_api, "_get_client", lambda: client)
    return calls


class FakeClock:
    """Scripted monotonic clock: tests advance time by assigning .now."""

    def __init__(self, start: float = 0.0):
        self.now = start

    def monotonic(self):
        return self.now
