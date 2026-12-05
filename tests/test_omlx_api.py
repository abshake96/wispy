"""Unit tests for omlx_api: base URL resolution, ping states, admin models."""

from __future__ import annotations

import json
import urllib.error

import pytest

from wispy import omlx_api


def test_base_url_default(monkeypatch):
    monkeypatch.delenv("OMLX_BASE_URL", raising=False)
    assert omlx_api.base_url() == "http://localhost:8000"


def test_base_url_env_override(monkeypatch):
    monkeypatch.setenv("OMLX_BASE_URL", "http://myserver:9000/")
    assert omlx_api.base_url() == "http://myserver:9000"


def test_api_url_joins(monkeypatch):
    monkeypatch.setenv("OMLX_BASE_URL", "http://x:1")
    assert omlx_api.api_url("/admin/api/models") == "http://x:1/admin/api/models"


class FakeResponse:
    def __init__(self, body=b"{}", status=200):
        self._body = body
        self.status = status

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


def _patch_urlopen(monkeypatch, handler):
    import urllib.request
    calls = []

    def fake_urlopen(req, timeout=None):
        calls.append(req)
        return handler(req)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    return calls


@pytest.fixture
def no_key(monkeypatch):
    monkeypatch.delenv("OMLX_API_KEY", raising=False)
    monkeypatch.setattr(omlx_api, "api_key", lambda: "")


def test_ping_up(monkeypatch, no_key):
    _patch_urlopen(monkeypatch, lambda req: FakeResponse(b"{}", 200))
    assert omlx_api.ping() == "up"


def test_ping_401_is_up_unauthorized(monkeypatch, no_key):
    def handler(req):
        raise urllib.error.HTTPError("u", 401, "e", {}, None)
    _patch_urlopen(monkeypatch, handler)
    assert omlx_api.ping() == "up_unauthorized"


def test_ping_down(monkeypatch, no_key):
    def handler(req):
        raise OSError("refused")
    _patch_urlopen(monkeypatch, handler)
    assert omlx_api.ping() == "down"


def test_request_sends_auth_and_body(monkeypatch):
    monkeypatch.setattr(omlx_api, "api_key", lambda: "sekret")
    calls = _patch_urlopen(monkeypatch, lambda req: FakeResponse(b'{"ok": true}'))
    result = omlx_api.request("POST", "/admin/api/hf/download", {"repo_id": "x/y"})
    assert result == {"ok": True}
    req = calls[0]
    assert req.get_header("Authorization") == "Bearer sekret"
    assert req.data == b'{"repo_id": "x/y"}'


def test_request_http_error_returns_dict(monkeypatch):
    monkeypatch.setattr(omlx_api, "api_key", lambda: "")

    class ErrBody:
        def read(self):
            return b'{"detail": "nope"}'

        def close(self):
            pass

    def handler(req):
        raise urllib.error.HTTPError("u", 404, "e", {}, ErrBody())
    _patch_urlopen(monkeypatch, handler)
    assert omlx_api.request("GET", "/x") == {"error": {"detail": "nope"}}


def test_request_transport_error_returns_none(monkeypatch):
    monkeypatch.setattr(omlx_api, "api_key", lambda: "")

    def handler(req):
        raise OSError("refused")
    _patch_urlopen(monkeypatch, handler)
    assert omlx_api.request("GET", "/x") is None


def test_admin_models_parses(monkeypatch):
    body = json.dumps({"models": [{"id": "a"}, {"id": "b"}]}).encode()
    _patch_urlopen(monkeypatch, lambda req: FakeResponse(body))
    assert omlx_api.admin_models() == [{"id": "a"}, {"id": "b"}]


def test_admin_models_unreachable(monkeypatch):
    def handler(req):
        raise OSError("refused")
    _patch_urlopen(monkeypatch, handler)
    assert omlx_api.admin_models() == []