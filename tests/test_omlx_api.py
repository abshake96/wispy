"""Unit tests for omlx_api: base URL resolution, ping states, admin models."""

from __future__ import annotations

import json

import pytest
from conftest import FakeHTTPError, FakeResponse, patch_urlopen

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


@pytest.fixture
def no_key(monkeypatch):
    monkeypatch.delenv("OMLX_API_KEY", raising=False)
    monkeypatch.setattr(omlx_api, "api_key", lambda: "")


@pytest.fixture
def clean_env(monkeypatch):
    monkeypatch.delenv("OMLX_API_KEY", raising=False)
    monkeypatch.delenv("OMLX_BASE_URL", raising=False)
    monkeypatch.setattr(omlx_api, "api_key", lambda: "")


def _raise(exc):
    def handler(req):
        raise exc
    return handler


def test_ping_up(monkeypatch, no_key):
    patch_urlopen(monkeypatch, lambda req: FakeResponse(b"{}", 200))
    assert omlx_api.ping() == "up"


def test_ping_401_is_up_unauthorized(monkeypatch, no_key):
    patch_urlopen(monkeypatch, _raise(FakeHTTPError(401)))
    assert omlx_api.ping() == "up_unauthorized"


def test_ping_down(monkeypatch, no_key):
    patch_urlopen(monkeypatch, _raise(OSError("refused")))
    assert omlx_api.ping() == "down"


def test_request_sends_auth_and_body(monkeypatch):
    monkeypatch.setattr(omlx_api, "api_key", lambda: "sekret")
    calls = patch_urlopen(monkeypatch, lambda req: FakeResponse(b'{"ok": true}'))
    result = omlx_api.request("POST", "/admin/api/hf/download", {"repo_id": "x/y"})
    assert result == {"ok": True}
    req = calls[0]
    assert req.get_header("Authorization") == "Bearer sekret"
    assert req.data == b'{"repo_id": "x/y"}'


def test_request_http_error_returns_dict(monkeypatch):
    monkeypatch.setattr(omlx_api, "api_key", lambda: "")
    patch_urlopen(monkeypatch, _raise(FakeHTTPError(404, b'{"detail": "nope"}')))
    assert omlx_api.request("GET", "/x") == {"error": {"detail": "nope"}}


def test_request_transport_error_returns_none(monkeypatch):
    monkeypatch.setattr(omlx_api, "api_key", lambda: "")
    patch_urlopen(monkeypatch, _raise(OSError("refused")))
    assert omlx_api.request("GET", "/x") is None


def test_admin_models_parses(monkeypatch):
    body = json.dumps({"models": [{"id": "a"}, {"id": "b"}]}).encode()
    patch_urlopen(monkeypatch, lambda req: FakeResponse(body))
    assert omlx_api.admin_models() == [{"id": "a"}, {"id": "b"}]


def test_admin_models_unreachable(monkeypatch):
    patch_urlopen(monkeypatch, _raise(OSError("refused")))
    assert omlx_api.admin_models() == []


def test_admin_models_timeout_passed_through(monkeypatch, no_key):
    """Menu-build callers pass a short timeout; make sure it reaches urlopen."""
    import urllib.request
    seen = {}

    def handler(req, timeout=None):
        seen["timeout"] = timeout
        return FakeResponse(b'{"models": []}')

    monkeypatch.setattr(urllib.request, "urlopen", handler)
    omlx_api.admin_models(timeout=3)
    assert seen["timeout"] == 3


# --- Residency (warm-up) endpoints ---------------------------------------


def _admin_models_response(monkeypatch, models):
    body = json.dumps({"models": models}).encode()
    return patch_urlopen(monkeypatch, lambda req: FakeResponse(body))


def test_model_load_state_loaded(monkeypatch):
    _admin_models_response(monkeypatch, [{"id": "a", "loaded": True}])
    assert omlx_api.model_load_state("a", timeout=1) == "loaded"


def test_model_load_state_loading(monkeypatch):
    _admin_models_response(monkeypatch, [{"id": "a", "loaded": False,
                                          "is_loading": True}])
    assert omlx_api.model_load_state("a") == "loading"


def test_model_load_state_unloaded(monkeypatch):
    _admin_models_response(monkeypatch, [{"id": "a", "loaded": False,
                                          "is_loading": False}])
    assert omlx_api.model_load_state("a") == "unloaded"


def test_model_load_state_unknown_id(monkeypatch):
    _admin_models_response(monkeypatch, [{"id": "other", "loaded": True}])
    assert omlx_api.model_load_state("a") == "unloaded"


def test_model_load_state_unreachable(monkeypatch):
    patch_urlopen(monkeypatch, _raise(OSError("refused")))
    assert omlx_api.model_load_state("a") == "unreachable"


def test_load_model_posts_quoted_id(monkeypatch, clean_env):
    calls = patch_urlopen(monkeypatch, lambda req: FakeResponse(b'{"status": "ok"}'))
    assert omlx_api.load_model("org/model", timeout=5) is True
    req = calls[0]
    assert req.get_full_url() == "http://localhost:8000/admin/api/models/org%2Fmodel/load"
    assert req.get_method() == "POST"


def test_load_model_reports_failure(monkeypatch, clean_env):
    patch_urlopen(monkeypatch, _raise(FakeHTTPError(409, b'{"detail": "already loading"}')))
    assert omlx_api.load_model("a") is False