"""Unit tests for omlx_api: base URL resolution, ping states, admin models.

HTTP is mocked at the transport layer (httpx.MockTransport via conftest's
mock_omlx_http) — no server needed.
"""

from __future__ import annotations

import json

import httpx
import pytest
from conftest import mock_omlx_http

from wispy import omlx_api


def _resp(status: int, payload: dict) -> httpx.Response:
    return httpx.Response(status, json=payload)


def _raise(exc):
    def handler(req):
        raise exc
    return handler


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


def test_ping_up(monkeypatch, no_key):
    mock_omlx_http(monkeypatch, lambda req: _resp(200, {}))
    assert omlx_api.ping() == "up"


def test_ping_401_is_up_unauthorized(monkeypatch, no_key):
    mock_omlx_http(monkeypatch, lambda req: _resp(401, {"error": "bad key"}))
    assert omlx_api.ping() == "up_unauthorized"


def test_ping_down(monkeypatch, no_key):
    mock_omlx_http(monkeypatch, _raise(httpx.ConnectError("refused")))
    assert omlx_api.ping() == "down"


def test_request_sends_auth_and_body(monkeypatch):
    monkeypatch.setattr(omlx_api, "api_key", lambda: "sekret")
    calls = mock_omlx_http(monkeypatch, lambda req: _resp(200, {"ok": True}))
    result = omlx_api.request("POST", "/admin/api/hf/download", {"repo_id": "x/y"})
    assert result == {"ok": True}
    req = calls[0]
    assert req.method == "POST"
    assert req.headers["Authorization"] == "Bearer sekret"
    # httpx serializes the json body compactly — compare the parsed body.
    assert json.loads(req.content) == {"repo_id": "x/y"}


def test_request_sends_no_auth_without_key(monkeypatch, no_key):
    calls = mock_omlx_http(monkeypatch, lambda req: _resp(200, {}))
    omlx_api.request("GET", "/v1/models")
    assert "Authorization" not in calls[0].headers


def test_request_http_error_returns_dict(monkeypatch):
    monkeypatch.setattr(omlx_api, "api_key", lambda: "")
    mock_omlx_http(monkeypatch, lambda req: _resp(404, {"detail": "nope"}))
    assert omlx_api.request("GET", "/x") == {"error": {"detail": "nope"}}


def test_request_http_error_with_non_json_body(monkeypatch):
    monkeypatch.setattr(omlx_api, "api_key", lambda: "")

    def handler(req):
        return httpx.Response(502, text="gateway down",
                               headers={"Content-Type": "text/plain"})

    mock_omlx_http(monkeypatch, handler)
    assert omlx_api.request("GET", "/x") == {"error": "gateway down"}


def test_request_transport_error_returns_none(monkeypatch):
    mock_omlx_http(monkeypatch, _raise(httpx.ConnectError("refused")))
    assert omlx_api.request("GET", "/x") is None


def test_admin_models_parses(monkeypatch):
    mock_omlx_http(monkeypatch,
                   lambda req: _resp(200, {"models": [{"id": "a"}, {"id": "b"}]}))
    assert omlx_api.admin_models() == [{"id": "a"}, {"id": "b"}]


def test_admin_models_unreachable(monkeypatch):
    mock_omlx_http(monkeypatch, _raise(httpx.ConnectError("refused")))
    assert omlx_api.admin_models() == []


def test_admin_models_timeout_passed_through(monkeypatch, no_key):
    """Menu-build callers pass a short timeout; make sure it reaches the
    request — a hung server must not freeze the UI."""
    calls = mock_omlx_http(monkeypatch, lambda req: _resp(200, {"models": []}))
    omlx_api.admin_models(timeout=3)
    timeout = calls[0].extensions["timeout"]
    assert timeout == {"connect": 3, "read": 3, "write": 3, "pool": 3}


# --- Residency (warm-up) endpoints ---------------------------------------


def _admin_models_response(monkeypatch, models):
    return mock_omlx_http(monkeypatch, lambda req: _resp(200, {"models": models}))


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
    mock_omlx_http(monkeypatch, _raise(httpx.ConnectError("refused")))
    assert omlx_api.model_load_state("a") == "unreachable"


def test_load_model_posts_quoted_id(monkeypatch, clean_env):
    calls = mock_omlx_http(monkeypatch, lambda req: _resp(200, {"status": "ok"}))
    assert omlx_api.load_model("org/model", timeout=5) is True
    req = calls[0]
    assert req.method == "POST"
    assert str(req.url) == "http://localhost:8000/admin/api/models/org%2Fmodel/load"


def test_load_model_reports_failure(monkeypatch, clean_env):
    mock_omlx_http(monkeypatch, lambda req: _resp(409, {"detail": "already loading"}))
    assert omlx_api.load_model("a") is False
