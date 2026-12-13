"""Single place for talking to the oMLX server.

One base URL (env ``OMLX_BASE_URL``), one API-key resolution (delegates to
config), one authenticated JSON helper — on the same httpx stack the
inference path uses, so there is a single HTTP stack with one timeout
convention and connection pooling for the loopback connection.
"""

from __future__ import annotations

import os
import urllib.parse

import httpx

DEFAULT_HOST = "http://localhost:8000"
ENV_BASE_URL = "OMLX_BASE_URL"

# One shared client serves all admin/probe traffic: it keeps the connection
# to the loopback server pooled, while every call site passes its own
# per-request timeout (a hung server must not freeze the UI thread).
_client: httpx.Client | None = None


def _get_client() -> httpx.Client:
    global _client
    if _client is None:
        _client = httpx.Client()
    return _client


def base_url() -> str:
    """oMLX server origin, no trailing slash (e.g. http://localhost:8000)."""
    return os.environ.get(ENV_BASE_URL, DEFAULT_HOST).rstrip("/")


def api_url(path: str) -> str:
    return f"{base_url()}{path}"


def api_key() -> str:
    """Resolve the API key (env → Wispy config → ~/.omlx/settings.json)."""
    from . import config
    return config.get_api_key()


def _auth_headers() -> dict[str, str]:
    key = api_key()
    return {"Authorization": f"Bearer {key}"} if key else {}


def request(method: str, path: str, body: dict | None = None,
            timeout: float = 30) -> dict | None:
    """Authenticated JSON request against the oMLX server.

    Returns the parsed JSON body on success. On HTTP errors returns
    ``{"error": ...}``; on transport errors returns None. Never raises.
    """
    try:
        resp = _get_client().request(method, api_url(path), json=body,
                                      headers=_auth_headers(), timeout=timeout)
    except httpx.HTTPError:
        return None
    if resp.status_code >= 400:
        try:
            return {"error": resp.json()}
        except ValueError:
            return {"error": resp.text}
    try:
        return resp.json()
    except ValueError:
        return None


def ping(timeout: float = 3) -> str:
    """Probe the server. Returns 'down', 'up', or 'up_unauthorized'."""
    try:
        resp = _get_client().get(api_url("/v1/models"),
                                 headers=_auth_headers(), timeout=timeout)
    except httpx.HTTPError:
        return "down"
    if resp.status_code == 401:
        # 401 means the server is up but our key is wrong/missing
        return "up_unauthorized"
    return "up" if resp.status_code == 200 else "down"


def model_load_state(model_id: str, timeout: float = 2) -> str:
    """Residency state of one model on the server.

    Returns 'loaded', 'loading', 'unloaded', or 'unreachable'. An id the
    server doesn't know reports 'unloaded' (the inference path would then
    trigger an on-demand load, same as for a known-but-evicted model).
    """
    data = request("GET", "/admin/api/models", timeout=timeout)
    if not data or "models" not in data:
        return "unreachable"
    for model in data.get("models") or []:
        if model.get("id") == model_id:
            if model.get("loaded"):
                return "loaded"
            return "loading" if model.get("is_loading") else "unloaded"
    return "unloaded"


def load_model(model_id: str, timeout: float = 300) -> bool:
    """Ask the server to load a model into memory (blocks until the load
    finishes).

    Returns True when the server reports the model loaded. Anything else
    (409 'already loading', transport failure) is just False — callers that
    care re-poll with model_load_state().
    """
    # The id is one path segment: quote it so slashes can't split the path.
    quoted = urllib.parse.quote(model_id, safe="")
    data = request("POST", f"/admin/api/models/{quoted}/load", {},
                  timeout=timeout)
    return bool(data and data.get("status") == "ok")


def admin_models(timeout: float = 30) -> list[dict]:
    """Model list from the admin API (id, estimated_size_formatted,
    model_type, …), or [] when unreachable.

    Callers on the UI thread (menu builds) should pass a short timeout so
    a hung server can't freeze the menu-bar UI.
    """
    data = request("GET", "/admin/api/models", timeout=timeout)
    if not data or "models" not in data:
        return []
    return data["models"]
