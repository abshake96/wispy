"""Single place for talking to the oMLX server.

One base URL (env ``OMLX_BASE_URL``), one API-key resolution (delegates to
config), one authenticated JSON request helper. Everything oMLX-facing
(model lists, admin endpoints, chat completions' base URL) derives from here.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

DEFAULT_HOST = "http://localhost:8000"
ENV_BASE_URL = "OMLX_BASE_URL"


def base_url() -> str:
    """oMLX server origin, no trailing slash (e.g. http://localhost:8000)."""
    return os.environ.get(ENV_BASE_URL, DEFAULT_HOST).rstrip("/")


def api_url(path: str) -> str:
    return f"{base_url()}{path}"


def api_key() -> str:
    """Resolve the API key (env → Wispy config → ~/.omlx/settings.json)."""
    from . import config
    return config.get_api_key()


def request(method: str, path: str, body: dict | None = None,
            timeout: float = 30) -> dict | None:
    """Authenticated JSON request against the oMLX server.

    Returns the parsed JSON body on success. On HTTP errors returns
    ``{"error": ...}``; on transport errors returns None. Never raises.
    """
    headers = {"Content-Type": "application/json"}
    key = api_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(api_url(path), data=data, headers=headers,
                                 method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        try:
            return {"error": json.loads(e.read().decode())}
        except Exception:
            return {"error": str(e)}
    except Exception:
        return None


def ping(timeout: float = 3) -> str:
    """Probe the server. Returns 'down', 'up', or 'up_unauthorized'."""
    key = api_key()
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    req = urllib.request.Request(api_url("/v1/models"), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return "up" if resp.status == 200 else "down"
    except urllib.error.HTTPError as e:
        # 401 means the server is up but our key is wrong/missing
        return "up_unauthorized" if e.code == 401 else "down"
    except Exception:
        return "down"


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