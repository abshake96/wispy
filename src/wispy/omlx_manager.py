"""oMLX server lifecycle management.

Handles detection, startup, model provisioning, and health monitoring
for the oMLX inference server that Wispy depends on.

Strategy:
1. Detect existing server on port 8000 (or configured URL)
2. If CLI exists but server not running → start it
3. If not installed → guide user to install (app or pip)
4. Once running → ensure default model is downloaded
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from . import config, paths

DEFAULT_MODEL_REPO = "mlx-community/gemma-4-E2B-it-qat-4bit"
DEFAULT_MODEL_ID = "gemma-4-E2B-it-qat-4bit"
SERVER_TIMEOUT = 30  # seconds to wait for server startup
POLL_INTERVAL = 2  # seconds between health checks


@dataclass
class OmlxStatus:
    """Current state of the oMLX integration."""
    server_running: bool = False
    cli_available: bool = False
    cli_path: str = ""
    api_key: str = ""
    model_ready: bool = False
    model_downloading: bool = False
    model_progress: float = 0.0
    message: str = ""
    base_url: str = ""


class OmlxManager:
    """Manages oMLX server lifecycle and model provisioning."""

    def __init__(self):
        self._base_url = os.environ.get("OMLX_BASE_URL", "http://localhost:8000")
        self._api_key = ""
        self._status = OmlxStatus()

    @property
    def status(self) -> OmlxStatus:
        return self._status

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def detect(self) -> OmlxStatus:
        """Full detection: server, CLI, API key, model."""
        self._status = OmlxStatus()
        self._status.base_url = self._base_url

        # 1. Check if server is running
        self._status.server_running = self._ping_server()

        # 2. Find CLI
        self._status.cli_available = self._find_cli() is not None
        if self._status.cli_available:
            self._status.cli_path = self._find_cli() or ""

        # 3. Get API key
        self._status.api_key = self._resolve_api_key()

        # 4. Check model (only if server is running)
        if self._status.server_running and self._status.api_key:
            self._status.model_ready = self._check_model_available()

        # 5. Compose status message
        self._status.message = self._compose_message()

        return self._status

    def _ping_server(self) -> bool:
        """Check if oMLX server responds on the configured URL."""
        try:
            url = f"{self._base_url}/v1/models"
            req = urllib.request.Request(url)
            # Server requires auth even for /v1/models
            api_key = self._resolve_api_key()
            if api_key:
                req.add_header("Authorization", f"Bearer {api_key}")
            resp = urllib.request.urlopen(req, timeout=3)
            return resp.status == 200
        except urllib.error.HTTPError as e:
            # 401 means server is running but auth failed - still counts as "running"
            if e.code == 401:
                return True
            return False
        except Exception:
            return False

    def _find_cli(self) -> str | None:
        """Find the omlx CLI executable."""
        # Check common locations
        candidates = [
            shutil.which("omlx"),
            str(Path.home() / ".omlx" / "bin" / "omlx"),
            "/Applications/oMLX.app/Contents/MacOS/omlx-cli",
        ]
        for path in candidates:
            if path and os.path.isfile(path) and os.access(path, os.X_OK):
                return path
        return None

    def _resolve_api_key(self) -> str:
        """Resolve the oMLX API key from various sources."""
        # Try Wispy's config first
        key = config.get_api_key()
        if key:
            return key

        # Try oMLX's own settings
        omlx_settings = Path.home() / ".omlx" / "settings.json"
        if omlx_settings.exists():
            try:
                data = json.loads(omlx_settings.read_text())
                return (data.get("auth", {}).get("api_key") or "").strip()
            except (json.JSONDecodeError, OSError):
                pass

        return ""

    def _check_model_available(self) -> bool:
        """Check if the default model is available on the server."""
        try:
            models = self._admin_api("GET", "/admin/api/models")
            if models and "models" in models:
                model_ids = [m["id"] for m in models["models"]]
                return DEFAULT_MODEL_ID in model_ids
        except Exception:
            pass
        return False

    def _compose_message(self) -> str:
        """Human-readable status message."""
        if not self._status.server_running:
            if self._status.cli_available:
                return "oMLX installed but not running. Starting…"
            return "oMLX not found. Installation required."
        if not self._status.model_ready:
            if self._status.model_downloading:
                pct = int(self._status.model_progress * 100)
                return f"Downloading model… {pct}%"
            return "Model not found. Download required."
        return "Ready"

    # ------------------------------------------------------------------
    # Server Management
    # ------------------------------------------------------------------

    def ensure_server(self, on_status=None) -> bool:
        """Ensure oMLX server is running. Returns True if ready.

        Tries to start the server if CLI is available but not running.
        Calls on_status(message) for progress updates.
        """
        if self._ping_server():
            self._status.server_running = True
            return True

        if not self._status.cli_available:
            self._status.message = "oMLX not installed"
            return False

        # Try to start via CLI
        if on_status:
            on_status("Starting oMLX server…")

        cli = self._find_cli()
        if not cli:
            return False

        try:
            # Try `omlx start` first (delegates to .app if available)
            proc = subprocess.run(
                [cli, "start", "--timeout", str(SERVER_TIMEOUT)],
                capture_output=True, text=True, timeout=SERVER_TIMEOUT + 5
            )
            if proc.returncode == 0:
                # Wait for server to be healthy
                return self._wait_for_server(on_status)
        except (subprocess.TimeoutExpired, OSError):
            pass

        # Fallback: try `omlx serve --headless`
        # This is more complex and requires model-dir management
        # For now, just report failure
        self._status.message = "Failed to start oMLX server"
        return False

    def _wait_for_server(self, on_status=None) -> bool:
        """Wait for server to become healthy."""
        deadline = time.monotonic() + SERVER_TIMEOUT
        while time.monotonic() < deadline:
            if self._ping_server():
                self._status.server_running = True
                return True
            if on_status:
                on_status("Waiting for oMLX…")
            time.sleep(POLL_INTERVAL)
        return False

    # ------------------------------------------------------------------
    # Model Management
    # ------------------------------------------------------------------

    def ensure_model(self, on_status=None) -> bool:
        """Ensure the default model is downloaded. Returns True if ready.

        Uses the oMLX admin API to search, download, and poll progress.
        """
        if self._check_model_available():
            self._status.model_ready = True
            return True

        # Start download
        if on_status:
            on_status(f"Downloading {DEFAULT_MODEL_REPO}…")

        try:
            # Start the download
            result = self._admin_api("POST", "/admin/api/hf/download", {
                "repo_id": DEFAULT_MODEL_REPO
            })
            if not result or not result.get("success"):
                self._status.message = "Failed to start model download"
                return False

            task_id = result["task"]["task_id"]
            self._status.model_downloading = True

            # Poll for completion
            deadline = time.monotonic() + 600  # 10 minute timeout
            while time.monotonic() < deadline:
                tasks = self._admin_api("GET", "/admin/api/hf/tasks")
                if not tasks:
                    break

                for task in tasks.get("tasks", []):
                    if task["task_id"] != task_id:
                        continue

                    status = task.get("status", "")
                    progress = task.get("progress", 0)
                    self._status.model_progress = progress / 100.0

                    if status == "completed":
                        self._status.model_downloading = False
                        self._status.model_ready = True
                        if on_status:
                            on_status("Model download complete!")
                        return True
                    elif status == "failed":
                        self._status.model_downloading = False
                        self._status.message = f"Model download failed: {task.get('error', 'unknown')}"
                        return False

                if on_status:
                    pct = int(self._status.model_progress * 100)
                    on_status(f"Downloading model… {pct}%")

                time.sleep(3)

        except Exception as e:
            self._status.model_downloading = False
            self._status.message = f"Model download error: {e}"

        return False

    # ------------------------------------------------------------------
    # Admin API Helper
    # ------------------------------------------------------------------

    def _admin_api(self, method: str, path: str, body: dict | None = None) -> dict | None:
        """Make a request to the oMLX admin API."""
        url = f"{self._base_url}{path}"
        headers = {"Content-Type": "application/json"}

        # Get API key
        api_key = self._status.api_key or self._resolve_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        try:
            data = json.dumps(body).encode() if body else None
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            resp = urllib.request.urlopen(req, timeout=30)
            return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            # Try to read error body
            try:
                error_body = json.loads(e.read().decode())
                return {"error": error_body}
            except Exception:
                return {"error": str(e)}
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Install Guidance
    # ------------------------------------------------------------------

    def get_install_url(self) -> str:
        """Return the oMLX download page URL."""
        return "https://omlx.ai"

    def can_install_via_pip(self) -> bool:
        """Check if pip install is feasible (Python 3.11-3.13, Apple Silicon)."""
        import platform
        import sys

        # Check Python version
        if not (3, 11) <= sys.version_info[:2] <= (3, 13):
            return False

        # Check platform
        if platform.system() != "Darwin":
            return False

        if platform.machine() != "arm64":
            return False

        return True

    def install_via_pip(self, on_status=None) -> bool:
        """Install oMLX via pip into a dedicated venv.

        Creates ~/Library/Application Support/Wispy/omlx-venv/
        """
        venv_dir = paths.CONFIG_DIR.parent / "omlx-venv"

        if on_status:
            on_status("Creating virtual environment…")

        try:
            # Create venv
            venv_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["uv", "venv", str(venv_dir)],
                capture_output=True, text=True, check=True
            )

            # Install omlx from git
            if on_status:
                on_status("Installing oMLX (this may take a few minutes)…")

            result = subprocess.run(
                ["uv", "pip", "install", "--python", str(venv_dir / "bin" / "python"),
                 "omlx @ git+https://github.com/jundot/omlx.git"],
                capture_output=True, text=True, timeout=600
            )

            if result.returncode != 0:
                self._status.message = f"pip install failed: {result.stderr[:200]}"
                return False

            if on_status:
                on_status("Starting oMLX server…")

            # Start the server
            omlx_bin = venv_dir / "bin" / "omlx"
            model_dir = Path.home() / ".omlx" / "models"
            model_dir.mkdir(parents=True, exist_ok=True)

            subprocess.Popen(
                [str(omlx_bin), "serve", "--headless", "--port", "8000",
                 "--model-dir", str(model_dir)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            # Wait for server
            return self._wait_for_server(on_status)

        except subprocess.TimeoutExpired:
            self._status.message = "Installation timed out"
            return False
        except Exception as e:
            self._status.message = f"Installation error: {e}"
            return False