"""macOS menu-bar UI via rumps only — no raw AppKit.

State changes (icon emoji + status line) come from listener/worker threads;
a rumps timer on the main run loop applies them. Menu editors just open the
plain-text config files in the default editor (see config.py) — no custom
dialog code.
"""

from __future__ import annotations

import subprocess
import sys
import threading

import rumps

from . import config, omlx_api, omlx_manager

# Status icon states: (emoji title, status line). Emoji in the status-item
# title avoid all NSImage/SF-Symbol plumbing; 🔴 is an unambiguous "live" cue.
IDLE = ("🎤", "Ready — hold Right Option to dictate")
RECORDING = ("🔴", "Recording…")
TRANSCRIBING = ("⏳", "Transcribing…")
ERROR = ("⚠️", "Error — see last status")
SETUP = ("🔧", "Setup required")


class WispyMenuBar(rumps.App):
    def __init__(self) -> None:
        super().__init__(name="Wispy", title="🔧", quit_button="Quit")
        self._status_item = rumps.MenuItem("Initializing…")
        self._omlx = omlx_manager.OmlxManager()
        self._build_menu()

        # Thread → main-thread handoff: workers only assign these attributes
        # (atomic under CPython); the timer applies them on the next tick.
        self._pending: tuple[str, str] | None = None
        self._applied: tuple[str, str] | None = None

        # Start oMLX setup check in background
        threading.Thread(target=self._check_omlx_setup, daemon=True).start()

    # --- Menu -------------------------------------------------------------

    def _build_menu(self) -> None:
        # Status line at the top
        status_item = rumps.MenuItem("Initializing…")
        self._status_item = status_item

        # Check oMLX status for setup section
        omlx_status = self._omlx.status

        # Build menu items
        menu = [status_item, None]  # separator

        # Setup section (only shown if oMLX not ready)
        if not omlx_status.server_running or not omlx_status.model_ready:
            menu.append(self._build_setup_menu(omlx_status))
            menu.append(None)  # separator

        # Models submenu
        models_menu = rumps.MenuItem("Models")

        # Fetch available models from oMLX admin API (with metadata)
        audio_models = config.get_audio_capable_models()
        cleanup_models = config.get_cleanup_models()

        # Transcribe model submenu: only models that actually support audio
        transcribe_menu = rumps.MenuItem("Transcribe Model")
        current_transcribe = config.get("transcribe_model")
        if audio_models:
            for model_dict in audio_models:
                model_id = model_dict.get("id", "")
                size = model_dict.get("estimated_size_formatted", "")
                label = f"{model_id} ({size})" if size else model_id
                item = rumps.MenuItem(label, callback=self._make_model_selector("transcribe_model", model_id))
                item.state = 1 if model_id == current_transcribe else 0
                transcribe_menu.add(item)
        else:
            # Fallback to text editor if can't fetch models
            transcribe_menu.add(rumps.MenuItem("Edit…",
                                              callback=self._make_edit(config.ITEMS["transcribe_model"])))
        models_menu.add(transcribe_menu)

        # Cleanup model submenu: llm + vlm (text-capable models)
        cleanup_menu = rumps.MenuItem("Cleanup Model")
        current_cleanup = config.get("cleanup_model")
        if cleanup_models:
            for model_dict in cleanup_models:
                model_id = model_dict.get("id", "")
                size = model_dict.get("estimated_size_formatted", "")
                label = f"{model_id} ({size})" if size else model_id
                item = rumps.MenuItem(label, callback=self._make_model_selector("cleanup_model", model_id))
                item.state = 1 if model_id == current_cleanup else 0
                cleanup_menu.add(item)
        else:
            # Fallback to text editor if can't fetch models
            cleanup_menu.add(rumps.MenuItem("Edit…",
                                           callback=self._make_edit(config.ITEMS["cleanup_model"])))
        models_menu.add(cleanup_menu)

        # Text Processing submenu
        text_menu = rumps.MenuItem("Text Processing")
        for key in ["cleanup_prompt", "vocabulary", "personal_info"]:
            item = config.ITEMS[key]
            text_menu.add(rumps.MenuItem(f"Edit {item.menu_label}…",
                                        callback=self._make_edit(item)))
            if item.default and config.is_custom(key):
                text_menu.add(rumps.MenuItem(f"Reset {item.menu_label}",
                                            callback=self._make_reset(item)))

        # Advanced submenu
        advanced_menu = rumps.MenuItem("Advanced")
        advanced_menu.add(rumps.MenuItem("Capture App Context",
                                        callback=self._on_toggle_context))
        advanced_menu.add(rumps.MenuItem("Edit API Key…",
                                        callback=self._make_edit(config.ITEMS["api_key"])))

        # Add remaining menu items
        menu += [
            models_menu,
            text_menu,
            advanced_menu,
            None,  # separator
            rumps.MenuItem("Reload Configs", callback=self._on_reload_configs),
            rumps.MenuItem("Show Config Files…", callback=self._on_reveal),
            rumps.MenuItem("Open oMLX…", callback=self._on_open_omlx),
        ]

        self.menu = menu
        # Set the checkmark state for the context toggle
        for key, item in advanced_menu.items():
            if "Capture App Context" in item.title:
                item.state = 1 if config.context_enabled() else 0
                break

    def _build_setup_menu(self, status: omlx_manager.OmlxStatus) -> rumps.MenuItem:
        """Build the oMLX setup section for the menu."""
        setup_menu = rumps.MenuItem("⚙️ Setup oMLX")

        if not status.server_running:
            # Server not running
            if status.cli_available:
                # CLI exists but server not running - offer to start
                setup_menu.add(rumps.MenuItem(
                    "Start oMLX Server",
                    callback=self._on_start_omlx
                ))
            else:
                # Not installed - show install options
                setup_menu.add(rumps.MenuItem(
                    "Install oMLX App (recommended)",
                    callback=self._on_install_omlx_app
                ))

                if self._omlx.can_install_via_pip():
                    setup_menu.add(rumps.MenuItem(
                        "Advanced: Install via pip",
                        callback=self._on_install_omlx_pip
                    ))

        if status.server_running and not status.model_ready:
            # Server running but model not downloaded
            if status.model_downloading:
                pct = int(status.model_progress * 100)
                setup_menu.add(rumps.MenuItem(f"Downloading model… {pct}%"))
            else:
                setup_menu.add(rumps.MenuItem(
                    "Download Default Model",
                    callback=self._on_download_model
                ))

        return setup_menu

    def _check_omlx_setup(self) -> None:
        """Background thread: check oMLX status and update UI."""
        status = self._omlx.detect()

        if status.server_running and status.model_ready:
            # All good - set idle
            self.set_idle()
        elif not status.server_running and status.cli_available:
            # CLI exists but server not running - try to start
            self.set_status(SETUP[0], "Starting oMLX server…")
            if self._omlx.ensure_server(on_status=lambda msg: self.set_status(SETUP[0], msg)):
                # Server started - check for model
                if not status.model_ready:
                    self.set_status(SETUP[0], "Downloading model…")
                    self._omlx.ensure_model(on_status=lambda msg: self.set_status(SETUP[0], msg))
                self.set_idle()
        else:
            # Need user intervention
            self.set_status(SETUP[0], status.message)

    def _on_start_omlx(self, _sender) -> None:
        """Start the oMLX server."""
        self.set_status(SETUP[0], "Starting oMLX server…")

        def start():
            if self._omlx.ensure_server(on_status=lambda msg: self.set_status(SETUP[0], msg)):
                # Check for model
                if not self._omlx.status.model_ready:
                    self.set_status(SETUP[0], "Downloading model…")
                    self._omlx.ensure_model(on_status=lambda msg: self.set_status(SETUP[0], msg))
                self.set_idle()
                self._rebuild_menu()

        threading.Thread(target=start, daemon=True).start()

    def _on_install_omlx_app(self, _sender) -> None:
        """Open oMLX download page in browser."""
        url = self._omlx.get_install_url()
        subprocess.run(["open", url], check=False)
        self.set_status(SETUP[0], "Download oMLX, then restart Wispy")

    def _on_install_omlx_pip(self, _sender) -> None:
        """Install oMLX via pip into a dedicated venv."""
        self.set_status(SETUP[0], "Installing oMLX via pip…")

        def install():
            if self._omlx.install_via_pip(on_status=lambda msg: self.set_status(SETUP[0], msg)):
                # Check for model
                if not self._omlx.status.model_ready:
                    self.set_status(SETUP[0], "Downloading model…")
                    self._omlx.ensure_model(on_status=lambda msg: self.set_status(SETUP[0], msg))
                self.set_idle()
                self._rebuild_menu()

        threading.Thread(target=install, daemon=True).start()

    def _on_download_model(self, _sender) -> None:
        """Download the default model."""
        self.set_status(SETUP[0], "Downloading model…")

        def download():
            if self._omlx.ensure_model(on_status=lambda msg: self.set_status(SETUP[0], msg)):
                self.set_idle()
                self._rebuild_menu()

        threading.Thread(target=download, daemon=True).start()

    def _on_toggle_context(self, sender) -> None:
        """Toggle AX context capture; reflect the new state as a checkmark."""
        enabled = not config.context_enabled()
        config.set_context_enabled(enabled)
        sender.state = 1 if enabled else 0

    def _make_edit(self, item: config.Item):
        def callback(_sender) -> None:
            # No confirmation dialogs: rumps.alert hangs LSUIElement apps.
            config.open_in_editor(item.key)
        return callback

    def _make_reset(self, item: config.Item):
        def callback(_sender) -> None:
            if not config.is_custom(item.key):
                return
            # Reset immediately without alert (rumps.alert hangs LSUIElement apps)
            config.reset(item.key)
            # Update status to show reset happened (use ERROR icon to be visible)
            self.set_status(ERROR[0], f"{item.menu_label} reset — click 'Reload Configs' to update menu")
        return callback

    def _make_model_selector(self, config_key: str, model_name: str):
        def callback(_sender) -> None:
            config.set(config_key, model_name)
        return callback

    def _on_reveal(self, _sender) -> None:
        config.reveal_config_dir()

    def _on_reload_configs(self, _sender) -> None:
        """Manually reload configs and rebuild menu."""
        self._rebuild_menu()
        # Note: _rebuild_menu() already sets status to IDLE

    def _on_open_omlx(self, _sender) -> None:
        subprocess.run(["open", omlx_api.base_url()], check=False)

    def _rebuild_menu(self) -> None:
        """Rebuild the menu to reflect current config state (e.g., show/hide reset buttons)."""
        print("[ui] Rebuilding menu...", file=sys.stderr, flush=True)
        # Clear the existing menu first
        self.menu.clear()
        # Rebuild
        self._build_menu()
        # Set status to idle (the _tick timer will apply it on next cycle)
        self._pending = IDLE
        print(f"[ui] Set pending to idle", file=sys.stderr, flush=True)

    # --- Status API (callable from any thread) ----------------------------

    def set_status(self, icon: str, message: str) -> None:
        self._pending = (icon, message)

    @rumps.timer(0.2)
    def _tick(self, _sender) -> None:
        if self._pending is not None and self._pending != self._applied:
            icon, message = self._pending
            self.title = icon
            self._status_item.title = message
            self._applied = self._pending
            print(f"[ui] {message}", file=sys.stderr, flush=True)

    def set_idle(self) -> None:
        self.set_status(*IDLE)

    def set_recording(self) -> None:
        self.set_status(*RECORDING)

    def set_transcribing(self) -> None:
        self.set_status(*TRANSCRIBING)

    def set_error(self, message: str) -> None:
        # No rumps.notification: it needs a bundled .app with a stable
        # CFBundleIdentifier and silently fails for LSUIElement dev runs.
        self.set_status(ERROR[0], f"Error: {message}")