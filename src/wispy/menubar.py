"""macOS menu-bar UI via rumps only — no raw AppKit.

State changes (menu-bar icon + status line) come from listener/worker threads;
a rumps timer on the main run loop applies them. Menu editors just open the
plain-text config files in the default editor (see config.py) — no custom
dialog code.

Icons are PNGs. Static fallbacks are binary-alpha; waveform frames use
anti-aliased RGBA for smooth edges. White idle frames and static fallbacks use
template images for light/dark menu bars; red recording and golden transcription
frames use template=False. Busy waveform frames share a continuous phase and
advance on a separate 0.1s timer; transcription uses 12 frames at 5 fps.
"""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path

import rumps

from . import config, omlx_api, omlx_manager

ICON_DIR = Path(__file__).parent / "icons"
TICK_INTERVAL_S = 0.2  # existing status/state-machine timer
WAVEFORM_TICK_INTERVAL_S = 0.1  # separate timer: recording 10 fps, transcription 5 fps

# Waveform frame counts. Idle is one static W spline for low power use;
# recording has six frames and transcription twelve for a smoother slow wave.
FRAME_COUNTS = {
    "idle": 1,
    "recording": 6,
    "transcribing": 12,
    "error": 1,
    "setup": 1,
}

FRAME_STRIDES = {
    "idle": 1,
    "recording": 1,
    "transcribing": 2,  # 12-frame phase at 5 fps
    "error": 1,
    "setup": 1,
}

# Red recording and golden transcription frames stay colored; white frames use
# template mode for visibility in both light and dark menu bars.
TEMPLATE_BY_STATE = {
    "idle": True,
    "recording": False,
    "transcribing": False,  # golden-yellow frames stay colored
    "error": True,
    "setup": True,
}


def _frame_path(icon_key: str, frame: int) -> Path:
    path = ICON_DIR / f"{icon_key}_{frame}.png"
    if path.exists():
        return path
    return ICON_DIR / f"{icon_key}.png"


# Status states: (icon name under icons/, status line). Waveforms are used for
# idle / recording / transcribing; error and setup keep static fallback icons.
IDLE = ("idle", "Ready — hold Right Option to dictate")
RECORDING = ("recording", "Recording…")
TRANSCRIBING = ("transcribing", "Transcribing…")
ERROR = ("error", "Error — see last status")
SETUP = ("setup", "Setup required")
BUSY_WAVEFORM_STATES = (RECORDING[0], TRANSCRIBING[0])


def _handoff_frame_index(previous: str, current: str, frame: int) -> int:
    """Convert between the 6-frame recording and 12-frame transcription phases."""
    if previous == RECORDING[0] and current == TRANSCRIBING[0]:
        return (frame * 2) % FRAME_COUNTS[current]
    if previous == TRANSCRIBING[0] and current == RECORDING[0]:
        return (frame // 2) % FRAME_COUNTS[current]
    return frame


class WispyMenuBar(rumps.App):
    def __init__(self) -> None:
        super().__init__(name="Wispy", title="", icon=str(_frame_path("idle", 0)),
                         template=True, quit_button="Quit")
        self._omlx = omlx_manager.OmlxManager()

        # Thread → main-thread handoff: workers only assign these attributes
        # (atomic under CPython); the timer applies them on the next tick.
        # Two slots, because busy and non-busy messages follow different
        # rules — the actual capture/worker state (main.py's globals) is
        # authoritative, so a late setup-flow set_idle() can't overwrite a
        # live "Recording…":
        # - _pending: non-busy messages (error/setup/idle). The last call wins.
        # - _progress: the latest progress message for a busy state. It renders
        #   under the authoritative icon, so a pipeline update ("Cleaning
        #   up…", "Done in 2.1s") is visible while the worker is active
        #   instead of being filtered out by the state machine.
        self._pending: tuple[str, str] | None = None
        self._progress: tuple[str, str] | None = None
        self._applied: tuple[str, str] | None = None
        # Animation state is separate from the authoritative status state so
        # progress-message changes do not unnecessarily restart the waveform.
        self._frame_icon: str | None = None
        self._frame_index = 0
        self._frame_ticks = 0

        self._build_menu()

        # Detect oMLX in the background; rebuild the menu after detection so
        # the setup section reflects reality (menu is built before detect()).
        threading.Thread(target=self._initial_setup_check, daemon=True).start()

    # --- Menu -------------------------------------------------------------

    def _build_menu(self) -> None:
        status = self._omlx.status
        ready = status.server_running and status.model_ready

        self._status_item = rumps.MenuItem("")
        menu: list = [self._status_item, None]  # separator

        if not ready:
            menu += [self._build_setup_menu(status), None]

        menu += [
            self._build_models_menu(),
            self._build_text_menu(),
            self._build_advanced_menu(),
            None,  # separator
            rumps.MenuItem("Reload Configs", callback=self._on_reload_configs),
            rumps.MenuItem("Show Config Files…", callback=self._on_reveal),
            rumps.MenuItem("Open oMLX…", callback=self._on_open_omlx),
        ]

        self.menu = menu
        self._status_item.title = self._compose_initial_status()

    def _compose_initial_status(self) -> str:
        """Status line right after (re)building, before any async update."""
        if self._applied:
            return self._applied[1]
        status = self._omlx.status
        if status.server_running and status.model_ready:
            return IDLE[1]
        return status.message or SETUP[1]

    def _build_setup_menu(self, status: omlx_manager.OmlxStatus) -> rumps.MenuItem:
        """Setup section, shown only while oMLX isn't fully ready."""
        setup_menu = rumps.MenuItem("⚙️ Setup oMLX")

        if not status.server_running:
            if status.cli_available:
                setup_menu.add(rumps.MenuItem("Start oMLX Server",
                                              callback=self._on_setup_action))
            else:
                setup_menu.add(rumps.MenuItem("Install oMLX App (recommended)",
                                              callback=self._on_install_omlx_app))
                if self._omlx.can_install_via_pip():
                    setup_menu.add(rumps.MenuItem("Advanced: Install via pip",
                                                  callback=self._on_install_omlx_pip))
        elif not status.model_ready:
            if status.model_downloading:
                pct = int(status.model_progress * 100)
                setup_menu.add(rumps.MenuItem(f"Downloading model… {pct}%"))
            else:
                setup_menu.add(rumps.MenuItem("Download Default Model",
                                              callback=self._on_setup_action))
        else:
            setup_menu.add(rumps.MenuItem("Refresh Status",
                                          callback=self._on_refresh_status))
        return setup_menu

    def _make_model_menu(self, title: str, config_key: str,
                         models: list[dict]) -> rumps.MenuItem:
        """Radio list of models for one config key; falls back to a file
        editor entry when the model list can't be fetched."""
        menu = rumps.MenuItem(title)
        current = config.get(config_key)
        if not models:
            menu.add(rumps.MenuItem("Edit…",
                                    callback=self._make_edit(config.ITEMS[config_key])))
            return menu
        for model in models:
            model_id = model.get("id", "")
            size = model.get("estimated_size_formatted", "")
            label = f"{model_id} ({size})" if size else model_id
            item = rumps.MenuItem(label,
                                  callback=self._make_model_selector(config_key, model_id))
            item.state = 1 if model_id == current else 0
            menu.add(item)
        return menu

    def _build_models_menu(self) -> rumps.MenuItem:
        # One admin-API fetch serves both submenus.
        # Short timeout: this runs on the rumps main thread; a hung oMLX
        # server must not freeze the menu-bar UI (falls back to Edit… items).
        audio, cleanup = config.get_model_lists(timeout=3)
        menu = rumps.MenuItem("Models")
        menu.add(self._make_model_menu("Transcribe Model", "transcribe_model", audio))
        menu.add(self._make_model_menu("Cleanup Model", "cleanup_model", cleanup))
        return menu

    def _build_text_menu(self) -> rumps.MenuItem:
        menu = rumps.MenuItem("Text Processing")
        for key in ["cleanup_prompt", "vocabulary", "personal_info"]:
            item = config.ITEMS[key]
            menu.add(rumps.MenuItem(f"Edit {item.menu_label}…",
                                    callback=self._make_edit(item)))
            if item.default and config.is_custom(key):
                menu.add(rumps.MenuItem(f"Reset {item.menu_label}",
                                        callback=self._make_reset(item)))
        return menu

    def _build_advanced_menu(self) -> rumps.MenuItem:
        menu = rumps.MenuItem("Advanced")
        toggle = rumps.MenuItem("Capture App Context",
                                callback=self._on_toggle_context)
        toggle.state = 1 if config.context_enabled() else 0
        menu.add(toggle)
        menu.add(rumps.MenuItem("Edit API Key…",
                                callback=self._make_edit(config.ITEMS["api_key"])))
        return menu

    # --- oMLX setup flow -----------------------------------------------------

    def _initial_setup_check(self) -> None:
        """First-run detection (background). Menu was built before detect(),
        so rebuild after to show the real state."""
        status = self._omlx.detect()
        if status.server_running and status.model_ready:
            self.set_idle()
        elif not status.server_running and status.cli_available:
            # _run_setup_flow rebuilds the menu itself on success
            self._run_setup_flow(rebuild=False)
        else:
            self.set_status(SETUP[0], status.message)
        self._rebuild_menu()

    def _on_refresh_status(self, _sender) -> None:
        threading.Thread(target=self._initial_setup_check, daemon=True).start()

    def _run_setup_flow(self, rebuild: bool = True) -> None:
        """Shared background flow: ensure server → ensure model → idle.
        Safe to call from any thread."""
        if not self._omlx.ensure_server(on_status=self._setup_status):
            self._setup_failed(rebuild)
            return
        if not self._omlx.status.model_ready:
            if not self._omlx.ensure_model(on_status=self._setup_status):
                self._setup_failed(rebuild)
                return
        self.set_idle()
        if rebuild:
            self._rebuild_menu()

    def _setup_status(self, msg: str) -> None:
        self.set_status(SETUP[0], msg)

    def _setup_failed(self, rebuild: bool) -> None:
        self.set_status(ERROR[0], self._omlx.status.message)
        if rebuild:
            self._rebuild_menu()

    def _on_setup_action(self, _sender) -> None:
        """Both 'Start oMLX Server' and 'Download Default Model' run the
        same ensure-server → ensure-model flow in the background."""
        threading.Thread(target=self._run_setup_flow, daemon=True).start()

    def _on_install_omlx_app(self, _sender) -> None:
        subprocess.run(["open", self._omlx.get_install_url()], check=False)
        self._setup_status("Download oMLX, then restart Wispy")

    def _on_install_omlx_pip(self, _sender) -> None:
        def install():
            if self._omlx.install_via_pip(on_status=self._setup_status):
                self._run_setup_flow()
            else:
                self._setup_failed(rebuild=False)
        threading.Thread(target=install, daemon=True).start()

    # --- Menu callbacks ----------------------------------------------------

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
            config.reset(item.key)
            self.set_status(ERROR[0],
                            f"{item.menu_label} reset — click 'Reload Configs' to update menu")
        return callback

    def _make_model_selector(self, config_key: str, model_name: str):
        def callback(_sender) -> None:
            config.set(config_key, model_name)
        return callback

    def _on_reveal(self, _sender) -> None:
        config.reveal_config_dir()

    def _on_reload_configs(self, _sender) -> None:
        self._rebuild_menu()

    def _on_open_omlx(self, _sender) -> None:
        subprocess.run(["open", omlx_api.base_url()], check=False)

    def _rebuild_menu(self) -> None:
        """Rebuild the menu (e.g. after config edits or oMLX state changes).
        The status line is re-derived from current state, not forced to idle."""
        print("[ui] Rebuilding menu...", file=sys.stderr, flush=True)
        self.menu.clear()
        self._build_menu()
        # If everything is actually ready, land on idle.
        status = self._omlx.status
        if status.server_running and status.model_ready:
            self._pending = IDLE

    # --- Status API (callable from any thread) ----------------------------

    def set_status(self, icon: str, message: str) -> None:
        """Accept a status update from any thread.

        Non-busy icons (error/setup/idle) queue: the last call wins. Busy
        icons (recording/transcribing) update the progress slot, which the
        state machine renders under the authoritative icon."""
        if icon in (RECORDING[0], TRANSCRIBING[0]):
            self._progress = (icon, message)
        else:
            self._pending = (icon, message)

    def _authoritative(self) -> tuple[str, str] | None:
        """State implied by the actual capture/worker globals, or None when
        nothing is in flight.

        These win over queued messages, so a status message can never outlive
        the state it described (a wedged "Recording…"/"Transcribing…" icon
        is a lie, never a message that got stuck in the queue)."""
        from . import main  # lazy: main.py imports this module
        if main.is_recording():
            return (RECORDING[0], RECORDING[1])
        if main.has_pending_work():
            return (TRANSCRIBING[0], TRANSCRIBING[1])
        return None

    def _busy_message(self, icon: str, default: str) -> str:
        """The text for a busy state: the latest real progress message wins
        over the state's default wording.

        Queue-aware on top: a bounded backlog is real state, so the status
        line says how much is waiting — an eviction or a slow server is
        never invisible behind a bare "Transcribing…"."""
        from . import main  # lazy: main.py imports this module
        progress = self._progress
        msg = progress[1] if progress is not None and progress[0] == icon else default
        if icon == TRANSCRIBING[0]:
            n = main.queued_jobs()
            if n > 0:
                msg = f"{msg} ({n} in queue)"
        return msg

    def _desired_state(self) -> tuple[str, str]:
        """The state the icon and status line should show right now.

        The capture/worker globals are authoritative for the icon; the text
        is the latest real progress message under it, so pipeline updates
        render while the worker is active instead of being filtered out.
        """
        authoritative = self._authoritative()
        if authoritative is not None:
            icon, default_msg = authoritative
            return (icon, self._busy_message(icon, default_msg))
        pending = self._pending
        if pending is not None:
            # Error/setup/idle messages queue as before: the last call wins.
            return pending
        status = self._omlx.status
        if status.server_running and status.model_ready:
            return IDLE
        return (SETUP[0], status.message or SETUP[1])

    @rumps.timer(TICK_INTERVAL_S)
    def _tick(self, _sender) -> None:
        desired = self._desired_state()
        icon_key, message = desired
        if desired != self._applied:
            self._status_item.title = message
            self._applied = desired
            print(f"[ui] {message}", file=sys.stderr, flush=True)
        if icon_key != self._frame_icon:
            previous = self._frame_icon
            self._frame_icon = icon_key
            # A busy-to-busy handoff converts the phase between frame counts.
            # Entering or leaving the busy states starts a fresh cycle instead.
            if (previous not in BUSY_WAVEFORM_STATES
                    or icon_key not in BUSY_WAVEFORM_STATES):
                self._frame_index = 0
                self._frame_ticks = 0
            else:
                self._frame_index = _handoff_frame_index(
                    previous, icon_key, self._frame_index
                )
            if self.template != TEMPLATE_BY_STATE[icon_key]:
                self.template = TEMPLATE_BY_STATE[icon_key]
        frame_path = str(_frame_path(icon_key, self._frame_index))
        if self.icon != frame_path:
            self.icon = frame_path

    @rumps.timer(WAVEFORM_TICK_INTERVAL_S)
    def _animate_waveform(self, _sender) -> None:
        """Advance the shared phase: recording 10 fps, transcription 5 fps."""
        if self._frame_icon not in BUSY_WAVEFORM_STATES:
            return
        self._frame_ticks += 1
        if self._frame_ticks >= FRAME_STRIDES[self._frame_icon]:
            self._frame_ticks = 0
            self._frame_index = (self._frame_index + 1) % FRAME_COUNTS[self._frame_icon]
        frame_path = str(_frame_path(self._frame_icon, self._frame_index))
        if self.icon != frame_path:
            self.icon = frame_path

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