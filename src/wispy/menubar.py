"""macOS menu-bar UI via rumps only — no raw AppKit.

State changes (icon emoji + status line) come from listener/worker threads;
a rumps timer on the main run loop applies them. Menu editors just open the
plain-text config files in the default editor (see config.py) — no custom
dialog code.
"""

from __future__ import annotations

import subprocess
import sys

import rumps

from . import config

# Status icon states: (emoji title, status line). Emoji in the status-item
# title avoid all NSImage/SF-Symbol plumbing; 🔴 is an unambiguous "live" cue.
IDLE = ("🎤", "Ready — hold Right Option to dictate")
RECORDING = ("🔴", "Recording…")
TRANSCRIBING = ("⏳", "Transcribing…")
ERROR = ("⚠️", "Error — see last status")


class WispyMenuBar(rumps.App):
    def __init__(self) -> None:
        super().__init__(name="Wispy", title="🎤", quit_button="Quit")
        self._status_item = rumps.MenuItem("Initializing…")
        self._build_menu()

        # Thread → main-thread handoff: workers only assign these attributes
        # (atomic under CPython); the timer applies them on the next tick.
        self._pending: tuple[str, str] | None = None
        self._applied: tuple[str, str] | None = None

    # --- Menu -------------------------------------------------------------

    def _build_menu(self) -> None:
        menu = [self._status_item, None]
        for item in config.ITEMS.values():
            menu.append(rumps.MenuItem(f"Edit {item.menu_label}…",
                                       callback=self._make_edit(item)))
            if item.default:
                menu.append(rumps.MenuItem("Reset to Default",
                                             callback=self._make_reset(item)))
        menu += [
            None,
            rumps.MenuItem("Capture App Context", callback=self._on_toggle_context),
            rumps.MenuItem("Show config files…", callback=self._on_reveal),
            rumps.MenuItem("Open oMLX…", callback=self._on_open_omlx),
        ]
        self.menu = menu
        self.menu["Capture App Context"].state = 1 if config.context_enabled() else 0

    def _on_toggle_context(self, sender) -> None:
        """Toggle AX context capture; reflect the new state as a checkmark."""
        enabled = not config.context_enabled()
        config.set_context_enabled(enabled)
        sender.state = 1 if enabled else 0

    def _make_edit(self, item: config.Item):
        def callback(_sender) -> None:
            if item.secret:
                if not rumps.alert(
                    title="Edit API key?",
                    message="This opens the key file in your text editor. "
                            "The file is stored unencrypted in your home directory.",
                    ok="Open", cancel="Cancel",
                ):
                    return
            config.open_in_editor(item.key)
        return callback

    def _make_reset(self, item: config.Item):
        def callback(_sender) -> None:
            if not config.is_custom(item.key):
                return
            label = "Reset to default" if item.default else "Remove"
            if rumps.alert(title=f"{label} {item.menu_label}?",
                           message="This deletes your saved override file."):
                config.reset(item.key)
        return callback

    def _on_reveal(self, _sender) -> None:
        config.reveal_config_dir()

    def _on_open_omlx(self, _sender) -> None:
        subprocess.run(["open", "http://localhost:8000"], check=False)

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
        self.set_status(ERROR[0], f"Error: {message}")
        rumps.notification("Wispy", "Dictation error", message[:200])