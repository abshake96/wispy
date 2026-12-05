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
        # Status line at the top
        status_item = rumps.MenuItem("Initializing…")
        self._status_item = status_item
        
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
                                        callback=self._make_edit_window(item)))
            if item.default and config.is_custom(key):
                text_menu.add(rumps.MenuItem(f"Reset {item.menu_label}",
                                            callback=self._make_reset(item)))
        
        # Advanced submenu
        advanced_menu = rumps.MenuItem("Advanced")
        advanced_menu.add(rumps.MenuItem("Capture App Context",
                                        callback=self._on_toggle_context))
        advanced_menu.add(rumps.MenuItem("Edit API Key…",
                                        callback=self._make_edit_window(config.ITEMS["api_key"])))
        
        # Build the main menu
        menu = [
            status_item,
            None,  # separator
            models_menu,
            text_menu,
            advanced_menu,
            None,  # separator
            rumps.MenuItem("Show Config Files…", callback=self._on_reveal),
            rumps.MenuItem("Open oMLX…", callback=self._on_open_omlx),
        ]
        
        self.menu = menu
        # Set the checkmark state for the context toggle
        for key, item in advanced_menu.items():
            if "Capture App Context" in item.title:
                item.state = 1 if config.context_enabled() else 0
                break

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
    
    def _make_edit_window(self, item: config.Item):
        """Edit a config item using rumps.Window (in-app, no external editor)."""
        def callback(_sender) -> None:
            current_value = config.get(item.key)
            
            # For secret items, show a warning first
            if item.secret:
                if not rumps.alert(
                    title="Edit API key?",
                    message="This value is stored unencrypted in your home directory.",
                    ok="Continue", cancel="Cancel",
                ):
                    return
            
            # Create a window for editing
            win = rumps.Window(
                title=f"Edit {item.menu_label}",
                message=item.editor_hint or f"Edit {item.menu_label}:",
                default_text=current_value,
                dimensions=(500, 400),
                ok="Save",
                cancel="Cancel",
            )
            
            # Run the window (blocks until user clicks OK or Cancel)
            response = win.run()
            
            # If user clicked OK, save the new value
            if response.clicked:
                new_value = response.text
                if new_value.strip() == item.default.strip():
                    # User restored to default, remove the file
                    config.reset(item.key)
                else:
                    config.set(item.key, new_value)
        
        return callback
    
    def _make_model_selector(self, config_key: str, model_name: str):
        def callback(_sender) -> None:
            config.set(config_key, model_name)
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