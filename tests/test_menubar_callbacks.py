"""Menu-construction + callback tests using a real rumps.App (no run loop).

These exercise wispy.menubar headlessly: build the menu, then invoke the
callbacks directly (simulating clicks). Requires macOS + rumps; skipped
elsewhere. The oMLX server may or may not be running — tests that depend
on live model lists skip when unreachable.
"""

from __future__ import annotations

import platform
import time

import pytest

pytestmark = pytest.mark.skipif(platform.system() != "Darwin",
                                reason="menubar tests are macOS-only")

rumps = pytest.importorskip("rumps")

from wispy import config, paths
from wispy.menubar import WispyMenuBar


@pytest.fixture(scope="module", autouse=True)
def isolated_config(tmp_path_factory):
    """Point CONFIG_DIR at a temp dir for the whole module.

    The menu is built once (module-scoped `app`) and reads config at
    construction; without isolation these tests depend on — and write to —
    the developer's real config, so a customized setting breaks them.
    """
    cfg = tmp_path_factory.mktemp("wispy-menubar-config")
    original = paths.CONFIG_DIR
    paths.CONFIG_DIR = cfg
    yield cfg
    paths.CONFIG_DIR = original


@pytest.fixture(scope="module")
def app(isolated_config):
    """One WispyMenuBar for the module; wait for the background setup check."""
    application = WispyMenuBar()
    time.sleep(2.0)  # _initial_setup_check thread
    return application


def find_item(menu, title_substring):
    items = menu.items() if hasattr(menu, "items") else menu
    for _key, item in items:
        title = getattr(item, "title", "") or ""
        if title_substring in title:
            return item
    return None


def children(menu_item):
    return list(menu_item.items())


@pytest.fixture(autouse=True)
def restore_config():
    """Undo any config writes a test makes."""
    saved = {k: config.path_for(k).read_text() if config.path_for(k).exists() else None
             for k in config.ITEMS}
    yield
    for key, text in saved.items():
        path = config.path_for(key)
        if text is None:
            path.unlink(missing_ok=True)
        else:
            path.write_text(text)


def test_models_submenu_lists_live_models(app):
    models = find_item(app.menu, "Models")
    assert models is not None
    transcribe = find_item(models, "Transcribe Model")
    cleanup = find_item(models, "Cleanup Model")
    assert transcribe is not None and cleanup is not None
    # When the server is reachable there must be model entries; when not,
    # the fallback "Edit…" entry appears instead.
    t_items = children(transcribe)
    assert len(t_items) >= 1
    titles = [t.title for _, t in t_items]
    assert any("Edit" in t or "(" in t for t in titles)


def test_transcribe_checkmark_reflects_config(app):
    # Force a rebuild so checkmarks match a config we control
    config.set("transcribe_model", config.DEFAULT_TRANSCRIBE_MODEL)
    app._rebuild_menu()
    current = config.get("transcribe_model")
    transcribe = find_item(find_item(app.menu, "Models"), "Transcribe Model")
    checked = [t.title for _, t in children(transcribe) if t.state == 1]
    # Either exactly one model entry is checked, or the fallback Edit… entry
    # shows (server unreachable → no model list)
    if len(checked) != 1:
        assert any("Edit" in t.title for _, t in children(transcribe))
    else:
        assert checked[0].startswith(current)


def test_model_selector_callback_writes_config(app):
    models = find_item(app.menu, "Models")
    transcribe = find_item(models, "Transcribe Model")
    items = children(transcribe)
    # Skip when server unreachable (fallback Edit… entry only)
    if len(items) < 2:
        pytest.skip("oMLX server unreachable — no model list")
    original = config.get("transcribe_model")
    target = next((t for _, t in items
                   if not t.title.startswith(original.split("(")[0].strip())), None)
    if target is None:
        pytest.skip("only one model available")
    target.callback(None)
    assert config.get("transcribe_model") != original


def test_context_toggle_callback(app):
    toggle = find_item(find_item(app.menu, "Advanced"), "Capture App Context")
    assert toggle is not None
    before = config.context_enabled()
    toggle.callback(toggle)
    assert config.context_enabled() != before
    assert toggle.state == (1 if config.context_enabled() else 0)
    toggle.callback(toggle)
    assert config.context_enabled() == before


def test_reload_configs_rebuilds_without_error(app):
    find_item(app.menu, "Reload Configs").callback(None)
    assert find_item(app.menu, "Models") is not None


def test_reset_flow_custom_reload_reset(app):
    # No Reset item while at default
    text = find_item(app.menu, "Text Processing")
    assert find_item(text, "Reset Vocabulary") is None
    # Customize → Reload → Reset appears → click resets
    config.set("vocabulary", "Zorbtest")
    find_item(app.menu, "Reload Configs").callback(None)
    time.sleep(0.2)
    reset_item = find_item(find_item(app.menu, "Text Processing"), "Reset Vocabulary")
    assert reset_item is not None
    reset_item.callback(None)
    assert config.get("vocabulary") == config.DEFAULT_VOCABULARY
    # Reload → item hides again
    find_item(app.menu, "Reload Configs").callback(None)
    time.sleep(0.2)
    assert find_item(find_item(app.menu, "Text Processing"), "Reset Vocabulary") is None


def test_edit_callback_opens_editor(app, monkeypatch):
    # Don't shell out to `open -t` (pops an editor window) or write the real
    # config during unit tests — assert the wiring instead.
    opened = []
    monkeypatch.setattr(config, "open_in_editor", lambda key: opened.append(key))
    find_item(find_item(app.menu, "Text Processing"), "Edit Vocabulary").callback(None)
    assert opened == ["vocabulary"]

# --- status reconciliation: the icon is a state machine, the text is the
#     latest real progress message under it --

import queue

from wispy import main


def _set_main_state(
    monkeypatch, recording=False, jobs=0, worker=False, handoff=False,
    transcribing_handoff=False,
):
    """Freeze main.py's capture/worker globals to a scripted state."""
    q: queue.Queue = queue.Queue()
    for _ in range(jobs):
        q.put((None, None))
    monkeypatch.setattr(main, "_job_q", q)
    monkeypatch.setattr(main, "_recording", recording)
    monkeypatch.setattr(main, "_recording_handoff", handoff)
    monkeypatch.setattr(main, "_transcribing_handoff", transcribing_handoff)
    monkeypatch.setattr(main, "_worker_active", worker)


def test_recording_state_wins_over_queued_message(app, monkeypatch):
    """The setup flow must never overwrite the status mid-recording: a
    late-arriving set_idle() (e.g. a background detection thread finishing)
    loses to the actual capture state."""
    _set_main_state(monkeypatch, recording=True)
    app.set_idle()          # queued message: "Ready"
    app._tick(None)
    assert app._applied[0] == "recording"


def test_queued_job_wins_over_queued_idle(app, monkeypatch):
    """set_idle must not clear the status while a job is still pending."""
    _set_main_state(monkeypatch, jobs=1)
    app.set_idle()
    app._tick(None)
    assert app._applied[0] == "transcribing"


def test_active_worker_shows_transcribing(app, monkeypatch):
    _set_main_state(monkeypatch, worker=True)
    app.set_idle()          # stale queued message from an earlier phase
    app._tick(None)
    assert app._applied[0] == "transcribing"


def test_queue_depth_shown_in_transcribing_status(app, monkeypatch):
    """A bounded backlog is real state: the status line says how much is
    waiting, so a slow server or an eviction is never invisible behind a
    bare 'Transcribing…'."""
    _set_main_state(monkeypatch, jobs=2)
    app._tick(None)
    assert app._applied[0] == "transcribing"
    assert "2 in queue" in app._applied[1]


def test_error_message_shown_while_idle(app, monkeypatch):
    _set_main_state(monkeypatch)
    app.set_error("Paste failed — the transcript never reached the target app")
    app._tick(None)
    assert app._applied[0] == "error"
    assert app._applied[1] == ("Error: Paste failed — the transcript never "
                               "reached the target app")
    app.set_idle()
    app._tick(None)
    assert app._applied[0] == "idle"


def test_progress_message_renders_while_worker_active(app, monkeypatch):
    """The pipeline's own updates must actually render while the worker is
    active: the busy-state text is the latest progress message (with the
    queue depth appended), never filtered out by the state machine."""
    _set_main_state(monkeypatch, jobs=2, worker=True)
    app.set_status("transcribing", "Cleaning up…")
    app._tick(None)
    assert app._applied[0] == "transcribing"
    assert app._applied[1] == "Cleaning up… (2 in queue)"


def test_progress_message_replaces_default_when_no_backlog(app, monkeypatch):
    _set_main_state(monkeypatch, jobs=0, worker=True)
    app.set_status("transcribing", "Done in 2.1s")
    app._tick(None)
    assert app._applied[0] == "transcribing"
    assert app._applied[1] == "Done in 2.1s"


def test_progress_message_of_another_icon_never_renders(app, monkeypatch):
    """Icon and text always agree: a progress message from a different busy
    state loses to the authoritative state's default wording."""
    _set_main_state(monkeypatch, recording=True, jobs=0, worker=False)
    app.set_status("transcribing", "Cleaning up…")  # stale, other icon
    app._tick(None)
    assert app._applied == ("recording", "Recording…")


def test_idle_state_recovers_from_stuck_busy_message(app, monkeypatch):
    """A stale busy message from an earlier phase cannot outlive the state
    it described: once the globals say nothing is in flight, the queued
    message decides, and the stale one never renders."""
    _set_main_state(monkeypatch, recording=False, jobs=0, worker=False)
    app.set_status("recording", "Recording…")  # stale, from an earlier phase
    app.set_idle()
    app._tick(None)
    assert app._applied[0] in ("idle", "setup")  # depends on oMLX state

    app.set_status("transcribing", "Transcribing…")
    app._tick(None)
    assert app._applied[0] in ("idle", "setup")


def test_idle_waveform_is_static_and_recording_advances(app, monkeypatch):
    _set_main_state(monkeypatch)
    app._frame_icon = None
    app._frame_index = 0
    app._frame_ticks = 0
    app._applied = None
    app.set_idle()
    app._tick(None)
    assert app.icon.endswith("idle_0.png")
    assert app.template is True
    app._tick(None)
    assert app.icon.endswith("idle_0.png")
    app._tick(None)
    assert app.icon.endswith("idle_0.png")
    app._tick(None)
    assert app.icon.endswith("idle_0.png")
    app._animate_waveform(None)
    assert app.icon.endswith("idle_0.png")

    _set_main_state(monkeypatch, recording=True)
    app._tick(None)
    assert app.icon.endswith("recording_0.png")
    assert app.template is False
    app._animate_waveform(None)
    assert app.icon.endswith("recording_1.png")


def test_finishing_handoff_keeps_recording_until_voice_decision(app, monkeypatch):
    _set_main_state(monkeypatch, recording=True)
    app._frame_icon = "recording"
    app._frame_index = 11
    app._frame_ticks = 0
    app._applied = None

    # No recording/queue/worker yet, but capture is still finishing. The
    # menu must not show either idle or premature transcription.
    _set_main_state(monkeypatch, handoff=True)
    app.set_idle()
    app._tick(None)
    assert app._applied[0] == "recording"
    assert app.icon.endswith("recording_11.png")


def test_busy_handoff_preserves_shared_phase_without_idle(app, monkeypatch):
    _set_main_state(monkeypatch, recording=True)
    app._frame_icon = "recording"
    app._frame_index = 11
    app._frame_ticks = 0
    app._applied = None

    _set_main_state(monkeypatch, handoff=True, transcribing_handoff=True)
    app.set_idle()
    app._tick(None)
    assert app._applied[0] == "transcribing"
    assert app.icon.endswith("transcribing_11.png")
    assert app._frame_index == 11

    # Both states have 12 frames; transcription advances every second tick.
    app._animate_waveform(None)
    assert app.icon.endswith("transcribing_11.png")
    app._animate_waveform(None)
    assert app.icon.endswith("transcribing_0.png")


def test_reverse_busy_handoff_preserves_shared_phase(app, monkeypatch):
    _set_main_state(monkeypatch, worker=True)
    app._frame_icon = "transcribing"
    app._frame_index = 11
    app._frame_ticks = 0
    app._applied = None

    _set_main_state(monkeypatch, recording=True)
    app._tick(None)
    assert app.icon.endswith("recording_11.png")
    assert app._frame_index == 11


def test_transcribing_waveform_and_static_error_fallback(app, monkeypatch):
    _set_main_state(monkeypatch, worker=True)
    app._frame_icon = None
    app._frame_index = 0
    app._frame_ticks = 0
    app._applied = None
    app._tick(None)
    assert app.icon.endswith("transcribing_0.png")
    assert app.template is False
    app._animate_waveform(None)
    assert app.icon.endswith("transcribing_0.png")
    app._animate_waveform(None)
    assert app.icon.endswith("transcribing_1.png")

    _set_main_state(monkeypatch)
    app.set_error("test error")
    app._tick(None)
    assert app.icon.endswith("error.png")
    assert app.template is True
