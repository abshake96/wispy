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