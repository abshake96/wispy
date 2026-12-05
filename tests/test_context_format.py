"""Unit tests for context.format_block / describe_field (pure dict input, no AX)."""

from __future__ import annotations

from wispy import context


def _ctx(**overrides):
    base = {
        "app": "Slack", "bundle_id": "com.tinyspeck.slackmacgap",
        "window_title": "#general", "field_role": "AXTextArea",
        "field_subrole": "", "field_description": "", "help": "",
        "placeholder": "Message #general", "identifier": "",
        "secure": False, "field_text": "", "selected_text": "",
        "doc": "", "char_count": 0, "is_terminal": False,
        "nearby_labels": [],
    }
    base.update(overrides)
    return base


def test_empty_context_yields_empty_block():
    assert context.format_block(None) == ""
    assert context.format_block({}) == ""


def test_header_only_context_is_dropped():
    # only "app" present beyond header → block should still include App line
    block = context.format_block(_ctx(window_title="", placeholder=""))
    assert block.startswith("[Active context]")
    assert "App: Slack" in block


def test_light_vs_full_block():
    ctx = _ctx(field_text="existing text in field")
    full = context.format_block(ctx, include_nearby_text=True)
    light = context.format_block(ctx, include_nearby_text=False)
    assert "existing text in field" in full
    assert "existing text in field" not in light
    # light still has the field description
    assert "typing into" in light


def test_secure_field_never_shows_text():
    ctx = _ctx(field_role="AXSecureTextField", secure=True,
               field_text="hunter2", selected_text="hunter2")
    block = context.format_block(ctx)
    assert "password field" in block
    assert "hunter2" not in block


def test_terminal_context_mentions_screen():
    ctx = _ctx(is_terminal=True, bundle_id="com.mitchellh.ghostty",
               field_text="user@host:~$ ls")
    block = context.format_block(ctx)
    assert "Terminal screen contents" in block
    assert "ls" in block


def test_describe_field_app_hint_wins():
    ctx = _ctx(bundle_id="com.microsoft.VSCode", field_role="AXWebArea")
    assert "source-code editor" in context.describe_field(ctx)


def test_describe_field_role_map():
    ctx = _ctx(bundle_id="", field_role="AXTextField",
               field_subrole="AXSearchField")
    assert context.describe_field(ctx) == "a search box"


def test_describe_field_role_description_fallback():
    ctx = _ctx(field_role="AXSomeCustom", field_description="weird widget",
               bundle_id="")
    assert "weird widget" in context.describe_field(ctx)


def test_nearby_labels_rendered():
    ctx = _ctx(nearby_labels=["To:", "Subject:"])
    block = context.format_block(ctx)
    assert "To: | Subject:" in block


def test_clean_screen():
    # trailing whitespace stripped per line, blank lines dropped,
    # leading whitespace preserved (layout matters in terminals)
    assert context._clean_screen("a  \n\n  b\n") == "a\n  b"


def test_slice_around_cursor():
    text = "x" * 2000
    sliced = context._slice_around_cursor(text, (1000, 0))
    assert len(sliced) <= context._CURSOR_BEFORE + context._CURSOR_AFTER + 1
    sliced_tail = context._slice_around_cursor(text, None)
    assert sliced_tail == text[-context._TAIL_CAP:]