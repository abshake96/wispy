"""Accessibility-based context capture: what app/field the user is dictating into.

Reads the frontmost app (via NSWorkspace, no permission) and the focused UI
element (via the Accessibility API — the SAME TCC grant the pynput keyboard
listener already needs, so no new permission).

Privacy: secure fields (password boxes, role ``AXSecureTextField``) are never
read; their text is dropped. Field text is capped and only the tail is kept.

Every AX call is wrapped defensively — a missing a11y grant, an app that
exposes nothing, or any PyObjC error returns a partial dict or ``None``. This
module runs on the hotkey path and must NEVER raise into it.

Status: capture + logging + injection. The formatted block describes WHERE
the dictation lands in semantic terms (app, window, field kind, placeholder,
nearby text) and is injected into both the transcription and cleanup prompts.
"""

from __future__ import annotations

import sys

import ApplicationServices as AX
from AppKit import NSWorkspace

# Role string for a macOS secure text field (password box). The PyObjC constant
# kAXSecureTextFieldRole isn't exported in this binding, so we match the literal.
_SECURE_ROLE = "AXSecureTextField"
# kAXFrameAttribute isn't exported by this PyObjC binding — use the literal.
_FRAME_ATTR = "AXFrame"

# Terminal emulators expose AXValue as the *visible screen buffer* (not a text
# document) and report a bogus cursor at (0,0), so cursor-slicing and tail
# heuristics both fail — for these we pass the whole cleaned screen instead.
_TERMINAL_BUNDLES = {
    "com.mitchellh.ghostty",
    "com.apple.Terminal",
    "com.googlecode.iterm2",
    "io.alacritty",
    "net.kovidgoyal.kitty",
    "com.github.wez.wezterm",
    "dev.warp.Warp-Stable",
}
_SCREEN_CAP = 3000   # chars of terminal screen to keep
_FIELD_TEXT_CAP = 4000   # full-field read cap we slice from
_CURSOR_BEFORE = 600     # chars of context kept before the cursor
_CURSOR_AFTER = 150      # chars of context kept after the cursor
_TAIL_CAP = 800          # fallback tail when cursor position is unavailable
_LABEL_BUDGET = 300      # max AX elements visited hunting nearby labels
_LABEL_CAP = 4           # max nearby labels kept

# (role, subrole) → human-friendly field description. Semantic labels beat raw
# AX role strings for a language model. Fallthrough uses AXRoleDescription.
_FRIENDLY_FIELDS: dict[tuple[str, str | None], str] = {
    ("AXTextField", "AXSearchField"): "a search box",
    ("AXTextField", None): "a single-line text field",
    ("AXTextArea", None): "a multi-line text area (message/doc composer)",
    ("AXComboBox", None): "a dropdown/combo box",
    ("AXWebArea", None): "a web page input",
    ("AXList", None): "a list input",
    ("AXTable", None): "a table/grid input",
    ("AXMenuButton", None): "a menu/button",
}

# bundle_id → field description override. Some apps' AX trees are too sparse
# (or too generic — Electron apps report AXWebArea everywhere) for the role
# map to mean anything; for these, the app identity IS the semantic signal.
# The window title (often filename + workspace) carries the rest.
_APP_FIELD_HINTS: dict[str, str] = {
    "com.microsoft.VSCode": "a source-code editor (the window title names the open file)",
    "com.todesktop.230313mzl4w4u92": "a source-code editor (Cursor)",
    "com.mitchellh.ghostty": "a terminal emulator",
    "com.apple.Terminal": "a terminal emulator",
    "com.googlecode.iterm2": "a terminal emulator",
    "com.tinyspeck.slackmacgap": "a chat application (Slack)",
    "com.apple.MobileSMS": "the Messages app (chat composer)",
    "com.readdle.SparkDesktop": "an email client",
    "com.apple.mail": "an email client (Apple Mail)",
}


def _ax_value(element, attribute):
    """Read one AX attribute; return its value or None on any failure."""
    try:
        err, value = AX.AXUIElementCopyAttributeValue(element, attribute, None)
    except Exception:
        return None
    if err != 0:
        return None
    return value


def _ax_range(element, attribute):
    """Read a CFRange-typed attribute (e.g. AXSelectedTextRange) as (loc, len)."""
    value = _ax_value(element, attribute)
    if value is None:
        return None
    try:
        ok, rng = AX.AXValueGetValue(value, AX.kAXValueCFRangeType, None)
        return rng if ok else None
    except Exception:
        return None


def _ax_frame(element):
    """Read an element's screen frame as (x, y, w, h), or None."""
    value = _ax_value(element, _FRAME_ATTR)
    if value is None:
        return None
    try:
        ok, rect = AX.AXValueGetValue(value, AX.kAXValueCGRectType, None)
        if not ok:
            return None
        # PyObjC returns CGRect as ((origin), (size)) tuples.
        (x, y), (w, h) = rect
        return (float(x), float(y), float(w), float(h))
    except Exception:
        return None


def _clean_screen(text: str) -> str:
    """Squash a terminal screen buffer: trim trailing whitespace per line and
    drop blank lines (nvim '~' padding etc.), keeping layout roughly intact."""
    lines = [line.rstrip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line.strip())


def _slice_around_cursor(text: str, cursor) -> str:
    """Cursor-centered slice when the position is known; else keep the tail."""
    if cursor and cursor[0] > 0:
        loc = cursor[0]
        return text[max(0, loc - _CURSOR_BEFORE):loc + _CURSOR_AFTER]
    return text[-_TAIL_CAP:]


def _nearby_labels(window_el, field_frame) -> list[str]:
    """Best-effort: AXStaticText values whose frames sit in the field's
    horizontal band and just above/around it (field labels, adjacent headings).
    Bounded by element budget; never raises."""
    if window_el is None or field_frame is None:
        return []
    fx, fy, fw, fh = field_frame
    labels: list[str] = []
    stack = [window_el]
    visited = 0
    while stack and visited < _LABEL_BUDGET and len(labels) < _LABEL_CAP:
        el = stack.pop()
        visited += 1
        try:
            if _ax_value(el, AX.kAXRoleAttribute) == "AXStaticText":
                value = _ax_value(el, AX.kAXValueAttribute)
                frame = _ax_frame(el)
                if value and frame:
                    x, y, w, h = frame
                    text = str(value).strip()
                    horiz_overlap = x < fx + fw and x + w > fx
                    # label sits above or beside the field, within ~40px
                    if text and horiz_overlap and fy - 40 <= y <= fy + fh + 10:
                        labels.append(text[:120])
            children = _ax_value(el, AX.kAXChildrenAttribute)
            if children:
                stack.extend(children)
        except Exception:
            continue
    return labels


def capture_context(include_field_text: bool = True) -> dict | None:
    """Snapshot the active app + focused field. Returns a small dict or None.

    Shape (any field may be absent/empty on failure)::

        {"app", "bundle_id", "window_title", "field_role", "secure", "field_text"}

    Defensive throughout: any error yields a partial dict (or None if even the
    frontmost app can't be read). Never raises.
    """
    try:
        app = NSWorkspace.sharedWorkspace().frontmostApplication()
    except Exception as e:
        print(f"[ctx] frontmost app unavailable: {e}", file=sys.stderr)
        return None
    if app is None:
        return None

    ctx: dict = {
        "app": app.localizedName() or "",
        "bundle_id": app.bundleIdentifier() or "",
        "window_title": "",
        "field_role": "",
        "field_subrole": "",
        "field_description": "",   # AXRoleDescription (human string)
        "help": "",                 # AXHelp — app-provided field hint
        "placeholder": "",
        "identifier": "",
        "secure": False,
        "field_text": "",
        "selected_text": "",        # user's current selection, if any
        "doc": "",                  # AXDocument (file path/URL) when exposed
        "char_count": 0,            # AXNumberOfCharacters
        "is_terminal": False,       # field text is a screen buffer, not a document
        "nearby_labels": [],        # adjacent AXStaticText (field labels etc.)
    }

    try:
        pid = app.processIdentifier()
        ax_app = AX.AXUIElementCreateApplication(pid)
    except Exception:
        return ctx  # app name/bundle still useful even without AX

    # Focused window title (best-effort).
    window = _ax_value(ax_app, AX.kAXFocusedWindowAttribute)
    if window is not None:
        title = _ax_value(window, AX.kAXTitleAttribute)
        if title:
            ctx["window_title"] = str(title)

    # Focused UI element → role + value. Some apps (terminals, Java, Electron)
    # withhold their AX tree until AXManualAccessibility is set — poke it once
    # and retry before giving up.
    element = _ax_value(ax_app, AX.kAXFocusedUIElementAttribute)
    if element is None:
        try:
            AX.AXUIElementSetAttributeValue(ax_app, "AXManualAccessibility", True)
        except Exception:
            pass
        element = _ax_value(ax_app, AX.kAXFocusedUIElementAttribute)
    if element is None:
        return ctx

    # Straight string attributes → ctx keys.
    for attr, key in ((AX.kAXRoleAttribute, "field_role"),
                      (AX.kAXSubroleAttribute, "field_subrole"),
                      (AX.kAXRoleDescriptionAttribute, "field_description"),
                      (AX.kAXHelpAttribute, "help"),
                      (AX.kAXPlaceholderValueAttribute, "placeholder"),
                      (AX.kAXIdentifierAttribute, "identifier")):
        value = _ax_value(element, attr)
        if value:
            ctx[key] = str(value)

    if ctx["field_role"] == _SECURE_ROLE:
        ctx["secure"] = True
        return ctx  # never read a password field's value

    # Document path (TextEdit, Pages, … expose it on the element or window).
    for candidate in (element, window):
        doc = _ax_value(candidate, AX.kAXDocumentAttribute) if candidate else None
        if doc:
            ctx["doc"] = str(doc)
            break

    char_count = _ax_value(element, AX.kAXNumberOfCharactersAttribute)
    if char_count:
        try:
            ctx["char_count"] = int(char_count)
        except (TypeError, ValueError):
            pass

    if include_field_text:
        value = _ax_value(element, AX.kAXValueAttribute)
        if value:
            text = str(value)
            if ctx["bundle_id"] in _TERMINAL_BUNDLES:
                # Screen buffer, not a document: no usable cursor. Hand over
                # the whole (cleaned) viewport and let the model read it —
                # nvim/vim status rulers etc. carry the cursor's file position.
                ctx["is_terminal"] = True
                ctx["field_text"] = _clean_screen(text)[-_SCREEN_CAP:]
            else:
                if len(text) > _FIELD_TEXT_CAP:
                    text = text[:_FIELD_TEXT_CAP]
                cursor = _ax_range(element, AX.kAXSelectedTextRangeAttribute)
                ctx["field_text"] = _slice_around_cursor(text, cursor)
        selected = _ax_value(element, AX.kAXSelectedTextAttribute)
        if selected:
            ctx["selected_text"] = str(selected)[-_TAIL_CAP:]
        ctx["nearby_labels"] = _nearby_labels(window, _ax_frame(element))

    return ctx


def describe_field(ctx: dict) -> str:
    """Semantic description of the focused field. App-specific hints win
    (Electron apps report generic AXWebArea everywhere); then the role map;
    then the OS's own AXRoleDescription."""
    hint = _APP_FIELD_HINTS.get(ctx.get("bundle_id", ""))
    if hint:
        return hint
    key = (ctx.get("field_role", ""), ctx.get("field_subrole") or None)
    if key in _FRIENDLY_FIELDS:
        return _FRIENDLY_FIELDS[key]
    # Custom/Electron roles: AXRoleDescription is the OS's own human string.
    if ctx.get("field_description"):
        return f"a {ctx['field_description']}"
    if ctx.get("field_role"):
        return f"a {ctx['field_role']} element"
    return ""


def format_block(ctx: dict | None, include_nearby_text: bool = True) -> str:
    """Render a captured context dict as an injectable prompt block.

    include_nearby_text=False drops the field's existing text — the light
    variant for the transcription pass (nearby text is noise there, signal in
    the cleanup pass). Empty string if ctx is None/empty.
    """
    if not ctx:
        return ""

    lines = ["[Active context]"]
    app = ctx.get("app") or ""
    if app:
        lines.append(f"App: {app}")
    if ctx.get("window_title"):
        lines.append(f"Window: {ctx['window_title']}")

    if ctx.get("secure"):
        lines.append("The user is typing into a password field. "
                     "Do not expect or request any nearby text.")
        return "\n".join(lines)

    field = describe_field(ctx)
    field_text = ctx.get("field_text") or ""
    if field:
        lines.append(f"The user is typing into {field}.")
    if ctx.get("help"):
        lines.append(f"App describes the field as: \"{ctx['help']}\"")
    if ctx.get("placeholder"):
        lines.append(f'Field placeholder: "{ctx["placeholder"]}"')
    labels = [l for l in ctx.get("nearby_labels") or [] if l]
    if labels:
        lines.append("Adjacent labels/headings: " + " | ".join(labels))
    if ctx.get("doc"):
        lines.append(f"Document: {ctx['doc']}")
    if ctx.get("char_count"):
        lines.append(f"Field contains {ctx['char_count']} characters total.")
    if ctx.get("selected_text"):
        lines.append("The user has selected this text:")
        lines.append(f'"""{ctx["selected_text"]}"""')
    if field_text and include_nearby_text:
        if ctx.get("is_terminal"):
            lines.append(
                "Terminal screen contents (visible viewport; the cursor is "
                "somewhere in it — an editor's status/ruler line may show "
                "its file position):"
            )
        else:
            lines.append("Text already in the field (cursor usually at the end):")
        lines.append(f'"""{field_text}"""')

    if len(lines) == 1:  # nothing beyond the header — not worth injecting
        return ""
    return "\n".join(lines)