#!/usr/bin/env python3
"""Dump everything the Accessibility API exposes about the focused UI element.

Usage: focus a text field in any app, then run:

    uv run python tools/ax_probe.py [--watch SECONDS]

--watch re-polls a few times per second so you can click around and see which
attributes each app populates (great for checking whether placeholder/label/
identifier carry useful signal in Electron apps, browsers, etc.).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import ApplicationServices as AX  # noqa: E402
from AppKit import NSWorkspace  # noqa: E402

from wispy import context  # noqa: E402


def dump(pid: int) -> None:
    app_el = AX.AXUIElementCreateApplication(pid)

    def val(el, attr):
        try:
            err, v = AX.AXUIElementCopyAttributeValue(el, attr, None)
            return v if err == 0 else None
        except Exception:
            return None

    window = val(app_el, AX.kAXFocusedWindowAttribute)
    el = val(app_el, AX.kAXFocusedUIElementAttribute)

    print(f"window title : {val(window, AX.kAXTitleAttribute) if window else None!r}")
    if el is None:
        print("focused element: <none>")
        return

    for name in ("AXRole", "AXSubrole", "AXRoleDescription", "AXTitle",
                 "AXDescription", "AXHelp", "AXPlaceholderValue",
                 "AXIdentifier", "AXSelectedText", "AXNumberOfCharacters",
                 "AXValue"):
        v = val(el, {"AXRole": AX.kAXRoleAttribute,
                     "AXSubrole": AX.kAXSubroleAttribute,
                     "AXRoleDescription": AX.kAXRoleDescriptionAttribute,
                     "AXTitle": AX.kAXTitleAttribute,
                     "AXDescription": AX.kAXDescriptionAttribute,
                     "AXHelp": AX.kAXHelpAttribute,
                     "AXPlaceholderValue": AX.kAXPlaceholderValueAttribute,
                     "AXIdentifier": AX.kAXIdentifierAttribute,
                     "AXSelectedText": AX.kAXSelectedTextAttribute,
                     "AXNumberOfCharacters": AX.kAXNumberOfCharactersAttribute,
                     "AXValue": AX.kAXValueAttribute}[name])
        if name == "AXValue" and v is not None:
            v = repr(str(v))[:120]
        print(f"{name:18}: {v!r}")

    # Parent chain helps identify containers (e.g. AXScrollArea inside AXWindow)
    parent = val(el, AX.kAXParentAttribute)
    chain = []
    for _ in range(5):
        if parent is None:
            break
        role = val(parent, AX.kAXRoleAttribute)
        sub = val(parent, AX.kAXSubroleAttribute)
        chain.append(f"{role}/{sub}" if sub else str(role))
        parent = val(parent, AX.kAXParentAttribute)
    print(f"{'parent chain':18}: {' <- '.join(chain) or '<none>'}")

    ctx = context.capture_context()
    print("\n--- wispy context block ---")
    print(context.format_block(ctx) or "(empty)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--watch", type=float, default=0,
                    help="re-poll for N seconds (click between fields)")
    args = ap.parse_args()

    app = NSWorkspace.sharedWorkspace().frontmostApplication()
    if app is None:
        sys.exit("No frontmost app")
    pid = app.processIdentifier()
    print(f"frontmost: {app.localizedName()} ({app.bundleIdentifier()})\n")

    if args.watch <= 0:
        dump(pid)
        return

    last = None
    deadline = time.monotonic() + args.watch
    while time.monotonic() < deadline:
        el = None
        try:
            app_el = AX.AXUIElementCreateApplication(pid)
            err, el = AX.AXUIElementCopyAttributeValue(
                app_el, AX.kAXFocusedUIElementAttribute, None)
            if err != 0:
                el = None
        except Exception:
            el = None
        marker = id(el)
        if marker != last:
            last = marker
            print(f"\n=== {time.strftime('%H:%M:%S')} ===")
            dump(pid)
        time.sleep(0.25)


if __name__ == "__main__":
    main()