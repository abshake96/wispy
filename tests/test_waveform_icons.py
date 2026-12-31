"""Waveform frame assets, colors, and template-mode tests."""

from __future__ import annotations

import struct
import zlib

from wispy import menubar


def _pixels(path):
    """Decode the generator's filter-0, 22x24 RGBA PNGs."""
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{path}: not a PNG"
    pos, idat = 8, b""
    while pos < len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        tag = data[pos + 4:pos + 8]
        if tag == b"IHDR":
            width, height = struct.unpack(">II", data[pos + 8:pos + 16])
            assert (width, height) == (22, 24), path
        elif tag == b"IDAT":
            idat += data[pos + 8:pos + 8 + length]
        elif tag == b"IEND":
            break
        pos += 12 + length
    raw = zlib.decompress(idat)
    stride = 1 + width * 4
    pixels = []
    for y in range(height):
        assert raw[y * stride] == 0, f"{path}: expected filter 0"
        row = raw[y * stride + 1:(y + 1) * stride]
        for x in range(width):
            pixels.append(row[x * 4:(x + 1) * 4])
    return pixels


def test_waveform_frame_sets():
    expected = {"idle": 1, "recording": 12, "transcribing": 12,
                "error": 1, "setup": 1}
    assert menubar.FRAME_COUNTS == expected
    assert menubar.FRAME_STRIDES["idle"] == 1
    assert menubar.FRAME_STRIDES["transcribing"] == 2
    assert menubar.TICK_INTERVAL_S == 0.2
    assert menubar.WAVEFORM_TICK_INTERVAL_S == 0.1
    for state in ("idle", "recording", "transcribing"):
        paths = list(menubar.ICON_DIR.glob(f"{state}_*.png"))
        assert len(paths) == expected[state], state
        for index in range(expected[state]):
            path = menubar.ICON_DIR / f"{state}_{index}.png"
            assert path.exists(), path
            _pixels(path)
    # Error and setup intentionally retain their static fallback icons.
    assert menubar._frame_path("error", 0) == menubar.ICON_DIR / "error.png"
    assert menubar._frame_path("setup", 0) == menubar.ICON_DIR / "setup.png"


def test_waveform_colors_and_templates():
    assert menubar.TEMPLATE_BY_STATE == {
        "idle": True,
        "recording": False,
        "transcribing": False,
        "error": True,
        "setup": True,
    }
    white = b"\xff\xff\xff\xff"
    red = b"\xff\x00\x00\xff"
    yellow = b"\xff\xc8\x00\xff"
    transparent = b"\x00\x00\x00\x00"
    for state, color in (("idle", white), ("recording", red),
                         ("transcribing", yellow)):
        for index in range(menubar.FRAME_COUNTS[state]):
            path = menubar.ICON_DIR / f"{state}_{index}.png"
            pixels = _pixels(path)
            assert all(px == transparent or px[:3] == color[:3] for px in pixels), path.name
            assert any(px[3] == 255 for px in pixels), path.name
            assert any(0 < px[3] < 255 for px in pixels), path.name
            # Thin waveform strokes, not large filled shapes.
            assert sum(px[3] > 0 for px in pixels) < 300, path.name
