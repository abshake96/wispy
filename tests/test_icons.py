"""Every menubar state must have a generated icon."""

from __future__ import annotations

import struct


def test_all_states_have_icons():
    from wispy import menubar

    for state in (menubar.IDLE, menubar.RECORDING, menubar.TRANSCRIBING,
                  menubar.ERROR, menubar.SETUP):
        key = state[0]
        path = menubar.ICON_DIR / f"{key}.png"
        assert path.exists(), f"missing icon for state {key!r}"
        # valid PNG magic + IHDR
        data = path.read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        assert data[12:16] == b"IHDR"
        w, h = struct.unpack(">II", data[16:24])
        assert (w, h) == (24, 24)


def test_icons_are_thresholded_binary():
    """Static fallback icons are binary; waveform frames may be anti-aliased."""
    import zlib

    from wispy import menubar

    for path in sorted(menubar.ICON_DIR.glob("*.png")):
        if "_" in path.stem:
            continue  # waveform frames use anti-aliased alpha
        data = path.read_bytes()
        # parse single IDAT chunk
        pos = 8
        idat = b""
        while pos < len(data):
            length = struct.unpack(">I", data[pos:pos + 4])[0]
            tag = data[pos + 4:pos + 8]
            if tag == b"IDAT":
                idat += data[pos + 8:pos + 8 + length]
            pos += 12 + length
        raw = zlib.decompress(idat)
        # 24 scanlines: 1 filter byte + 24 px * 4 bytes
        for y in range(24):
            row = raw[y * 97 + 1:(y + 1) * 97]
            for x in range(24):
                px = row[x * 4:(x + 1) * 4]
                assert px in (b"\xff\xff\xff\xff", b"\xff\x00\x00\xff", b"\x00\x00\x00\x00"), \
                    f"{path.name} pixel ({x},{y}) not binary: {px!r}"