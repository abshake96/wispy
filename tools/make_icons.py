"""Generate wispy's menu-bar icons as thresholded (binary) PNGs.

Source art: the 24x24 pixel skull (design/skull.svg). Every pixel is run
through a threshold filter: above threshold → fully opaque white, below →
fully transparent. The menubar app loads these as *template* images
(rumps template=True), so macOS renders them in the correct menu-bar color
(white on dark mode, black on light) automatically.

Variants (same skull, state distinguished by shape, not color):
  idle        — the skull
  recording   — skull + solid dot, top right
  transcribing— skull + three dots carved into the forehead
  error       — skull + X eyes
  setup       — skull + "!" carved into the forehead

Output: src/wispy/icons/<state>.png (24x24 RGBA).

Usage: uv run python tools/make_icons.py
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "src" / "wispy" / "icons"
N = 24
THRESHOLD = 128  # grayscale threshold: above → white opaque, below → transparent

# --- Base skull grid (from design/skull.svg), B=background W=skull --------

_ROWS = [
    "B" * 24, "B" * 24, "B" * 24, "B" * 24,
    "B" * 8 + "W" * 8 + "B" * 8,
    "B" * 7 + "W" * 11 + "B" * 6,
    "B" * 5 + "W" * 13 + "B" * 6,
    "B" * 4 + "W" * 16 + "B" * 4,
    "B" * 4 + "W" * 16 + "B" * 4,
    "B" * 3 + "W" * 18 + "B" * 3,
    "B" * 3 + "W" * 18 + "B" * 3,
    "B" * 2 + "W" * 20 + "B" * 2,
    # big 5x5 eye sockets: x5-9 and x14-18, y12-16
    "B" * 2 + "W" * 3 + "B" * 5 + "W" * 4 + "B" * 5 + "W" * 3 + "B" * 2,
    "B" * 2 + "W" * 3 + "B" * 5 + "W" * 4 + "B" * 5 + "W" * 3 + "B" * 2,
    "B" * 2 + "W" * 3 + "B" * 5 + "W" * 4 + "B" * 5 + "W" * 3 + "B" * 2,
    "B" * 2 + "W" * 3 + "B" * 5 + "W" * 4 + "B" * 5 + "W" * 3 + "B" * 2,
    "B" * 2 + "W" * 3 + "B" * 5 + "W" * 4 + "B" * 5 + "W" * 3 + "B" * 2,
    "B" * 3 + "W" * 18 + "B" * 3,
    "B" * 3 + "W" * 18 + "B" * 3,
    "B" * 4 + "W" * 16 + "B" * 4,
    "B" * 5 + "W" * 14 + "B" * 5,
    "B" * 5 + "W" * 14 + "B" * 5,
    "B" * 5 + "WWBWWBWWBWWBWW" + "B" * 5,
    "B" * 5 + "WWBWWBWWBWWBWW" + "B" * 5,
]
assert len(_ROWS) == N and all(len(r) == N for r in _ROWS)

# Symmetrize (left half mirrored onto right), then threshold to a mask:
# True = opaque white pixel, False = transparent.
_MASK = [[c == "W" for c in r[:12]] for r in _ROWS]
_MASK = [row + row[::-1] for row in _MASK]


def _blank():
    return [[False] * N for _ in range(N)]


def _fill(mask, x0, y0, w, h, value=True):
    for y in range(y0, y0 + h):
        for x in range(x0, x0 + w):
            if 0 <= x < N and 0 <= y < N:
                mask[y][x] = value


def _mirror_x(mask):
    """Copy the left half's changes onto the right (for symmetric detail)."""
    for row in mask:
        for x in range(12):
            row[N - 1 - x] = row[x]


# --- Variants ---------------------------------------------------------------

def _idle():
    return [row[:] for row in _MASK]


def _recording():
    m = _idle()
    _fill(m, 18, 1, 4, 4)  # solid dot, top right
    return m


def _transcribing():
    m = _idle()
    # three dots carved out of the forehead (transparent holes in white)
    _fill(m, 7, 6, 2, 2, False)
    _fill(m, 11, 6, 2, 2, False)
    _fill(m, 15, 6, 2, 2, False)
    return m


# Explicit 5x5 X-eye pattern: bold 2px corners, 1px crossing — reads as an
# X at 18px where thin diagonals blur away.
_X_EYE = (
    "XX.XX",
    ".X.X.",
    "..X..",
    ".X.X.",
    "XX.XX",
)


def _error():
    m = _idle()
    # X eyes inside the 5x5 sockets (left: x5-9, y12-16), then mirror.
    for dy, row in enumerate(_X_EYE):
        for dx, c in enumerate(row):
            if c == "X":
                m[12 + dy][5 + dx] = True
    _mirror_x(m)
    return m


def _setup():
    m = _idle()
    # "!" carved into the forehead: vertical bar + dot
    _fill(m, 11, 5, 2, 4, False)
    _fill(m, 11, 10, 2, 1, False)
    return m


VARIANTS = {
    "idle": _idle,
    "recording": _recording,
    "transcribing": _transcribing,
    "error": _error,
    "setup": _setup,
}

# --- Minimal PNG writer (RGBA, no dependencies) ------------------------------

def _chunk(tag: bytes, data: bytes) -> bytes:
    return (struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))


def write_png(mask, path: Path, scale: int = 1) -> None:
    width = height = N * scale
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter: none
        for x in range(width):
            opaque = mask[y // scale][x // scale]
            # Threshold filter result: white opaque, or fully transparent.
            raw += b"\xff\xff\xff\xff" if opaque else b"\x00\x00\x00\x00"
    png = (b"\x89PNG\r\n\x1a\n"
           + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
           + _chunk(b"IDAT", zlib.compress(bytes(raw), 9))
           + _chunk(b"IEND", b""))
    path.write_bytes(png)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, builder in VARIANTS.items():
        mask = builder()
        write_png(mask, OUT_DIR / f"{name}.png", scale=1)
        # ASCII preview
        print(f"--- {name} ---")
        for row in mask:
            print("".join("██" if c else "  " for c in row))
        print()
    print(f"wrote {len(VARIANTS)} icons to {OUT_DIR}")


if __name__ == "__main__":
    main()