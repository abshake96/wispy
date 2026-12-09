"""Generate wispy's menu-bar icons from the portfolio pixel-art set.

Source art lives in design/icons-src/ (vendored from the portfolio project:
mic, robot, brain, bug, gear). Each state maps to one icon; the generator
thresholds its alpha to binary (white-on-transparent), scales it to a common
~20px footprint, and centers it on a 24x24 canvas. The menubar app loads the
results as *template* images (rumps template=True), so macOS renders them in
the correct menu-bar color (white on dark mode, black on light) automatically.

States (same treatment, distinct shapes):
  idle         → robot   (AI assistant on standby)
  recording    → mic     (capturing your voice)
  transcribing → brain   (AI processing the words)
  error        → bug     (something broke)
  setup        → gear    (configuration / oMLX setup)

Output: src/wispy/icons/<state>.png (24x24 RGBA, binary alpha).

Usage: uv run python tools/make_icons.py
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "design" / "icons-src"
OUT_DIR = ROOT / "src" / "wispy" / "icons"

CANVAS = 24          # output canvas (matches menu-bar icon convention + tests)
TARGET = 20          # largest dimension of the scaled source icon
THRESHOLD = 128      # alpha threshold: above → opaque white, below → transparent

# state name → source icon (file stem in design/icons-src/)
STATES = {
    "idle": "robot",
    "recording": "mic",
    "transcribing": "brain",
    "error": "bug",
    "setup": "gear",
}


# --- Minimal PNG reader (RGBA8, no dependencies) ----------------------------

def _read_png(path: Path):
    """Decode an 8-bit RGBA PNG into (width, height, rows-of-RGBA-bytes)."""
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{path}: not a PNG"
    pos, idat = 8, b""
    width = height = None
    while pos < len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        tag = data[pos + 4:pos + 8]
        if tag == b"IHDR":
            width, height, bitdepth, colortype = struct.unpack(
                ">IIBB", data[pos + 8:pos + 18])
            assert bitdepth == 8 and colortype == 6, \
                f"{path}: need 8-bit RGBA, got depth={bitdepth} type={colortype}"
        elif tag == b"IDAT":
            idat += data[pos + 8:pos + 8 + length]
        elif tag == b"IEND":
            break
        pos += 12 + length

    raw = zlib.decompress(idat)
    bpp = 4
    stride = width * bpp
    rows = []
    prev = bytearray(stride)
    p = 0
    for _ in range(height):
        ft = raw[p]; p += 1
        line = bytearray(raw[p:p + stride]); p += stride
        if ft == 1:      # Sub
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 255
        elif ft == 2:    # Up
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 255
        elif ft == 3:    # Average
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + (left + prev[i]) // 2) & 255
        elif ft == 4:    # Paeth
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                pp = a + b - c
                pa, pb, pc = abs(pp - a), abs(pp - b), abs(pp - c)
                pred = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pred) & 255
        rows.append(line)
        prev = line
    return width, height, rows


def _load_mask(path: Path) -> tuple[int, int, list[list[bool]]]:
    """Threshold a PNG's alpha into a boolean mask (True = opaque)."""
    w, h, rows = _read_png(path)
    return w, h, [[row[x * 4 + 3] > THRESHOLD for x in range(w)] for row in rows]


# --- Scale + center onto the canvas -----------------------------------------

def _scale_nearest(mask, w, h, target):
    """Nearest-neighbor scale so the larger dimension == target."""
    f = target / max(w, h)
    nw, nh = max(1, round(w * f)), max(1, round(h * f))
    out = []
    for y in range(nh):
        sy = min(h - 1, int((y + 0.5) * h / nh))
        out.append([mask[sy][min(w - 1, int((x + 0.5) * w / nw))] for x in range(nw)])
    return out, nw, nh


def _center(mask, nw, nh, canvas=CANVAS):
    ox, oy = (canvas - nw) // 2, (canvas - nh) // 2
    out = [[False] * canvas for _ in range(canvas)]
    for y in range(nh):
        for x in range(nw):
            out[oy + y][ox + x] = mask[y][x]
    return out


def build_state(icon_stem: str) -> list[list[bool]]:
    w, h, mask = _load_mask(SRC_DIR / f"{icon_stem}.png")
    scaled, nw, nh = _scale_nearest(mask, w, h, TARGET)
    return _center(scaled, nw, nh)


# --- Minimal PNG writer (RGBA, no dependencies) ------------------------------

def _chunk(tag: bytes, data: bytes) -> bytes:
    return (struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))


def write_png(mask, path: Path) -> None:
    width = height = len(mask)
    raw = bytearray()
    for row in mask:
        raw.append(0)  # filter: none
        for opaque in row:
            # Threshold filter result: white opaque, or fully transparent.
            raw += b"\xff\xff\xff\xff" if opaque else b"\x00\x00\x00\x00"
    png = (b"\x89PNG\r\n\x1a\n"
           + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
           + _chunk(b"IDAT", zlib.compress(bytes(raw), 9))
           + _chunk(b"IEND", b""))
    path.write_bytes(png)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for state, stem in STATES.items():
        mask = build_state(stem)
        write_png(mask, OUT_DIR / f"{state}.png")
        print(f"--- {state} ({stem}) ---")
        for row in mask:
            print("".join("██" if c else "··" for c in row))
        print()
    print(f"wrote {len(STATES)} icons to {OUT_DIR}")


if __name__ == "__main__":
    main()