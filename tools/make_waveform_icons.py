"""Generate a static W idle and animated waveform frames for Wispy.

The generator uses a Catmull–Rom spline through editable control points on a
24x24 spline canvas. Waveform frames use a 4-pixel stroke, rendered at 16×
supersampling and downsampled to anti-aliased RGBA, then cropped by one pixel
per side to a 22x24 output for a narrower menu-bar icon. A 4-pixel upward
offset is applied after animation to center the W vertically.
Idle is static for low power use. Recording and transcribing share a 12-frame
phase in either direction; recording animates at 10 fps and transcribing at
5 fps in a separate waveform timer. Error and setup keep static fallback icons
from tools/make_icons.py.

Usage:
  uv run python tools/make_waveform_icons.py
  uv run python tools/make_waveform_icons.py --spline tools/waveform_spline.json

The optional JSON file uses the same schema exported by waveform_editor.html:
{"canvas": 24, "stroke": 3, "points": [{"x": 2, "y": 5}, ...]}
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "src" / "wispy" / "icons"
CANVAS = 24
SIDE_CROP = 1
OUTPUT_WIDTH = CANVAS - 2 * SIDE_CROP
OUTPUT_HEIGHT = CANVAS
SUPERSAMPLE = 16
DEFAULT_STROKE = 4
VERTICAL_OFFSET = -4
WHITE = (255, 255, 255)
RED = (255, 0, 0)
YELLOW = (255, 200, 0)

# Both busy states use the same phase in either handoff direction.
BUSY_FRAMES = 12
BUSY_AMPLITUDE = 2.0
BUSY_DIRECTION = 1

DEFAULT_SPLINE = {
    "canvas": CANVAS,
    "stroke": DEFAULT_STROKE,
    "points": [
        (1.1835451244813278, 9.659362033195022),
        (2.917920124481328, 8.681794605809129),
        (6.574170124481328, 17.920059647302903),
        (11.556535269709544, 11.770293049792532),
        (16.40158195020747, 20.30290456431535),
        (20.225687240663902, 10.008298755186722),
        (22, 12),
    ],
}

# state → (frame count, animation amplitude, color, phase direction)
SPECS = {
    "idle": (1, 0.0, WHITE, 1),
    "recording": (BUSY_FRAMES, BUSY_AMPLITUDE, RED, BUSY_DIRECTION),
    "transcribing": (BUSY_FRAMES, BUSY_AMPLITUDE, YELLOW, BUSY_DIRECTION),
}


def _chunk(tag: bytes, data: bytes) -> bytes:
    return (struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))


def write_png(alpha: list[list[int]], path: Path,
              color: tuple[int, int, int]) -> None:
    """Write rectangular RGBA pixels with per-pixel alpha coverage."""
    height = len(alpha)
    width = len(alpha[0]) if height else 0
    raw = bytearray()
    for row in alpha:
        raw.append(0)  # filter: none
        for coverage in row:
            if coverage:
                raw += bytes((*color, coverage))
            else:
                raw += b"\x00\x00\x00\x00"
    png = (b"\x89PNG\r\n\x1a\n"
           + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
           + _chunk(b"IDAT", zlib.compress(bytes(raw), 9))
           + _chunk(b"IEND", b""))
    path.write_bytes(png)


def _draw_line(mask: list[list[bool]], x0: int, y0: int,
               x1: int, y1: int, stroke: int = 4,
               canvas_size: int = CANVAS) -> None:
    """Draw a vertical Bresenham stroke between two spline points."""
    dx = abs(x1 - x0)
    sx = 1 if x0 < x1 else -1
    dy = -abs(y1 - y0)
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    while True:
        if 0 <= x0 < canvas_size:
            for offset in range(stroke):
                y = y0 + offset
                if 0 <= y < canvas_size:
                    mask[y][x0] = True
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


def _catmull_value(p0: float, p1: float, p2: float, p3: float,
                   t: float) -> float:
    return 0.5 * (
        2 * p1
        + (-p0 + p2) * t
        + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
        + (-p0 + 3 * p1 - 3 * p2 + p3) * t * t * t
    )


def _catmull_rom(points: list[tuple[float, float]],
                 samples_per_segment: int = 12) -> list[tuple[float, float]]:
    """Sample a smooth spline through the control points."""
    if len(points) < 2:
        return list(points)
    extended = [points[0], *points, points[-1]]
    result: list[tuple[float, float]] = []
    for i in range(1, len(extended) - 2):
        p0, p1, p2, p3 = extended[i - 1], extended[i], extended[i + 1], extended[i + 2]
        for step in range(samples_per_segment):
            t = step / samples_per_segment
            x = _catmull_value(p0[0], p1[0], p2[0], p3[0], t)
            y = _catmull_value(p0[1], p1[1], p2[1], p3[1], t)
            result.append((x, y))
    result.append(points[-1])
    return result


def _animated_points(points: list[tuple[float, float]], index: int,
                     frames: int, amplitude: float,
                     direction: int) -> list[tuple[float, float]]:
    if frames <= 1 or amplitude <= 0:
        return list(points)
    phase = direction * math.tau * index / frames
    return [
        (x, min(CANVAS - 3, max(3, y + amplitude * (
            math.sin(phase + x * math.tau / CANVAS)
            - math.sin(x * math.tau / CANVAS)
        ))))
        for x, y in points
    ]


def _downsample(mask: list[list[bool]], factor: int) -> list[list[int]]:
    """Convert high-resolution coverage into anti-aliased alpha values."""
    output_size = len(mask) // factor
    result = []
    for y in range(output_size):
        row = []
        for x in range(output_size):
            opaque = sum(
                mask[y * factor + dy][x * factor + dx]
                for dy in range(factor)
                for dx in range(factor)
            )
            row.append(round(opaque * 255 / (factor * factor)))
        result.append(row)
    return result


def _wave_frame(points: list[tuple[float, float]], stroke: int) -> list[list[int]]:
    # Apply alignment after the animation clamp so every busy state shifts
    # uniformly instead of being clipped at the bottom of the canvas.
    samples = [(x, y + VERTICAL_OFFSET) for x, y in _catmull_rom(points)]
    high_size = CANVAS * SUPERSAMPLE
    raster = [
        (max(1, min(high_size - 2, round(x * SUPERSAMPLE))),
         max(1, min(high_size - 2, round(y * SUPERSAMPLE))))
        for x, y in samples
    ]
    mask = [[False] * high_size for _ in range(high_size)]
    for (x0, y0), (x1, y1) in zip(raster, raster[1:]):
        _draw_line(mask, x0, y0, x1, y1, stroke * SUPERSAMPLE, high_size)
    alpha = _downsample(mask, SUPERSAMPLE)
    return [row[SIDE_CROP:CANVAS - SIDE_CROP] for row in alpha]


def load_spline(path: Path) -> dict:
    """Load and validate the editor's JSON control-point schema."""
    data = json.loads(path.read_text())
    canvas = int(data.get("canvas", CANVAS))
    if canvas != CANVAS:
        raise ValueError(f"canvas must be {CANVAS}, got {canvas}")
    stroke = int(data.get("stroke", DEFAULT_STROKE))
    if not 1 <= stroke <= 4:
        raise ValueError("stroke must be between 1 and 4 pixels")
    raw_points = data.get("points")
    if not isinstance(raw_points, list) or len(raw_points) < 2:
        raise ValueError("points must contain at least two control points")
    points = []
    for point in raw_points:
        x, y = float(point["x"]), float(point["y"])
        if not (SIDE_CROP <= x <= CANVAS - SIDE_CROP - 1 and 0 <= y < CANVAS):
            raise ValueError(f"point outside cropped canvas: {(x, y)}")
        points.append((x, y))
    return {"canvas": canvas, "stroke": stroke, "points": points}


def generate_frames(spline: dict, out_dir: Path) -> int:
    """Generate all state frames from a spline and return the file count."""
    out_dir.mkdir(parents=True, exist_ok=True)
    points = [(float(x), float(y)) for x, y in spline["points"]]
    stroke = int(spline.get("stroke", DEFAULT_STROKE))
    count = 0
    for state, (frames, amplitude, color, direction) in SPECS.items():
        for index in range(frames):
            animated = _animated_points(points, index, frames, amplitude, direction)
            mask = _wave_frame(animated, stroke)
            write_png(mask, out_dir / f"{state}_{index}.png", color)
            count += 1
        print(f"{state}: {frames} waveform frames")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spline", type=Path,
                        help="JSON control points exported by waveform_editor.html")
    args = parser.parse_args()
    spline = load_spline(args.spline) if args.spline else DEFAULT_SPLINE
    count = generate_frames(spline, OUT_DIR)
    print(f"wrote {count} waveform frames to {OUT_DIR}")


if __name__ == "__main__":
    main()
