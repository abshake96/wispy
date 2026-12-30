"""Spline editor and JSON-to-PNG generator contract tests."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _generator():
    spec = importlib.util.spec_from_file_location(
        "make_waveform_icons", ROOT / "tools" / "make_waveform_icons.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_editor_is_offline_and_has_drag_and_json_controls():
    text = (ROOT / "tools" / "waveform_editor.html").read_text()
    assert "pointerdown" in text
    assert "catmullRom" in text
    assert "Export JSON" in text
    assert "Apply JSON" in text
    assert "http://" not in text
    assert "https://" not in text


def test_default_json_matches_generator():
    data = json.loads((ROOT / "tools" / "waveform_spline.json").read_text())
    module = _generator()
    assert module.SUPERSAMPLE == 16
    assert module.DEFAULT_STROKE == 3
    assert data["canvas"] == module.CANVAS
    assert data["stroke"] == module.DEFAULT_STROKE
    assert [(point["x"], point["y"]) for point in data["points"]] == module.DEFAULT_SPLINE["points"]


def test_busy_states_share_phase_with_double_transcription_resolution():
    module = _generator()
    points = module.DEFAULT_SPLINE["points"]
    recording = module.SPECS["recording"]
    transcribing = module.SPECS["transcribing"]
    assert recording[0] == module.RECORDING_FRAMES
    assert transcribing[0] == module.TRANSCRIBING_FRAMES == 2 * module.RECORDING_FRAMES
    assert recording[1] == transcribing[1] == module.BUSY_AMPLITUDE
    assert recording[3] == transcribing[3] == module.BUSY_DIRECTION
    for index in range(recording[0]):
        recording_points = module._animated_points(
            points, index, recording[0], recording[1], recording[3]
        )
        transcribing_points = module._animated_points(
            points, index * 2, transcribing[0], transcribing[1], transcribing[3]
        )
        assert recording_points == transcribing_points
        assert module._wave_frame(recording_points, 3) == module._wave_frame(
            transcribing_points, 3
        )


def test_editor_json_generates_static_idle_and_busy_frames(tmp_path):
    module = _generator()
    spline_path = tmp_path / "spline.json"
    spline_path.write_text(json.dumps({
        "canvas": 24,
        "stroke": 2,
        "points": [
            {"x": 2, "y": 4}, {"x": 8, "y": 20}, {"x": 14, "y": 4},
            {"x": 20, "y": 20}, {"x": 22, "y": 4},
        ],
    }))
    spline = module.load_spline(spline_path)
    out_dir = tmp_path / "icons"
    count = module.generate_frames(spline, out_dir)
    assert count == 19
    assert len(list(out_dir.glob("*.png"))) == 19
    assert (out_dir / "idle_0.png").exists()
    assert not (out_dir / "idle_1.png").exists()
    assert (out_dir / "recording_5.png").exists()
    assert (out_dir / "transcribing_11.png").exists()
