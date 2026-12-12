"""Tests for the record→finish flow in main.py (P1/P2 fixes).

Uses fakes for the recorder, menubar, and AX context — no mic, no pynput,
no Accessibility permissions needed.
"""

from __future__ import annotations

import queue

import numpy as np
import pytest

from wispy import main


class FakeRecorder:
    def __init__(self, samples):
        self._samples = samples
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True
        return self._samples


class FakeMenuBar:
    def __init__(self):
        self.calls = []

    def set_recording(self):
        self.calls.append("recording")

    def set_idle(self):
        self.calls.append("idle")

    def set_transcribing(self):
        self.calls.append("transcribing")

    def set_status(self, icon, msg):
        self.calls.append(("status", icon, msg))


@pytest.fixture
def flow(monkeypatch):
    """Reset main.py's module globals and hand back control doubles."""
    mb = FakeMenuBar()
    q: queue.Queue = queue.Queue()
    monkeypatch.setattr(main, "_menubar", mb)
    monkeypatch.setattr(main, "_job_q", q)
    monkeypatch.setattr(main, "_recorder", None)
    monkeypatch.setattr(main, "_recording", False)
    monkeypatch.setattr(main, "_cap_timer", None)
    monkeypatch.setattr(main, "_pending_context", None)
    return mb, q


def _speech(samples_per_s: float = 0.5, seconds: float = 1.0) -> np.ndarray:
    n = int(samples_per_s * main.SAMPLE_RATE * seconds)
    return np.full(n, 0.5, dtype=np.float32)


def test_cap_finishes_recording_instead_of_dropping_it(flow, monkeypatch):
    """P1 regression: hitting MAX_SECONDS must queue the audio and leave
    the icon in a non-wedged state — not discard it."""
    mb, q = flow
    rec = FakeRecorder(_speech())
    monkeypatch.setattr(main, "_recorder", rec)
    monkeypatch.setattr(main, "_recording", True)
    monkeypatch.setattr(main, "_pending_context", {"app": "Slack"})

    main._on_max_duration()

    assert rec.stopped
    assert q.qsize() == 1
    samples, ctx = q.get_nowait()
    assert ctx == {"app": "Slack"}
    assert mb.calls == ["transcribing"]
    # state is clean for the next dictation
    assert main._recording is False
    assert main._pending_context is None


def test_key_release_queues_speech(flow, monkeypatch):
    mb, q = flow
    rec = FakeRecorder(_speech())
    monkeypatch.setattr(main, "_recorder", rec)
    monkeypatch.setattr(main, "_recording", True)

    class Key:
        pass

    main._on_key_release(type("K", (), {})())  # not our key → no-op
    assert q.empty()
    assert main._recording is True

    # emulate our key: patch the comparison target
    monkeypatch.setattr(main, "PTT_KEY", None)
    main._on_key_release(None)
    assert q.qsize() == 1
    assert mb.calls == ["transcribing"]


def test_silence_is_skipped(flow, monkeypatch):
    mb, q = flow
    rec = FakeRecorder(np.full(1600, 0.0001, dtype=np.float32))  # below RMS gate
    monkeypatch.setattr(main, "_recorder", rec)
    monkeypatch.setattr(main, "_recording", True)

    main._finish_recording()

    assert q.empty()
    assert mb.calls == ["idle"]
    assert main._recording is False


def test_start_recording_opens_mic_before_context_capture(flow, monkeypatch):
    """P2 regression: the mic stream must be open BEFORE the (potentially
    slow) AX context capture runs."""
    mb, q = flow
    order = []

    class OrderedRecorder:
        def start(self):
            order.append("mic")

        def stop(self):
            return None

    monkeypatch.setattr(main.recorder, "Recorder", OrderedRecorder)
    monkeypatch.setattr(main.config, "context_enabled", lambda: True)

    def slow_capture():
        order.append("ax")
        return {"app": "Slack"}

    monkeypatch.setattr(main.context, "capture_context", slow_capture)

    try:
        main._start_recording()
    finally:
        if main._cap_timer is not None:
            main._cap_timer.cancel()

    assert order == ["mic", "ax"]
    assert main._recording is True
    assert mb.calls == ["recording"]

def test_paste_does_not_clobber_clipboard_when_save_fails(flow, monkeypatch):
    """If reading the clipboard fails, the restore step must be skipped —
    otherwise the user's real clipboard gets replaced with garbage."""
    calls = []

    class FakeClip:
        def paste(self):
            raise RuntimeError("pbpaste missing")

        def copy(self, text):
            calls.append(text)

    monkeypatch.setattr(main.pyperclip, "paste", FakeClip().paste, raising=False)
    monkeypatch.setattr(main.pyperclip, "copy", FakeClip().copy, raising=False)

    class FakeController:
        class _Pressed:
            def __enter__(self): return self
            def __exit__(self, *a): return False
        def pressed(self, key): return self._Pressed()
        def tap(self, key): pass

    monkeypatch.setattr(main, "_controller", FakeController())
    monkeypatch.setattr(main.time, "sleep", lambda s: None)

    main._paste_at_cursor("hello")

    # Only the transcript copy happened; no bogus restore of ""
    assert calls == ["hello"]


def test_double_finish_does_not_flip_status(flow, monkeypatch):
    """Review finding: cap timer and key release can both reach
    _finish_recording; the loser must not overwrite the winner's
    'Transcribing' status with 'Ready'."""
    mb, q = flow
    rec = FakeRecorder(_speech())
    monkeypatch.setattr(main, "_recorder", rec)
    monkeypatch.setattr(main, "_recording", True)

    main._finish_recording()   # winner: queues audio, sets transcribing
    assert mb.calls == ["transcribing"]
    assert q.qsize() == 1

    main._finish_recording()   # loser: sees already-stopped, no-ops
    assert mb.calls == ["transcribing"]  # status NOT flipped to idle
    assert q.qsize() == 1                  # no duplicate enqueue


def test_key_press_kicks_warmup(flow, config_dir, monkeypatch):
    """Key-down must kick the background warm-up for every configured model
    (deduped) and still start the recording."""
    mb, q = flow
    kicked = []
    monkeypatch.setattr(main.warmup, "warm_models",
                        lambda models: kicked.append(models))
    monkeypatch.setattr(main, "PTT_KEY", None)
    monkeypatch.setattr(main.recorder, "Recorder",
                        lambda: type("R", (), {"start": lambda s: None,
                                                "stop": lambda s: None})())
    try:
        main._on_key_press(None)
    finally:
        if main._cap_timer is not None:
            main._cap_timer.cancel()

    assert kicked == [["gemma-4-E2B-it-qat-4bit"]]  # default, deduped
    assert main._recording is True
    assert mb.calls == ["recording"]
