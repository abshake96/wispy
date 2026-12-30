"""Tests for the Recorder teardown contract in recorder.py.

No mic, no PortAudio, no network: the sounddevice module is faked out.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest
from conftest import FakeClock

from wispy import recorder


class FakeStream:
    """Stand-in for sounddevice.InputStream."""

    def __init__(self, close_raises: bool = False):
        self.closed = False
        self.started = False
        self.aborted = False
        self._close_raises = close_raises

    def start(self):
        self.started = True

    def close(self):
        self.closed = True
        if self._close_raises:
            raise RuntimeError("PortAudio: stream close failed")

    def abort(self):
        self.aborted = True


class FakeSD:
    """Stand-in for the sounddevice module, serving one scripted stream."""

    def __init__(self, stream):
        self._stream = stream
        self.constructed = 0

    def InputStream(self, **kwargs):
        self.constructed += 1
        return self._stream


def _make(monkeypatch, stream):
    monkeypatch.setattr(recorder, "sd", FakeSD(stream))
    return recorder.Recorder()


def _feed(rec, *blocks):
    for b in blocks:
        rec._on_block(b, len(b), None, "")


def test_stop_drains_and_returns_even_if_close_raises(monkeypatch):
    """The captured audio must survive a raising stream.close() — teardown
    can never lose the capture or wedge the caller."""
    stream = FakeStream(close_raises=True)
    rec = _make(monkeypatch, stream)
    rec.start()
    _feed(rec, np.full(16, 0.5, dtype=np.float32),
           np.full(16, -0.5, dtype=np.float32))

    out = rec.stop()  # must not raise

    assert stream.closed
    assert out is not None
    assert len(out) == 32
    assert out[0] == 0.5
    assert out[16] == -0.5


def test_stop_returns_audio_when_native_close_blocks(monkeypatch):
    class BlockingStream(FakeStream):
        def __init__(self):
            super().__init__()
            self.close_started = threading.Event()
            self.release_close = threading.Event()
            self.close_done = threading.Event()

        def close(self):
            self.close_started.set()
            if not self.release_close.wait(timeout=2):
                raise RuntimeError("test close was not released")
            super().close()
            self.close_done.set()

    stream = BlockingStream()
    rec = _make(monkeypatch, stream)
    monkeypatch.setattr(recorder, "TEARDOWN_TIMEOUT_S", 0.05)
    rec.start()
    _feed(rec, np.full(16, 0.5, dtype=np.float32))

    try:
        out = rec.stop()
        assert out is not None and len(out) == 16
        assert stream.close_started.wait(timeout=1)
        assert not stream.close_done.is_set()
    finally:
        stream.release_close.set()
        assert stream.close_done.wait(timeout=2)


def test_stop_without_blocks_returns_none(monkeypatch):
    rec = _make(monkeypatch, FakeStream())
    rec.start()
    assert rec.stop() is None


def test_abort_closes_stream_and_swallows_close_error(monkeypatch):
    stream = FakeStream(close_raises=True)
    rec = _make(monkeypatch, stream)
    rec.start()
    rec.abort()  # must not raise: callers use this on failure paths
    assert stream.closed
    assert rec._stream is None


def test_failed_start_leaves_no_stream_behind(monkeypatch):
    """A stream that fails to start is closed: a half-open stream must
    never linger for the caller to trip over."""

    class BadStartStream(FakeStream):
        def start(self):
            raise RuntimeError("no default input device")

    stream = BadStartStream()
    rec = _make(monkeypatch, stream)

    with pytest.raises(RuntimeError):
        rec.start()

    assert stream.closed
    assert rec._stream is None


# --- voice tracking: the single silence API both the CLI and the app read -----

def _timed_rec(monkeypatch, clock, threshold=0.01):
    monkeypatch.setattr(recorder, "sd", FakeSD(FakeStream()))
    monkeypatch.setattr(recorder.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(recorder, "SPEECH_RMS", threshold)
    return recorder.Recorder()


def test_voice_tracking_counts_loud_blocks(monkeypatch):
    """Blocks above the threshold reset the voice timer; quiet blocks don't."""
    clock = FakeClock()
    rec = _timed_rec(monkeypatch, clock)

    clock.now = 10.0
    _feed(rec, np.full(16, 0.5, dtype=np.float32))    # loud ⇒ voice @ 10.0
    clock.now = 13.0
    _feed(rec, np.full(16, 0.001, dtype=np.float32))  # quiet ⇒ no update
    clock.now = 15.0

    assert rec.time_since_voice() == 5.0  # last voice @ 10.0, now @ 15.0


def test_voice_threshold_is_respected(monkeypatch):
    """A block below the (raised) threshold does not count as voice, so the
    timer keeps growing from construction."""
    clock = FakeClock()
    rec = _timed_rec(monkeypatch, clock, threshold=0.1)

    clock.now = 3.0
    _feed(rec, np.full(16, 0.05, dtype=np.float32))  # 0.05 < 0.1 ⇒ not voice

    assert rec.time_since_voice() == 3.0


def test_has_heard_voice_tracks_arriving_blocks(monkeypatch):
    """has_heard_voice() is the single source of truth for "has the mic
    heard speech?" — set by the first above-threshold block, and never
    un-set by a later quiet one."""
    clock = FakeClock()
    rec = _timed_rec(monkeypatch, clock)

    assert rec.has_heard_voice() is False

    _feed(rec, np.full(16, 0.5, dtype=np.float32))    # loud ⇒ voice heard
    assert rec.has_heard_voice() is True

    _feed(rec, np.full(16, 0.0001, dtype=np.float32))  # quiet ⇒ still "heard"
    assert rec.has_heard_voice() is True


def test_time_since_voice_measured_from_creation_before_any_speech(monkeypatch):
    """Before the first voice block the timer grows from the recorder's
    creation: a capture that has heard nothing ages like silence."""
    clock = FakeClock(start=5.0)
    rec = _timed_rec(monkeypatch, clock)  # _opened_at = 5.0

    clock.now = 9.0
    assert rec.has_heard_voice() is False
    assert rec.time_since_voice() == 4.0
