"""Tests for the Recorder teardown contract in recorder.py.

No mic, no PortAudio, no network: the sounddevice module is faked out.
"""

from __future__ import annotations

import numpy as np
import pytest

from wispy import recorder


class FakeStream:
    """Stand-in for sounddevice.InputStream."""

    def __init__(self, close_raises: bool = False):
        self.closed = False
        self.started = False
        self._close_raises = close_raises

    def start(self):
        self.started = True

    def close(self):
        self.closed = True
        if self._close_raises:
            raise RuntimeError("PortAudio: stream close failed")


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
