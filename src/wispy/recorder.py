"""Microphone capture shared by the CLI and the menubar app."""

from __future__ import annotations

import queue
import sys
import time

import numpy as np
import sounddevice as sd

from . import pipeline

# Block-RMS threshold above which a block counts as "speech". Single source
# of truth for the silence rule: the per-block voice tracking, the CLI's
# pull-loop, the app's watchdog, and main.py's whole-capture gate all read
# this constant.
SPEECH_RMS = 0.01


class Recorder:
    """Collects float32 mono blocks from the default microphone.

    start() opens the stream; stop() closes it and returns the concatenated
    capture (or None if nothing was recorded). read_block() lets a caller
    watch blocks as they arrive (used for CLI silence detection).

    Teardown never raises and never loses captured audio: stop() always
    drains the queue and returns the capture, even if the underlying
    stream.close() fails (PortAudio errors, aborted streams).

    Voice tracking: every arriving block is measured, and the recorder is
    the single silence API both consumers read: has_heard_voice() answers
    "has the mic heard speech?" and time_since_voice() how long the mic has
    heard nothing above SPEECH_RMS. The CLI's pull-loop ends a capture on a
    trailing silence; the app's missed-key-release watchdog uses the same
    tracking to end a capture that has gone quiet.
    """

    def __init__(self, sample_rate: int = pipeline.SAMPLE_RATE):
        self.sample_rate = sample_rate
        self._q: queue.Queue = queue.Queue()
        self._stream: sd.InputStream | None = None
        self._opened_at = time.monotonic()
        self._last_voice: float | None = None

    def has_heard_voice(self) -> bool:
        """True once an arriving block has measured at least SPEECH_RMS."""
        return self._last_voice is not None

    def time_since_voice(self) -> float:
        """Seconds since the last block that counted as speech (>= SPEECH_RMS);
        seconds since the recorder was created while the mic has heard none."""
        last = self._last_voice if self._last_voice is not None else self._opened_at
        return time.monotonic() - last

    def start(self) -> None:
        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate, channels=1, dtype="float32",
                callback=self._on_block,
            )
            self._stream.start()
        except Exception:
            # A half-open stream must not linger: callers rely on start()
            # either succeeding or leaving the recorder fully closed.
            self.abort()
            raise

    def abort(self) -> None:
        """Close the stream, discarding any captured audio.

        Never raises: callers use this on failure/teardown paths where the
        stream is already being abandoned.
        """
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.close()
            except Exception as e:
                print(f"[audio] stream close failed: {e}", file=sys.stderr)

    def stop(self) -> np.ndarray | None:
        """Close the stream and return the capture (None if nothing arrived).

        The queue is drained in a finally block, so the captured audio is
        always recovered even when stream.close() raises.
        """
        chunks: list[np.ndarray] = []
        try:
            self.abort()
        finally:
            while not self._q.empty():
                chunks.append(self._q.get_nowait())
        if not chunks:
            return None
        return np.concatenate(chunks).flatten()

    def read_block(self, timeout: float = 0.1) -> np.ndarray | None:
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def _on_block(self, indata, frames, time_info, status) -> None:
        if status:
            print(f"[audio] {status}", file=sys.stderr)
        self._q.put(indata.copy())
        if float(np.sqrt(np.mean(indata ** 2))) >= SPEECH_RMS:
            self._last_voice = time.monotonic()
