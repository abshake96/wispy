"""Microphone capture shared by the CLI and the menubar app."""

from __future__ import annotations

import queue
import sys

import numpy as np
import sounddevice as sd

from . import pipeline


class Recorder:
    """Collects float32 mono blocks from the default microphone.

    start() opens the stream; stop() closes it and returns the concatenated
    capture (or None if nothing was recorded). read_block() lets a caller
    watch blocks as they arrive (used for CLI silence detection).
    """

    def __init__(self, sample_rate: int = pipeline.SAMPLE_RATE):
        self.sample_rate = sample_rate
        self._q: queue.Queue = queue.Queue()
        self._stream: sd.InputStream | None = None

    def start(self) -> None:
        self._stream = sd.InputStream(
            samplerate=self.sample_rate, channels=1, dtype="float32",
            callback=self._on_block,
        )
        self._stream.start()

    def stop(self) -> np.ndarray | None:
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.close()
        chunks = []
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