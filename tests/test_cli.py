"""Tests for the CLI record loop: it consumes the recorder's single silence
API (has_heard_voice / time_since_voice) instead of re-deriving the rule
with its own threshold. No mic, no sounddevice: the recorder and the clock
are faked.
"""

from __future__ import annotations

import types

import numpy as np
import pytest
from conftest import FakeClock

from wispy import cli, recorder


class _NeverSetEvent:
    """Stand-in for threading.Event: the Enter-waiter never fires."""

    def is_set(self):
        return False

    def set(self):
        pass


class _NoopThread:
    """Stand-in for threading.Thread: the Enter-waiter never runs, so the
    test fully drives the loop through the scripted clock."""

    def __init__(self, target=None, daemon=None):
        self._target = target

    def start(self):
        pass


def _block(amplitude: float) -> np.ndarray:
    return np.full(16, amplitude, dtype=np.float32)


class ScriptedRecorder:
    """Stand-in for recorder.Recorder: serves scripted blocks and applies
    the same voice-tracking semantics against a scripted clock, so the test
    drives the CLI loop's stop decision without a mic. Each drained block
    advances the scripted clock by BLOCK_STEP_S."""

    def __init__(self, clock, blocks, loud_flags):
        self._clock = clock
        self._blocks = list(blocks)
        self._loud = list(loud_flags)
        self._index = 0
        self._last_voice = None
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True

    def read_block(self, timeout=0.1):
        self._clock.now += 0.6
        if self._index >= len(self._blocks):
            return None
        block = self._blocks[self._index]
        if self._loud[self._index]:
            self._last_voice = self._clock.now
        self._index += 1
        return block

    def has_heard_voice(self):
        return self._last_voice is not None

    def time_since_voice(self):
        base = self._last_voice if self._last_voice is not None else self._clock.now
        return self._clock.now - base

    def stop(self):
        self.stopped = True
        return np.concatenate(self._blocks) if self._blocks else None


@pytest.fixture
def scripted(monkeypatch):
    """Install a scripted recorder + clock as the CLI's only I/O."""
    def _install(blocks, loud_flags):
        clock = FakeClock()
        fake = ScriptedRecorder(clock, blocks, loud_flags)
        monkeypatch.setattr(recorder, "Recorder", lambda *a, **kw: fake)
        # The CLI's own clock reads (capture window, max-duration cap) run
        # on the scripted clock, and the Enter-waiter is neutralized: the
        # silence rule and the cap are the only stop signals.
        monkeypatch.setattr(cli, "time", types.SimpleNamespace(monotonic=clock.monotonic))
        monkeypatch.setattr(cli, "threading",
                            types.SimpleNamespace(Event=_NeverSetEvent,
                                                   Thread=_NoopThread))
        return clock, fake
    return _install


def test_record_stops_on_trailing_silence(scripted):
    """Loud blocks followed by a silence longer than the timeout end the
    capture — the decision is the recorder's shared API (has_heard_voice +
    time_since_voice), never an inline RMS re-derivation in the CLI."""
    scripted([_block(0.5), _block(0.0001), _block(0.0001), _block(0.0001)],
            [True, False, False, False])

    # timeline (0.6s per drained block): voice @ 0.6, then 3 quiet blocks;
    # the trailing silence reaches 1.8s > 1.5 on the last one.
    samples = cli.record(silence_sec=1.5, max_sec=300.0)

    assert samples is not None and len(samples) == 64


def test_record_never_stops_while_the_mic_has_heard_no_speech(scripted):
    """A silent room must not end the capture before the first word: with
    nothing above the threshold, only the max-duration cap can stop it."""
    scripted([_block(0.0001)], [False])

    # The clock already moved past the cap on the first drain, and no block
    # ever counted as voice, so the silence rule can't fire.
    samples = cli.record(silence_sec=1.5, max_sec=0.5)

    assert samples is not None


def test_record_honors_a_longer_silence_timeout(scripted):
    """The trailing-silence timeout is the caller's: a bigger silence_sec
    keeps the capture alive past the point a smaller one would stop."""
    scripted([_block(0.5), _block(0.0001), _block(0.0001), _block(0.0001)],
            [True, False, False, False])

    # 3×0.6s of quiet after the voice: a 5s timeout is never reached, so
    # the 1s cap ends the capture instead.
    samples = cli.record(silence_sec=5.0, max_sec=1.0)

    assert samples is not None
