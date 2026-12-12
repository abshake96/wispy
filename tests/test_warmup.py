"""Tests for the background model warmer: residency polling and load
triggering. The oMLX calls are faked — no server needed.
"""

from __future__ import annotations

import pytest

from wispy import warmup


@pytest.fixture
def fake_api(monkeypatch):
    """Fake omlx_api calls: a queue of residency states + call logs."""
    class Fake:
        def __init__(self):
            self.states: list[str] = []
            self.loads: list[tuple[str, float]] = []
            self.sleeps: list[float] = []

        def model_load_state(self, model_id, timeout=2):
            return self.states.pop(0) if self.states else "unloaded"

        def load_model(self, model_id, timeout=300):
            self.loads.append((model_id, timeout))
            return True

    fake = Fake()
    monkeypatch.setattr(warmup.omlx_api, "model_load_state",
                        fake.model_load_state)
    monkeypatch.setattr(warmup.omlx_api, "load_model", fake.load_model)
    monkeypatch.setattr(warmup.time, "sleep", fake.sleeps.append)
    return fake


def test_configured_models_dedupes(config_dir):
    # Default config: transcribe and cleanup are the same model.
    assert warmup.configured_models() == ["gemma-4-E2B-it-qat-4bit"]


def test_warm_one_triggers_load_until_loaded(fake_api):
    fake_api.states = ["unloaded", "loaded"]
    warmup._warm_one("m", give_up_s=30)
    assert fake_api.loads == [("m", warmup.LOAD_TIMEOUT_S)]
    assert fake_api.sleeps == [warmup.POLL_INTERVAL_S]


def test_warm_one_returns_without_loading_when_already_loaded(fake_api):
    fake_api.states = ["loaded"]
    warmup._warm_one("m", give_up_s=30)
    assert fake_api.loads == []


def test_warm_one_gives_up_when_unreachable(fake_api):
    fake_api.states = ["unreachable"]
    warmup._warm_one("m", give_up_s=30)
    assert fake_api.loads == []


def test_warm_one_stops_after_deadline(fake_api, monkeypatch):
    # Clock jumps past the deadline once the first load attempt returns.
    ticks = iter([0.0, 0.0, 100.0])  # deadline = 0 + 1; loop checks 0 < 1,
    monkeypatch.setattr(warmup.time, "monotonic", lambda: next(ticks))
    fake_api.states = ["unloaded", "loaded"]
    warmup._warm_one("m", give_up_s=1.0)  # then 100 → out of the loop
    assert fake_api.loads == [("m", warmup.LOAD_TIMEOUT_S)]
    assert len(fake_api.sleeps) == 1


def test_warm_one_gives_up_when_clock_passes_deadline(fake_api, monkeypatch):
    # If the clock races past the deadline, the loop exits without a
    # second load attempt.
    ticks = iter([0.0, 0.0, 0.0, 100.0])
    monkeypatch.setattr(warmup.time, "monotonic", lambda: next(ticks))
    fake_api.states = ["unloaded", "loaded"]
    warmup._warm_one("m", give_up_s=0.5)
    assert fake_api.loads == [("m", warmup.LOAD_TIMEOUT_S)]


def test_warm_models_spawns_threads_per_model(monkeypatch):
    started = []

    class FakeThread:
        def __init__(self, target, args, daemon, name):
            self.target, self.args, self.daemon, self.name = \
                target, args, daemon, name

        def start(self):
            started.append((self.name, self.args, self.daemon))

    monkeypatch.setattr(warmup.threading, "Thread", FakeThread)
    warmup.warm_models(["a", "b", "a"])  # duplicate is deduped
    assert started == [("warmup:a", ("a", 60.0), True),
                       ("warmup:b", ("b", 60.0), True)]


def test_warm_models_skips_empty_ids(monkeypatch):
    started = []

    class FakeThread:
        def __init__(self, target, args, daemon, name):
            self.args = args

        def start(self):
            started.append(self.args)

    monkeypatch.setattr(warmup.threading, "Thread", FakeThread)
    warmup.warm_models(["", "a"])
    assert started == [("a", warmup.GIVE_UP_S)]
    warmup.warm_models([""])
    assert len(started) == 1  # empty id skipped, no thread
