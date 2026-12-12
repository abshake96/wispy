"""Tests for the background model warmer: residency polling, the in-flight
pass registry (the auto-repeat thread-storm guard), and deadline handling.
The oMLX calls are faked — no server needed.
"""

from __future__ import annotations

import threading

import pytest

from wispy import warmup

# Capture the REAL Thread class before any fixture patches warmup.threading
# (which is the same module object as the one imported here).
RealThread = threading.Thread


@pytest.fixture(autouse=True)
def clean_registry():
    """Start each test with an empty in-flight registry."""
    warmup._passes.clear()
    yield
    warmup._passes.clear()


@pytest.fixture
def fake_api(monkeypatch):
    """Fake omlx_api calls: a queue of residency states + call logs.

    ``sleeps`` records the requested interval; the fake sleep also drives the
    fake clock forward by the same amount, so the polling loop advances
    deterministically without real delays.
    """
    class Fake:
        def __init__(self):
            self.states: list[str] = []
            self.loads: list[tuple[str, float]] = []
            self.sleeps: list[float] = []
            self.clock = 0.0

        def model_load_state(self, model_id, timeout=2):
            return self.states.pop(0) if self.states else "unloaded"

        def load_model(self, model_id, timeout=300):
            self.loads.append((model_id, timeout))
            return True

        def sleep(self, seconds):
            self.sleeps.append(seconds)
            self.clock += seconds

    fake = Fake()
    monkeypatch.setattr(warmup.omlx_api, "model_load_state",
                        fake.model_load_state)
    monkeypatch.setattr(warmup.omlx_api, "load_model", fake.load_model)
    monkeypatch.setattr(warmup.time, "sleep", fake.sleep)
    monkeypatch.setattr(warmup.time, "monotonic", lambda: fake.clock)
    return fake


@pytest.fixture
def fake_threads(monkeypatch):
    """Fake threading.Thread: records spawns, never runs anything."""
    started: list[tuple[str, object, object, bool]] = []

    class FakeThread:
        def __init__(self, target, args, daemon, name):
            self.target, self.args, self.daemon, self.name = \
                target, args, daemon, name

        def start(self):
            started.append((self.name, self.target, self.args, self.daemon))

    monkeypatch.setattr(warmup.threading, "Thread", FakeThread)
    return started


# --- configured_models -------------------------------------------------

def test_configured_models_dedupes(config_dir):
    # Default config: transcribe and cleanup are the same model.
    assert warmup.configured_models() == ["gemma-4-E2B-it-qat-4bit"]


# --- the polling pass itself ---------------------------------------------

def test_pass_triggers_load_until_loaded(fake_api):
    fake_api.states = ["unloaded", "loaded"]
    p = warmup._Pass("m", give_up_s=30)
    p.run()
    assert fake_api.loads == [("m", warmup.LOAD_TIMEOUT_S)]
    assert fake_api.sleeps == [warmup.POLL_INTERVAL_S]


def test_pass_returns_without_loading_when_already_loaded(fake_api):
    fake_api.states = ["loaded"]
    p = warmup._Pass("m", give_up_s=30)
    p.run()
    assert fake_api.loads == []


def test_pass_returns_without_loading_when_unreachable(fake_api):
    fake_api.states = ["unreachable"]
    p = warmup._Pass("m", give_up_s=30)
    p.run()
    assert fake_api.loads == []


def test_pass_stops_after_deadline(fake_api):
    # The fake sleep advances the clock, so the loop runs until the deadline.
    # states is empty ⇒ 'unloaded' forever: two polls within the 1.0s
    # window (0.0 and 0.5), then 0.5 + 0.5 >= 1.0 → expired, no more polls.
    p = warmup._Pass("m", give_up_s=1.0)
    p.run()
    assert fake_api.loads == [("m", warmup.LOAD_TIMEOUT_S)] * 2
    assert fake_api.sleeps == [warmup.POLL_INTERVAL_S] * 2
    assert p.expired()


def test_extend_rearms_the_deadline(fake_api):
    # A fresh key-press while the pass is live re-arms the window, so the
    # loop survives past the ORIGINAL 1.0s deadline and reaches 'loaded'.
    fake_api.states = ["unloaded", "unloaded", "loaded"]
    p = warmup._Pass("m", give_up_s=1.0)
    p.extend(2.0)
    assert p.give_up_s == 2.0
    assert p.deadline == fake_api.clock + 2.0
    p.run()
    # Polls at 0.0 and 0.5 (both 'unloaded'), then 1.0 < 2.0 still holds
    # → the third poll sees 'loaded' and the pass ends.
    assert fake_api.loads == [("m", warmup.LOAD_TIMEOUT_S)] * 2
    assert fake_api.sleeps == [warmup.POLL_INTERVAL_S] * 2


# --- warm_models(): registry + thread accounting ---------------------------

def test_warm_models_spawns_one_thread_per_model(fake_api, fake_threads):
    warmup.warm_models(["a", "b", "a"])  # duplicate id is deduped
    assert [name for name, *_ in fake_threads] == ["warmup:a", "warmup:b"]
    assert all(daemon for *_rest, daemon in fake_threads)
    # Each model gets exactly one live pass; entries key on the model id.
    assert sorted(warmup._passes) == ["a", "b"]
    assert all(p.model_id == mid for mid, p in warmup._passes.items())


def test_warm_models_skips_empty_ids(fake_api, fake_threads):
    warmup.warm_models(["", "a"])
    assert len(fake_threads) == 1
    assert list(warmup._passes) == ["a"]
    warmup.warm_models([""])
    assert len(fake_threads) == 1  # empty id skipped, no thread, no pass


def test_duplicate_warm_models_does_not_spawn_a_second_thread(fake_api,
                                                                fake_threads):
    # The auto-repeat scenario: the same model is requested again while its
    # pass is still live — the window is re-armed and NO new thread spawns.
    warmup.warm_models(["a"])
    assert len(fake_threads) == 1
    live = warmup._passes["a"]
    assert live.deadline == warmup.GIVE_UP_S  # armed from the fake clock's 0

    fake_api.clock += 10  # 10s of auto-repeat passes...
    warmup.warm_models(["a"])
    assert len(fake_threads) == 1  # ...spawned nothing
    assert live.deadline == 10 + warmup.GIVE_UP_S  # window re-armed from now


def test_warm_models_starts_a_new_pass_once_the_old_one_expired(fake_api,
                                                                 fake_threads):
    warmup.warm_models(["a"])
    assert len(fake_threads) == 1
    warmup._passes["a"].deadline -= warmup.GIVE_UP_S + 1  # clock ran out

    warmup.warm_models(["a"])  # expired pass: re-armed with a fresh window
    assert len(fake_threads) == 2
    assert warmup._passes["a"].give_up_s == warmup.GIVE_UP_S


def test_a_finished_pass_leaves_the_registry(fake_api):
    # When the pass loop ends (model loaded), its registry entry is retired,
    # so the next key-press starts a genuinely fresh pass.
    fake_api.states = ["loaded"]
    p = warmup._Pass("m", give_up_s=30)
    warmup._passes["m"] = p
    warmup._run_pass(p)
    assert warmup._passes == {}

    # A stale pass finishing later must not clobber a newer pass's entry.
    fake_api.states = ["loaded"]
    newer = warmup._Pass("m", give_up_s=30)
    warmup._passes["m"] = newer
    stale = warmup._Pass("m", give_up_s=30)
    warmup._run_pass(stale)
    assert warmup._passes["m"] is newer


def test_concurrent_warm_models_starts_at_most_one_thread_per_model(
        fake_api, monkeypatch):
    # Hammer warm_models() from many threads (an auto-repeat storm) with the
    # REAL registry lock but a fake Thread: every call must see the same
    # single pass per model.
    spawned: list[str] = []
    spawn_lock = threading.Lock()

    class FakeThread:
        def __init__(self, target, args, daemon, name):
            self.args = args

        def start(self):
            with spawn_lock:
                spawned.append(self.args[0].model_id)

    monkeypatch.setattr(warmup.threading, "Thread", FakeThread)

    def hammer():
        warmup.warm_models(["a", "b"])

    threads = [RealThread(target=hammer) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # 16 calls over 2 models: each model gets exactly one pass, ever.
    assert sorted(spawned) == ["a", "b"]
    assert sorted(warmup._passes) == ["a", "b"]
