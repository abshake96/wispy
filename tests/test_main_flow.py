"""Tests for the record→finish flow in main.py (P1/P2 fixes).

Uses fakes for the recorder, menubar, and AX context — no mic, no pynput,
no Accessibility permissions needed.
"""

from __future__ import annotations

import queue
import threading
import time

import numpy as np
import pytest

from wispy import main


class FakeRecorder:
    def __init__(self, samples, voice_age=0.0, heard_voice=True):
        self._samples = samples
        self._voice_age = voice_age  # seconds since the last "speech" block
        self._heard_voice = heard_voice
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True
        return self._samples

    def time_since_voice(self):
        return self._voice_age

    def has_heard_voice(self):
        return self._heard_voice


class FakeTimer:
    """Stand-in for threading.Timer: records the delay/callback and fires
    only when told to — tests must never depend on real timer threads."""

    def __init__(self, delay, func):
        self.delay = delay
        self.func = func
        self.cancelled = False

    def start(self):
        pass

    def cancel(self):
        self.cancelled = True

    def fire(self):
        if not self.cancelled:
            self.func()


class FakeMenuBar:
    def __init__(self):
        self.calls = []

    def set_recording(self):
        self.calls.append("recording")

    def set_idle(self):
        self.calls.append("idle")

    def set_transcribing(self):
        self.calls.append("transcribing")

    def set_error(self, message):
        self.calls.append(("error", message))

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
    monkeypatch.setattr(main, "_recording_handoff", False)
    monkeypatch.setattr(main, "_transcribing_handoff", False)
    monkeypatch.setattr(main, "_recording_generation", 0)
    monkeypatch.setattr(main, "_worker_active", False)
    monkeypatch.setattr(main, "_cap_timer", None)
    monkeypatch.setattr(main, "_watchdog_timer", None)
    monkeypatch.setattr(main, "_pending_context", None)
    monkeypatch.setattr(main, "_client", None)
    monkeypatch.setattr(main, "_client_key", "")
    # No real timer threads during tests: the cap timer and the silence
    # watchdog are scripted fakes the tests fire (or don't) explicitly.
    monkeypatch.setattr(main.threading, "Timer", FakeTimer)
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


def test_stale_cap_callback_cannot_stop_new_recording(flow, monkeypatch):
    mb, q = flow
    rec = FakeRecorder(_speech())
    monkeypatch.setattr(main, "_recorder", rec)
    monkeypatch.setattr(main, "_recording", True)
    monkeypatch.setattr(main, "_recording_generation", 2)

    main._on_max_duration(generation=1)
    assert main._recording is True
    assert q.empty()
    assert mb.calls == []

    main._on_max_duration(generation=2)
    assert q.qsize() == 1
    assert mb.calls == ["transcribing"]


def test_stale_watchdog_callback_cannot_stop_new_recording(flow, monkeypatch):
    mb, q = flow
    old_rec = FakeRecorder(_speech(), voice_age=0.0)
    monkeypatch.setattr(main, "_recorder", old_rec)
    monkeypatch.setattr(main, "_recording", True)
    monkeypatch.setattr(main, "_recording_generation", 1)

    main._watchdog_tick(generation=1)
    old_timer = main._watchdog_timer
    assert old_timer is not None

    # Start recording B with a different generation and an already-silent
    # recorder. Firing A's old timer must not stop B.
    new_rec = FakeRecorder(_speech(), voice_age=99.0)
    monkeypatch.setattr(main, "_recorder", new_rec)
    monkeypatch.setattr(main, "_recording_generation", 2)
    old_timer.fire()

    assert main._recording is True
    assert main._recorder is new_rec
    assert q.empty()
    assert mb.calls == []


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


def test_finish_recording_marks_handoff_before_enqueue(flow, monkeypatch):
    mb, q = flow
    rec = FakeRecorder(_speech())
    monkeypatch.setattr(main, "_recorder", rec)
    monkeypatch.setattr(main, "_recording", True)

    def set_transcribing():
        # The stop has cleared _recording, but the handoff must still count
        # as pending work until this audio is enqueued.
        assert main.has_pending_work() is True
        mb.calls.append("transcribing")

    monkeypatch.setattr(mb, "set_transcribing", set_transcribing)
    main._finish_recording()

    assert q.qsize() == 1
    assert main._recording_handoff is False
    assert main._transcribing_handoff is False
    assert main.has_pending_work() is True


def test_voice_arriving_during_stop_is_not_dropped(flow, monkeypatch):
    mb, q = flow

    class LateVoiceRecorder(FakeRecorder):
        def stop(self):
            # Simulate a loud callback arriving while stop() drains the queue.
            self._heard_voice = True
            return super().stop()

    rec = LateVoiceRecorder(_speech(), heard_voice=False)
    monkeypatch.setattr(main, "_recorder", rec)
    monkeypatch.setattr(main, "_recording", True)

    main._finish_recording()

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


def test_no_voice_is_skipped_even_with_loud_samples(flow, monkeypatch):
    mb, q = flow
    rec = FakeRecorder(np.full(1600, 0.5, dtype=np.float32), heard_voice=False)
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


# --- lifecycle hardening: failure paths must never wedge or leak -----------

class _FakeClient:
    def __init__(self, api_key=""):
        self.key = api_key

    def close(self):
        pass


def test_mic_open_failure_resets_state_and_shows_error(flow, monkeypatch):
    """A raising mic open must not leave a non-None _recorder that
    _stop_recording can't reach, and must show an error, never a live
    capture state."""
    mb, q = flow
    aborted = []

    class BadRec:
        def start(self):
            raise RuntimeError("no default input device")

        def abort(self):
            aborted.append(True)

        def stop(self):
            return None

    monkeypatch.setattr(main.recorder, "Recorder", BadRec)

    main._start_recording()  # must not raise

    assert main._recording is False
    assert main._recorder is None
    assert main._pending_context is None
    assert aborted == [True]
    assert q.empty()
    assert mb.calls == [("error", "no default input device")]


def test_raising_start_handler_cannot_kill_listener(flow, monkeypatch):
    """An exception escaping an on_press handler would kill the listener
    thread (hotkey dead until restart) — the handler must contain it and
    transition the status instead of wedging on "Recording…"."""
    mb, q = flow
    monkeypatch.setattr(main, "PTT_KEY", None)

    def boom(_models):
        raise RuntimeError("warmup blew up")

    monkeypatch.setattr(main.warmup, "warm_models", boom)

    main._on_key_press(None)  # must not raise

    assert main._recording is False
    assert main._recorder is None
    assert q.empty()
    assert mb.calls == [("error", "warmup blew up")]


def test_raising_finish_handler_cannot_kill_listener(flow, monkeypatch):
    mb, q = flow
    monkeypatch.setattr(main, "PTT_KEY", None)
    monkeypatch.setattr(main, "_recording", True)

    def boom():
        raise RuntimeError("kaput")

    monkeypatch.setattr(main, "_finish_recording", boom)

    main._on_key_release(None)  # must not raise

    assert mb.calls == [("error", "kaput")]


def _fake_paste(monkeypatch, fails: bool):
    """Wire the clipboard/controller doubles; return the copied texts."""
    copied: list[str] = []

    class Clip:
        def paste(self):
            if fails:
                raise RuntimeError("no clipboard")
            return ""

        def copy(self, text):
            if fails:
                raise RuntimeError("no clipboard")
            copied.append(text)

    class Controller:
        class _Pressed:
            def __enter__(self): return self
            def __exit__(self, *a): return False
        def pressed(self, key): return self._Pressed()
        def tap(self, key): pass

    monkeypatch.setattr(main.pyperclip, "paste", Clip().paste)
    monkeypatch.setattr(main.pyperclip, "copy", Clip().copy)
    monkeypatch.setattr(main, "_controller", Controller())
    monkeypatch.setattr(main.time, "sleep", lambda s: None)
    return copied


def _stub_pipeline(monkeypatch, result):
    monkeypatch.setattr(main.config, "get_api_key", lambda: "test-key")
    monkeypatch.setattr(main.pipeline, "OmlxClient", _FakeClient)
    monkeypatch.setattr(main.pipeline, "transcribe_and_cleanup",
                        lambda *a, **kw: result)


def _run_worker_once(q, mb, timeout=2.0):
    """Run one queued job and stop the test worker before returning."""
    stop = threading.Event()
    thread = threading.Thread(target=main._worker, args=(stop,), daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and q.qsize() > 0:
            time.sleep(0.01)
        while time.monotonic() < deadline and not mb.calls:
            time.sleep(0.01)
    finally:
        stop.set()
        thread.join(timeout=2)


def test_worker_dequeue_is_atomic_with_pending_state(flow, monkeypatch):
    mb, q = flow

    class PausingQueue(queue.Queue):
        """Pause after dequeue to force the race window open."""

        def __init__(self):
            super().__init__()
            self.dequeued = threading.Event()
            self.resume = threading.Event()

        def _pause_after_get(self, item):
            self.dequeued.set()
            if not self.resume.wait(timeout=2):
                raise RuntimeError("test worker did not resume")
            return item

        def get(self, block=True, timeout=None):
            item = super().get(block=block, timeout=timeout)
            return self._pause_after_get(item)

    paused_q = PausingQueue()
    monkeypatch.setattr(main, "_job_q", paused_q)
    paused_q.put((np.full(160, 0.5, dtype=np.float32), None))

    run_started = threading.Event()
    finish_release = threading.Event()
    stop = threading.Event()

    def fake_run_job(samples, ctx):
        run_started.set()
        finish_release.wait(timeout=2)

    monkeypatch.setattr(main, "_run_job", fake_run_job)
    worker = threading.Thread(target=main._worker, args=(stop,), daemon=True)
    checker = None
    try:
        worker.start()
        assert paused_q.dequeued.wait(timeout=2)

        result = []
        check_started = threading.Event()
        check_done = threading.Event()

        def check():
            check_started.set()
            result.append(main.has_pending_work())
            check_done.set()

        checker = threading.Thread(target=check, daemon=True)
        checker.start()
        assert check_started.wait(timeout=2)
        paused_q.resume.set()
        assert run_started.wait(timeout=2)
        assert check_done.wait(timeout=2)
        assert result == [True]
    finally:
        paused_q.resume.set()
        finish_release.set()
        stop.set()
        worker.join(timeout=2)
        if checker is not None:
            checker.join(timeout=2)


def test_paste_failure_sets_error_not_idle(flow, monkeypatch, config_dir):
    """A transcript that never appeared must surface an error — the icon
    must not fall back to "Ready" as if the paste had succeeded."""
    mb, q = flow
    _stub_pipeline(monkeypatch, ("raw words", "clean words"))
    _fake_paste(monkeypatch, fails=True)
    q.put((np.full(160, 0.5, dtype=np.float32), None))

    _run_worker_once(q, mb)

    assert "idle" not in mb.calls
    assert mb.calls[-1][0] == "error"
    assert "never" in mb.calls[-1][1]
    assert main._worker_active is False


def test_successful_paste_shows_idle(flow, monkeypatch, config_dir):
    mb, q = flow
    _stub_pipeline(monkeypatch, ("raw words", "clean words"))
    copied = _fake_paste(monkeypatch, fails=False)
    q.put((np.full(160, 0.5, dtype=np.float32), None))

    _run_worker_once(q, mb)

    # transcript copied first, then the (empty) saved clipboard restored
    assert copied == ["clean words", ""]
    assert mb.calls == ["idle"]


def test_pipeline_exception_sets_error(flow, monkeypatch, config_dir):
    mb, q = flow
    _stub_pipeline(monkeypatch, None)

    def boom(*a, **kw):
        raise ConnectionError("server hung up")

    monkeypatch.setattr(main.pipeline, "transcribe_and_cleanup", boom)
    q.put((np.full(160, 0.5, dtype=np.float32), None))

    _run_worker_once(q, mb)

    assert mb.calls == [("error", "server hung up")]


def test_empty_transcription_skips_without_paste(flow, monkeypatch, config_dir):
    mb, q = flow
    _stub_pipeline(monkeypatch, None)

    def empty(*a, **kw):
        raise main.pipeline.EmptyTranscriptionError("empty transcription")

    monkeypatch.setattr(main.pipeline, "transcribe_and_cleanup", empty)
    q.put((np.full(160, 0.5, dtype=np.float32), None))

    _run_worker_once(q, mb)

    assert mb.calls == ["idle"]
    assert main._worker_active is False


def test_state_accessors_track_actual_state(flow, monkeypatch):
    mb, q = flow
    assert main.is_recording() is False
    assert main.has_pending_work() is False

    monkeypatch.setattr(main, "_recording", True)
    assert main.is_recording() is True

    q.put((np.zeros(16, dtype=np.float32), None))
    assert main.has_pending_work() is True
    q.get_nowait()
    monkeypatch.setattr(main, "_worker_active", True)
    assert main.has_pending_work() is True


def test_shutdown_closes_stream_and_client(flow, monkeypatch):
    """Quit cleanup: no stream may be orphaned on the way out."""
    mb, q = flow
    closed = []

    class Rec:
        def abort(self):
            closed.append(True)

    class Client:
        def close(self):
            closed.append(True)

    monkeypatch.setattr(main, "_recorder", Rec())
    monkeypatch.setattr(main, "_recording", True)
    monkeypatch.setattr(main, "_client", Client())

    main._shutdown()

    assert closed == [True, True]
    assert main._recorder is None
    assert main._recording is False


def test_stop_recording_discards_leftover_recorder(flow, monkeypatch):
    """A non-None _recorder with _recording already False (shouldn't happen,
    but must never leak) is still drained and closed."""
    mb, q = flow
    closed = []

    class Rec:
        def stop(self):
            closed.append(True)
            return None

    monkeypatch.setattr(main, "_recorder", Rec())
    monkeypatch.setattr(main, "_recording", False)

    result = main._stop_recording()

    assert result is main._STOPPED_ELSEWHERE
    assert closed == [True]
    assert main._recorder is None


# --- silence watchdog: a missed key-release must not leave the mic open -----


def test_watchdog_stops_a_silent_capture(flow, monkeypatch):
    """A missed key-release (focus change, disabled event tap, dead listener
    thread) must not leave the mic open until the 30s cap: the watchdog ends
    the capture after pure silence."""
    mb, q = flow
    rec = FakeRecorder(_speech(), voice_age=99.0)  # silence past the timeout
    monkeypatch.setattr(main, "_recorder", rec)
    monkeypatch.setattr(main, "_recording", True)

    main._watchdog_tick()

    assert rec.stopped
    assert q.qsize() == 1
    assert mb.calls == ["transcribing"]
    assert main._recording is False


def test_watchdog_leaves_an_active_capture_alone(flow, monkeypatch):
    """Speech heard recently ⇒ the chain reschedules, the capture continues."""
    mb, q = flow
    rec = FakeRecorder(_speech(), voice_age=1.0)  # speech just now
    monkeypatch.setattr(main, "_recorder", rec)
    monkeypatch.setattr(main, "_recording", True)

    main._watchdog_tick()

    assert not rec.stopped
    assert q.empty()
    assert main._watchdog_timer is not None
    assert main._watchdog_timer.delay == main.WATCHDOG_INTERVAL_S


def test_watchdog_chain_cannot_outlive_the_recording(flow, monkeypatch):
    """Stopping the capture cancels the watchdog: the chain can't keep
    firing (or wake the PTT key) after the state has been flipped."""
    mb, q = flow
    rec = FakeRecorder(_speech())
    monkeypatch.setattr(main, "_recorder", rec)
    monkeypatch.setattr(main, "_recording", True)
    timer = main.threading.Timer(0, lambda: None)
    monkeypatch.setattr(main, "_watchdog_timer", timer)

    main._finish_recording()

    assert timer.cancelled
    assert main._watchdog_timer is None


# --- bounded backlog: a slow server must not grow the queue without limit ---


def test_queue_evicts_oldest_when_full(flow, monkeypatch):
    """The newest dictation always wins: with the backlog at the cap, the
    oldest queued job is evicted (logged, never silent) to make room."""
    mb, q = flow
    for _ in range(main.MAX_QUEUED_JOBS):
        q.put(("oldest", None))
    rec = FakeRecorder(_speech())
    monkeypatch.setattr(main, "_recorder", rec)
    monkeypatch.setattr(main, "_recording", True)

    main._finish_recording()

    assert q.qsize() == main.MAX_QUEUED_JOBS
    jobs = [q.get_nowait() for _ in range(q.qsize())]
    # FIFO: the evicted marker is gone, the new capture is at the tail.
    assert all(s == "oldest" for s, _ in jobs[:-1])
    assert float(np.sqrt(np.mean(jobs[-1][0] ** 2))) == 0.5
    assert mb.calls == ["transcribing"]


def test_queued_jobs_reports_backlog_depth(flow):
    mb, q = flow
    assert main.queued_jobs() == 0
    q.put(("a", None))
    assert main.queued_jobs() == 1
