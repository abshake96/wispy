"""Wispy menubar app: hold Right Option → speak → release → cleaned text pasted.

pynput listens for the global hotkey, sounddevice captures audio, a worker
thread runs the oMLX transcription+cleanup pipeline, and the result is pasted
at the cursor via clipboard + synthetic ⌘V (original clipboard restored).
The rumps menu-bar app runs on the main thread.

Lifecycle rule: the capture/worker globals below are the single source of
truth, and the menubar icon is reconciled against them every tick — queued
status messages (set_* calls) only ever decide the non-busy state, so no
failure path can leave the icon wedged on "Recording…"/"Transcribing…" or
an open stream behind.

Two backstops keep a degraded server from wedging the session:
- a silence watchdog ends a capture that has gone quiet (a missed key-release
  or a dead listener thread must not leave the mic open until the 30s cap),
- the job queue is bounded: the newest dictation always wins, so a slow
  server can't grow the backlog without limit.
"""

from __future__ import annotations

import queue
import sys
import threading
import time
import traceback

import numpy as np
import pyperclip
from pynput import keyboard

from . import config, context, menubar, paths, pipeline, recorder, warmup

SAMPLE_RATE = pipeline.SAMPLE_RATE
MAX_SECONDS = 30.0          # Gemma 4 audio tower caps clips at ~30s
PTT_KEY = keyboard.Key.alt_r
SILENCE_TIMEOUT_S = 10.0    # pure silence this long ends the capture (watchdog)
WATCHDOG_INTERVAL_S = 2.0   # silence checks run this often while recording
MAX_QUEUED_JOBS = 5          # bounded backlog: the newest dictation wins
_KEYUP_SETTLE_S = 0.08
_PASTE_SETTLE_S = 0.15

_job_q: queue.Queue = queue.Queue()
_pending_context: dict | None = None  # AX snapshot from key-down (see _start_recording)
_recorder: recorder.Recorder | None = None
_recording = False
_recording_handoff = False   # True from capture stop until the audio is queued
_transcribing_handoff = False  # True once speech is approved for transcription
_recording_generation = 0      # Invalidates callbacks from an earlier capture
_worker_active = False       # True between dequeuing a job and its status flip
_rec_lock = threading.RLock()  # serialize start/stop/finish across key/timer threads
_job_condition = threading.Condition(_rec_lock)  # atomic dequeue + active transition
_controller = keyboard.Controller()
_menubar: menubar.WispyMenuBar | None = None
_cap_timer: threading.Timer | None = None
_watchdog_timer: threading.Timer | None = None
_client: pipeline.OmlxClient | None = None
_client_key = ""


def _redirect_stdio_to_log() -> None:
    """When packaged (no terminal), point stdio at a log file."""
    if not paths.IS_BUNDLE:
        return
    paths.LOG_DIR.mkdir(parents=True, exist_ok=True)
    fh = open(paths.LOG_DIR / "app.log", "a", buffering=1, encoding="utf-8")
    sys.stdout = sys.stderr = fh


# Sentinel: recording was already stopped by another path (cap timer vs
# key-release race). Distinct from None, which means "capture produced no
# blocks" (genuine no-speech).
_STOPPED_ELSEWHERE = object()


def _error_text(e: BaseException) -> str:
    """Human-readable failure text for the status line. Some httpx/OS
    exceptions render as an empty str(); show the type then, never a
    bare "Error: " with no detail."""
    text = str(e).strip()
    return text if text else f"{type(e).__name__} (no details)"


def _stop_recording(
    *, handoff: bool = False
) -> tuple[np.ndarray | None, dict | None, bool] | object:
    """Stop the capture, cancel the cap timer, and snapshot the pending
    context; return samples, context, and whether any block counted as voice,
    or the _STOPPED_ELSEWHERE sentinel when recording was already stopped.

    The context snapshot is taken together with the state flip, under the
    same lock: key-release and the cap timer both run here, and the
    snapshot must belong to the enqueued job, never to whatever a later
    key-press has written in the meantime. ``handoff=True`` keeps work marked
    pending until the caller queues the captured audio, preventing an idle
    menu frame between recording and transcription.
    """
    global _recorder, _recording, _recording_handoff, _transcribing_handoff
    global _cap_timer, _watchdog_timer, _pending_context
    with _rec_lock:
        rec, was_recording = _recorder, _recording
        if was_recording:
            _recording_handoff = handoff
            _transcribing_handoff = False
        _recorder, _recording = None, False
        pending = _pending_context
        _pending_context = None
        if _cap_timer is not None:
            _cap_timer.cancel()
            _cap_timer = None
        if _watchdog_timer is not None:
            _watchdog_timer.cancel()
            _watchdog_timer = None
        if not was_recording:
            # Defensive: a leftover recorder must never outlive its state —
            # drain/close it here so no stream is orphaned.
            if rec is not None:
                try:
                    rec.stop()
                except Exception:
                    traceback.print_exc()
            return _STOPPED_ELSEWHERE
        # Drain first: a callback can arrive while stop() closes the stream.
        # Checking voice afterward includes that final block instead of
        # skipping speech based on a stale pre-stop flag.
        samples = rec.stop() if rec is not None else None
        heard_voice = True  # compatibility fallback for older recorder doubles
        if rec is not None:
            has_voice = getattr(rec, "has_heard_voice", None)
            if callable(has_voice):
                heard_voice = has_voice()
        return samples, pending, heard_voice


def _start_recording() -> None:
    global _recorder, _recording, _recording_generation
    global _cap_timer, _watchdog_timer, _pending_context
    error: Exception | None = None
    with _rec_lock:
        if _recording:
            return
        # Open the mic BEFORE capturing AX context: capture does up to ~1000
        # IPC round-trips on complex AX trees and would clip the first slice
        # of speech. Still on the key-down path, so the snapshot remains the
        # true dictation target.
        #
        # Only publish the recorder once the stream is actually open: a
        # failed open (device unavailable, TCC denial, PortAudio error) must
        # not leave a half-open stream that _stop_recording can't reach.
        rec = recorder.Recorder()
        try:
            rec.start()
        except Exception as e:
            error = e
        else:
            _recording_generation += 1
            generation = _recording_generation
            _recorder, _recording = rec, True
            # Start the cap timer BEFORE capture: if capture ever raised (its
            # contract says it never does), the timer still recovers the state
            # instead of wedging the PTT key until release. The generation
            # makes an already-running stale callback a no-op.
            _cap_timer = threading.Timer(
                MAX_SECONDS, lambda: _on_max_duration(generation)
            )
            _cap_timer.start()
            # Silence watchdog: own Timer chain, independent of the pynput
            # listener, so a missed key-release (or a dead listener thread)
            # can't leave the mic open until the 30s cap.
            _watchdog_timer = threading.Timer(
                WATCHDOG_INTERVAL_S, lambda: _watchdog_tick(generation)
            )
            _watchdog_timer.start()
            _pending_context = (
                context.capture_context() if config.context_enabled() else None
            )
    if error is not None:
        # Close any half-open stream before giving up: a failed open must
        # not leave a stream that _stop_recording can't reach.
        try:
            rec.abort()
        except Exception:
            traceback.print_exc()
        print(f"[ptt] mic open failed: {error}", file=sys.stderr, flush=True)
        _menubar.set_error(_error_text(error))
        return
    if _recording:
        _menubar.set_recording()
        print("[ptt] recording started", flush=True)


def _finish_recording() -> None:
    """Stop capture and dispatch the result: RMS-gate, enqueue, reset status.

    Shared by key-release and the max-duration cap, so hitting the cap
    doesn't discard the recording or wedge the icon on "Recording…".
    The lifecycle lock keeps start/stop/finish operations serialized. The
    handoff flags bridge the stop-to-enqueue gap without exposing idle or a
    premature transcription state while the voice decision is pending.
    """
    global _recording_handoff, _transcribing_handoff
    with _rec_lock:
        try:
            result = _stop_recording(handoff=True)
        except Exception:
            _recording_handoff = False
            _transcribing_handoff = False
            raise
        if result is _STOPPED_ELSEWHERE:
            # Another lifecycle path owns the stop; don't clear its handoff.
            return
        samples, ctx, heard_voice = result  # type: ignore[misc]
        try:
            if samples is None or not heard_voice or float(np.sqrt(np.mean(samples**2))) < recorder.SPEECH_RMS:
                print("[ptt] no speech — skipped", flush=True)
                _recording_handoff = False
                _transcribing_handoff = False
                _menubar.set_idle()
                return
            _transcribing_handoff = True
            _menubar.set_transcribing()
            _enqueue_job(samples, ctx)
            print(f"[ptt] queued {len(samples) / SAMPLE_RATE:.1f}s of audio", flush=True)
        finally:
            _recording_handoff = False
            _transcribing_handoff = False


def _enqueue_job(samples: np.ndarray, ctx: dict | None) -> None:
    """Queue a capture, evicting the oldest queued job when the backlog
    already holds MAX_QUEUED_JOBS.

    The backlog is bounded so a slow/hung oMLX server can't grow it without
    limit (memory + wait time). Eviction keeps the newest dictation — the
    user is speaking now, so the newest capture is the one that matters;
    evictions are logged, never silent. The condition makes insertion and
    worker wakeup atomic with the lifecycle lock.
    """
    with _job_condition:
        while _job_q.qsize() >= MAX_QUEUED_JOBS:
            try:
                _job_q.get_nowait()
            except queue.Empty:
                break
            print("[ptt] queue full — evicted the oldest queued dictation",
                  file=sys.stderr, flush=True)
        _job_q.put((samples, ctx))
        _job_condition.notify()


def _watchdog_tick(generation: int | None = None) -> None:
    """Run one generation-guarded silence check on the watchdog chain.

    The primary stop signal is key-release; this is the backstop for when
    that event is missed (focus change, disabled event tap, dead listener
    thread) — the same trailing-silence rule the CLI record() uses, at a
    conservative timeout so a long thinking pause mid-sentence doesn't cut
    a dictation short. Holding the lifecycle lock through the decision and
    finish prevents a stale callback from stopping a newer capture.
    """
    global _watchdog_timer
    with _rec_lock:
        current_generation = _recording_generation
        if generation is not None and generation != current_generation:
            return
        if not _recording or _recorder is None:
            _watchdog_timer = None
            return
        if _recorder.time_since_voice() < SILENCE_TIMEOUT_S:
            # Capture the generation now: Timer.cancel() cannot join a callback
            # that is already running, and the lambda must not read a newer one.
            _watchdog_timer = threading.Timer(
                WATCHDOG_INTERVAL_S,
                lambda: _watchdog_tick(current_generation),
            )
            _watchdog_timer.start()
            return
        print(f"[ptt] {SILENCE_TIMEOUT_S:.0f}s of silence — stopping capture",
              file=sys.stderr, flush=True)
        _finish_recording()


def _on_max_duration(generation: int | None = None) -> None:
    """Finish only the capture generation that scheduled this cap timer."""
    with _rec_lock:
        if generation is not None and generation != _recording_generation:
            return
        if not _recording:
            return
        print(f"[ptt] hit {MAX_SECONDS:.0f}s cap", file=sys.stderr, flush=True)
        _finish_recording()


def _on_key_press(key) -> None:
    """pynput callback — must never raise: an escaped exception kills the
    listener thread, which would leave the hotkey dead until restart."""
    try:
        if key == PTT_KEY:
            # Kick the background warm-up before the mic opens: thread spawns are
            # O(µs), and an oMLX eviction (model not resident) then gets loaded
            # while the user is speaking instead of after key-release.
            warmup.warm_models(warmup.configured_models())
            _start_recording()
    except Exception as e:
        traceback.print_exc()
        # Never leave a stream open or the icon on "Recording…" behind us.
        try:
            _stop_recording()
        except Exception:
            traceback.print_exc()
        _menubar.set_error(_error_text(e))


def _on_key_release(key) -> None:
    """pynput callback — must never raise: an escaped exception kills the
    listener thread, which would leave the hotkey dead until restart."""
    try:
        if key != PTT_KEY or not _recording:
            return
        _finish_recording()
    except Exception as e:
        traceback.print_exc()
        _menubar.set_error(_error_text(e))


def is_recording() -> bool:
    """Actual capture state; the menubar icon is reconciled against this
    every tick, so a stale status message can never outlive a capture."""
    return _recording


def is_recording_handoff() -> bool:
    """True while capture is stopping but the voice decision is pending."""
    return _recording_handoff and not _transcribing_handoff


def has_pending_work() -> bool:
    """True while a transcription job is queued/running or recording is
    handing off — i.e. the user has not yet been shown its result."""
    with _rec_lock:
        return _recording_handoff or _transcribing_handoff or not _job_q.empty() or _worker_active


def queued_jobs() -> int:
    """Depth of the pending transcription backlog (for the status line)."""
    with _rec_lock:
        return _job_q.qsize()


def _paste_at_cursor(text: str) -> bool:
    """Save clipboard → copy transcript → ⌘V → restore clipboard.

    Returns True when the transcript was dispatched; the worker shows an
    error (not "Ready") when the paste never happened, so a lost transcript
    is never mistaken for a successful one.
    """
    if not text:
        return False
    saved: str | None = None
    try:
        saved = pyperclip.paste()
    except Exception:
        pass  # couldn't read the clipboard — don't clobber it on restore
    ok = True
    try:
        pyperclip.copy(text)
        time.sleep(_KEYUP_SETTLE_S)
        with _controller.pressed(keyboard.Key.cmd):
            _controller.tap("v")
        time.sleep(_PASTE_SETTLE_S)
    except Exception as e:
        print(f"[paste] failed: {e}", file=sys.stderr)
        ok = False
    finally:
        if saved is not None:
            try:
                pyperclip.copy(saved)
            except Exception:
                pass
    return ok


def _get_client() -> pipeline.OmlxClient:
    global _client, _client_key
    # Recreate the client when the API key changes (user may edit it
    # from the menu after launch).
    key = config.get_api_key()
    if _client is None or key != _client_key:
        if _client is not None:
            _client.close()
        _client = pipeline.OmlxClient(api_key=key)
        _client_key = key
    return _client


# TODO: Pipeline the record + cleanup cycle as a follow-up; the current
# record → transcribe → cleanup flow is sequential.
def _run_job(samples: np.ndarray, ctx: dict | None) -> None:
    """Run the two-pass pipeline on one capture and paste the result.

    The status transition runs on every exit — idle on success, error on
    failure — so no job can ever leave the icon lying about its state.
    """
    audio_b64 = pipeline.encode_wav(samples)
    raw, final = pipeline.transcribe_and_cleanup(
        audio_b64,
        client=_get_client(),
        transcribe_model=config.get("transcribe_model"),
        cleanup_model=config.get("cleanup_model"),
        cleanup_prompt_template=config.get("cleanup_prompt"),
        vocab_line=config.get_vocabulary_line(),
        context_block=config.get_context_block(),
        app_context_short=context.format_block(ctx, include_nearby_text=False),
        app_context_block=context.format_block(ctx),
        on_status=lambda msg: _menubar.set_status("transcribing", msg),
    )
    print(f"[pipe] raw: {raw!r}", flush=True)
    if _paste_at_cursor(final):
        _menubar.set_idle()
    else:
        _menubar.set_error("Paste failed — the transcript never reached the "
                           "target app")


def _worker(stop_event: threading.Event | None = None) -> None:
    """Consume recordings; run the two-pass pipeline; paste the result.

    Dequeue and active-state assignment happen under the same condition lock
    used by has_pending_work(), so a dequeued job can never look like idle.
    The optional stop event lets tests shut down an individual worker cleanly.
    """
    global _worker_active
    while stop_event is None or not stop_event.is_set():
        with _job_condition:
            while _job_q.empty() and not (
                stop_event is not None and stop_event.is_set()
            ):
                timeout = 0.1 if stop_event is not None else None
                _job_condition.wait(timeout=timeout)
            if stop_event is not None and stop_event.is_set():
                return
            try:
                samples, ctx = _job_q.get_nowait()
            except queue.Empty:
                continue
            _worker_active = True
        try:
            _run_job(samples, ctx)
        except pipeline.EmptyTranscriptionError:
            print("[pipe] empty transcription — skipped; no paste", flush=True)
            _menubar.set_idle()
        except Exception as e:
            traceback.print_exc()
            _menubar.set_error(_error_text(e))
        finally:
            with _job_condition:
                _worker_active = False


def _shutdown() -> None:
    """Quit cleanup: never orphan an open stream or client on the way out."""
    global _recorder, _recording, _recording_handoff, _transcribing_handoff
    global _recording_generation, _cap_timer, _watchdog_timer, _client, _client_key
    with _rec_lock:
        rec, _recorder = _recorder, None
        _recording = False
        _recording_handoff = False
        _transcribing_handoff = False
        _recording_generation += 1  # invalidate any already-running timer callback
        if _cap_timer is not None:
            _cap_timer.cancel()
            _cap_timer = None
        if _watchdog_timer is not None:
            _watchdog_timer.cancel()
            _watchdog_timer = None
    if rec is not None:
        rec.abort()  # discard the capture; the process is going away
    client, _client = _client, None
    _client_key = ""
    if client is not None:
        try:
            client.close()
        except Exception:
            pass


def main() -> None:
    _redirect_stdio_to_log()
    config.ensure_defaults()
    if not config.get_api_key():
        print("[startup] WARNING: no oMLX API key "
              "(set OMLX_API_KEY or edit it from the menu)", file=sys.stderr)

    menubar_app = menubar.WispyMenuBar()
    global _menubar
    _menubar = menubar_app

    threading.Thread(target=_worker, daemon=True).start()

    listener = keyboard.Listener(on_press=_on_key_press, on_release=_on_key_release)
    listener.start()

    _menubar.set_idle()
    try:
        menubar_app.run()
    finally:
        listener.stop()
        _shutdown()


if __name__ == "__main__":
    main()
