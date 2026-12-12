"""Wispy menubar app: hold Right Option → speak → release → cleaned text pasted.

pynput listens for the global hotkey, sounddevice captures audio, a worker
thread runs the oMLX transcription+cleanup pipeline, and the result is pasted
at the cursor via clipboard + synthetic ⌘V (original clipboard restored).
The rumps menu-bar app runs on the main thread.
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
SILENCE_RMS = 0.01          # below this peak-RMS ⇒ treat capture as "no speech"
_KEYUP_SETTLE_S = 0.08
_PASTE_SETTLE_S = 0.15

_job_q: queue.Queue = queue.Queue()
_pending_context: dict | None = None  # AX snapshot from key-down (see _start_recording)
_recorder: recorder.Recorder | None = None
_recording = False
_rec_lock = threading.Lock()
_controller = keyboard.Controller()
_menubar: menubar.WispyMenuBar | None = None
_cap_timer: threading.Timer | None = None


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


def _stop_recording() -> np.ndarray | None | object:
    """Stop the capture and return the recorded samples.

    Returns the _STOPPED_ELSEWHERE sentinel when recording had already been
    stopped — callers must not treat that as "no speech".
    """
    global _recorder, _recording, _cap_timer
    with _rec_lock:
        if not _recording:
            return _STOPPED_ELSEWHERE
        _recording = False
        rec, _recorder = _recorder, None
        if _cap_timer is not None:
            _cap_timer.cancel()
            _cap_timer = None
    return rec.stop() if rec is not None else None


def _start_recording() -> None:
    global _recorder, _recording, _cap_timer, _pending_context
    with _rec_lock:
        if _recording:
            return
        # Open the mic BEFORE capturing AX context: capture does up to ~1000
        # IPC round-trips on complex AX trees (Electron/Chrome), which would
        # otherwise clip the first slice of speech. Still on the key-down
        # path, so the snapshot remains the true dictation target.
        # Runs on the pynput listener thread; never raises.
        _recorder = recorder.Recorder()
        _recorder.start()
        _recording = True
        # Start the cap timer BEFORE capture: if capture ever raised (its
        # contract says it never does), the timer still recovers the state
        # instead of wedging the PTT key until release.
        _cap_timer = threading.Timer(MAX_SECONDS, _on_max_duration)
        _cap_timer.start()
        _pending_context = (
            context.capture_context() if config.context_enabled() else None
        )
        block = context.format_block(_pending_context)
        print(f"[ctx] {block or '(nothing captured)'}", flush=True)
    _menubar.set_recording()
    print("[ptt] recording started", flush=True)


def _finish_recording() -> None:
    """Stop capture and dispatch the result: RMS-gate, enqueue, reset status.

    Shared by key-release and the max-duration cap, so hitting the cap
    doesn't discard the recording or wedge the icon on "Recording…".
    """
    global _pending_context
    samples = _stop_recording()
    if samples is _STOPPED_ELSEWHERE:
        # Cap timer and key release raced; the winner owns the status
        # transition — don't flip the icon under it.
        return
    if samples is None or float(np.sqrt(np.mean(samples**2))) < SILENCE_RMS:
        print("[ptt] no speech — skipped", flush=True)
        _pending_context = None
        _menubar.set_idle()
        return
    _menubar.set_transcribing()
    _job_q.put((samples, _pending_context))
    _pending_context = None  # don't keep a field-text snapshot around
    print(f"[ptt] queued {len(samples) / SAMPLE_RATE:.1f}s of audio", flush=True)


def _on_max_duration() -> None:
    print(f"[ptt] hit {MAX_SECONDS:.0f}s cap", file=sys.stderr, flush=True)
    _finish_recording()


def _on_key_press(key) -> None:
    if key == PTT_KEY:
        # Kick the background warm-up before the mic opens: thread spawns are
        # O(µs), and an oMLX eviction (model not resident) then gets loaded
        # while the user is speaking instead of after key-release.
        warmup.warm_models(warmup.configured_models())
        _start_recording()


def _on_key_release(key) -> None:
    if key != PTT_KEY or not _recording:
        return
    _finish_recording()


def _paste_at_cursor(text: str) -> None:
    """Save clipboard → copy transcript → ⌘V → restore clipboard."""
    if not text:
        return
    saved: str | None = None
    try:
        saved = pyperclip.paste()
    except Exception:
        pass  # couldn't read the clipboard — don't clobber it on restore
    try:
        pyperclip.copy(text)
        time.sleep(_KEYUP_SETTLE_S)
        with _controller.pressed(keyboard.Key.cmd):
            _controller.tap("v")
        time.sleep(_PASTE_SETTLE_S)
    except Exception as e:
        print(f"[paste] failed: {e}", file=sys.stderr)
    finally:
        if saved is not None:
            try:
                pyperclip.copy(saved)
            except Exception:
                pass


def _worker() -> None:
    """Consume recordings; run the two-pass pipeline; paste the result."""
    client: pipeline.OmlxClient | None = None
    client_key = ""
    while True:
        samples, ctx = _job_q.get()
        try:
            # Recreate the client when the API key changes (user may edit it
            # from the menu after launch).
            key = config.get_api_key()
            if client is None or key != client_key:
                if client is not None:
                    client.close()
                client = pipeline.OmlxClient(api_key=key)
                client_key = key
            audio_b64 = pipeline.encode_wav(samples)
            raw, final = pipeline.transcribe_and_cleanup(
                audio_b64,
                client=client,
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
            _paste_at_cursor(final)
        except Exception as e:
            traceback.print_exc()
            _menubar.set_error(str(e))
        else:
            _menubar.set_idle()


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


if __name__ == "__main__":
    main()