"""Background model warm-up: keep the configured oMLX models resident.

oMLX evicts idle models after an idle timeout, so the first dictation after a
quiet spell pays the full model-load time before any inference can start.
The menubar app kicks this warmer on key-press: residency polling for the
configured models runs on daemon thread(s) that ask the admin API for a
model's state and trigger a load if it isn't resident. The load then happens
while the user is already speaking, so by key-release the models are
(hopefully) resident and the worker's transcription goes straight to
inference.

Thread-storm guard (why this module exists): macOS delivers a repeated
key-down event for every repeat interval while a key is held, and the pynput
listener fires ``warm_models()`` on EVERY event. Spawning a fresh polling
thread per call would therefore multiply threads (and admin-API polls) with
the auto-repeat rate — hundreds of threads during a long dictation. Instead,
this module keeps an in-flight registry: at most one live residency-polling
pass per model, ever. ``warm_models()`` for a model that is already being
polled extends that pass's give-up window instead of starting a duplicate
pass, so the worst case is one thread per configured model, no matter how
fast the keys repeat.

Deadline policy: a key-press while a pass is running REFRESHES the pass
deadline (re-arms the give-up window from the latest press) rather than
being a no-op. A press means an active dictation session in progress — the
user is speaking right now — so the warmer should keep trying to make the
model resident while that lasts. The window stays bounded: a pass dies
GIVE_UP_S after the LAST key event (no more presses ⇒ no more extensions),
so the warmer can never outlive the dictation by much. The trade-off: on a
pathologically slow server that never finishes a load, polling simply
continues (at the fixed POLL_INTERVAL_S cadence on one thread) until the
user stops pressing keys and GIVE_UP_S elapses — cheap, and still strictly
better than giving up mid-session and leaving the model cold.

Best-effort by design: an unreachable server or a failed load just means the
warmer gives up quietly — the worker's own request still triggers an
on-demand load, so warm-up can only ever shave latency off, never add any.
"""

from __future__ import annotations

import threading
import time

from . import config, omlx_api

POLL_INTERVAL_S = 0.5      # gap between residency re-checks
GIVE_UP_S = 60.0            # stop polling a model after this long
LOAD_TIMEOUT_S = 300        # HTTP timeout for the (blocking) load request


def configured_models() -> list[str]:
    """Distinct models the pipeline may need, in dispatch order (deduped:
    transcribe and cleanup are the same model by default)."""
    return list(dict.fromkeys(
        m for m in (config.get("transcribe_model"),
                    config.get("cleanup_model")) if m
    ))


class _Pass:
    """One model's residency-polling window ("a pass").

    A pass owns the polling loop and the give-up deadline for ONE model.
    ``warm_models()`` reuses a live (unexpired) pass by extending its
    deadline instead of starting a duplicate pass/thread.
    """

    def __init__(self, model_id: str, give_up_s: float) -> None:
        self.model_id = model_id
        self.give_up_s = give_up_s
        self.deadline = time.monotonic() + give_up_s

    def extend(self, give_up_s: float) -> None:
        """Re-arm the give-up window from now (a new key-press for us)."""
        self.give_up_s = give_up_s
        self.deadline = time.monotonic() + give_up_s

    def expired(self) -> bool:
        return time.monotonic() >= self.deadline

    def run(self) -> None:
        """Poll this model's residency until loaded, unreachable, or the
        deadline passes. Runs on the warmer's daemon thread."""
        while not self.expired():
            state = omlx_api.model_load_state(self.model_id)
            if state == "loaded":
                return
            if state == "unreachable":
                return  # the worker's request will surface the real error
            if state == "unloaded":
                omlx_api.load_model(self.model_id, timeout=LOAD_TIMEOUT_S)
            # 'loading': someone else (e.g. the worker) is already loading it.
            time.sleep(POLL_INTERVAL_S)


_registry_lock = threading.Lock()  # guards _passes
_passes: dict[str, _Pass] = {}   # model id -> in-flight pass (at most one)


def _run_pass(p: _Pass) -> None:
    """Thread entry point: run the pass, then retire its registry entry."""
    try:
        p.run()
    finally:
        with _registry_lock:
            if _passes.get(p.model_id) is p:
                del _passes[p.model_id]


def warm_models(models: list[str], give_up_s: float = GIVE_UP_S) -> None:
    """Kick off background residency polling for the models. Non-blocking.

    At most one daemon thread per model, ever: a model that is already being
    polled gets its give-up window extended (a fresh key-press means an
    active dictation session) instead of starting a duplicate pass, so key
    auto-repeat can't spawn a thread storm. Returns immediately.
    """
    for model_id in dict.fromkeys(models):
        if not model_id:
            continue
        with _registry_lock:
            live = _passes.get(model_id)
            if live is not None and not live.expired():
                live.extend(give_up_s)      # pass is live: re-arm, no thread
                continue
            p = _Pass(model_id, give_up_s)  # replaces any stale entry
            _passes[model_id] = p
        threading.Thread(target=_run_pass, args=(p,),
                         daemon=True, name=f"warmup:{model_id}").start()
