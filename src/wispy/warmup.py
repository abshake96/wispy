"""Background model warm-up: keep the configured oMLX models resident.

oMLX evicts idle models after an idle timeout, so the first dictation after a
quiet spell pays the full model-load time before any inference can start.
The menubar app kicks this warmer on key-press: each configured model gets a
daemon thread that polls the admin API for its residency and asks the server
to load it if it isn't. The load then happens while the user is already
speaking, so by key-release the models are (hopefully) resident and the
worker's transcription goes straight to inference.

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


def warm_models(models: list[str], give_up_s: float = GIVE_UP_S) -> None:
    """Kick off background residency polling for the models. Non-blocking.

    One daemon thread per model, so a slow load can't delay another model's
    load trigger. Returns immediately.
    """
    for model_id in dict.fromkeys(models):
        if not model_id:
            continue
        threading.Thread(target=_warm_one, args=(model_id, give_up_s),
                         daemon=True, name=f"warmup:{model_id}").start()


def _warm_one(model_id: str, give_up_s: float) -> None:
    """Poll one model's residency until it's loaded (or we give up)."""
    deadline = time.monotonic() + give_up_s
    while time.monotonic() < deadline:
        state = omlx_api.model_load_state(model_id)
        if state == "loaded":
            return
        if state == "unreachable":
            return  # the worker's request will surface the real error
        if state == "unloaded":
            omlx_api.load_model(model_id, timeout=LOAD_TIMEOUT_S)
        # 'loading': someone else (e.g. the worker) is already loading it.
        time.sleep(POLL_INTERVAL_S)
