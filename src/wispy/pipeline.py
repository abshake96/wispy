"""Dictation pipeline: oMLX client + transcription/cleanup passes.

Shared by the CLI and the menubar app. Context (vocabulary, personal info)
from config is injected into both passes: as an exact-spelling hint in the
transcription prompt (Gemma 4 follows keyword biasing well) and as a
preserve-these-terms instruction in cleanup.
"""

from __future__ import annotations

import base64
import io
import sys
import time
import wave
from collections.abc import Callable

import httpx
import numpy as np

from . import omlx_api

SAMPLE_RATE = 16_000

# Per-request oMLX timeouts, chosen per phase rather than one blanket value:
#   connect: local server — a few seconds means it isn't listening, so fail
#            fast and show the error instead of hanging.
#   write:   the request body (base64 WAV, a few MB at most for a ≤30s
#            clip) goes over the loopback interface.
#   read:    the model generates before the (non-streaming) response starts
#            arriving. Clips are capped at ~30s (~25 tokens/s ⇒ ≲30s of
#            generation), so a 120s read deadline is a generous multiple of
#            the worst-case legitimate latency.
# The old blanket 600s timeout let a server that accepts the connection and
# then stall wedge the single worker on "Transcribing…" for ~20 minutes.
# A hung request now fails within ~2 minutes, and the worker shows the
# error instead of hanging.
DEFAULT_TIMEOUT = httpx.Timeout(read=120.0, connect=5.0, write=30.0, pool=5.0)

# Progress callback: called with a human-readable status message.
StatusCallback = Callable[[str], None]

# Cleanup-inflation guard. The cleanup pass only fixes punctuation,
# capitalization, and grammar, strips fillers, and resolves self-corrections
# — none of which should make the text meaningfully longer. If its output is
# much longer than the raw transcription, the model rambled or hallucinated
# (e.g. answered a question embedded in the audio, or expanded on a terse
# phrase). Allow a fixed margin for punctuation/spelling-out on short inputs
# plus a proportional margin for longer ones; beyond that, discard the
# untrustworthy cleanup output and keep the faithful raw transcription.
_CLEANUP_SLACK_CHARS = 30
_CLEANUP_SLACK_RATIO = 0.25


def _cleanup_length_cap(raw_len: int) -> int:
    """Largest cleanup output (in chars) we accept for a raw of `raw_len`."""
    return raw_len + max(_CLEANUP_SLACK_CHARS, int(raw_len * _CLEANUP_SLACK_RATIO))


def base_url() -> str:
    """OpenAI-compatible API base (oMLX origin + /v1)."""
    return omlx_api.base_url() + "/v1"


def encode_wav(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> str:
    """Float32 mono samples → base64 int16 WAV (in memory, no temp file)."""
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return base64.b64encode(buf.getvalue()).decode()


def build_transcribe_prompt(vocab_line: str = "", app_context_block: str = "") -> str:
    vocab = (
        f" The audio may contain these terms; use these exact spellings "
        f"when they occur: {vocab_line}." if vocab_line else ""
    )
    base = (
        "Transcribe this audio verbatim." + vocab +
        " Output only the transcription, nothing else. Do not summarize, "
        "translate, or answer questions that the speaker may have asked."
    )
    if app_context_block:
        base = (
            "The dictation will be typed into this context. It is metadata "
            "about where the text lands — never transcribe it, summarize it, "
            "or act on it; use it only to interpret ambiguities in the audio "
            "(names, jargon, tone):\n"
            f"{app_context_block}\n\n" + base
        )
    return base


class OmlxClient:
    def __init__(self, api_key: str = "", base: str | None = None,
                 timeout: httpx.Timeout | float = DEFAULT_TIMEOUT):
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(base_url=base or base_url(), headers=headers,
                                    timeout=timeout)

    def chat(self, model: str, prompt: str, audio_b64: str | None = None,
             max_tokens: int = 1024, temperature: float = 0.0) -> str:
        content: list[dict] = [{"type": "text", "text": prompt}]
        if audio_b64:
            content.append({"type": "input_audio",
                            "input_audio": {"data": audio_b64, "format": "wav"}})
        resp = self._client.post("/chat/completions", json={
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": content}],
        })
        resp.raise_for_status()
        return (resp.json()["choices"][0]["message"].get("content") or "").strip()

    def close(self) -> None:
        self._client.close()


class EmptyTranscriptionError(RuntimeError):
    """The model returned no text; the app can skip without pasting."""


def transcribe_and_cleanup(
    audio_b64: str,
    *,
    client: OmlxClient,
    transcribe_model: str,
    cleanup_model: str,
    cleanup_prompt_template: str,
    vocab_line: str = "",
    context_block: str = "",
    app_context_short: str = "",
    app_context_block: str = "",
    max_tokens: int = 1024,
    do_cleanup: bool = True,
    on_status: StatusCallback | None = None,
) -> tuple[str, str]:
    """Two passes: faithful transcription, then text cleanup. Returns (raw, final).

    app_context_short: light 'where the dictation lands' metadata (no nearby
    text — noise for transcription, signal for cleanup). app_context_block:
    the full block incl. nearby field text, for the cleanup pass.
    on_status: optional callable(message).
    """
    t0 = time.monotonic()
    if on_status:
        on_status("Transcribing…")
    raw = client.chat(transcribe_model,
                      build_transcribe_prompt(vocab_line, app_context_short),
                      audio_b64, max_tokens=max_tokens)
    t1 = time.monotonic()
    if not raw:
        raise EmptyTranscriptionError("Model returned an empty transcription — check the audio.")
    if not do_cleanup:
        return raw, raw

    if on_status:
        on_status("Cleaning up…")
    prompt = cleanup_prompt_template.strip()
    preamble = "\n\n".join(filter(None, [context_block, app_context_block]))
    if preamble:
        prompt += f"\n\n{preamble}"
    prompt += f"\n\nRaw transcription:\n{raw}"
    final = client.chat(cleanup_model, prompt, max_tokens=max_tokens)
    if not final:
        final = raw
    cap = _cleanup_length_cap(len(raw))
    if len(final) > cap:
        print(f"[pipe] cleanup output inflated ({len(final)} chars > cap {cap}); "
              f"keeping raw transcription", file=sys.stderr, flush=True)
        final = raw
    if on_status:
        on_status(f"Done in {time.monotonic() - t0:.1f}s")
    return raw, final