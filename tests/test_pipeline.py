"""Unit tests for pipeline.py: WAV encoding, prompt building, two-pass flow."""

from __future__ import annotations

import io
import wave

import numpy as np
import pytest

from wispy import pipeline


# --- encode_wav -------------------------------------------------------------

def test_encode_wav_roundtrip():
    samples = np.array([0.0, 0.5, -0.5, 1.0, -1.0], dtype=np.float32)
    b64 = pipeline.encode_wav(samples, sample_rate=16000)

    import base64
    raw = base64.b64decode(b64)
    wf = wave.open(io.BytesIO(raw), "rb")
    assert wf.getnchannels() == 1
    assert wf.getsampwidth() == 2
    assert wf.getframerate() == 16000
    frames = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    expected = (samples * 32767).astype(np.int16)
    assert np.array_equal(frames, expected)


def test_encode_wav_clips_out_of_range():
    samples = np.array([2.0, -3.0], dtype=np.float32)
    b64 = pipeline.encode_wav(samples)
    import base64
    raw = base64.b64decode(b64)
    wf = wave.open(io.BytesIO(raw), "rb")
    frames = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    assert frames[0] == 32767
    assert frames[1] == -32767  # clip(-1.0) * 32767


# --- build_transcribe_prompt ------------------------------------------------

def test_transcribe_prompt_minimal():
    p = pipeline.build_transcribe_prompt()
    assert p.startswith("Transcribe this audio verbatim.")
    assert "exact spellings" not in p


def test_transcribe_prompt_with_vocab():
    p = pipeline.build_transcribe_prompt(vocab_line="Zorblax, Grafana")
    assert "Zorblax, Grafana" in p
    assert "exact spellings" in p


def test_transcribe_prompt_with_context():
    p = pipeline.build_transcribe_prompt(app_context_block="App: Slack")
    assert "never transcribe it" in p
    assert "App: Slack" in p
    # context comes before the base instruction
    assert p.index("App: Slack") < p.index("Transcribe this audio verbatim.")


# --- transcribe_and_cleanup with a fake client ------------------------------

class FakeClient:
    """Records prompts; returns scripted responses."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []  # (model, prompt, audio_b64)

    def chat(self, model, prompt, audio_b64=None, **kw):
        self.calls.append((model, prompt, audio_b64))
        return self.responses.pop(0)


def test_two_pass_flow():
    client = FakeClient(["raw words", "clean words"])
    raw, final = pipeline.transcribe_and_cleanup(
        "AUDIO", client=client,
        transcribe_model="t-model", cleanup_model="c-model",
        cleanup_prompt_template="CLEANUP:",
    )
    assert raw == "raw words"
    assert final == "clean words"
    # pass 1 gets the audio; pass 2 doesn't
    assert client.calls[0][2] == "AUDIO"
    assert client.calls[1][2] is None
    # pass 2 embeds the template + raw transcription
    assert client.calls[1][1].startswith("CLEANUP:")
    assert "raw words" in client.calls[1][1]


def test_no_cleanup_short_circuits():
    client = FakeClient(["raw words"])
    raw, final = pipeline.transcribe_and_cleanup(
        "AUDIO", client=client,
        transcribe_model="t-model", cleanup_model="c-model",
        cleanup_prompt_template="CLEANUP:",
        do_cleanup=False,
    )
    assert raw == final == "raw words"
    assert len(client.calls) == 1


def test_empty_transcription_raises():
    client = FakeClient([""])
    with pytest.raises(RuntimeError, match="empty transcription"):
        pipeline.transcribe_and_cleanup(
            "AUDIO", client=client,
            transcribe_model="t-model", cleanup_model="c-model",
            cleanup_prompt_template="CLEANUP:",
        )


def test_empty_cleanup_falls_back_to_raw():
    client = FakeClient(["raw words", ""])
    raw, final = pipeline.transcribe_and_cleanup(
        "AUDIO", client=client,
        transcribe_model="t-model", cleanup_model="c-model",
        cleanup_prompt_template="CLEANUP:",
    )
    assert final == raw


def test_context_split_between_passes():
    client = FakeClient(["raw", "final"])
    pipeline.transcribe_and_cleanup(
        "AUDIO", client=client,
        transcribe_model="t-model", cleanup_model="c-model",
        cleanup_prompt_template="CLEANUP:",
        vocab_line="Zorblax",
        context_block="[About the user]",
        app_context_short="light ctx",
        app_context_block="full ctx",
    )
    t_prompt, c_prompt = client.calls[0][1], client.calls[1][1]
    # transcription gets vocab + light context, NOT full context
    assert "Zorblax" in t_prompt
    assert "light ctx" in t_prompt
    assert "full ctx" not in t_prompt
    # cleanup gets the full block
    assert "[About the user]" in c_prompt
    assert "full ctx" in c_prompt

# --- cleanup-inflation guard -------------------------------------------------

def test_cleanup_length_cap_formula():
    # fixed margin dominates short inputs; proportional margin dominates long
    assert pipeline._cleanup_length_cap(0) == 30
    assert pipeline._cleanup_length_cap(9) == 39      # 9 + 30 (fixed wins)
    assert pipeline._cleanup_length_cap(100) == 130   # 100 + 30 (fixed still wins)
    assert pipeline._cleanup_length_cap(200) == 250   # 200 + 50 (ratio wins)
    assert pipeline._cleanup_length_cap(500) == 625   # 500 + 125 (ratio wins)


def test_cleanup_inflation_falls_back_to_raw():
    """A cleanup output much longer than the raw transcription is hallucination;
    the guard must discard it and keep the faithful raw text."""
    raw = "what's the weather"  # 18 chars, cap = 48
    rambling = "The user is asking about the weather. " * 20  # ~800 chars
    client = FakeClient([raw, rambling])
    out_raw, final = pipeline.transcribe_and_cleanup(
        "AUDIO", client=client,
        transcribe_model="t-model", cleanup_model="c-model",
        cleanup_prompt_template="CLEANUP:",
    )
    assert out_raw == raw
    assert final == raw  # inflated output discarded


def test_cleanup_within_cap_is_kept():
    """Legitimate cleanup that slightly lengthens text (punctuation, spelling
    out an abbreviation) stays within the cap and is kept."""
    raw = "ok thanks"  # 9 chars, cap = 39
    cleaned = "Okay, thanks."  # 13 chars — legitimate expansion
    client = FakeClient([raw, cleaned])
    _, final = pipeline.transcribe_and_cleanup(
        "AUDIO", client=client,
        transcribe_model="t-model", cleanup_model="c-model",
        cleanup_prompt_template="CLEANUP:",
    )
    assert final == cleaned


def test_cleanup_shortening_is_kept():
    """Normal cleanup (filler removal) shortens the text and is kept."""
    raw = "um so like the numbers are good"
    cleaned = "The numbers are good."
    client = FakeClient([raw, cleaned])
    _, final = pipeline.transcribe_and_cleanup(
        "AUDIO", client=client,
        transcribe_model="t-model", cleanup_model="c-model",
        cleanup_prompt_template="CLEANUP:",
    )
    assert final == cleaned

# --- request timeout configuration ------------------------------------------

def test_default_timeout_is_bounded_per_phase():
    """A hung server must not be able to wedge the worker for the old
    blanket 600s: every phase gets a deliberate, bounded value."""
    t = pipeline.DEFAULT_TIMEOUT
    assert t.connect == 5.0    # local server: wrong config fails fast
    assert t.read == 120.0     # ≫ worst-case legit latency for a ≤30s clip
    assert t.write == 30.0
    assert t.pool == 5.0
    # bounded: no phase can hold the worker anywhere near 20 minutes
    for value in (t.connect, t.read, t.write, t.pool):
        assert value is not None and value <= 300


def test_client_uses_default_timeout():
    client = pipeline.OmlxClient(api_key="k")
    try:
        t = client._client.timeout
        assert t.read == 120.0
        assert t.connect == 5.0
    finally:
        client.close()


def test_timeout_can_be_overridden():
    client = pipeline.OmlxClient(api_key="k", timeout=7.0)
    try:
        t = client._client.timeout
        assert (t.connect, t.read, t.write, t.pool) == (7.0, 7.0, 7.0, 7.0)
    finally:
        client.close()


def test_timeout_is_passed_to_the_http_client(monkeypatch):
    """The bounded timeout must actually reach the httpx client — a hung
    server then surfaces as a per-request timeout error the worker turns
    into an error status, instead of wedging it for ~20 minutes."""
    captured: dict = {}

    class FakeHttpxClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def close(self):
            pass

    monkeypatch.setattr(pipeline.httpx, "Client", FakeHttpxClient)
    pipeline.OmlxClient(api_key="k")

    t = captured["timeout"]
    assert (t.read, t.connect, t.write, t.pool) == (120.0, 5.0, 30.0, 5.0)
    assert all(v is not None for v in (t.read, t.connect, t.write, t.pool))
