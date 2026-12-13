"""Wispy CLI: dictation and file transcription without the menubar app.

The menubar app (`wispy-app`) is the primary UX; this CLI shares the same
pipeline, config files, and context injection for scripting and testing.
"""

from __future__ import annotations

import argparse
import base64
import os
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

from . import config, pipeline, recorder


# ---------------------------------------------------------------------------
# Recording (Enter or trailing silence to stop)
# ---------------------------------------------------------------------------

MIN_CAPTURE_S = 2.0   # a capture never ends before this window has run


def record(silence_sec: float = 1.5, max_sec: float = 300.0) -> np.ndarray:
    """Record from the default mic; stop on Enter or after trailing silence."""
    rec = recorder.Recorder()
    rec.start()

    stop = threading.Event()

    def wait_for_enter():
        try:
            input()
        except EOFError:
            pass
        stop.set()

    threading.Thread(target=wait_for_enter, daemon=True).start()

    print("🎙  Recording… press Enter (or wait for silence) to stop.", file=sys.stderr)
    start = time.monotonic()

    while not stop.is_set():
        # Drain one block per pass. The recorder's own voice tracking is
        # the single silence rule: stop on a trailing silence longer than
        # the caller's timeout, but only after the mic has actually heard
        # speech (a silent room must not end the capture before the first
        # word) and only past the minimum capture window.
        rec.read_block()
        elapsed = time.monotonic() - start
        if (elapsed > MIN_CAPTURE_S and rec.has_heard_voice()
                and rec.time_since_voice() > silence_sec):
            break
        if elapsed > max_sec:
            print(f"[warn] hit {max_sec:.0f}s cap", file=sys.stderr)
            break

    samples = rec.stop()
    print("⏹  Stopped.", file=sys.stderr)
    if samples is None:
        sys.exit("No audio recorded.")
    return samples


# ---------------------------------------------------------------------------
# File reading
# ---------------------------------------------------------------------------


def _read_wav_float(path: Path) -> tuple[np.ndarray, int]:
    """Read a WAV file as mono float32, with its native sample rate."""
    with wave.open(str(path), "rb") as wf:
        n = wf.getnframes()
        width = wf.getsampwidth()
        channels = wf.getnchannels()
        src_rate = wf.getframerate()
        raw = wf.readframes(n)
    if width == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif width == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2**31
    elif width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128.0
    else:
        sys.exit(f"Unsupported WAV sample width: {width * 8} bit")
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, src_rate


def _resample_to(data: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate:
        return data
    n_out = int(round(len(data) * dst_rate / src_rate))
    x_old = np.linspace(0.0, 1.0, num=len(data), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    return np.interp(x_new, x_old, data).astype(np.float32)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def _run(audio_b64: str, args: argparse.Namespace) -> None:
    vocab_line = args.context or config.get_vocabulary_line()
    context_block = config.get_context_block() if not args.context else ""
    client = pipeline.OmlxClient(api_key=config.get_api_key())
    raw, final = pipeline.transcribe_and_cleanup(
        audio_b64,
        client=client,
        transcribe_model=args.model or config.get("transcribe_model"),
        cleanup_model=args.cleanup_model or config.get("cleanup_model"),
        cleanup_prompt_template=config.get("cleanup_prompt"),
        vocab_line=vocab_line,
        context_block=context_block,
        max_tokens=args.max_tokens,
        do_cleanup=not args.no_cleanup,
    )
    print(f"[raw] {raw}", file=sys.stderr)
    print(final)
    if args.clipboard:
        subprocess.run(["pbcopy"], input=final.encode(), check=False)
        print("📋 Copied to clipboard.", file=sys.stderr)


def cmd_record(args: argparse.Namespace) -> None:
    samples = record(silence_sec=args.silence, max_sec=args.max_seconds)
    _run(pipeline.encode_wav(samples), args)


def cmd_transcribe(args: argparse.Namespace) -> None:
    path = Path(args.file)
    if not path.exists():
        sys.exit(f"No such file: {path}")
    if path.suffix.lower() == ".wav" and args.resample:
        data, src_rate = _read_wav_float(path)
        audio_b64 = pipeline.encode_wav(_resample_to(data, src_rate, pipeline.SAMPLE_RATE))
    else:
        audio_b64 = base64.b64encode(path.read_bytes()).decode()
    _run(audio_b64, args)


def main() -> None:
    config.ensure_defaults()
    p = argparse.ArgumentParser(prog="wispy", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=os.environ.get("WISPY_MODEL"),
                   help="oMLX transcription model (default: config/transcribe_model.txt)")
    p.add_argument("--cleanup-model", default=None,
                   help="oMLX cleanup model (default: config/cleanup_model.txt)")
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--context", default="",
                   help="comma-separated terms to bias transcription spelling; "
                        "overrides the saved vocabulary")
    p.add_argument("--no-cleanup", action="store_true")
    p.add_argument("--no-clipboard", dest="clipboard", action="store_false")

    sub = p.add_subparsers(dest="command", required=True)

    rec = sub.add_parser("record", help="record from the microphone")
    rec.add_argument("--silence", type=float, default=1.5)
    rec.add_argument("--max-seconds", type=float, default=300.0)
    rec.set_defaults(func=cmd_record)

    tr = sub.add_parser("transcribe", help="transcribe an existing audio file")
    tr.add_argument("file")
    tr.add_argument("--resample", action="store_true",
                    help="re-encode WAV to 16 kHz mono before sending")
    tr.set_defaults(func=cmd_transcribe)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()