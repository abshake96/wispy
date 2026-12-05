# wispy

Tiny Wispr-style dictation for macOS. Two ways to run it:

- **`wispy-app`** — menu-bar app: hold **Right Option**, speak, release →
  cleaned text is pasted at your cursor (original clipboard restored).
- **`wispy`** — CLI for scripting/testing: `wispy record` or `wispy transcribe FILE`.

Pipeline (shared by both): transcribe with **Gemma 4 E2B QAT** over your local
[omlx](http://localhost:8000) server (`input_audio` chat completions), then a
**cleanup pass** that fixes punctuation and strips fillers. Vocabulary and
personal info are injected into both passes for exact spelling.

## Setup

```bash
uv sync
```

Requires a running oMLX server with an audio-capable Gemma 4 model loaded
(default: `gemma-4-E2B-it-qat-4bit`). API key resolution order:
`$OMLX_API_KEY` → menu-editable config file → `~/.omlx/settings.json`.

## Menubar app

```bash
uv run wispy-app
```

- 🎤 idle · 🔴 recording · ⏳ transcribing/cleaning · ⚠️ error (+ notification)
- PTT: hold Right Option (requires Accessibility + Microphone permissions)
- 30s capture cap (Gemma 4 audio tower limit); sub-threshold captures are skipped

## Config — editable in the menu, stored as plain text

Everything editable lives in `~/Library/Application Support/Wispy/config/`
as plain-text files (see **Show config files…** in the menu). Edits take
effect on the next dictation — no reload needed.

| File | Purpose |
|---|---|
| `cleanup_prompt.txt` | The cleanup-pass prompt |
| `vocabulary.txt` | Terms to spell exactly, one per line (`#` comments ignored) |
| `personal_info.txt` | Labeled lines about you (`Name: …`) for correct spelling |
| `transcribe_model.txt` | oMLX model id for transcription |
| `cleanup_model.txt` | oMLX model id for cleanup |
| `omlx_api_key.txt` | API key (env var wins) |

A file's absence (or empty content) means "use the default"; **Reset to
Default** in the menu deletes the override.

## CLI

```bash
uv run wispy record                              # Enter or silence to stop
uv run wispy transcribe meeting.m4a
uv run wispy transcribe weird.wav --resample     # re-encode WAV to 16k mono
uv run wispy --context "Priyanka, Grafana" transcribe x.wav   # one-off bias terms
uv run wispy --no-cleanup transcribe x.wav       # raw transcription only
```

CLI flags (`--model`, `--cleanup-model`, …) override the config files;
`--context` overrides the saved vocabulary for that run.

## Env vars

- `OMLX_BASE_URL` — server URL (default `http://localhost:8000/v1`)
- `OMLX_API_KEY` — API key (highest precedence)