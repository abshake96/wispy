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

Requires an oMLX server with an audio-capable Gemma 4 model (default:
`gemma-4-E2B-it-qat-4bit`). The app handles this for you: on launch it
detects a running server, starts it via the `omlx` CLI when installed,
and offers in-menu install/download flows otherwise (⚙️ **Setup oMLX**).
API key resolution order: `$OMLX_API_KEY` → menu-editable config file →
`~/.omlx/settings.json`.

## Menubar app

```bash
uv run wispy-app
```

- Menu-bar icons: minimal 22×24 W-spline waveforms (static fallbacks remain
  24×24) with 4-pixel anti-aliased strokes, vertically centered — static white idle for low power use, 12-frame red recording at
  10 fps, and a 12-frame golden-yellow traveling transcription wave at 5 fps.
  Both busy states share one continuous phase in either direction, with no idle
  gap during the handoff.
  Error and setup keep static fallbacks. Customize the
  control points with the offline `tools/waveform_editor.html` (JSON
  import/export), then regenerate with
  `uv run python tools/make_waveform_icons.py --spline tools/waveform_spline.json`.
  Static fallbacks use `uv run python tools/make_icons.py`.
- Models submenu: pick transcribe/cleanup models from the live oMLX list
- PTT: hold Right Option (requires Accessibility + Microphone permissions)
- Recorder teardown stops intake, drains audio immediately, and performs native
  PortAudio cleanup on a bounded daemon thread so a hung close cannot wedge
  recording → transcription
- 30s capture cap (Gemma 4 audio tower limit); sub-threshold captures are skipped
- Config *values* are read fresh on every dictation (no reload needed);
  **Reload Configs** refreshes menu state (e.g. Reset items) after edits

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

- `OMLX_BASE_URL` — server origin (default `http://localhost:8000`; `/v1` is appended)
- `OMLX_API_KEY` — API key (highest precedence)

## Development

```bash
uv run pytest                      # unit tests (no server needed — HTTP is mocked)
uv run python -m evals.run_evals   # cleanup-prompt eval suite (needs oMLX running)
```

See [AGENTS.md](AGENTS.md) for architecture and the macOS/rumps constraints
that shape the code.