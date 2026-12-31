# AGENTS.md

## Project Overview

**wispy** is a tiny macOS dictation tool (Wispr Flow alternative): hold Right Option → speak → release → cleaned text is transcribed and pasted at the cursor.

- **Transcription**: Gemma 4 E2B QAT (multimodal audio input) served by a local [oMLX](https://omlx.ai) server over its OpenAI-compatible API (`/v1/chat/completions` with `input_audio` content parts).
- **Cleanup**: a second text pass (same or different model) that fixes punctuation, strips fillers, and resolves self-corrections.
- **Two entry points**: `wispy` (CLI, for scripting/testing) and `wispy-app` (rumps menu-bar app, the primary UX). Both share the same pipeline and config.

### Architecture

```
src/wispy/
├── main.py          # wispy-app entry: pynput PTT hotkey, worker thread, paste-at-cursor
├── cli.py           # wispy CLI entry: record / transcribe subcommands
├── pipeline.py      # OmlxClient + build_transcribe_prompt + transcribe_and_cleanup (two passes)
├── omlx_api.py      # THE oMLX HTTP layer: base_url (env OMLX_BASE_URL), api key, ping, admin models
├── omlx_manager.py  # oMLX server detection/startup, default-model download via admin API
├── recorder.py      # Recorder: mic capture + bounded async PortAudio teardown (shared by CLI and app)
├── warmup.py        # background model warm-up: poll residency, trigger loads
├── menubar.py       # rumps menu-bar UI, oMLX setup section, status icon state machine
├── config.py        # Item registry: plain-text config files + defaults + model-list filtering
├── context.py       # macOS Accessibility capture (focused app/field) → prompt block
├── paths.py         # config/log locations, dev vs bundled
tools/
├── ax_probe.py      # CLI to dump AX attributes of the focused element (context debugging)
├── make_icons.py    # generates static fallback icons in src/wispy/icons/
├── make_waveform_icons.py  # generates spline waveform frames in src/wispy/icons/
├── waveform_editor.html  # offline draggable spline editor with JSON import/export
└── waveform_spline.json  # editable W control points
evals/
└── run_evals.py     # cleanup-prompt evaluation suite (14 cases)
tests/
├── conftest.py          # shared fixtures: config_dir isolation + HTTP mocks
│                        # (FakeResponse/FakeHTTPError/patch_urlopen) — reuse,
│                        # don't re-create per file
├── test_*.py            # unit tests (pytest; HTTP mocked, no server needed)
│                      # (test_warmup.py covers the residency-polling warmer)
└── test_menubar_callbacks.py  # headless rumps menu tests (macOS-only; skips
                         # server-dependent cases when oMLX is unreachable)
```

### Key runtime dependencies

- **oMLX server** on `http://localhost:8000` (NOT bundled; NOT on PyPI — installed via .app or git). oMLX is only needed as a running HTTP server; wispy never imports it.
- Python 3.12, uv for env/dependency management.

## Setup Commands

```bash
uv sync                          # install deps into .venv
uv run wispy --help              # CLI works
uv run wispy-app                 # menu-bar app (needs mic + Accessibility permissions)
```

Requires a running oMLX server with an audio-capable Gemma 4 model (e.g. `gemma-4-E2B-it-qat-4bit`). The app auto-detects and can start/download (see `omlx_manager.py`). API key resolution order: `$OMLX_API_KEY` → `~/Library/Application Support/Wispy/config/omlx_api_key.txt` → `~/.omlx/settings.json`.

## Development Workflow

```bash
uv run wispy transcribe FILE.wav [--resample]   # transcribe an audio file (fast iteration)
uv run wispy record                              # mic recording (Enter/silence to stop)
uv run wispy-app                                 # menubar app; logs go to stderr in dev
uv run python tools/ax_probe.py [--watch SECS]   # inspect what AX exposes in any app
```

Test audio files used during development: `/tmp/ctx.wav` (keyword biasing), `/tmp/verbatim.wav` (self-correction), `/tmp/wisprtest.wav`. Generate more with `say -o /tmp/t.aiff "..."` + `ffmpeg -ar 16000 -ac 1`.

## Testing Instructions

```bash
uv run pytest                        # unit tests (fast; no server/network needed)
uv run python -m evals.run_evals     # cleanup-prompt eval suite (must be 14/14; needs oMLX)
```

**Run `uv run pytest` after every change**; run evals after any change to the cleanup
prompt or cleanup model. Add/update unit tests for code you change. New oMLX-facing
logic goes in `omlx_api.py` (mocked-HTTP tests in `tests/test_omlx_api.py`).

**Critical rules for evals:**

- Eval cases must be **novel patterns, never copies of the few-shot examples inside the cleanup prompt** — testing with the prompt's own examples only proves copying. When adding cases, invent new domains/structures.
- Run the evals after ANY change to the cleanup prompt (`DEFAULT_CLEANUP_PROMPT` in `config.py`) or the cleanup model.
- If a config file exists on disk with old content, it overrides code defaults: `uv run python -c "from wispy import config; config.reset('cleanup_prompt')"` after changing defaults.
- Match tolerance: results are checked with `expected.lower() in result.lower()`; minor punctuation differences are acceptable.

Smoke checks before committing:

```bash
uv run pytest -q                                            # all unit tests
uv run wispy --no-clipboard transcribe /tmp/ctx.wav          # end-to-end
uv run wispy-app                                             # boots to Ready
```

## Code Style

- Python 3.12, `from __future__ import annotations`, type hints throughout.
- src layout: `src/wispy/`, built with `uv_build` backend.
- Config is **plain-text files** under `~/Library/Application Support/Wispy/config/`, one file per setting, read fresh on every use. Absent/empty file ⇒ default. Never add a database or binary config.
- Editable settings live in the `Item` registry in `config.py` (`ITEMS` dict) — menu entries and get/set/reset are generated from it. Add new settings there, don't hand-roll accessors.

## Hard-Won Constraints (do not regress)

These cost significant debugging time; each is a known macOS/rumps pitfall:

1. **`rumps.alert()` and `rumps.Window` hang menu-bar (LSUIElement) apps.** Dialogs never appear and the app freezes. Use status-line updates (`set_status`) instead. Never add confirmation dialogs.
2. **`rumps.notification()` needs a bundled .app** (CFBundleIdentifier in Info.plist). Fails in dev. Prefer status updates.
3. **Rebuilding the menu inside a menu callback hangs the UI.** `_rebuild_menu()` is only safe from the "Reload Configs" / background threads, never directly from a menu item's callback.
4. **Menu rebuilds must `self.menu.clear()` first** or items duplicate.
5. **Status icon updates go through `_pending` + the 0.2s `_tick` timer** (thread-safety with rumps). The last `set_status` call wins. `_rebuild_menu()` re-derives the status from oMLX state (it no longer forces idle — that caused a lying "Ready" icon during incomplete setup); don't fight it with a `set_status` right after.
5b. **Menu-bar icons are PNGs; waveform frames are 22×24 and static fallbacks remain 24×24** in `src/wispy/icons/`. Static fallbacks come from `design/icons-src/` via `tools/make_icons.py`; spline waveform frames come from `tools/make_waveform_icons.py`: idle static white W (1 frame for low power use), recording red (12 frames at 10 fps) and transcribing golden yellow (12 frames at 5 fps) share the same phase in either handoff direction via a separate 0.1s waveform timer; busy-to-busy handoffs preserve the frame without an idle gap, and the status timer remains 0.2s. Error and setup keep static fallbacks. Red recording and golden transcription frames use rumps `template=False`; white frames use `template=True`. Customize control points with the offline `tools/waveform_editor.html` and `tools/waveform_spline.json`; frames use a 4-pixel Catmull–Rom spline stroke with a 4-pixel upward offset after animation, rendered at 16× supersampling and downsampled to anti-aliased RGBA, then cropped one pixel per side to 22×24; static fallbacks remain binary-alpha. New states = add generator metadata + `FRAME_COUNTS`/`TEMPLATE_BY_STATE` + a state tuple; don't hand-edit PNGs. Animation stays in the main-run-loop status/waveform timers—never rebuild the menu to animate.
6. **oMLX requires auth even on `/v1/models`** — `omlx_api.ping()` returns `up_unauthorized` on 401, which counts as "server running".
7. **`OMLX_BASE_URL` is honored everywhere** via `omlx_api.base_url()` — never hardcode `localhost:8000` in a new call site.
8. **Gemma 4 audio input caps at ~30s** clips (25 tokens/sec). `MAX_SECONDS = 30.0` in main.py.
9. **Context injection is split**: transcription pass gets the *light* block (no nearby field text — it's noise and measurably degraded output), cleanup pass gets the full block. Don't unify them.
10. **Terminal AX values are screen buffers, not documents** — cursor range is fake `(0,0)`; terminals get the whole cleaned screen instead of cursor slicing.
11. **App-level semantic hints beat AX roles**: Electron apps report generic `AXWebArea`; `_APP_FIELD_HINTS` in `context.py` maps bundle IDs to semantic descriptions. VS Code exposes no editor text via AX at all — window title (filename) is the signal.
12. **The mic must open BEFORE AX context capture** in `_start_recording`: capture does up to ~1000 IPC round-trips on complex AX trees and would clip the first slice of speech. Still on the key-down path (snapshot stays the dictation target); the cap timer starts before capture so a raising capture can't wedge the PTT key.
13. **Key-release and the 30s cap share `_finish_recording()`** — never re-split them (the old split dropped capped audio and wedged the icon). If both fire simultaneously, `_stop_recording()` returns the `_STOPPED_ELSEWHERE` sentinel and the caller must no-op — the winner owns the status transition. `_rec_lock` is an `RLock` held across start/stop/finish so overlapping lifecycle calls cannot clear a newer handoff. `_recording_generation` invalidates stale cap/watchdog callbacks; `_recording_handoff` keeps work pending from capture stop until enqueue, and `_transcribing_handoff` distinguishes approved speech so no-speech completion never flashes “Transcribing…”. `_job_condition` makes dequeue and `_worker_active` assignment atomic with `has_pending_work()`.

## Screenshot-context experiment — negative result (2026-12-30)

A screenshot-context prototype was evaluated and removed; it is not part of the current
pipeline. Do not make screenshots the default for verbatim dictation without a broader
real-window study.

- **Coverage:** 4 synthetic cases × 3 resolutions (1024/2048/4096) × 4 modes (`ax`,
  `screenshot_cleanup`, `screenshot_transcribe`, `screenshot_both`) = **48 pipeline runs**.
  A separate real-Ghostty phrase test checked whether dense visible text was actually used.
- **Accuracy:** no resolution-dependent accuracy gain was found. In the targeted Ghostty
  clip, no-context and `screenshot_cleanup` produced `LFM30MLX ... LLM Rauta ... ways`;
  transcription/both produced `LFM3 OMLX` but still misread `LLM Router` and `Vaice`.
  Cleanup outputs were rejected as inflated (for example, 154 chars > a 122-char cap),
  so the raw transcription was retained.
- **Local timing/payload check** (median of 3 on the real Ghostty capture; clipboard and
  keystroke mocked with real settle delays, no GUI paste):

  | Max side | Encode | PNG payload | Paste path |
  |---|---:|---:|---:|
  | 1024 | 15.7 ms | 479.4 KB | 236.5 ms |
  | 2048 | 50.4 ms | 1311.9 KB | 240.1 ms |
  | 4096 | 165.4 ms | 3145.3 KB | 236.5 ms |

- **Decision:** keep AX metadata or no context for normal dictation. Screenshots may only
  be reconsidered as an opt-in, narrowly scoped disambiguation aid; they are not a general
  OCR improvement.

14. **PortAudio teardown must not block the PTT thread** — `Recorder.abort()` disables callback intake under `_callback_lock`, `stop()` drains captured audio immediately, and native `close()` (with `abort()` fallback) runs on a daemon thread bounded by `TEARDOWN_TIMEOUT_S`. Never make recording → transcription wait on a native PortAudio close that can hang.

## oMLX Integration

- All HTTP goes through `omlx_api.py`: `base_url()` (env `OMLX_BASE_URL`), `api_key()`
  (env → Wispy config → `~/.omlx/settings.json`), `request()`, `ping()`, `admin_models()`.
- Model lists: `config.get_model_lists()` does ONE admin-API fetch → (audio-capable,
  cleanup-suitable). Filter rules: only `audio_stt` + Gemma 4 `vlm` models take audio
  (Qwen/Inkling VLMs are text+image only); DFlash2 models excluded (draft models).
  Menu-build callers pass `timeout=3` — the fetch runs on the rumps main thread and
  a hung server must not freeze the UI (falls back to Edit… items).
- Default provisioning model: `omlx_manager.DEFAULT_MODEL_ID` = `config.DEFAULT_TRANSCRIBE_MODEL`.
- oMLX is not a Python dependency of wispy. Install paths: .app from omlx.ai (recommended), or pip from git into an isolated venv (see `omlx_manager.install_via_pip`). Never add `omlx` to pyproject dependencies.

## Gotchas

- `config.is_custom()` compares content against the default — pre-created default files don't count as customized (so Reset items stay hidden until real edits).
- After externally editing a config file, click **Reload Configs** in the menu to refresh menu state (reset buttons appear/hide).
- Git identity: commits are made with the machine's default git config; no special requirements.
- `.python-version` pins 3.12; system Python is 3.9 — always use `uv run`.