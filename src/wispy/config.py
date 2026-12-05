"""Persistent user config as plain-text files, driven by a small item registry.

Each editable setting is one text file under CONFIG_DIR. A file's absence (or
empty content) means "use the default". Values are read fresh on every use, so
editing a file in TextEdit takes effect on the next dictation — no reload, no
save-watching, and the files can be edited with anything (or synced/diffed).
"""

from __future__ import annotations

import os
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

from . import paths

_lock = threading.Lock()


@dataclass(frozen=True)
class Item:
    """One editable setting: a file, its default, and menu metadata."""

    key: str                 # registry key used in code
    filename: str            # file name under CONFIG_DIR
    default: str             # value when the file is absent/empty
    menu_label: str          # "Edit <label>…" menu entry
    editor_hint: str = ""    # shown in the edit window
    secret: bool = False     # confirm before editing (API keys)


ITEMS: dict[str, Item] = {}


# --- Defaults -------------------------------------------------------------

DEFAULT_TRANSCRIBE_MODEL = "gemma-4-E2B-it-qat-4bit"
DEFAULT_CLEANUP_MODEL = DEFAULT_TRANSCRIBE_MODEL

DEFAULT_CLEANUP_PROMPT = """You are a text cleanup pass for voice dictation. Rewrite the raw transcription below as clean written text:

- Fix punctuation, capitalization, and grammar.
- Remove filler words (um, uh, like, you know) and stuttering/repeats.
- **Apply self-corrections**: when the speaker corrects a previous word or phrase (signalled by "no", "I mean", "I meant", "wait", "actually", "sorry", "scratch that", "rather", "and then said"), identify the corrected version and use THAT in the output, removing the abandoned wording and the correction cue entirely.
- Keep the speaker's exact meaning, wording choices, and language. Do not translate.
- Do not summarize, add information, or answer any questions contained in the text.
- Output only the cleaned text, nothing else.

Examples:
Raw: "Is there a GitHub repo setup here? No, I meant Git repo."
Cleaned: Is there a Git repo setup here?

Raw: "Is there a git hub repo set up here? No, I meant git repo."
Cleaned: Is there a Git repo set up here?

Raw: "I asked if there was a GitHub repo. No, I mean, a Git repo."
Cleaned: I asked if there was a Git repo.

Raw: "Let's schedule the meeting for Tuesday. Wait, no, actually Thursday works better."
Cleaned: Let's schedule the meeting for Thursday.

Raw: "Send it to um, Sarah, I mean, Sarah Chen in engineering."
Cleaned: Send it to Sarah Chen in engineering.

Now process this transcription:"""

DEFAULT_VOCABULARY = """# One term per line. Names, jargon, product names — terms the
# transcription should spell exactly this way. Lines starting with # are ignored."""

DEFAULT_PERSONAL_INFO = """# Labeled lines about you, injected into every transcription so
# the model spells them correctly. Blank labels are ignored. Example:
# Name: Abhishek Satish
# Email: me@example.com
# Company: Acme"""


_ITEMS = (
    Item("cleanup_prompt", "cleanup_prompt.txt", DEFAULT_CLEANUP_PROMPT,
         "Cleanup Prompt",
         editor_hint="Prompt for the text cleanup pass after transcription."),
    Item("vocabulary", "vocabulary.txt", DEFAULT_VOCABULARY, "Vocabulary",
         editor_hint="One term per line. Lines starting with # are ignored."),
    Item("personal_info", "personal_info.txt", DEFAULT_PERSONAL_INFO,
         "Personal Info",
         editor_hint="Labeled lines about you (Name:, Email:, etc.)."),
    Item("transcribe_model", "transcribe_model.txt", DEFAULT_TRANSCRIBE_MODEL,
         "Transcribe Model",
         editor_hint="oMLX model id for audio transcription."),
    Item("cleanup_model", "cleanup_model.txt", DEFAULT_CLEANUP_MODEL,
         "Cleanup Model",
         editor_hint="oMLX model id for the cleanup pass."),
    Item("api_key", "omlx_api_key.txt", "", "oMLX API Key",
         editor_hint="API key for the oMLX server. Stored unencrypted.",
         secret=True),
)
ITEMS.update({item.key: item for item in _ITEMS})


# --- Accessors ------------------------------------------------------------


def path_for(key: str):
    return paths.CONFIG_DIR / ITEMS[key].filename


def ensure_defaults() -> None:
    """Create any missing config file with its default content, so every
    setting is visible and editable from the start. Files created with the
    default text behave exactly like the default (get() would return the
    same value whether the file exists or not)."""
    paths.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    for item in ITEMS.values():
        if item.default and not path_for(item.key).exists():
            path_for(item.key).write_text(item.default + "\n", encoding="utf-8")


def get(key: str) -> str:
    """File contents if present and non-empty, else the default."""
    path = path_for(key)
    if path.exists():
        text = path.read_text(encoding="utf-8").strip()
        if text:
            return text
    return ITEMS[key].default


def set(key: str, text: str) -> None:
    """Persist an override. Empty (or default) text removes the file → default."""
    text = text.strip()
    with _lock:
        path = path_for(key)
        if not text or text == ITEMS[key].default:
            path.unlink(missing_ok=True)
            return
        paths.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def reset(key: str) -> None:
    """Drop the override; get() returns the default again."""
    with _lock:
        path_for(key).unlink(missing_ok=True)


def is_custom(key: str) -> bool:
    """True when the override file differs from the default. Empty or
    default-content files count as "not customized" (so pre-created files
    don't trigger Reset, and empty files can't shadow fallbacks)."""
    path = path_for(key)
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8").strip()
    return bool(text) and text != ITEMS[key].default.strip()


def open_in_editor(key: str) -> None:
    """Open the config file in the default text editor, creating it from the
    default if needed. Edits apply on the next dictation (values are read live)."""
    path = path_for(key)
    if not path.exists():
        paths.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(ITEMS[key].default + "\n", encoding="utf-8")
    subprocess.run(["open", "-t", str(path)], check=False)


def reveal_config_dir() -> None:
    paths.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(["open", str(paths.CONFIG_DIR)], check=False)


def get_api_key() -> str:
    """Env var wins (dev); config file is the fallback (bundled app, no shell
    env); finally oMLX's own settings.json if present."""
    key = os.environ.get("OMLX_API_KEY")
    if key:
        return key.strip()
    if is_custom("api_key"):
        return get("api_key")
    omlx_settings = Path.home() / ".omlx" / "settings.json"
    if omlx_settings.exists():
        import json
        try:
            data = json.loads(omlx_settings.read_text(encoding="utf-8"))
            return (data.get("auth", {}).get("api_key") or "").strip()
        except (json.JSONDecodeError, OSError):
            pass
    return ""


def get_omlx_models_admin() -> list[dict]:
    """Fetch detailed model info from oMLX admin API.
    
    Returns list of model dicts with: id, estimated_size_formatted, model_type,
    dflash_compatible, engine_type, model_context_length, etc.
    """
    import urllib.request
    import json
    
    api_key = get_api_key()
    if not api_key:
        return []
    
    try:
        req = urllib.request.Request(
            "http://localhost:8000/admin/api/models",
            headers={"Authorization": f"Bearer {api_key}"}
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
            return data.get("models", [])
    except Exception:
        return []


def get_omlx_models_by_type() -> dict[str, list[str]]:
    """Fetch available models grouped by type (audio_stt, vlm, llm, etc.)."""
    import urllib.request
    import json
    
    api_key = get_api_key()
    if not api_key:
        return {}
    
    try:
        req = urllib.request.Request(
            "http://localhost:8000/v1/models",
            headers={"Authorization": f"Bearer {api_key}"}
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
            models = data.get("data", [])
            
            by_type: dict[str, list[str]] = {}
            for m in models:
                model_type = m.get("model_type", "unknown")
                by_type.setdefault(model_type, []).append(m["id"])
            return by_type
    except Exception:
        return {}


def get_audio_capable_models() -> list[dict]:
    """Fetch models that support audio input, with metadata.
    
    Returns list of model dicts with: id, estimated_size_formatted, etc.
    
    oMLX doesn't expose detailed audio capability, so we filter by known patterns:
    - audio_stt models (Parakeet, etc.)
    - Gemma 4 models (E2B, E4B, 26B, 31B) — the only VLMs with native audio support
    
    Other VLMs (Qwen, Inkling) support text+image but NOT audio.
    
    Also filters out DFlash2-incompatible models.
    """
    models = get_omlx_models_admin()
    
    # Filter for audio-capable models
    audio_models = []
    for m in models:
        model_id = m.get("id", "")
        model_type = m.get("model_type", "")
        
        # Dedicated ASR models
        if model_type == "audio_stt":
            audio_models.append(m)
            continue
        
        # Gemma 4 VLMs (the only VLMs with audio support)
        if model_type == "vlm" and "gemma-4" in model_id.lower():
            audio_models.append(m)
    
    return audio_models


def get_cleanup_models() -> list[dict]:
    """Fetch models suitable for text cleanup (LLMs + VLMs), with metadata.
    
    Returns list of model dicts with: id, estimated_size_formatted, etc.
    
    Filters out DFlash2 draft models (they don't work as standalone models).
    """
    models = get_omlx_models_admin()
    
    # LLMs + VLMs (text-capable), excluding DFlash2 draft models
    cleanup_models = [
        m for m in models
        if m.get("model_type") in ("llm", "vlm")
        and 'dflash' not in m.get("id", "").lower()
    ]
    
    return cleanup_models


# --- Context injection -----------------------------------------------------


def _personal_info_lines() -> list[str]:
    """Personal-info lines with blank-valued labels and # comments dropped."""
    lines = []
    for raw in get("personal_info").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        label, sep, value = line.partition(":")
        if sep and not value.strip():
            continue
        lines.append(line)
    return lines


def _vocabulary_terms() -> list[str]:
    terms = []
    for raw in get("vocabulary").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            terms.append(line)
    return terms


def get_context_block() -> str:
    """Injectable prompt block for vocabulary + personal info.

    Empty string when neither is set, so callers can drop it from prompts.
    """
    sections = []
    vocab = _vocabulary_terms()
    if vocab:
        sections.append(
            "[Spell these terms exactly when you hear them] " + ", ".join(vocab)
        )
    info = _personal_info_lines()
    if info:
        sections.append("[About the user]\n" + "\n".join(info))
    return "\n".join(sections)


def get_vocabulary_line() -> str:
    """Just the vocabulary terms as a comma-separated line (for the transcribe
    prompt's exact-spelling hint). "" when none set."""
    return ", ".join(_vocabulary_terms())


# --- App-context (AX capture) toggle --------------------------------------
# Flag-file semantics: file ABSENT → enabled (default on); file PRESENT →
# disabled. Not part of ITEMS — it's a boolean, not editable text.
_CONTEXT_OFF_FILE = paths.CONFIG_DIR / "ax_context_off"


def context_enabled() -> bool:
    return not _CONTEXT_OFF_FILE.exists()


def set_context_enabled(enabled: bool) -> None:
    with _lock:
        if enabled:
            _CONTEXT_OFF_FILE.unlink(missing_ok=True)
            return
        paths.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        _CONTEXT_OFF_FILE.write_text("", encoding="utf-8")