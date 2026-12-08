"""Unit tests for config.py file semantics (isolated CONFIG_DIR)."""

from __future__ import annotations

from wispy import config


def test_get_returns_default_when_no_file(config_dir):
    assert config.get("cleanup_prompt") == config.DEFAULT_CLEANUP_PROMPT


def test_get_returns_file_content(config_dir):
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "cleanup_prompt.txt").write_text("custom prompt")
    assert config.get("cleanup_prompt") == "custom prompt"


def test_get_falls_back_on_empty_file(config_dir):
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "vocabulary.txt").write_text("   \n")
    assert config.get("vocabulary") == config.DEFAULT_VOCABULARY


def test_set_writes_file(config_dir):
    config.set("vocabulary", "Zorb, Blax")
    assert (config_dir / "vocabulary.txt").read_text() == "Zorb, Blax"
    assert config.get("vocabulary") == "Zorb, Blax"


def test_set_default_removes_file(config_dir):
    config.set("vocabulary", "Zorb")
    config.set("vocabulary", config.DEFAULT_VOCABULARY)
    assert not (config_dir / "vocabulary.txt").exists()
    assert config.get("vocabulary") == config.DEFAULT_VOCABULARY


def test_reset_removes_override(config_dir):
    config.set("vocabulary", "Zorb")
    config.reset("vocabulary")
    assert config.get("vocabulary") == config.DEFAULT_VOCABULARY


def test_is_custom_false_for_default_content(config_dir):
    config.ensure_defaults()
    for key in config.ITEMS:
        assert not config.is_custom(key), f"{key} pre-created file should not count as custom"


def test_is_custom_true_for_real_edits(config_dir):
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "vocabulary.txt").write_text("Zorb\nBlax\n")
    assert config.is_custom("vocabulary")


def test_ensure_defaults_creates_all_files(config_dir):
    config.ensure_defaults()
    for item in config.ITEMS.values():
        if item.default:
            assert (config_dir / item.filename).exists()


def test_context_block_empty_by_default(config_dir):
    assert config.get_context_block() == ""


def test_context_block_with_vocabulary_and_info(config_dir):
    config.set("vocabulary", "Zorblax, Grafana")
    config.set("personal_info", "Name: Ada\nEmail:\nCompany: Acme")
    block = config.get_context_block()
    assert "Zorblax, Grafana" in block
    assert "Name: Ada" in block
    assert "Company: Acme" in block
    assert "Email:" not in block.replace("Email:", "", 0) or "Email:\n" not in block


def test_vocabulary_line(config_dir):
    config.set("vocabulary", "# comment\nZorblax, Grafana")
    assert config.get_vocabulary_line() == "Zorblax, Grafana"


def test_context_toggle(config_dir):
    assert config.context_enabled() is True
    config.set_context_enabled(False)
    assert config.context_enabled() is False
    config.set_context_enabled(True)


# --- model list filtering ------------------------------------------------------

def test_get_model_lists_filters(config_dir, monkeypatch):
    models = [
        {"id": "parakeet-tdt-0.6b-v2", "model_type": "audio_stt"},
        {"id": "gemma-4-E2B-it-qat-4bit", "model_type": "vlm"},
        {"id": "qwen3-vl-8b", "model_type": "vlm"},          # no audio
        {"id": "gemma-4-26B-dflash2-draft", "model_type": "vlm"},  # draft, no dflash filter for audio? 
        {"id": "llama-3-8b", "model_type": "llm"},
        {"id": "llama-3-8b-dflash2", "model_type": "llm"},   # draft, excluded
        {"id": "embedding-gemma", "model_type": "embedding"},
    ]
    monkeypatch.setattr(config, "get_omlx_models_admin", lambda timeout=30: models)
    audio, cleanup = config.get_model_lists()

    audio_ids = {m["id"] for m in audio}
    assert "parakeet-tdt-0.6b-v2" in audio_ids          # audio_stt
    assert "gemma-4-E2B-it-qat-4bit" in audio_ids       # gemma-4 vlm
    assert "qwen3-vl-8b" not in audio_ids               # non-gemma vlm
    assert "llama-3-8b" not in audio_ids

    cleanup_ids = {m["id"] for m in cleanup}
    assert "llama-3-8b" in cleanup_ids
    assert "llama-3-8b-dflash2" not in cleanup_ids      # drafts excluded
    assert "embedding-gemma" not in cleanup_ids
    assert "gemma-4-E2B-it-qat-4bit" in cleanup_ids     # vlm is text-capable


def test_get_model_lists_unreachable(config_dir, monkeypatch):
    monkeypatch.setattr(config, "get_omlx_models_admin", lambda timeout=30: [])
    audio, cleanup = config.get_model_lists()
    assert audio == [] and cleanup == []
    assert config.context_enabled() is True