"""Tests for provider resolution and knowledge base path handling."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from agentic_rag.config import Settings


def _settings(**overrides) -> Settings:
    """Build Settings without reading the developer's real .env."""
    base = {"OPENAI_API_KEY": "sk-test", "_env_file": None}
    return Settings(**{**base, **overrides})


# --------------------------------------------------------------------------
# Provider resolution
# --------------------------------------------------------------------------

def test_auto_selects_openai_when_no_azure_key():
    assert _settings(LLM_PROVIDER="auto").provider == "openai"


def test_auto_selects_azure_once_the_azure_key_is_filled_in():
    settings = _settings(
        LLM_PROVIDER="auto",
        AZURE_OPENAI_API_KEY="azure-key",
        AZURE_OPENAI_ENDPOINT="https://example.openai.azure.com/",
    )
    assert settings.provider == "azure"


def test_explicit_provider_wins_over_auto_detection():
    settings = _settings(
        LLM_PROVIDER="openai",
        AZURE_OPENAI_API_KEY="azure-key",
    )
    assert settings.provider == "openai"


def test_missing_openai_key_is_rejected_with_a_useful_message():
    with pytest.raises(ValidationError, match="OPENAI_API_KEY"):
        Settings(OPENAI_API_KEY="", LLM_PROVIDER="openai", _env_file=None)


def test_azure_without_an_endpoint_is_rejected():
    with pytest.raises(ValidationError, match="AZURE_OPENAI_ENDPOINT"):
        Settings(
            LLM_PROVIDER="azure",
            AZURE_OPENAI_API_KEY="azure-key",
            AZURE_OPENAI_ENDPOINT="",
            _env_file=None,
        )


# --------------------------------------------------------------------------
# Knowledge base path
# --------------------------------------------------------------------------

def test_relative_path_resolves_against_the_repo_root(tmp_path, monkeypatch):
    # Run from somewhere else entirely; the default must still be found.
    monkeypatch.chdir(tmp_path)
    resolved = _settings().knowledge_base_file
    assert resolved.is_file()
    assert resolved.name == "knowledge_base.txt"


def test_relative_path_prefers_the_current_directory(tmp_path, monkeypatch):
    local = tmp_path / "knowledge_base.txt"
    local.write_text("# local\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert _settings().knowledge_base_file == local.resolve()


def test_absolute_path_is_used_as_is(tmp_path):
    target = tmp_path / "custom.txt"
    settings = _settings(KNOWLEDGE_BASE_PATH=str(target))
    assert settings.knowledge_base_file == target


# --------------------------------------------------------------------------
# Bounds
# --------------------------------------------------------------------------

def test_top_k_must_be_positive():
    with pytest.raises(ValidationError):
        _settings(TOP_K=0)


def test_max_retrieval_turns_has_an_upper_bound():
    with pytest.raises(ValidationError):
        _settings(MAX_RETRIEVAL_TURNS=500)
