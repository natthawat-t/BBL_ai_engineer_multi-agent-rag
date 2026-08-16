"""Environment-driven settings.

Supports the public OpenAI API and an Azure OpenAI deployment behind the same
interface, because the deployment name (``gpt-5-mini``) is identical on both.
Switching providers is a matter of filling in the Azure vars — no code change.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["openai", "azure", "auto"]

# Repo root, i.e. the directory holding main.py and knowledge_base.txt.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime configuration, read from the environment and ``.env``."""

    # --- Provider ---------------------------------------------------------
    LLM_PROVIDER: Provider = "auto"

    OPENAI_API_KEY: str = ""

    AZURE_OPENAI_ENDPOINT: str = ""
    AZURE_OPENAI_API_KEY: str = ""
    AZURE_OPENAI_DEPLOYMENT: str = "gpt-5-mini"
    AZURE_OPENAI_API_VERSION: str = "2024-12-01-preview"

    # --- Models -----------------------------------------------------------
    RETRIEVER_MODEL: str = "gpt-5-mini"
    REPORTER_MODEL: str = "gpt-5-mini"

    # --- Retrieval --------------------------------------------------------
    KNOWLEDGE_BASE_PATH: str = "knowledge_base.txt"
    TOP_K: int = Field(default=4, ge=1, le=20)
    # Ceiling on the merged context after several searches are deduplicated.
    # Keeps a broad question from handing the reporter half the corpus.
    MAX_CONTEXT_SNIPPETS: int = Field(default=10, ge=1, le=40)
    # Caps the retriever's tool-call loop. One turn per search plus a final
    # message, so 6 allows a handful of query reformulations and no runaway.
    MAX_RETRIEVAL_TURNS: int = Field(default=6, ge=2, le=20)

    # --- Observability ----------------------------------------------------
    TRACING_ENABLED: bool = False

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )

    @property
    def knowledge_base_file(self) -> Path:
        """Absolute path to the knowledge base.

        A relative path is tried against the current directory first, then
        against the repo root, so ``python /path/to/main.py`` works from
        anywhere instead of only from the project directory.
        """
        path = Path(self.KNOWLEDGE_BASE_PATH).expanduser()
        if path.is_absolute():
            return path
        if path.is_file():
            return path.resolve()
        return (_PROJECT_ROOT / path).resolve()

    @property
    def provider(self) -> Literal["openai", "azure"]:
        """Resolve ``auto`` to a concrete provider."""
        if self.LLM_PROVIDER != "auto":
            return self.LLM_PROVIDER  # type: ignore[return-value]
        return "azure" if self.AZURE_OPENAI_API_KEY.strip() else "openai"

    @model_validator(mode="after")
    def _require_credentials(self) -> "Settings":
        if self.provider == "azure":
            if not self.AZURE_OPENAI_ENDPOINT.strip():
                raise ValueError("AZURE_OPENAI_ENDPOINT is required when using Azure")
        elif not self.OPENAI_API_KEY.strip():
            raise ValueError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and fill it in."
            )
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings instance. Call ``get_settings.cache_clear()`` in tests."""
    return Settings()
