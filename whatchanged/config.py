"""WhatChanged configuration via Pydantic settings."""

from __future__ import annotations

import logging
from enum import Enum
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMProvider(str, Enum):
    """Supported LLM providers."""

    OLLAMA = "ollama"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GROQ = "groq"
    MISTRAL = "mistral"
    TOGETHER = "together"


class DiscoveryAlgorithm(str, Enum):
    """Supported causal discovery algorithms."""

    PC = "pc"
    GES = "ges"
    FCI = "fci"


# ── Model defaults per provider ────────────────────────────────
_DEFAULT_MODELS: dict[LLMProvider, str] = {
    LLMProvider.OLLAMA: "llama3.1",
    LLMProvider.OPENAI: "gpt-4o",
    LLMProvider.ANTHROPIC: "claude-sonnet-4-5-20250929",
    LLMProvider.GROQ: "llama-3.1-70b-versatile",
    LLMProvider.MISTRAL: "mistral-large-latest",
    LLMProvider.TOGETHER: "meta-llama/Llama-3-70b-chat-hf",
}


class WhatChangedSettings(BaseSettings):
    """Application settings loaded from env vars / .env file."""

    model_config = SettingsConfigDict(
        env_prefix="WHATCHANGED_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── LLM ─────────────────────────────────────────────────────
    llm_provider: LLMProvider = Field(
        default=LLMProvider.OLLAMA,
        description="LLM provider to use for explanations",
    )
    llm_model: str = Field(
        default="",
        description="Model name override. Empty = use provider default",
    )
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_max_retries: int = Field(default=3, ge=1, le=10)

    # ── Causal Discovery ────────────────────────────────────────
    discovery_algorithm: DiscoveryAlgorithm = Field(
        default=DiscoveryAlgorithm.PC,
        description="Algorithm for causal structure discovery",
    )
    alpha: float = Field(
        default=0.05,
        ge=0.001,
        le=0.5,
        description="Significance level for independence tests",
    )
    min_samples: int = Field(
        default=20,
        ge=5,
        description="Minimum observations required for discovery",
    )
    strength_threshold: float = Field(
        default=0.1,
        ge=0.0,
        le=1.0,
        description="Minimum edge strength change to report as break",
    )

    # ── General ─────────────────────────────────────────────────
    log_level: str = Field(default="INFO")

    # ── Derived helpers ─────────────────────────────────────────
    @property
    def resolved_model(self) -> str:
        """Return the LiteLLM model string."""
        base = self.llm_model or _DEFAULT_MODELS.get(self.llm_provider, "llama3.1")
        if self.llm_provider == LLMProvider.OLLAMA and "/" not in base:
            return f"ollama/{base}"
        return base


def configure_logging(level: str = "INFO") -> None:
    """Set up structured logging."""
    fmt = "%(asctime)s │ %(name)s │ %(levelname)-7s │ %(message)s"
    logging.basicConfig(format=fmt, datefmt="%H:%M:%S", level=getattr(logging, level.upper()))
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("LiteLLM").setLevel(logging.WARNING)


@lru_cache(maxsize=1)
def get_settings() -> WhatChangedSettings:
    """Singleton settings accessor."""
    return WhatChangedSettings()
