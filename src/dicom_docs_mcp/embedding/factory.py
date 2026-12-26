"""Provider factory of plan §5.6 (iteration It8).

:func:`create_provider` builds the provider an :class:`dicom_docs_mcp.config.EmbeddingSettings`
selects and rejects what the settings models cannot catch: an unknown provider name and an
empty remote API key. The key error names the environment variable to set and never echoes
a key.
"""

from __future__ import annotations

from dicom_docs_mcp.config import ConfigError, ConfigErrorCode, EmbeddingSettings
from dicom_docs_mcp.embedding.base import EmbeddingProvider
from dicom_docs_mcp.embedding.local_fastembed import FastEmbedProvider
from dicom_docs_mcp.embedding.openai_compatible import OpenAICompatibleProvider

__all__ = ["create_provider"]

_VALID_PROVIDERS: str = "local, openai_compatible"
"""The provider names the factory accepts, for the error message of an unknown one."""


def create_provider(
    settings: EmbeddingSettings,
    *,
    max_retries: int = 5,
    timeout_seconds: float = 120.0,
) -> EmbeddingProvider:
    """Return the provider ``settings.provider`` selects.

    ``max_retries`` and ``timeout_seconds`` configure the remote provider's retries.

    Raises:
        ConfigError: ``VALIDATION`` for an unknown provider (listing the valid ones) or for
            an empty ``openai_compatible.api_key`` (naming the variable to set, never
            echoing a key).
        ValueError: for impossible retry or timeout arguments of the remote provider.
    """
    provider: str = settings.provider
    if provider == "local":
        return FastEmbedProvider(settings.local)
    if provider == "openai_compatible":
        if not settings.openai_compatible.api_key.get_secret_value():
            raise ConfigError(
                ConfigErrorCode.VALIDATION,
                "embedding.openai_compatible.api_key is empty: set the API key, e.g. the "
                "environment variable DICOM_DOCS_EMBEDDING__OPENAI_COMPATIBLE__API_KEY",
            )
        return OpenAICompatibleProvider(
            settings.openai_compatible,
            max_retries=max_retries,
            timeout_seconds=timeout_seconds,
        )
    raise ConfigError(
        ConfigErrorCode.VALIDATION,
        f"unknown embedding provider {provider!r}; valid providers: {_VALID_PROVIDERS}",
    )
