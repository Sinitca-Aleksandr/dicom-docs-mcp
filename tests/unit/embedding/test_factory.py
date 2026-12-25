"""Unit tests of the embedding provider factory (plan §5.6; iteration It8).

The factory selects the provider the settings name and rejects the two configurations the
settings models cannot catch: an unknown provider name and an empty remote API key.
"""

from __future__ import annotations

import pytest
from pydantic import SecretStr

from dicom_docs_mcp.config import (
    ConfigError,
    ConfigErrorCode,
    EmbeddingSettings,
    LocalEmbeddingSettings,
    OpenAICompatibleSettings,
)
from dicom_docs_mcp.constants import DEFAULT_LOCAL_EMBEDDING_MODEL
from dicom_docs_mcp.embedding import (
    FastEmbedProvider,
    OpenAICompatibleProvider,
    create_provider,
)


def test_creates_the_local_provider() -> None:
    """``provider = "local"`` builds a :class:`FastEmbedProvider` for the local settings."""
    settings = EmbeddingSettings(provider="local", local=LocalEmbeddingSettings())
    provider = create_provider(settings)
    assert isinstance(provider, FastEmbedProvider)
    assert provider.provider_id == "local-fastembed"
    assert provider.model_name == DEFAULT_LOCAL_EMBEDDING_MODEL


def test_creates_the_openai_compatible_provider() -> None:
    """``provider = "openai_compatible"`` builds the remote provider with the retry knobs."""
    settings = EmbeddingSettings(
        provider="openai_compatible",
        openai_compatible=OpenAICompatibleSettings(
            api_key=SecretStr("sk-invented-test-key"), dimensions=8
        ),
    )
    provider = create_provider(settings, max_retries=3, timeout_seconds=9.5)
    assert isinstance(provider, OpenAICompatibleProvider)
    assert provider.provider_id == "openai-compatible"
    assert provider.model_name == "text-embedding-3-small"
    assert provider.dim == 8
    assert provider._max_retries == 3
    assert provider._timeout_seconds == 9.5


def test_unknown_provider_raises_config_error() -> None:
    """A provider name the settings models let through is rejected with the valid names."""
    settings: EmbeddingSettings = EmbeddingSettings.model_construct(
        provider="bogus",
        local=LocalEmbeddingSettings(),
        openai_compatible=OpenAICompatibleSettings(),
    )
    with pytest.raises(ConfigError) as exc_info:
        create_provider(settings)
    message = str(exc_info.value)
    assert "bogus" in message
    assert "local" in message and "openai_compatible" in message
    assert exc_info.value.code == ConfigErrorCode.VALIDATION


def test_missing_api_key_raises_config_error() -> None:
    """An empty remote API key is rejected naming the variable to set, never echoing a key."""
    settings = EmbeddingSettings(
        provider="openai_compatible",
        openai_compatible=OpenAICompatibleSettings(api_key=SecretStr("")),
    )
    with pytest.raises(ConfigError) as exc_info:
        create_provider(settings)
    message = str(exc_info.value)
    assert "DICOM_DOCS_EMBEDDING__OPENAI_COMPATIBLE__API_KEY" in message
    assert exc_info.value.code == ConfigErrorCode.VALIDATION


def test_missing_api_key_message_dumps_no_settings() -> None:
    """The key error names the field and the variable; it never dumps the settings section."""
    settings = EmbeddingSettings(provider="openai_compatible")
    with pytest.raises(ConfigError) as exc_info:
        create_provider(settings)
    message = str(exc_info.value)
    assert "api_key" in message
    assert "SecretStr" not in message
