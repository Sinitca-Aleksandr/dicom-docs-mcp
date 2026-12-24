"""Layered configuration (plan §5.10): built-in defaults, TOML file, environment, CLI overrides.

:func:`load_config` finds the TOML file (:func:`dicom_docs_mcp.paths.find_config_file`), parses it
with ``tomllib`` and rejects unknown keys before the settings are built. The values then come from
three pydantic-settings sources in the order of :meth:`AppSettings.settings_customise_sources`:
CLI ``overrides`` (dotted keys such as ``"embedding.provider"``) → environment variables
``DICOM_DOCS_<SECTION>__<KEY>`` → the TOML document. The sources are merged field by field, so an
environment variable never discards the other keys of its section, and the model defaults fill
what no source sets. A list read from the environment (``DICOM_DOCS_INDEX__PARTS``) is
comma-separated or a JSON array; an empty variable is a value and overrides the file; a
settings variable whose first segment is not a section is rejected like an unknown key of the
file. Every failure raises :class:`ConfigError` with an actionable message. Secrets
(``api_key``, ``auth_token``) are ``SecretStr`` values that never appear in ``repr``, ``str``,
validation messages or :meth:`AppSettings.redacted`.
"""

from __future__ import annotations

import codecs
import difflib
import json
import os
import re
import tomllib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any, Final, Literal, Self
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic.fields import FieldInfo
from pydantic_core import ErrorDetails, InitErrorDetails, PydanticCustomError
from pydantic_settings import (
    BaseSettings,
    EnvSettingsSource,
    InitSettingsSource,
    NoDecode,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    SettingsError,
)

from dicom_docs_mcp.constants import (
    DEFAULT_HTML_BASE_URL,
    DEFAULT_LOCAL_EMBEDDING_MODEL,
    DEFAULT_SOURCE_BASE_URL,
)
from dicom_docs_mcp.domain import PartParseError, parse_part
from dicom_docs_mcp.paths import CONFIG_ENV_VAR, find_config_file, resolve_path

__all__ = [
    "ENV_NESTED_DELIMITER",
    "ENV_PREFIX",
    "AppSettings",
    "ConfigError",
    "ConfigErrorCode",
    "EmbeddingSettings",
    "IndexSettings",
    "LoadedConfig",
    "LocalEmbeddingSettings",
    "OpenAICompatibleSettings",
    "SearchSettings",
    "ServerSettings",
    "SourceSettings",
    "StorageSettings",
    "UpdateSettings",
    "load_config",
    "nest_overrides",
    "setting_keys",
]

ENV_PREFIX: Final = "DICOM_DOCS_"
"""Prefix of every settings variable: ``DICOM_DOCS_<SECTION>__<KEY>``.

A variable with this prefix whose first segment is not a section is rejected, except the
reserved ``DICOM_DOCS_MCP_CONFIG`` (names the file) and ``DICOM_DOCS_TEST_NETWORK`` (test suite).
Variables without the prefix are ignored.
"""

ENV_NESTED_DELIMITER: Final = "__"
"""Separates the section and the key: ``DICOM_DOCS_EMBEDDING__PROVIDER``."""

_RESERVED_ENV_NAMES: Final[frozenset[str]] = frozenset(
    name.lower() for name in (CONFIG_ENV_VAR, "DICOM_DOCS_TEST_NETWORK")
)
"""Variables with the prefix that are not settings: the file selector and the test-suite switch."""

REDACTED: Final = "***"
"""Replacement of a configured secret in :meth:`AppSettings.redacted`."""

_MIN_CHUNK_MAX_TOKENS: Final = 16
"""Smallest explicit chunk budget; ``0`` selects 0.85 × the model window."""

_MAX_ECHO_LENGTH: Final = 100
"""Longest value echoed in a validation message."""

_LIST_SEPARATORS: Final = re.compile(r"[,\s]+")
_TOML_POSITION: Final = re.compile(r"\(at line (\d+), column (\d+)\)$")
_FIELD_NAME: Final = re.compile(r'field "(\w+)"')

_BOUNDS: Final[Mapping[str, tuple[str, str]]] = MappingProxyType(
    {
        "greater_than": (">", "gt"),
        "greater_than_equal": (">=", "ge"),
        "less_than": ("<", "lt"),
        "less_than_equal": ("<=", "le"),
    }
)
"""Pydantic constraint errors: the comparison they name and the context key of the bound."""

_SIMPLE_RULES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "bool_parsing": "must be a boolean (true or false)",
        "bool_type": "must be a boolean (true or false)",
        "float_parsing": "must be a number",
        "int_from_float": "must be an integer without a fractional part",
        "int_parsing": "must be an integer",
        "int_type": "must be an integer",
        "list_type": "must be a list",
        "string_type": "must be a string",
        "string_unicode": "must be a string",
    }
)
"""Pydantic type errors in the wording of the configuration."""


def _normalize_url(value: str) -> str:
    """Return an ``http``/``https`` URL without its trailing slash."""
    parts = urlsplit(value)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError(
            f'must be an http:// or https:// URL such as "{DEFAULT_SOURCE_BASE_URL}", got {value!r}'
        )
    return value.rstrip("/")


def _detail(loc: str | int, value: object, message: str) -> InitErrorDetails:
    """Describe one invalid field or list item of a section for a validator to raise."""
    error = PydanticCustomError("config_invalid", "{message}", {"message": message})
    return {"type": error, "loc": (loc,), "input": value}


class ConfigErrorCode(StrEnum):
    """Machine-readable reason of a :class:`ConfigError`."""

    FILE_NOT_FOUND = "FILE_NOT_FOUND"
    """The path given explicitly or in ``$DICOM_DOCS_MCP_CONFIG`` is not an existing file."""

    UNREADABLE_FILE = "UNREADABLE_FILE"
    """The configuration file exists but its content cannot be read."""

    INVALID_TOML = "INVALID_TOML"
    """The configuration file is not UTF-8 TOML."""

    UNKNOWN_KEY = "UNKNOWN_KEY"
    """A section or key that no settings model has: in the file, or as the first segment of a
    settings variable name."""

    INVALID_OVERRIDE = "INVALID_OVERRIDE"
    """A CLI override does not name a setting."""

    VALIDATION = "VALIDATION"
    """A value breaks a validation rule."""


class ConfigError(ValueError):
    """Raised when the configuration cannot be loaded; ``str()`` is ``message``."""

    code: ConfigErrorCode
    """Reason of the failure, safe for programmatic use."""

    message: str
    """Actionable text: what is wrong, where, and the valid keys or values."""

    path: Path | None
    """Configuration file the problem belongs to, when there is one."""

    line: int | None
    """Line of ``path`` the problem belongs to, when it is known."""

    def __init__(
        self,
        code: ConfigErrorCode,
        message: str,
        *,
        path: Path | None = None,
        line: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.path = path
        self.line = line

    def __reduce__(self) -> tuple[type[Self], tuple[ConfigErrorCode, str], dict[str, Any]]:
        """Rebuild the error with its code, message, path and line when it is copied or pickled."""
        return type(self), (self.code, self.message), {"path": self.path, "line": self.line}


class _SectionModel(BaseModel):
    """Base class of the settings sections: every key must be declared; values never change."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_default=True,
        hide_input_in_errors=True,
    )


class SourceSettings(_SectionModel):
    """Download of the DocBook source (plan §5.2, §5.6)."""

    base_url: str = DEFAULT_SOURCE_BASE_URL
    """Directory of the DocBook XML, without a trailing slash."""

    html_base_url: str = DEFAULT_HTML_BASE_URL
    """Directory of the published HTML used for deep links, without a trailing slash."""

    xml_dir: str = "dicom_standart"
    """Directory of the downloaded editions; relative to the configuration file, else the CWD."""

    timeout_seconds: float = Field(default=120, gt=0)
    """Timeout of one HTTP request in seconds."""

    max_retries: int = Field(default=5, ge=0)
    """Retries of one request after connection errors, 429 and 5xx."""

    concurrency: int = Field(default=4, ge=1)
    """Number of files downloaded in parallel."""

    @field_validator("base_url", "html_base_url")
    @classmethod
    def _http_url(cls, value: str) -> str:
        """Require an ``http``/``https`` URL and drop a trailing slash."""
        return _normalize_url(value)


class StorageSettings(_SectionModel):
    """Location and retention of the data derived from the source (plan §5.2, §5.3)."""

    cache_dir: str = ".cache"
    """Root of the index, state and logs; relative to the configuration file, else the CWD."""

    keep_versions: int = Field(default=2, ge=1)
    """Index directories and source editions kept after a successful update."""


class LocalEmbeddingSettings(_SectionModel):
    """Local embeddings through fastembed (plan §5.6)."""

    model: str = DEFAULT_LOCAL_EMBEDDING_MODEL
    """fastembed model name."""

    cache_dir: str = ".cache/models"
    """Model download cache; relative to the configuration file, else the CWD."""

    device: Literal["cpu", "cuda", "auto"] = "cpu"
    """Execution device."""

    threads: int = Field(default=0, ge=0)
    """Inference threads; ``0`` lets fastembed choose."""


class OpenAICompatibleSettings(_SectionModel):
    """Remote embeddings from an OpenAI-compatible ``/embeddings`` endpoint (plan §5.6)."""

    base_url: str = "https://api.openai.com/v1"
    """API root; ``/embeddings`` is appended, without a trailing slash."""

    model: str = "text-embedding-3-small"
    """Model name of the remote service."""

    api_key: SecretStr = SecretStr("")
    """Bearer token; prefer the environment variable over the file.

    An empty variable is a value: it blanks a key set in the file.
    """

    dimensions: int = Field(default=0, ge=0)
    """Vector dimension; ``0`` is the model default."""

    max_batch_size: int = Field(default=128, ge=1)
    """Largest number of texts in one request."""

    max_batch_tokens: int = Field(default=240000, ge=1000)
    """Largest number of tokens in one request; ``1000`` or more."""

    @field_validator("base_url")
    @classmethod
    def _http_url(cls, value: str) -> str:
        """Require an ``http``/``https`` URL and drop a trailing slash."""
        return _normalize_url(value)


class EmbeddingSettings(_SectionModel):
    """Choice of the embedding provider and the settings of both providers."""

    provider: Literal["local", "openai_compatible"] = "local"
    """Provider in use; the settings of the other one are kept."""

    local: LocalEmbeddingSettings = LocalEmbeddingSettings()
    """fastembed settings."""

    openai_compatible: OpenAICompatibleSettings = OpenAICompatibleSettings()
    """Remote settings."""


class IndexSettings(_SectionModel):
    """Chunking and content selection of the index (plan §5.7)."""

    chunk_max_tokens: int = Field(default=0, description="Chunk budget; 0 = 0.85 × model window.")
    """Token budget of a chunk; ``0`` means 0.85 × the model window."""

    chunk_overlap_pct: int = Field(default=12, ge=0, le=50)
    """Share of a chunk repeated by the next one, in percent; ``0`` to ``50``."""

    embed_codes: bool = False
    """Embed the single codes of PS3.16 (100k+ short rows)."""

    include_withdrawn_parts: bool = True
    """Also index withdrawn parts (PS3.11, PS3.12, PS3.19)."""

    parts: Annotated[list[str], NoDecode] = Field(default_factory=list)
    """Parts to index in any notation of §5.1; ``[]`` means all.

    From the environment the value is comma-separated or a JSON array.
    """

    @field_validator("chunk_max_tokens")
    @classmethod
    def _chunk_max_tokens(cls, value: int) -> int:
        """Allow ``0`` (0.85 × the model window) or a budget of at least 16 tokens."""
        if value != 0 and value < _MIN_CHUNK_MAX_TOKENS:
            budget = _MIN_CHUNK_MAX_TOKENS
            raise ValueError(
                f"must be 0 (0.85 × the model window) or at least {budget}, got {value}"
            )
        return value

    @field_validator("parts", mode="before")
    @classmethod
    def _split_parts(cls, value: object) -> object:
        """Split a string (environment variable) into ids: comma-separated or a JSON array."""
        if not isinstance(value, str):
            return value
        text = value.strip()
        if not text.startswith("["):
            return [item for item in _LIST_SEPARATORS.split(text) if item]
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"must be a JSON array of part ids or a comma-separated list, got {text!r}"
            ) from exc

    @field_validator("parts")
    @classmethod
    def _canonical_parts(cls, value: list[str]) -> list[str]:
        """Store canonical Part ids (``PS3.03``, ``RN``), dropping duplicates across notations."""
        result: list[str] = []
        problems: list[InitErrorDetails] = []
        for position, item in enumerate(value):
            try:
                part_id = parse_part(item)
            except PartParseError as exc:
                problems.append(_detail(position, item, exc.message))
            else:
                if part_id not in result:
                    result.append(part_id)
        if problems:
            raise ValidationError.from_exception_data(IndexSettings.__name__, problems)
        return result


class SearchSettings(_SectionModel):
    """Caps and fusion of ``search_docs`` (plan §5.11)."""

    limit_default: int = Field(default=8, ge=1)
    """Results returned when the caller passes no ``limit``."""

    limit_max: int = Field(default=25, ge=1)
    """Largest ``limit`` a caller may ask for."""

    rrf_k: int = Field(default=60, ge=1)
    """Smoothing constant of reciprocal rank fusion."""

    max_per_section: int = Field(default=2, ge=1)
    """Chunks of one section in one result."""

    @model_validator(mode="after")
    def _limit_default_within_limit_max(self) -> SearchSettings:
        """Keep the default limit usable: it must not exceed the largest allowed limit."""
        if self.limit_default > self.limit_max:
            raise ValidationError.from_exception_data(
                SearchSettings.__name__,
                [
                    _detail(
                        "limit_default",
                        self.limit_default,
                        f"must be <= search.limit_max (limit_max = {self.limit_max})",
                    )
                ],
            )
        return self


class UpdateSettings(_SectionModel):
    """Edition checks between manual updates (plan §5.12)."""

    check_on_start: bool = True
    """Check the remote edition when the server starts and the interval has passed."""

    check_interval_hours: int = Field(default=24, ge=1)
    """Hours between two edition checks."""


class ServerSettings(_SectionModel):
    """Transport and listener of the MCP server (plan §5.12)."""

    transport: Literal["stdio", "http"] = "stdio"
    """``stdio`` for MCP clients, ``http`` for streamable HTTP."""

    host: str = "127.0.0.1"
    """Bind address of ``http`` mode."""

    port: int = Field(default=8765, ge=1, le=65535)
    """TCP port of ``http`` mode."""

    path: str = "/mcp"
    """Mount path of ``http`` mode."""

    auth_token: SecretStr = SecretStr("")
    """Optional static bearer token of ``http`` mode."""

    @field_validator("path")
    @classmethod
    def _absolute_path(cls, value: str) -> str:
        """Require a mount path that starts with a slash."""
        if not value.startswith("/"):
            raise ValueError(f'must start with "/", got {value!r}')
        return value


class AppSettings(BaseSettings):
    """Every setting of plan §5.10 with its built-in default.

    :func:`load_config` builds it from the defaults, the TOML file, the environment and CLI
    overrides; constructed directly it reads the defaults and the process environment. A
    validation error never renders the rejected input, which may hold a secret; the message of
    :class:`ConfigError` names the field and masks the input instead.
    """

    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX,
        env_nested_delimiter=ENV_NESTED_DELIMITER,
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
    )

    source: SourceSettings = SourceSettings()
    """Download of the DocBook source."""

    storage: StorageSettings = StorageSettings()
    """Derived data on disk."""

    embedding: EmbeddingSettings = EmbeddingSettings()
    """Embedding provider and its settings."""

    index: IndexSettings = IndexSettings()
    """Chunking and content selection."""

    search: SearchSettings = SearchSettings()
    """Caps and fusion of the search."""

    update: UpdateSettings = UpdateSettings()
    """Edition checks."""

    server: ServerSettings = ServerSettings()
    """Transport and listener of the MCP server."""

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource | None = None,
        file_secret_settings: PydanticBaseSettingsSource | None = None,
        toml_settings: PydanticBaseSettingsSource | None = None,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Return the sources in priority order: init values, environment, TOML file.

        pydantic-settings merges them field by field in this order when the class is constructed
        directly; :func:`load_config` hands the same sources to :meth:`from_sources`. dotenv
        files and secrets directories are never read, so the two sources pydantic-settings hands
        in are unused.
        """
        sources: tuple[PydanticBaseSettingsSource, ...] = (init_settings, env_settings)
        return sources if toml_settings is None else (*sources, toml_settings)

    @classmethod
    def from_sources(cls, sources: Sequence[PydanticBaseSettingsSource]) -> Self:
        """Build the settings from sources the caller built, merged in the given order.

        The first source has the highest priority. :func:`load_config` uses this so that an
        environment mapping and an already parsed TOML document can be supplied through ordinary
        settings sources; the constructor and ``model_validate`` would both read ``os.environ``
        again, because ``BaseSettings`` has its own ``__init__``.
        """
        settings = cls.__new__(cls)
        BaseModel.__init__(settings, **_merge_sources(sources))
        return settings

    def redacted(self) -> dict[str, Any]:
        """Return every setting as a JSON-ready nested dict with the secrets masked.

        A secret is ``"***"`` when set and ``""`` when empty. The dotted keys of the result are
        exactly :func:`setting_keys`.
        """
        return _redacted(self)


@dataclass(frozen=True)
class LoadedConfig:
    """Settings with their origin and the on-disk locations of plan §5.2."""

    settings: AppSettings
    """The validated settings."""

    config_path: Path | None
    """The TOML file that was loaded; ``None`` when no file was found."""

    base_dir: Path
    """Directory of the TOML file, else the working directory; relative paths resolve against it."""

    @property
    def xml_dir(self) -> Path:
        """Directory of the downloaded source editions."""
        return resolve_path(self.settings.source.xml_dir, self.base_dir)

    @property
    def cache_dir(self) -> Path:
        """Root of the index, the state file and the logs."""
        return resolve_path(self.settings.storage.cache_dir, self.base_dir)

    @property
    def model_cache_dir(self) -> Path:
        """Download cache of the local embedding model."""
        return resolve_path(self.settings.embedding.local.cache_dir, self.base_dir)

    @property
    def index_dir(self) -> Path:
        """Directory holding one sub-directory per index key."""
        return self.cache_dir / "index"

    @property
    def state_path(self) -> Path:
        """JSON file with the last edition check and the job state."""
        return self.cache_dir / "state.json"

    @property
    def log_dir(self) -> Path:
        """Directory of the rotating log file."""
        return self.cache_dir / "logs"

    @property
    def current_pointer(self) -> Path:
        """JSON file naming the active index key."""
        return self.index_dir / "CURRENT.json"


def setting_keys() -> tuple[str, ...]:
    """Return every setting as a dotted key in declaration order (``embedding.local.model``)."""
    return tuple(_leaf_keys(AppSettings, ""))


def nest_overrides(overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    """Turn CLI overrides keyed by dotted setting names into the nested shape of the models.

    ``{"embedding.provider": "local", "index.parts": ["3"]}`` becomes
    ``{"embedding": {"provider": "local"}, "index": {"parts": ["3"]}}``. Only the keys of
    :func:`setting_keys` are valid; anything else raises ``ConfigError(INVALID_OVERRIDE)``.
    """
    valid = setting_keys()
    nested: dict[str, Any] = {}
    problems: list[str] = []
    for key, value in (overrides or {}).items():
        if not (isinstance(key, str) and key in valid):
            hint = _hint(str(key), valid)
            problems.append(f'Unknown configuration override "{key}"{hint}')
            continue
        node = nested
        *parents, leaf = key.split(".")
        for parent in parents:
            node = node.setdefault(parent, {})
        node[leaf] = value
    if problems:
        raise ConfigError(
            ConfigErrorCode.INVALID_OVERRIDE,
            "\n".join(problems) + f"\nValid keys: {', '.join(valid)}",
        )
    return nested


def load_config(
    path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> LoadedConfig:
    """Load the settings from the defaults, the TOML file, the environment and CLI overrides.

    ``path`` names the TOML file explicitly; without it :func:`find_config_file` looks one up.
    ``overrides`` maps dotted setting keys (:func:`setting_keys`) to values and takes priority
    over everything. ``env`` defaults to ``os.environ`` and ``cwd`` to the current working
    directory. Relative directories resolve against the directory of the TOML file, else ``cwd``.
    Unknown keys are rejected in the file, in ``overrides`` and as the first segment of a settings
    variable (:data:`ENV_PREFIX`).

    Raises:
        ConfigError: ``FILE_NOT_FOUND`` (a named file is missing), ``UNREADABLE_FILE``,
            ``INVALID_TOML``, ``UNKNOWN_KEY``, ``INVALID_OVERRIDE`` or ``VALIDATION``. The pydantic
            error behind a ``VALIDATION`` failure is not chained: its rendering would print the
            rejected input.
    """
    environ = os.environ if env is None else env
    here = resolve_path(".", cwd)
    config_path = find_config_file(path, environ, here)
    document = _read_toml(config_path)
    _check_unknown_keys(document, config_path)
    _check_env_names(environ)
    cli_values = nest_overrides(overrides)
    env_source = _MappingEnvSettingsSource(AppSettings, environ)
    sources = AppSettings.settings_customise_sources(
        AppSettings,
        init_settings=InitSettingsSource(AppSettings, cli_values),
        env_settings=env_source,
        toml_settings=_DocumentSource(AppSettings, document),
    )
    try:
        settings = AppSettings.from_sources(sources)
    except ValidationError as exc:
        error = _validation_error(exc, cli_values, environ, env_source(), document, config_path)
        raise error from None
    except SettingsError as exc:
        raise _env_value_error(exc, environ, env_source.decoding) from exc
    base_dir = here if config_path is None else config_path.parent
    return LoadedConfig(settings, config_path, base_dir)


def _merge_sources(sources: Sequence[PydanticBaseSettingsSource]) -> dict[str, Any]:
    """Return the values of ``sources`` merged in priority order: the first source wins.

    The sources are read from the last (lowest priority) to the first, and each one overrides
    what was read before it; a section given by two sources merges key by key. The model
    defaults apply to what no source provides.
    """
    values: dict[str, Any] = {}
    for source in reversed(sources):
        values = _merge(values, source())
    return values


def _merge(lower: Mapping[str, Any], higher: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``lower`` updated with ``higher``; a section given by both merges key by key."""
    merged = dict(lower)
    for name, value in higher.items():
        current = merged.get(name)
        merged[name] = (
            _merge(current, value)
            if isinstance(current, Mapping) and isinstance(value, Mapping)
            else value
        )
    return merged


class _DocumentSource(PydanticBaseSettingsSource):
    """Settings source that returns a mapping parsed before the sources were built."""

    def __init__(self, settings_cls: type[BaseSettings], document: Mapping[str, Any]) -> None:
        super().__init__(settings_cls)
        self.document = dict(document)

    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
        """Return the value of one top-level setting, without JSON decoding."""
        return self.document.get(field_name), field_name, False

    def __call__(self) -> dict[str, Any]:
        """Return the settings of the document that the settings model declares."""
        return {
            name: self.document[name]
            for name in self.settings_cls.model_fields
            if name in self.document
        }


class _MappingEnvSettingsSource(EnvSettingsSource):
    """``EnvSettingsSource`` that reads the given mapping instead of ``os.environ``.

    ``env_vars``, the public mapping the source reads from, is replaced after construction. Its
    names are keyed and its values filtered with the source's own ``case_sensitive`` and
    ``env_ignore_empty`` settings, exactly as pydantic-settings treats ``os.environ``: an empty
    variable is a value and overrides the file. ``env_parse_none_str`` is not configured on
    :class:`AppSettings` (no setting is optional) and is not replicated here.

    ``decoding`` holds the last raw value handed to JSON decoding, so that a variable whose
    value fails to decode can be named.
    """

    def __init__(self, settings_cls: type[BaseSettings], env_vars: Mapping[str, str]) -> None:
        super().__init__(settings_cls)
        self.decoding: str | None = None
        self.env_vars = {
            name if self.case_sensitive else name.lower(): value
            for name, value in env_vars.items()
            if not (self.env_ignore_empty and value == "")
        }

    def decode_complex_value(self, field_name: str, field: FieldInfo, value: Any) -> Any:
        """Decode ``value`` as JSON after recording it in :attr:`decoding`."""
        self.decoding = value
        return super().decode_complex_value(field_name, field, value)


def _redacted(model: BaseModel) -> dict[str, Any]:
    """Mask the secrets of ``model``; plain values are copied so the settings stay untouched."""
    values: dict[str, Any] = {}
    for name in type(model).model_fields:
        value = getattr(model, name)
        if isinstance(value, SecretStr):
            values[name] = REDACTED if value.get_secret_value() else ""
        elif isinstance(value, BaseModel):
            values[name] = _redacted(value)
        else:
            values[name] = deepcopy(value)
    return values


def _section_model(annotation: object) -> type[BaseModel] | None:
    """Return the settings model ``annotation`` declares, or ``None`` for a plain setting."""
    return (
        annotation if isinstance(annotation, type) and issubclass(annotation, BaseModel) else None
    )


def _leaf_keys(model: type[BaseModel], prefix: str) -> Iterator[str]:
    for name, field in model.model_fields.items():
        key = f"{prefix}{name}"
        section = _section_model(field.annotation)
        if section is None:
            yield key
        else:
            yield from _leaf_keys(section, f"{key}.")


def _hint(name: str, candidates: Iterable[str]) -> str:
    """Return a sentence naming the closest candidate, or nothing when none is close."""
    close = difflib.get_close_matches(name, list(candidates), n=1)
    return f'. Did you mean "{close[0]}"?' if close else ""


def _read_toml(path: Path | None) -> dict[str, Any]:
    """Parse the configuration file as UTF-8 TOML; an empty dict when no file is used.

    A leading UTF-8 byte order mark is ignored: editors on Windows add it to UTF-8 files, and
    ``tomllib`` would reject the file because of it.
    """
    if path is None:
        return {}
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ConfigError(
            ConfigErrorCode.UNREADABLE_FILE,
            f"Configuration file {path} cannot be read ({exc}). Make it readable, or remove it "
            "to fall back on the other configuration locations.",
            path=path,
        ) from exc
    try:
        return tomllib.loads(data.removeprefix(codecs.BOM_UTF8).decode("utf-8"))
    except tomllib.TOMLDecodeError as exc:
        text = str(exc)
        match = _TOML_POSITION.search(text)
        where = f" at line {match.group(1)}, column {match.group(2)}" if match else ""
        detail = text[: match.start()] if match else text
        raise ConfigError(
            ConfigErrorCode.INVALID_TOML,
            f"Configuration file {path} is not valid TOML{where}: {detail}",
            path=path,
            line=int(match.group(1)) if match else None,
        ) from exc
    except UnicodeDecodeError as exc:
        raise ConfigError(
            ConfigErrorCode.INVALID_TOML,
            f"Configuration file {path} is not UTF-8 encoded TOML ({exc}); save it as UTF-8.",
            path=path,
        ) from exc


def _unknown_keys(
    data: Mapping[str, Any], model: type[BaseModel], prefix: tuple[str, ...], path: Path
) -> Iterator[str]:
    """Describe every key of ``data`` that ``model`` does not declare, with the valid keys."""
    fields = model.model_fields
    section = ".".join(prefix)
    for key, value in data.items():
        field = fields.get(key)
        if field is None:
            if prefix:
                line = f'Unknown key "{section}.{key}" in {path}. Valid keys in [{section}]'
            else:
                line = f'Unknown section "{key}" in {path}. Valid sections'
            yield f"{line}: {', '.join(fields)}{_hint(key, fields)}"
            continue
        nested = _section_model(field.annotation)
        if nested is not None and isinstance(value, Mapping):
            yield from _unknown_keys(value, nested, (*prefix, key), path)


def _check_unknown_keys(document: Mapping[str, Any], path: Path | None) -> None:
    """Reject configuration file keys that no settings model declares."""
    if path is None:
        return
    problems = list(_unknown_keys(document, AppSettings, (), path))
    if problems:
        raise ConfigError(ConfigErrorCode.UNKNOWN_KEY, "\n".join(problems), path=path)


def _check_env_names(environ: Mapping[str, str]) -> None:
    """Reject settings variables whose first segment is not a section.

    pydantic-settings silently ignores such a variable (``DICOM_DOCS_SERVR__PORT``), while the
    same typo in the file or in an override is an error. The message names the variable and the
    closest section, never the value.
    """
    sections = {name.lower(): name for name in AppSettings.model_fields}
    prefix = ENV_PREFIX.lower()
    problems: list[str] = []
    for name in environ:
        lower = name.lower()
        if not lower.startswith(prefix) or lower in _RESERVED_ENV_NAMES:
            continue
        shown = name[len(ENV_PREFIX) :].split(ENV_NESTED_DELIMITER, 1)[0]
        if shown.lower() not in sections:
            problems.append(
                f'Unknown settings variable {name}: "{shown}" is not a section. '
                f"Valid sections: {', '.join(sections.values())}{_hint(shown.lower(), sections)}"
            )
    if problems:
        raise ConfigError(
            ConfigErrorCode.UNKNOWN_KEY,
            "\n".join(problems)
            + f"\nSettings variables are named {ENV_PREFIX}<SECTION>{ENV_NESTED_DELIMITER}<KEY>, "
            f"for example {ENV_PREFIX}SERVER{ENV_NESTED_DELIMITER}PORT.",
        )


def _text_parts(loc: tuple[int | str, ...]) -> tuple[str, ...]:
    return tuple(part for part in loc if isinstance(part, str))


def _dotted(loc: tuple[int | str, ...]) -> str:
    text = ""
    for part in loc:
        if isinstance(part, int):
            text += f"[{part}]"
        else:
            text += f".{part}" if text else part
    return text


def _has(values: Mapping[str, Any], parts: Sequence[str]) -> bool:
    node: Any = values
    for part in parts:
        if not isinstance(node, Mapping) or part not in node:
            return False
        node = node[part]
    return True


def _field_at(parts: Sequence[str]) -> FieldInfo | None:
    """Return the settings field a validation location ends at, when it exists."""
    return _model_at(parts[:-1]).model_fields.get(parts[-1]) if parts else None


def _is_secret(parts: Sequence[str]) -> bool:
    """Tell whether a validation location ends at a secret (its value is never echoed)."""
    field = _field_at(parts)
    return field is not None and field.annotation is SecretStr


def _rule(error: ErrorDetails, parts: tuple[str, ...]) -> str:
    """Name the rule a pydantic error breaks, in the wording of the configuration."""
    kind = error["type"]
    context = error.get("ctx") or {}
    if kind == "value_error":
        return error["msg"].removeprefix("Value error, ")
    if kind in _BOUNDS:
        symbol, name = _BOUNDS[kind]
        return f"must be {symbol} {context[name]}"
    if kind == "literal_error":
        return f"must be {context['expected']}"
    if kind == "extra_forbidden":
        keys = ", ".join(_model_at(parts).model_fields)
        return f"unknown key; valid keys in [{_dotted(parts[:-1])}]: {keys}"
    if kind == "model_type":
        keys = ", ".join(_model_at(parts).model_fields)
        return f"must be a section [{_dotted(parts)}] with the keys {keys}"
    return _SIMPLE_RULES.get(kind, error["msg"])


def _model_at(parts: Sequence[str]) -> type[BaseModel]:
    """Return the deepest settings model along a validation location.

    The walk stops at the first part that is not a section, so an unknown key still resolves to
    the model that should have declared it.
    """
    model: type[BaseModel] = AppSettings
    for part in parts:
        field = model.model_fields.get(part)
        section = _section_model(field.annotation) if field is not None else None
        if section is None:
            break
        model = section
    return model


def _validation_error(
    exc: ValidationError,
    cli_values: Mapping[str, Any],
    environ: Mapping[str, str],
    env_values: Mapping[str, Any],
    document: Mapping[str, Any],
    config_path: Path | None,
) -> ConfigError:
    """Turn a pydantic ``ValidationError`` into one ``ConfigError`` naming every invalid value."""
    lines: list[str] = []
    from_file = False
    variables = {name.lower(): name for name in environ}
    for error in exc.errors():
        parts = _text_parts(error["loc"])
        origin = "built-in default"
        if _has(cli_values, parts):
            origin = "command line override"
        elif _has(env_values, parts):
            origin = f"environment variable {_variable(variables, parts)}"
        elif config_path is not None and _has(document, parts):
            origin = f"configuration file {config_path}"
            from_file = True
        lines.append(f"{_described(error, parts)} ({origin}): {_rule(error, parts)}")
    count = len(lines)
    return ConfigError(
        ConfigErrorCode.VALIDATION,
        f"Invalid configuration ({count} invalid value{'s' if count > 1 else ''}):\n  - "
        + "\n  - ".join(lines),
        path=config_path if from_file else None,
    )


def _env_name(parts: Sequence[str]) -> str:
    return ENV_PREFIX + ENV_NESTED_DELIMITER.join(part.upper() for part in parts)


def _variable(variables: Mapping[str, str], parts: Sequence[str]) -> str:
    """Return the settings variable that provides the value at ``parts``, as it is spelled.

    ``variables`` maps each lower-cased variable name of the environment to its spelling. A
    nested value may come from its own variable (``DICOM_DOCS_SERVER__PORT``) or from one holding
    a whole section as JSON (``DICOM_DOCS_SERVER``): the longest name that exists is the one.
    Without a match the dotted name spells the variable pydantic-settings would have read.
    """
    for depth in range(len(parts), 0, -1):
        found = variables.get(_env_name(parts[:depth]).lower())
        if found is not None:
            return found
    return _env_name(parts)


def _described(error: ErrorDetails, parts: tuple[str, ...]) -> str:
    """Name the invalid field and echo its value, unless the value must not be shown.

    A secret is masked, also inside a section that is echoed as a whole. The value of an unknown
    key is left out altogether: a misspelled name such as
    ``DICOM_DOCS_EMBEDDING__OPENAI_COMPATIBLE__APIKEY`` usually carries a secret.
    """
    key = _dotted(error["loc"])
    if error["type"] == "extra_forbidden":
        return key
    value = error.get("input")
    shown = REDACTED if _is_secret(parts) else _short(repr(_masked(value, _model_at(parts))))
    return f"{key} = {shown}"


def _masked(value: object, model: type[BaseModel]) -> object:
    """Return ``value`` with every secret field of ``model`` replaced by :data:`REDACTED`.

    Sections are masked recursively; a value that is not a mapping is returned unchanged.
    """
    if not isinstance(value, Mapping):
        return value
    masked: dict[Any, Any] = {}
    for name, item in value.items():
        field = model.model_fields.get(name) if isinstance(name, str) else None
        if field is not None and field.annotation is SecretStr:
            masked[name] = REDACTED
        else:
            section = _section_model(field.annotation) if field is not None else None
            masked[name] = _masked(item, section) if section is not None else item
    return masked


def _env_value_error(
    exc: SettingsError, environ: Mapping[str, str], failed: str | None
) -> ConfigError:
    """Turn a pydantic-settings ``SettingsError`` about environment values into a ``ConfigError``.

    pydantic-settings names the settings field only. The variables are found through the value
    that failed to decode (``failed``), so a nested variable such as
    ``DICOM_DOCS_EMBEDDING__LOCAL`` is not blamed on its section. ``path`` stays unset: the value
    of a variable fails before the file is merged, so the file never contributes to this error.
    """
    match = _FIELD_NAME.search(str(exc))
    prefix = _env_name([match.group(1)]) if match else ENV_PREFIX
    names = [
        name
        for name, value in environ.items()
        if failed is not None and value == failed and name.lower().startswith(prefix.lower())
    ]
    if names:
        where = f"variable{'s' if len(names) > 1 else ''} {', '.join(names)}"
    else:
        where = f"variable {prefix}*"
    cause = f": {exc.__cause__}" if exc.__cause__ is not None else ""
    return ConfigError(
        ConfigErrorCode.VALIDATION,
        f"Invalid value from the environment {where}{cause}",
    )


def _short(text: str) -> str:
    return text if len(text) <= _MAX_ECHO_LENGTH else text[: _MAX_ECHO_LENGTH - 3] + "..."
