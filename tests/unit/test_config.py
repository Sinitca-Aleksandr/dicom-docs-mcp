"""Unit tests of ``dicom_docs_mcp.config``: layered settings of plan §5.10."""

from __future__ import annotations

import copy
import json
import os
import pickle
import tomllib
import traceback
from collections.abc import Callable, Mapping
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr, ValidationError
from pydantic_core import ErrorDetails
from pydantic_settings import EnvSettingsSource, PydanticBaseSettingsSource, SettingsConfigDict

from dicom_docs_mcp.config import (
    ENV_NESTED_DELIMITER,
    ENV_PREFIX,
    AppSettings,
    ConfigError,
    ConfigErrorCode,
    LoadedConfig,
    OpenAICompatibleSettings,
    _described,
    _MappingEnvSettingsSource,
    load_config,
    nest_overrides,
    setting_keys,
)
from dicom_docs_mcp.constants import (
    DEFAULT_HTML_BASE_URL,
    DEFAULT_LOCAL_EMBEDDING_MODEL,
    DEFAULT_SOURCE_BASE_URL,
)
from dicom_docs_mcp.paths import CONFIG_ENV_VAR, CONFIG_FILE_NAME, user_config_file

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_TOML = REPO_ROOT / "dicom-docs-mcp.example.toml"

DEFAULTS = [
    ("source.base_url", DEFAULT_SOURCE_BASE_URL),
    ("source.html_base_url", DEFAULT_HTML_BASE_URL),
    ("source.xml_dir", "dicom_standart"),
    ("source.timeout_seconds", 120),
    ("source.max_retries", 5),
    ("source.concurrency", 4),
    ("storage.cache_dir", ".cache"),
    ("storage.keep_versions", 2),
    ("embedding.provider", "local"),
    ("embedding.local.model", DEFAULT_LOCAL_EMBEDDING_MODEL),
    ("embedding.local.cache_dir", ".cache/models"),
    ("embedding.local.device", "cpu"),
    ("embedding.local.threads", 0),
    ("embedding.openai_compatible.base_url", "https://api.openai.com/v1"),
    ("embedding.openai_compatible.model", "text-embedding-3-small"),
    ("embedding.openai_compatible.api_key", ""),
    ("embedding.openai_compatible.dimensions", 0),
    ("embedding.openai_compatible.max_batch_size", 128),
    ("embedding.openai_compatible.max_batch_tokens", 240000),
    ("index.chunk_max_tokens", 0),
    ("index.chunk_overlap_pct", 12),
    ("index.embed_codes", False),
    ("index.include_withdrawn_parts", True),
    ("index.parts", []),
    ("search.limit_default", 8),
    ("search.limit_max", 25),
    ("search.rrf_k", 60),
    ("search.max_per_section", 2),
    ("update.check_on_start", True),
    ("update.check_interval_hours", 24),
    ("server.transport", "stdio"),
    ("server.host", "127.0.0.1"),
    ("server.port", 8765),
    ("server.path", "/mcp"),
    ("server.auth_token", ""),
]

FULL_TOML = """\
[source]
base_url = "https://mirror.example.org/dicom/source/docbook/"
html_base_url = "https://mirror.example.org/dicom/output/html"
xml_dir = "data/xml"
timeout_seconds = 30.5
max_retries = 0
concurrency = 8

[storage]
cache_dir = "var/cache"
keep_versions = 3

[embedding]
provider = "openai_compatible"

[embedding.local]
model = "BAAI/bge-small-en-v1.5"
cache_dir = "var/models"
device = "auto"
threads = 2

[embedding.openai_compatible]
base_url = "https://embed.example.org/v1/"
model = "text-embedding-3-large"
api_key = "sk-from-file"
dimensions = 512
max_batch_size = 64
max_batch_tokens = 100000

[index]
chunk_max_tokens = 64
chunk_overlap_pct = 20
embed_codes = true
include_withdrawn_parts = false
parts = ["PS3.03", "PS3.06"]

[search]
limit_default = 5
limit_max = 50
rrf_k = 10
max_per_section = 3

[update]
check_on_start = false
check_interval_hours = 6

[server]
transport = "http"
host = "0.0.0.0"
port = 8000
path = "/dicom"
auth_token = "file-token"
"""

FULL_EXPECTED = [
    ("source.base_url", "https://mirror.example.org/dicom/source/docbook"),
    ("source.html_base_url", "https://mirror.example.org/dicom/output/html"),
    ("source.xml_dir", "data/xml"),
    ("source.timeout_seconds", 30.5),
    ("source.max_retries", 0),
    ("source.concurrency", 8),
    ("storage.cache_dir", "var/cache"),
    ("storage.keep_versions", 3),
    ("embedding.provider", "openai_compatible"),
    ("embedding.local.model", "BAAI/bge-small-en-v1.5"),
    ("embedding.local.cache_dir", "var/models"),
    ("embedding.local.device", "auto"),
    ("embedding.local.threads", 2),
    ("embedding.openai_compatible.base_url", "https://embed.example.org/v1"),
    ("embedding.openai_compatible.model", "text-embedding-3-large"),
    ("embedding.openai_compatible.api_key", "sk-from-file"),
    ("embedding.openai_compatible.dimensions", 512),
    ("embedding.openai_compatible.max_batch_size", 64),
    ("embedding.openai_compatible.max_batch_tokens", 100000),
    ("index.chunk_max_tokens", 64),
    ("index.chunk_overlap_pct", 20),
    ("index.embed_codes", True),
    ("index.include_withdrawn_parts", False),
    ("index.parts", ["PS3.03", "PS3.06"]),
    ("search.limit_default", 5),
    ("search.limit_max", 50),
    ("search.rrf_k", 10),
    ("search.max_per_section", 3),
    ("update.check_on_start", False),
    ("update.check_interval_hours", 6),
    ("server.transport", "http"),
    ("server.host", "0.0.0.0"),
    ("server.port", 8000),
    ("server.path", "/dicom"),
    ("server.auth_token", "file-token"),
]

INVALID = [
    ({"source.timeout_seconds": 0}, "source.timeout_seconds", "must be > 0"),
    ({"source.timeout_seconds": -1.5}, "source.timeout_seconds", "must be > 0"),
    ({"source.base_url": "ftp://dicom.nema.org/docbook"}, "source.base_url", "http"),
    ({"source.base_url": "dicom.nema.org/medical/dicom"}, "source.base_url", "http"),
    ({"source.html_base_url": ""}, "source.html_base_url", "http"),
    ({"source.max_retries": -1}, "source.max_retries", "must be >= 0"),
    ({"source.concurrency": 0}, "source.concurrency", "must be >= 1"),
    ({"storage.keep_versions": 0}, "storage.keep_versions", "must be >= 1"),
    ({"storage.keep_versions": 1.5}, "storage.keep_versions", "integer"),
    ({"embedding.provider": "remote"}, "embedding.provider", "'local' or 'openai_compatible'"),
    ({"embedding.local.threads": -1}, "embedding.local.threads", "must be >= 0"),
    ({"embedding.local.device": "gpu"}, "embedding.local.device", "'cpu', 'cuda' or 'auto'"),
    (
        {"embedding.openai_compatible.base_url": "localhost:8080/v1"},
        "embedding.openai_compatible.base_url",
        "http",
    ),
    (
        {"embedding.openai_compatible.dimensions": -1},
        "embedding.openai_compatible.dimensions",
        "must be >= 0",
    ),
    (
        {"embedding.openai_compatible.max_batch_size": 0},
        "embedding.openai_compatible.max_batch_size",
        "must be >= 1",
    ),
    (
        {"embedding.openai_compatible.max_batch_tokens": 999},
        "embedding.openai_compatible.max_batch_tokens",
        "must be >= 1000",
    ),
    ({"index.chunk_max_tokens": 1}, "index.chunk_max_tokens", "at least 16"),
    ({"index.chunk_max_tokens": 15}, "index.chunk_max_tokens", "at least 16"),
    ({"index.chunk_overlap_pct": -1}, "index.chunk_overlap_pct", "must be >= 0"),
    ({"index.chunk_overlap_pct": 51}, "index.chunk_overlap_pct", "must be <= 50"),
    ({"index.embed_codes": "maybe"}, "index.embed_codes", "boolean"),
    ({"index.parts": ["PS3.03", "PS3.09"]}, "index.parts[1]", "no part PS3.09"),
    ({"index.parts": ["nope"]}, "index.parts[0]", "not a part"),
    ({"index.parts": ["3", 6]}, "index.parts[1]", "string"),
    ({"search.limit_default": 0}, "search.limit_default", "must be >= 1"),
    ({"search.limit_default": 30}, "search.limit_default", "must be <= search.limit_max"),
    ({"search.rrf_k": 0}, "search.rrf_k", "must be >= 1"),
    ({"search.max_per_section": 0}, "search.max_per_section", "must be >= 1"),
    ({"update.check_interval_hours": 0}, "update.check_interval_hours", "must be >= 1"),
    ({"server.transport": "tcp"}, "server.transport", "'stdio' or 'http'"),
    ({"server.port": 0}, "server.port", "must be >= 1"),
    ({"server.port": 70000}, "server.port", "must be <= 65535"),
    ({"server.port": 70000.5}, "server.port", "integer"),
    ({"server.port": "eight"}, "server.port", "integer"),
    ({"server.path": "mcp"}, "server.path", 'must start with "/"'),
]

ACCEPTED = [
    {"source.timeout_seconds": 0.5},
    {"source.max_retries": 0},
    {"source.concurrency": 1},
    {"source.base_url": "http://localhost:8080/docbook/"},
    {"storage.keep_versions": 1},
    {"embedding.local.threads": 0},
    {"embedding.openai_compatible.dimensions": 1},
    {"embedding.openai_compatible.max_batch_size": 1},
    {"embedding.openai_compatible.max_batch_tokens": 1000},
    {"index.chunk_max_tokens": 0},
    {"index.chunk_max_tokens": 16},
    {"index.chunk_overlap_pct": 0},
    {"index.chunk_overlap_pct": 50},
    {"index.parts": []},
    {"search.limit_default": 1},
    {"search.limit_default": 25},
    {"search.rrf_k": 1},
    {"search.max_per_section": 1},
    {"update.check_interval_hours": 1},
    {"server.port": 1},
    {"server.port": 65535},
    {"server.path": "/"},
]


def _error(action: Callable[[], Any]) -> ConfigError:
    with pytest.raises(ConfigError) as info:
        action()
    return info.value


def _get(settings: AppSettings, key: str) -> Any:
    value: Any = settings
    for part in key.split("."):
        value = getattr(value, part)
    return value.get_secret_value() if isinstance(value, SecretStr) else value


API_KEY = "embedding.openai_compatible.api_key"


def _secret_is(settings: AppSettings, expected: str) -> bool:
    """Compare the API key with ``expected`` without showing the key in a failure message."""
    return _get(settings, API_KEY) == expected


def _has_defaults_elsewhere(settings: AppSettings, changed: set[str]) -> bool:
    """Tell whether every setting outside ``changed`` still has its built-in default."""
    return all(_get(settings, key) == default for key, default in DEFAULTS if key not in changed)


def _at(data: Mapping[str, Any], key: str) -> Any:
    value: Any = data
    for part in key.split("."):
        value = value[part]
    return value


def _dotted(data: dict[str, Any], prefix: str = "") -> set[str]:
    keys: set[str] = set()
    for key, value in data.items():
        if isinstance(value, dict):
            keys |= _dotted(value, f"{prefix}{key}.")
        else:
            keys.add(f"{prefix}{key}")
    return keys


def _isolated_env(tmp_path: Path) -> dict[str, str]:
    """Point every configuration location into ``tmp_path`` so that no real file is found."""
    return {
        "APPDATA": str(tmp_path / "appdata"),
        "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
        "HOME": str(tmp_path / "home"),
        "USERPROFILE": str(tmp_path / "home"),
    }


def _load(
    tmp_path: Path,
    overrides: Mapping[str, Any] | None = None,
    *,
    path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> LoadedConfig:
    """Load with overrides and every configuration location under ``tmp_path``."""
    return load_config(
        path, overrides, env={**_isolated_env(tmp_path), **(env or {})}, cwd=tmp_path
    )


def _load_file(
    tmp_path: Path, path: str | Path, env: Mapping[str, str] | None = None
) -> LoadedConfig:
    return load_config(path, env={**_isolated_env(tmp_path), **(env or {})}, cwd=tmp_path)


def _write(tmp_path: Path, text: str, name: str | Path = CONFIG_FILE_NAME) -> Path:
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------- defaults and contract


def test_every_default_of_the_plan(tmp_path: Path) -> None:
    loaded = _load(tmp_path)
    assert type(loaded) is LoadedConfig
    assert loaded.config_path is None
    assert loaded.base_dir == tmp_path
    assert isinstance(loaded.settings, AppSettings)
    for key, expected in DEFAULTS:
        assert _get(loaded.settings, key) == expected, key
    assert [key for key, _ in DEFAULTS] == list(setting_keys())


def test_settings_keys_equal_the_keys_of_the_example_toml() -> None:
    with EXAMPLE_TOML.open("rb") as stream:
        document = tomllib.load(stream)
    assert set(setting_keys()) == _dotted(document)
    assert {key for key, _ in DEFAULTS} == _dotted(document)


def test_default_paths_resolve_against_the_cwd(tmp_path: Path) -> None:
    loaded = _load(tmp_path)
    cache = tmp_path / ".cache"
    assert loaded.xml_dir == tmp_path / "dicom_standart"
    assert loaded.cache_dir == cache
    assert loaded.model_cache_dir == cache / "models"
    assert loaded.index_dir == cache / "index"
    assert loaded.state_path == cache / "state.json"
    assert loaded.log_dir == cache / "logs"
    assert loaded.current_pointer == cache / "index" / "CURRENT.json"


def test_the_shipped_example_toml_loads(tmp_path: Path) -> None:
    loaded = _load_file(tmp_path, EXAMPLE_TOML)
    assert loaded.config_path == EXAMPLE_TOML
    assert loaded.base_dir == REPO_ROOT
    for key, expected in DEFAULTS:
        assert _get(loaded.settings, key) == expected, key
    assert loaded.xml_dir == REPO_ROOT / "dicom_standart"
    assert loaded == _load_file(tmp_path, str(EXAMPLE_TOML))


# ---------------------------------------------------------------- file, environment, precedence


def test_full_toml_file_loads(tmp_path: Path) -> None:
    file = _write(tmp_path, FULL_TOML, Path("conf") / CONFIG_FILE_NAME)
    loaded = _load_file(tmp_path, file)
    assert loaded.config_path == file
    assert loaded.base_dir == file.parent
    for key, expected in FULL_EXPECTED:
        assert _get(loaded.settings, key) == expected, key
    assert type(loaded.settings.source.timeout_seconds) is float


def test_file_is_found_through_the_environment_and_the_cwd(tmp_path: Path) -> None:
    from_env = _write(tmp_path, "[server]\nport = 9001\n", "env.toml")
    _write(tmp_path, "[server]\nport = 9002\n")
    loaded = _load(tmp_path, env={CONFIG_ENV_VAR: "env.toml"})
    assert loaded.config_path == from_env
    assert loaded.settings.server.port == 9001
    assert loaded.base_dir == tmp_path
    error = _error(lambda: _load(tmp_path, env={CONFIG_ENV_VAR: "missing.toml"}))
    assert error.code is ConfigErrorCode.FILE_NOT_FOUND
    loaded = _load(tmp_path, path=from_env, env={CONFIG_ENV_VAR: "missing.toml"})
    assert loaded.config_path == from_env


def test_file_is_found_in_the_per_user_location(tmp_path: Path) -> None:
    user_file = user_config_file(_isolated_env(tmp_path))
    _write(tmp_path, "[server]\nport = 9003\n", user_file.relative_to(tmp_path).as_posix())
    loaded = _load(tmp_path)
    assert loaded.config_path == user_file
    assert loaded.settings.server.port == 9003


def test_environment_overrides_the_file_and_defaults(tmp_path: Path) -> None:
    _write(tmp_path, "[server]\nport = 9000\npath = '/file'\n")
    loaded = _load(
        tmp_path, env={"DICOM_DOCS_SERVER__PORT": "9001", "DICOM_DOCS_SERVER__HOST": "env-host"}
    )
    assert loaded.settings.server.port == 9001
    assert loaded.settings.server.host == "env-host"
    assert loaded.settings.server.path == "/file"
    without_file = _load(tmp_path.parent / "empty", env={"DICOM_DOCS_SERVER__PORT": "9001"})
    assert without_file.settings.server.port == 9001
    assert without_file.settings.server.path == "/mcp"


def test_cli_overrides_beat_the_environment_and_the_file(tmp_path: Path) -> None:
    _write(tmp_path, "[server]\nport = 9000\npath = '/file'\n")
    env = {"DICOM_DOCS_SERVER__PORT": "9001", "DICOM_DOCS_SERVER__HOST": "env-host"}
    loaded = _load(tmp_path, {"server.port": 9002}, env=env)
    assert loaded.settings.server.port == 9002
    assert loaded.settings.server.host == "env-host"
    assert loaded.settings.server.path == "/file"
    assert loaded.config_path == tmp_path / CONFIG_FILE_NAME


def test_list_and_secret_take_the_value_of_the_highest_source(tmp_path: Path) -> None:
    """``index.parts`` and ``api_key`` set by the file, then the environment, then an override."""
    _write(
        tmp_path,
        '[index]\nparts = ["PS3.17"]\n\n[embedding.openai_compatible]\napi_key = "sk-from-file"\n',
    )
    env = {
        "DICOM_DOCS_INDEX__PARTS": "6",
        "DICOM_DOCS_EMBEDDING__OPENAI_COMPATIBLE__API_KEY": "sk-from-env",
    }
    overrides: dict[str, Any] = {API_KEY: "sk-from-cli", "index.parts": ["3"]}

    from_file = _load(tmp_path).settings
    assert from_file.index.parts == ["PS3.17"]
    assert _secret_is(from_file, "sk-from-file")

    from_env = _load(tmp_path, env=env).settings
    assert from_env.index.parts == ["PS3.06"]
    assert _secret_is(from_env, "sk-from-env")

    from_override = _load(tmp_path, overrides, env=env).settings
    assert from_override.index.parts == ["PS3.03"]
    assert _secret_is(from_override, "sk-from-cli")
    assert _has_defaults_elsewhere(from_override, {API_KEY, "index.parts"})


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"embedding.provider": "openai_compatible"}, {"embedding.provider": "openai_compatible"}),
        (
            {"embedding.provider": "openai_compatible", "embedding.local.device": "cuda"},
            {"embedding.provider": "openai_compatible", "embedding.local.device": "cuda"},
        ),
        (
            {"server.port": 9002, "index.parts": ["3"]},
            {"server.port": 9002, "index.parts": ["PS3.03"]},
        ),
    ],
    ids=lambda value: repr(value)[:80],
)
def test_cli_overrides_do_not_touch_other_keys(
    tmp_path: Path, overrides: dict[str, Any], expected: dict[str, Any]
) -> None:
    loaded = _load(tmp_path, overrides)
    for key, default in DEFAULTS:
        assert _get(loaded.settings, key) == expected.get(key, default), key


def test_nested_environment_values_keep_the_other_keys_of_the_section(tmp_path: Path) -> None:
    _write(tmp_path, '[embedding.local]\nmodel = "file-model"\ncache_dir = "file-cache"\n')
    local = _load(
        tmp_path, env={"DICOM_DOCS_EMBEDDING__LOCAL__MODEL": "env-model"}
    ).settings.embedding.local
    assert local.model == "env-model"
    assert local.cache_dir == "file-cache"
    assert local.device == "cpu"
    remote = _load(
        tmp_path, env={"DICOM_DOCS_EMBEDDING__PROVIDER": "openai_compatible"}
    ).settings.embedding
    assert remote.provider == "openai_compatible"
    assert remote.local.model == "file-model"
    assert remote.openai_compatible.api_key.get_secret_value() == ""


def test_environment_values_of_every_type(tmp_path: Path) -> None:
    env = {
        "DICOM_DOCS_SERVER__PORT": "9000",
        "DICOM_DOCS_EMBEDDING__LOCAL__DEVICE": "cuda",
        "DICOM_DOCS_EMBEDDING__OPENAI_COMPATIBLE__API_KEY": "sk-env",
        "DICOM_DOCS_INDEX__EMBED_CODES": "true",
        "DICOM_DOCS_SOURCE__TIMEOUT_SECONDS": "0.5",
        "dicom_docs_server__host": "lower-case",
        "DICOM_DOCS_UPDATE__CHECK_INTERVAL_HOURS": "6",
    }
    settings = _load(tmp_path, env=env).settings
    assert settings.server.port == 9000
    assert settings.embedding.local.device == "cuda"
    assert settings.embedding.openai_compatible.api_key.get_secret_value() == "sk-env"
    assert settings.index.embed_codes is True
    assert settings.source.timeout_seconds == 0.5
    assert settings.server.host == "lower-case"
    assert settings.update.check_interval_hours == 6


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("3, ps3.6,RN", ["PS3.03", "PS3.06", "RN"]),
        ('["3", "releasenotes"]', ["PS3.03", "RN"]),
        ("", []),
        ("[]", []),
    ],
    ids=repr,
)
def test_list_values_from_the_environment_are_csv_or_json(
    tmp_path: Path, value: str, expected: list[str]
) -> None:
    settings = _load(tmp_path, env={"DICOM_DOCS_INDEX__PARTS": value}).settings
    assert settings.index.parts == expected


def test_environment_variables_of_other_names_are_ignored(tmp_path: Path) -> None:
    """Reserved names and names without the prefix never reach the settings."""
    env = {
        "DICOM_DOCS_TEST_NETWORK": "1",
        "dicom_docs_test_network": "1",
        "DICOM_DOCS": "1",
        "DICOM_DOC_SERVER__PORT": "1",
        "SERVER__PORT": "1",
    }
    assert _load(tmp_path, env=env).settings == _load(tmp_path).settings


@pytest.mark.parametrize(
    "name",
    [
        "DICOM_DOCS_NOPE",
        "DICOM_DOCS_NOPE__X",
        "DICOM_DOCS_SERVR__PORT",
        "dicom_docs_servr__port",
        "DICOM_DOCS_",
    ],
    ids=repr,
)
def test_environment_variable_of_an_unknown_section_is_rejected(name: str, tmp_path: Path) -> None:
    """pydantic-settings ignores such a variable; the same typo in the file is an error."""
    error = _error(lambda: _load(tmp_path, env={name: "sk-secret-value-0123456789"}))
    assert error.code is ConfigErrorCode.UNKNOWN_KEY
    assert (error.path, error.line) == (None, None)
    assert f"Unknown settings variable {name}:" in error.message
    assert (
        "Valid sections: source, storage, embedding, index, search, update, server" in error.message
    )
    assert "DICOM_DOCS_<SECTION>__<KEY>" in error.message
    assert "sk-secret-value" not in error.message


def test_unknown_section_in_a_variable_gets_the_closest_section(tmp_path: Path) -> None:
    env = {
        "DICOM_DOCS_SERVR__PORT": "1",
        "DICOM_DOCS_STORAG__CACHE_DIR": "x",
        "DICOM_DOCS_ZZZ": "1",
    }
    error = _error(lambda: _load(tmp_path, env=env))
    assert error.code is ConfigErrorCode.UNKNOWN_KEY
    assert error.message.count("Unknown settings variable") == 3
    assert 'DICOM_DOCS_SERVR__PORT: "SERVR" is not a section.' in error.message
    assert 'DICOM_DOCS_STORAG__CACHE_DIR: "STORAG" is not a section.' in error.message
    assert 'DICOM_DOCS_ZZZ: "ZZZ" is not a section. Valid sections' in error.message
    assert 'Did you mean "server"?' in error.message
    assert 'Did you mean "storage"?' in error.message
    assert error.message.count("Did you mean") == 2


def test_unknown_section_is_reported_before_any_other_problem(tmp_path: Path) -> None:
    _write(tmp_path, "[server]\nport = 70000\n")
    env = {"DICOM_DOCS_SERVR__PORT": "1", "DICOM_DOCS_SEARCH__RRF_K": "0"}
    error = _error(lambda: _load(tmp_path, {"server.prot": 1}, env=env))
    assert error.code is ConfigErrorCode.UNKNOWN_KEY
    assert "DICOM_DOCS_SERVR__PORT" in error.message


def test_empty_environment_value_is_a_value_and_overrides_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``DICOM_DOCS_EMBEDDING__OPENAI_COMPATIBLE__API_KEY=`` blanks a key set in the file."""
    text = '[index]\nparts = ["3"]\n\n[embedding.openai_compatible]\napi_key = "sk-from-file"\n'
    _write(tmp_path, text)
    variables = {
        "DICOM_DOCS_EMBEDDING__OPENAI_COMPATIBLE__API_KEY": "",
        "DICOM_DOCS_INDEX__PARTS": "",
        "DICOM_DOCS_SERVER__HOST": "",
    }
    loaded = _load(tmp_path, env=variables).settings
    assert not _secret_is(loaded, "sk-from-file")
    assert _secret_is(loaded, "")
    assert loaded.index.parts == []
    assert loaded.server.host == ""
    for name, value in {**_isolated_env(tmp_path), **variables}.items():
        monkeypatch.setenv(name, value)
    assert loaded == AppSettings()


def test_env_parse_none_str_is_not_configured() -> None:
    """The environment source of the loader does not replicate it; no setting is optional."""
    assert AppSettings.model_config.get("env_parse_none_str") is None


def test_injected_environment_is_filtered_like_the_process_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``env_ignore_empty`` of the settings class must apply to an injected mapping as well."""

    class NoEmpty(AppSettings):
        model_config = SettingsConfigDict(env_ignore_empty=True)

    variables = {"DICOM_DOCS_SERVER__PORT": "9001", "DICOM_DOCS_SERVER__HOST": ""}
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    injected = _MappingEnvSettingsSource(NoEmpty, dict(os.environ))()
    direct = EnvSettingsSource(NoEmpty)()
    assert injected == direct
    assert direct["server"] == {"port": "9001"}


def test_misspelled_nested_environment_key_is_rejected(tmp_path: Path) -> None:
    error = _error(lambda: _load(tmp_path, env={"DICOM_DOCS_SOURCE__BASEURL": "https://x"}))
    assert error.code is ConfigErrorCode.VALIDATION
    assert "source.baseurl" in error.message
    assert "environment variable DICOM_DOCS_SOURCE__BASEURL" in error.message
    assert "valid keys in [source]: base_url" in error.message
    assert "https://x" not in error.message


def test_value_of_an_unknown_environment_key_is_never_echoed(tmp_path: Path) -> None:
    """A misspelled name next to a secret field usually carries the secret itself.

    The value is hidden in the message, in the chained exception and in the rendering pydantic
    gives a ``ValidationError`` on its own.
    """
    secret = "sk-misspelled-secret-0123456789"
    env = {
        "DICOM_DOCS_EMBEDDING__OPENAI_COMPATIBLE__APIKEY": secret,
        "DICOM_DOCS_EMBEDDING__OPENAI_COMPATIBLE__API_KEY": "sk-real-secret-9876543210",
    }
    error = _error(lambda: _load(tmp_path, env=env))
    assert error.code is ConfigErrorCode.VALIDATION
    assert "embedding.openai_compatible.apikey" in error.message
    assert "environment variable DICOM_DOCS_EMBEDDING__OPENAI_COMPATIBLE__APIKEY" in error.message
    assert "valid keys in [embedding.openai_compatible]" in error.message
    assert "secret" not in error.message
    assert error.__cause__ is None
    assert secret not in "".join(traceback.format_exception(error))
    rejected = error.__context__
    assert isinstance(rejected, ValidationError)
    assert secret not in str(rejected) + repr(rejected)
    settings_values: dict[str, Any] = {"embedding": {"openai_compatible": {"apikey": secret}}}
    with pytest.raises(ValidationError) as info:
        AppSettings(**settings_values)
    assert secret not in str(info.value) + repr(info.value)
    section_values: dict[str, Any] = {"apikey": secret}
    with pytest.raises(ValidationError) as info:
        OpenAICompatibleSettings(**section_values)
    assert secret not in str(info.value) + repr(info.value)


def test_injected_environment_replaces_os_environ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DICOM_DOCS_SERVER__PORT", "1")
    assert _load(tmp_path).settings.server.port == 8765


def test_os_environ_and_the_cwd_are_used_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, value in _isolated_env(tmp_path).items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    monkeypatch.chdir(tmp_path)
    local = _write(tmp_path, "[server]\npath = '/local'\n")
    loaded = load_config()
    assert loaded.config_path == local
    assert loaded.base_dir == tmp_path
    monkeypatch.setenv("DICOM_DOCS_SERVER__PORT", "9123")
    loaded = load_config(env={**_isolated_env(tmp_path), "DICOM_DOCS_SERVER__PORT": "9123"})
    assert loaded.settings.server.port == 9123
    assert loaded.settings.server.path == "/local"
    loaded = load_config(local, {"server.path": "/cli"}, env=_isolated_env(tmp_path))
    assert loaded.settings.server.path == "/cli"


def test_app_settings_reads_the_process_environment_directly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DICOM_DOCS_SERVER__PORT", "9123")
    assert AppSettings().server.port == 9123


# ---------------------------------------------------------------- resolved paths


def test_relative_paths_resolve_against_the_file_directory(tmp_path: Path) -> None:
    text = (
        '[source]\nxml_dir = "xml"\n\n[storage]\ncache_dir = "cache"\n\n'
        '[embedding.local]\ncache_dir = "models"\n'
    )
    file = _write(tmp_path, text, Path("cfg") / CONFIG_FILE_NAME)
    loaded = _load_file(tmp_path, file)
    base = file.parent
    assert loaded.base_dir == base
    assert loaded.xml_dir == base / "xml"
    assert loaded.cache_dir == base / "cache"
    assert loaded.model_cache_dir == base / "models"
    assert loaded.index_dir == base / "cache" / "index"
    assert loaded.state_path == base / "cache" / "state.json"
    assert loaded.log_dir == base / "cache" / "logs"
    assert loaded.current_pointer == base / "cache" / "index" / "CURRENT.json"
    dot_dot = _write(tmp_path, "[source]\nxml_dir = '../xml'\n", Path("cfg") / "dot.toml")
    assert _load_file(tmp_path, dot_dot).xml_dir == base / ".." / "xml"


def test_absolute_paths_are_kept_and_tilde_is_expanded(tmp_path: Path) -> None:
    absolute = tmp_path / "elsewhere"
    text = (
        f'[source]\nxml_dir = "{absolute.as_posix()}"\n\n[storage]\ncache_dir = "~/dicom-cache"\n'
        '\n[embedding.local]\ncache_dir = "~/dicom-models"\n'
    )
    file = _write(tmp_path, text, Path("cfg") / CONFIG_FILE_NAME)
    loaded = _load_file(tmp_path, file)
    assert loaded.xml_dir == absolute
    assert loaded.cache_dir == Path.home() / "dicom-cache"
    assert loaded.model_cache_dir == Path.home() / "dicom-models"
    assert loaded.index_dir == Path.home() / "dicom-cache" / "index"
    assert loaded.current_pointer == Path.home() / "dicom-cache" / "index" / "CURRENT.json"
    assert loaded.settings.storage.cache_dir == "~/dicom-cache"


# ---------------------------------------------------------------- errors


def test_invalid_toml_reports_the_file_and_the_line(tmp_path: Path) -> None:
    file = _write(
        tmp_path, '[source]\nbase_url = "https://x"\n\nmax_retries = = 5\n', "broken.toml"
    )
    error = _error(lambda: _load_file(tmp_path, file))
    assert error.code is ConfigErrorCode.INVALID_TOML
    assert error.path == file
    assert error.line == 4
    assert str(file) in error.message
    assert "line 4" in error.message
    assert "Invalid value" in error.message


def test_invalid_toml_reports_a_duplicate_table(tmp_path: Path) -> None:
    file = _write(tmp_path, "[server]\nport = 1\n\n[server]\nport = 2\n", "broken.toml")
    error = _error(lambda: _load_file(tmp_path, file))
    assert error.code is ConfigErrorCode.INVALID_TOML
    assert error.line == 4


def test_invalid_toml_at_the_end_of_the_file_has_no_line(tmp_path: Path) -> None:
    file = _write(tmp_path, "[server]\nport = ", "broken.toml")
    error = _error(lambda: _load_file(tmp_path, file))
    assert error.code is ConfigErrorCode.INVALID_TOML
    assert error.path == file
    assert error.line is None
    assert "not valid TOML" in error.message
    assert "at line" not in error.message


def test_non_utf8_toml_is_rejected(tmp_path: Path) -> None:
    file = tmp_path / "cp1251.toml"
    file.write_bytes(b'[server]\npath = "/\xf1\xf2\xe0\xed"\n')
    error = _error(lambda: _load_file(tmp_path, file))
    assert error.code is ConfigErrorCode.INVALID_TOML
    assert error.path == file
    assert error.line is None
    assert "UTF-8" in error.message


def test_utf8_byte_order_mark_is_ignored(tmp_path: Path) -> None:
    """Editors on Windows save UTF-8 with a BOM, which ``tomllib`` alone rejects."""
    file = tmp_path / "bom.toml"
    file.write_bytes(b"\xef\xbb\xbf[server]\nport = 9001\n")
    assert _load_file(tmp_path, file).settings.server.port == 9001
    file.write_bytes(b"\xef\xbb\xbf[server]\nport = 9001\n\nhost = = 'x'\n")
    error = _error(lambda: _load_file(tmp_path, file))
    assert error.code is ConfigErrorCode.INVALID_TOML
    assert (error.path, error.line) == (file, 4)


def test_unreadable_file_is_a_config_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    file = _write(tmp_path, "[server]\nport = 1\n")
    read_bytes = Path.read_bytes

    def denied(self: Path) -> bytes:
        if self == file:
            raise PermissionError(13, "Permission denied")
        return read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", denied)
    error = _error(lambda: _load_file(tmp_path, file))
    assert error.code is ConfigErrorCode.UNREADABLE_FILE
    assert (error.path, error.line) == (file, None)
    assert str(file) in error.message
    assert "Permission denied" in error.message


def test_unknown_top_level_key_lists_the_valid_sections(tmp_path: Path) -> None:
    file = _write(tmp_path, '[storag]\ncache_dir = "x"\n\n[server]\nport = 1\n')
    error = _error(lambda: _load_file(tmp_path, file))
    assert error.code is ConfigErrorCode.UNKNOWN_KEY
    assert error.path == file
    assert error.line is None
    assert 'Unknown section "storag"' in error.message
    assert str(file) in error.message
    assert (
        "Valid sections: source, storage, embedding, index, search, update, server" in error.message
    )
    assert 'Did you mean "storage"?' in error.message


def test_unknown_nested_key_lists_the_valid_keys_of_the_section(tmp_path: Path) -> None:
    file = _write(tmp_path, '[server]\nport = 1\n\n[embedding.local]\nmodle = "x"\n')
    error = _error(lambda: _load_file(tmp_path, file))
    assert error.code is ConfigErrorCode.UNKNOWN_KEY
    assert error.path == file
    assert 'Unknown key "embedding.local.modle"' in error.message
    assert "Valid keys in [embedding.local]: model, cache_dir, device, threads" in error.message
    assert 'Did you mean "model"?' in error.message


def test_every_unknown_key_is_reported(tmp_path: Path) -> None:
    file = _write(tmp_path, '[source]\nbaseurl = "x"\ntimeout = 1\n\n[nope]\nx = 1\n')
    error = _error(lambda: _load_file(tmp_path, file))
    assert error.code is ConfigErrorCode.UNKNOWN_KEY
    for name in ('"source.baseurl"', '"source.timeout"', 'Unknown section "nope"'):
        assert name in error.message
    assert (
        "Valid keys in [source]: base_url, html_base_url, xml_dir, timeout_seconds, "
        "max_retries, concurrency"
    ) in error.message


def test_unknown_key_with_wrong_case_is_unknown(tmp_path: Path) -> None:
    file = _write(tmp_path, '[Source]\nbase_url = "https://x"\n')
    error = _error(lambda: _load_file(tmp_path, file))
    assert error.code is ConfigErrorCode.UNKNOWN_KEY
    assert 'Did you mean "source"?' in error.message


@pytest.mark.parametrize(
    "overrides",
    [
        {"server.prot": 1},
        {"embedding": {"provider": "local"}},
        {"": 1},
        {".a": 1},
        {"a.": 1},
        {"a..b": 1},
        {1: "x"},
        {"embedding.local.model.x": 1},
        {"SOURCE.base_url": "https://x"},
    ],
    ids=repr,
)
def test_unknown_override_key_is_rejected(overrides: dict[str, Any], tmp_path: Path) -> None:
    error = _error(lambda: _load(tmp_path, overrides))
    assert error.code is ConfigErrorCode.INVALID_OVERRIDE
    assert error.path is None
    assert error.line is None
    assert "Valid keys: " in error.message
    for key in setting_keys():
        assert key in error.message
    assert "https://x" not in error.message


def test_unknown_override_key_gets_a_hint() -> None:
    error = _error(lambda: nest_overrides({"server.prot": 1}))
    assert 'Unknown configuration override "server.prot"' in error.message
    assert 'Did you mean "server.port"?' in error.message
    error = _error(lambda: nest_overrides({"a": 1, "b": 2}))
    assert '"a"' in error.message
    assert '"b"' in error.message
    assert "Did you mean" not in error.message


def test_unknown_override_is_reported_before_invalid_values(tmp_path: Path) -> None:
    error = _error(lambda: _load(tmp_path, {"server.port": 70000, "server.prot": 1}))
    assert error.code is ConfigErrorCode.INVALID_OVERRIDE


@pytest.mark.parametrize(("overrides", "key", "rule"), INVALID, ids=lambda value: repr(value)[:70])
def test_validation_rules(overrides: dict[str, Any], key: str, rule: str, tmp_path: Path) -> None:
    error = _error(lambda: _load(tmp_path, overrides))
    assert error.code is ConfigErrorCode.VALIDATION
    assert error.path is None
    assert error.line is None
    assert f"{key} = " in error.message
    assert rule in error.message
    assert "(command line override)" in error.message
    assert str(error) == error.message


def test_validation_error_names_every_invalid_value(tmp_path: Path) -> None:
    error = _error(lambda: _load(tmp_path, {"server.port": 70000, "search.rrf_k": 0}))
    assert error.code is ConfigErrorCode.VALIDATION
    assert "2 invalid values" in error.message
    assert "server.port = 70000" in error.message
    assert "search.rrf_k = 0" in error.message


def test_validation_error_names_the_source_and_the_file(tmp_path: Path) -> None:
    file = _write(tmp_path, "[server]\nport = 70000\npath = 'mcp'\n")
    error = _error(lambda: _load_file(tmp_path, file))
    assert error.code is ConfigErrorCode.VALIDATION
    assert error.path == file
    assert f"(configuration file {file})" in error.message
    assert "server.port = 70000" in error.message
    assert "server.path = 'mcp'" in error.message
    error = _error(lambda: _load_file(tmp_path, file, env={"DICOM_DOCS_SEARCH__RRF_K": "0"}))
    assert "(environment variable DICOM_DOCS_SEARCH__RRF_K)" in error.message
    assert "(configuration file" in error.message


def test_cross_section_rule_names_the_other_value(tmp_path: Path) -> None:
    error = _error(lambda: _load(tmp_path, {"search.limit_default": 30}))
    assert "limit_max = 25" in error.message
    assert "(command line override)" in error.message
    error = _error(lambda: _load(tmp_path, {"search.limit_max": 5}))
    assert "limit_default = 8" in error.message
    assert "limit_max = 5" in error.message
    assert "(built-in default)" in error.message


@pytest.mark.parametrize("overrides", ACCEPTED, ids=repr)
def test_boundary_values_are_accepted(overrides: dict[str, Any], tmp_path: Path) -> None:
    load_config(None, overrides, env=_isolated_env(tmp_path), cwd=tmp_path)


def test_section_given_a_scalar_is_rejected(tmp_path: Path) -> None:
    file = _write(tmp_path, '[embedding]\nlocal = "x"\n')
    error = _error(lambda: _load_file(tmp_path, file))
    assert error.code is ConfigErrorCode.VALIDATION
    assert error.path == file
    assert "embedding.local = 'x' (configuration file" in error.message
    assert (
        "must be a section [embedding.local] with the keys model, cache_dir, device, threads"
        in (error.message)
    )


def test_leaf_given_a_table_is_rejected(tmp_path: Path) -> None:
    file = _write(tmp_path, '[source.base_url]\nhost = "x"\n')
    error = _error(lambda: _load_file(tmp_path, file))
    assert error.code is ConfigErrorCode.VALIDATION
    assert "source.base_url = " in error.message
    assert "must be a string" in error.message


def test_boundary_values_are_stored(tmp_path: Path) -> None:
    settings = _load(
        tmp_path, {"source.base_url": "http://localhost:8080/docbook/", "server.path": "/"}
    ).settings
    assert settings.source.base_url == "http://localhost:8080/docbook"
    assert settings.server.path == "/"


def test_urls_lose_their_trailing_slash(tmp_path: Path) -> None:
    text = (
        '[source]\nbase_url = "https://dicom.nema.org/medical/dicom/current/source/docbook/"\n'
        'html_base_url = "https://dicom.nema.org/medical/dicom/current/output/html/"\n'
        '\n[embedding.openai_compatible]\nbase_url = "https://embed.example.org/v1/"\n'
    )
    _write(tmp_path, text)
    settings = _load(tmp_path).settings
    assert settings.source.base_url == DEFAULT_SOURCE_BASE_URL
    assert settings.source.html_base_url == DEFAULT_HTML_BASE_URL
    assert settings.embedding.openai_compatible.base_url == "https://embed.example.org/v1"
    settings = _load(
        tmp_path, env={"DICOM_DOCS_SOURCE__BASE_URL": "http://localhost:8080/docbook/"}
    ).settings
    assert settings.source.base_url == "http://localhost:8080/docbook"


def test_invalid_json_in_the_environment_is_a_config_error(tmp_path: Path) -> None:
    error = _error(lambda: _load(tmp_path, env={"DICOM_DOCS_EMBEDDING": "{not json"}))
    assert error.code is ConfigErrorCode.VALIDATION
    assert (error.path, error.line) == (None, None)
    assert "environment variable DICOM_DOCS_EMBEDDING: " in error.message
    assert "Expecting" in error.message
    assert "{not json" not in error.message


def test_json_error_names_the_nested_variable_and_no_file(tmp_path: Path) -> None:
    """pydantic-settings blames the section; the file has no part in the value of a variable."""
    file = _write(tmp_path, "[server]\nport = 1\n")
    error = _error(
        lambda: _load_file(tmp_path, file, env={"DICOM_DOCS_EMBEDDING__LOCAL": "{not json"})
    )
    assert error.code is ConfigErrorCode.VALIDATION
    assert (error.path, error.line) == (None, None)
    assert "environment variable DICOM_DOCS_EMBEDDING__LOCAL: " in error.message
    assert "DICOM_DOCS_EMBEDDING:" not in error.message


def test_validation_error_names_the_variable_that_exists(tmp_path: Path) -> None:
    """A section given as JSON comes from one variable, not from ``<SECTION>__<KEY>``."""
    env = {
        "DICOM_DOCS_SERVER__PORT": "x",
        "DICOM_DOCS_SERVER": '{"host": 5}',
        "dicom_docs_search": '{"rrf_k": 0}',
    }
    error = _error(lambda: _load(tmp_path, env=env))
    assert error.code is ConfigErrorCode.VALIDATION
    assert "server.host = 5 (environment variable DICOM_DOCS_SERVER)" in error.message
    assert "server.port = 'x' (environment variable DICOM_DOCS_SERVER__PORT)" in error.message
    assert "search.rrf_k = 0 (environment variable dicom_docs_search)" in error.message
    assert "DICOM_DOCS_SERVER__HOST" not in error.message
    assert "DICOM_DOCS_SEARCH__RRF_K" not in error.message


def test_part_ids_are_canonical(tmp_path: Path) -> None:
    settings = _load(tmp_path, {"index.parts": ["3", "ps3.6", "RN", "PS3.03", "part16"]}).settings
    assert settings.index.parts == ["PS3.03", "PS3.06", "RN", "PS3.16"]
    settings = _load(tmp_path, {"index.parts": "6"}).settings
    assert settings.index.parts == ["PS3.06"]


# ---------------------------------------------------------------- secrets


@pytest.mark.parametrize("secret", ["sk-test-secret-0123456789", "tok-test-secret-0123456789"])
def test_secrets_never_appear_in_repr_or_str(tmp_path: Path, secret: str) -> None:
    text = (
        f'[embedding.openai_compatible]\napi_key = "{secret}"\n'
        f'\n[server]\nauth_token = "{secret}"\n'
    )
    file = _write(tmp_path, text)
    loaded = _load_file(tmp_path, file)
    assert loaded.settings.embedding.openai_compatible.api_key.get_secret_value() == secret
    assert loaded.settings.server.auth_token.get_secret_value() == secret
    for shown in (
        repr(loaded),
        repr(loaded.settings),
        str(loaded.settings),
        repr(loaded.settings.embedding),
    ):
        assert secret not in shown
        assert "**********" in shown


def test_secrets_from_the_environment_are_not_printed(tmp_path: Path) -> None:
    secret = "sk-env-secret-0123456789"
    loaded = _load(
        tmp_path,
        env={
            "DICOM_DOCS_EMBEDDING__OPENAI_COMPATIBLE__API_KEY": secret,
            "DICOM_DOCS_SERVER__AUTH_TOKEN": secret,
        },
    )
    assert loaded.settings.embedding.openai_compatible.api_key.get_secret_value() == secret
    assert loaded.settings.server.auth_token.get_secret_value() == secret
    assert secret not in repr(loaded) + str(loaded.settings)


def test_redacted_replaces_secrets_and_keeps_every_other_value(tmp_path: Path) -> None:
    redacted = _load_file(tmp_path, _write(tmp_path, FULL_TOML, "full.toml")).settings.redacted()
    assert isinstance(redacted, dict)
    assert _dotted(redacted) == set(setting_keys())
    secrets = {"embedding.openai_compatible.api_key", "server.auth_token"}
    for key, expected in FULL_EXPECTED:
        if key not in secrets:
            assert _at(redacted, key) == expected, key
    assert json.dumps(redacted).count('"***"') == 2


def test_redacted_shows_empty_secrets_as_empty(tmp_path: Path) -> None:
    redacted = _load(tmp_path).settings.redacted()
    assert redacted["embedding"]["openai_compatible"]["api_key"] == ""
    assert redacted["server"]["auth_token"] == ""
    for key, expected in DEFAULTS:
        assert _at(redacted, key) == expected, key


def test_redacted_is_a_fresh_json_ready_dict(tmp_path: Path) -> None:
    settings = _load(tmp_path, {"server.auth_token": "tok", "index.parts": ["3"]}).settings
    first = settings.redacted()
    assert json.loads(json.dumps(first)) == first
    first["server"]["port"] = 1
    first["index"]["parts"].append("RN")
    again = settings.redacted()
    assert again["server"]["port"] == 8765
    assert (again["index"]["parts"], settings.index.parts) == (["PS3.03"], ["PS3.03"])


def test_validation_errors_do_not_echo_secrets(tmp_path: Path) -> None:
    token = 12345
    error = _error(lambda: _load(tmp_path, {"server.auth_token": token}))
    assert error.code is ConfigErrorCode.VALIDATION
    assert "12345" not in error.message
    assert "***" in error.message
    assert error.__cause__ is None
    assert "12345" not in "".join(traceback.format_exception(error))


def test_validation_message_masks_the_secrets_inside_a_section() -> None:
    """An error on a whole section echoes the section as a mapping; its secrets stay masked."""
    secret = "sk-inside-a-section-0123456789"
    section: ErrorDetails = {
        "type": "value_error",
        "loc": ("embedding", "openai_compatible"),
        "input": {"api_key": secret, "model": "m"},
        "msg": "Value error, broken section",
    }
    line = _described(section, ("embedding", "openai_compatible"))
    assert secret not in line
    assert "embedding.openai_compatible = {'api_key': '***', 'model': 'm'}" == line
    whole: ErrorDetails = {
        "type": "value_error",
        "loc": (),
        "input": {"embedding": {"openai_compatible": {"api_key": secret}}, "index": {}},
        "msg": "Value error, broken settings",
    }
    rendered = _described(whole, ())
    assert secret not in rendered
    assert "'api_key': '***'" in rendered


# ---------------------------------------------------------------- helpers and types


def test_nest_overrides_builds_the_nested_shape() -> None:
    overrides = {"embedding.provider": "local", "index.parts": ["3"], "server.port": 1}
    assert nest_overrides(overrides) == {
        "embedding": {"provider": "local"},
        "index": {"parts": ["3"]},
        "server": {"port": 1},
    }
    assert nest_overrides(None) == {}
    assert nest_overrides({}) == {}
    assert overrides == {"embedding.provider": "local", "index.parts": ["3"], "server.port": 1}


def test_setting_keys_are_dotted_leaf_keys() -> None:
    keys = setting_keys()
    assert list(keys) == list(dict.fromkeys(keys))
    assert (keys[0], keys[-1]) == ("source.base_url", "server.auth_token")
    assert "embedding.openai_compatible.api_key" in keys
    assert not {"embedding", "embedding.local", "source"} & set(keys)


def test_config_error_attributes() -> None:
    path = Path("dicom-docs-mcp.toml")
    error = ConfigError(ConfigErrorCode.VALIDATION, "message", path=path, line=3)
    assert isinstance(error, ValueError)
    assert error.code is ConfigErrorCode.VALIDATION
    assert (error.message, error.path, error.line) == ("message", path, 3)
    assert str(error) == "message"
    bare = ConfigError(ConfigErrorCode.UNKNOWN_KEY, "other")
    assert (bare.path, bare.line) == (None, None)
    assert [code.value for code in ConfigErrorCode] == [
        "FILE_NOT_FOUND",
        "UNREADABLE_FILE",
        "INVALID_TOML",
        "UNKNOWN_KEY",
        "INVALID_OVERRIDE",
        "VALIDATION",
    ]


def test_config_error_survives_copy_and_pickle() -> None:
    error = ConfigError(ConfigErrorCode.INVALID_TOML, "message", path=Path("x.toml"), line=2)
    for clone in (copy.copy(error), copy.deepcopy(error), pickle.loads(pickle.dumps(error))):
        assert type(clone) is ConfigError
        assert clone.code is ConfigErrorCode.INVALID_TOML
        assert (clone.message, clone.path, clone.line) == ("message", Path("x.toml"), 2)


def test_loaded_config_and_settings_are_immutable(tmp_path: Path) -> None:
    loaded = _load(tmp_path)
    with pytest.raises(ValidationError):
        loaded.settings.server.port = 1  # type: ignore[misc]
    with pytest.raises(ValidationError):
        loaded.settings.source = loaded.settings.source  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        loaded.base_dir = tmp_path  # type: ignore[misc]


def test_env_names_follow_the_contract() -> None:
    assert (ENV_PREFIX, ENV_NESTED_DELIMITER) == ("DICOM_DOCS_", "__")
    assert CONFIG_ENV_VAR == "DICOM_DOCS_MCP_CONFIG"
    assert (
        f"{ENV_PREFIX}EMBEDDING{ENV_NESTED_DELIMITER}OPENAI_COMPATIBLE{ENV_NESTED_DELIMITER}API_KEY"
        == "DICOM_DOCS_EMBEDDING__OPENAI_COMPATIBLE__API_KEY"
    )


class _StaticSource(PydanticBaseSettingsSource):
    """A settings source that returns a fixed mapping."""

    def __init__(self, settings_cls: type[AppSettings], data: dict[str, Any]) -> None:
        super().__init__(settings_cls)
        self.data = data

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        return None, "", False

    def __call__(self) -> dict[str, Any]:
        return self.data


def test_sources_are_combined_in_the_order_of_the_hook() -> None:
    init = _StaticSource(AppSettings, {"server": {"port": 1}})
    env = _StaticSource(AppSettings, {"server": {"port": 2, "host": "env"}, "search": {"rrf_k": 1}})
    toml = _StaticSource(
        AppSettings, {"server": {"port": 3, "path": "/toml"}, "search": {"limit_max": 9}}
    )
    sources = AppSettings.settings_customise_sources(
        AppSettings, init_settings=init, env_settings=env, toml_settings=toml
    )
    assert sources == (init, env, toml)
    settings = AppSettings.from_sources(sources)
    assert (settings.server.port, settings.server.host, settings.server.path) == (1, "env", "/toml")
    assert (settings.search.rrf_k, settings.search.limit_max, settings.search.limit_default) == (
        1,
        9,
        8,
    )
    sources = AppSettings.settings_customise_sources(AppSettings, init, env)
    assert sources == (init, env)
    settings = AppSettings.from_sources(sources)
    assert (settings.server.port, settings.server.host, settings.server.path) == (1, "env", "/mcp")
    with pytest.raises(ValidationError):
        AppSettings.from_sources((_StaticSource(AppSettings, {"server": "x"}), init, toml))


def test_from_sources_reads_the_process_environment_never(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``model_validate`` would run ``BaseSettings.__init__`` and read ``os.environ`` again."""
    monkeypatch.setenv("DICOM_DOCS_SERVER__PORT", "1")
    settings = AppSettings.from_sources(())
    assert settings.server.port == 8765
    assert settings == AppSettings.from_sources(())


def test_load_config_merges_like_pydantic_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the same environment, ``load_config`` and ``AppSettings()`` must agree."""
    variables = {
        "DICOM_DOCS_SERVER__PORT": "9001",
        "DICOM_DOCS_SERVER__AUTH_TOKEN": "tok-env",
        "DICOM_DOCS_EMBEDDING__PROVIDER": "openai_compatible",
        "DICOM_DOCS_EMBEDDING__LOCAL__DEVICE": "cuda",
        "DICOM_DOCS_EMBEDDING__OPENAI_COMPATIBLE__API_KEY": "sk-env",
        "DICOM_DOCS_INDEX__PARTS": "3, ps3.6",
        "DICOM_DOCS_SOURCE__BASE_URL": "http://localhost:8080/docbook/",
        "DICOM_DOCS_UPDATE__CHECK_ON_START": "false",
    }
    environ = {**_isolated_env(tmp_path), **variables}
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    overrides: dict[str, Any] = {"source.timeout_seconds": 30, "server.path": "/cli"}
    expected = AppSettings(**nest_overrides(overrides))
    loaded = load_config(None, overrides, env=environ, cwd=tmp_path)
    assert loaded.settings == expected
    assert loaded.settings.source.timeout_seconds == 30.0
    assert loaded.settings.index.parts == ["PS3.03", "PS3.06"]
    assert loaded.settings.server.path == "/cli"
    assert loaded.settings.server.auth_token.get_secret_value() == "tok-env"
