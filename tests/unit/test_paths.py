"""Unit tests of ``dicom_docs_mcp.paths``: configuration file lookup and path resolution."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from dicom_docs_mcp.config import ConfigError, ConfigErrorCode
from dicom_docs_mcp.paths import (
    CONFIG_ENV_VAR,
    CONFIG_FILE_NAME,
    find_config_file,
    resolve_path,
    user_config_file,
)

USER_FILE_PARTS = ("dicom-docs-mcp", "config.toml")


def _error(action: Callable[[], Any]) -> ConfigError:
    with pytest.raises(ConfigError) as info:
        action()
    return info.value


def _write(path: Path, text: str = "[server]\nport = 9000\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _isolated_env(tmp_path: Path) -> dict[str, str]:
    """Point every per-user location into ``tmp_path`` so that no real file is found."""
    return {
        "APPDATA": str(tmp_path / "appdata"),
        "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
        "HOME": str(tmp_path / "home"),
        "USERPROFILE": str(tmp_path / "home"),
    }


def test_resolve_path_joins_relative_values_with_the_base_directory(tmp_path: Path) -> None:
    base = tmp_path / "cfg"
    assert resolve_path("dicom_standart", base) == base / "dicom_standart"
    assert resolve_path(Path(".cache") / "models", base) == base / ".cache" / "models"
    assert resolve_path("nested", base).is_absolute()


def test_resolve_path_keeps_absolute_values(tmp_path: Path) -> None:
    absolute = tmp_path / "elsewhere" / "xml"
    assert resolve_path(absolute, tmp_path / "cfg") == absolute
    assert resolve_path(str(absolute), tmp_path / "cfg") == absolute


def test_resolve_path_expands_tilde(tmp_path: Path) -> None:
    assert resolve_path("~/dicom-cache", tmp_path) == Path.home() / "dicom-cache"
    assert resolve_path("~", tmp_path) == Path.home()


def test_resolve_path_defaults_to_the_cwd_and_accepts_a_relative_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert resolve_path("x") == tmp_path / "x"
    assert resolve_path("x", Path("cfg")) == tmp_path / "cfg" / "x"


def test_resolve_path_needs_no_filesystem_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A base directory that does not exist is fine: nothing is probed on disk."""

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("resolve_path touched the filesystem")

    monkeypatch.setattr(os, "stat", forbidden)
    monkeypatch.setattr(os, "lstat", forbidden)
    monkeypatch.setattr(os, "getcwd", forbidden)
    monkeypatch.setattr(Path, "home", forbidden)
    missing = tmp_path / "does-not-exist" / "x"
    assert resolve_path("x", missing) == missing / "x"
    assert resolve_path(str(missing / "y"), missing) == missing / "y"


def test_user_config_file_uses_appdata_on_windows() -> None:
    appdata = Path(os.path.join("C:", "Users", "x", "AppData", "Roaming"))
    expected = appdata.joinpath(*USER_FILE_PARTS)
    assert user_config_file({"APPDATA": str(appdata)}, windows=True) == expected


def test_user_config_file_uses_xdg_config_home_else_the_home_directory(tmp_path: Path) -> None:
    xdg = tmp_path / "xdg"
    home = tmp_path / "home"
    expected_xdg = xdg.joinpath(*USER_FILE_PARTS)
    expected_home = (home / ".config").joinpath(*USER_FILE_PARTS)
    env = {"XDG_CONFIG_HOME": str(xdg), "HOME": str(home)}
    assert user_config_file(env, windows=False) == expected_xdg
    env = {"HOME": str(home)}
    assert user_config_file(env, windows=False) == expected_home
    env = {"XDG_CONFIG_HOME": "relative/is/ignored", "HOME": str(home)}
    assert user_config_file(env, windows=False) == expected_home


def test_user_config_file_falls_back_to_the_platform_home_directory() -> None:
    expected = Path.home() / ".config"
    assert user_config_file({}, windows=False) == expected.joinpath(*USER_FILE_PARTS)
    assert user_config_file({}, windows=True) == expected.joinpath(*USER_FILE_PARTS)


def test_user_config_file_defaults_to_the_current_platform() -> None:
    env = {"APPDATA": "/appdata", "XDG_CONFIG_HOME": "/xdg"}
    assert user_config_file(env) == user_config_file(env, windows=os.name == "nt")


def test_find_config_file_returns_none_without_any_file(tmp_path: Path) -> None:
    env = _isolated_env(tmp_path)
    assert find_config_file(None, env, tmp_path) is None
    assert find_config_file(env=env, cwd=tmp_path) is None
    assert find_config_file(explicit=None, env=env, cwd=tmp_path) is None


def test_find_config_file_uses_the_file_in_the_cwd(tmp_path: Path) -> None:
    env = _isolated_env(tmp_path)
    local = _write(tmp_path / CONFIG_FILE_NAME)
    assert find_config_file(None, env, tmp_path) == local


def test_find_config_file_uses_the_per_user_file(tmp_path: Path) -> None:
    env = _isolated_env(tmp_path)
    user_file = _write(user_config_file(env))
    assert find_config_file(None, env, tmp_path) == user_file


def test_find_config_file_obeys_the_lookup_order(tmp_path: Path) -> None:
    env = _isolated_env(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    explicit = _write(tmp_path / "explicit.toml")
    from_env = _write(tmp_path / "from-env.toml")
    local = _write(work / CONFIG_FILE_NAME)
    user_file = _write(user_config_file(env))
    with_env = {**env, CONFIG_ENV_VAR: str(from_env)}
    assert find_config_file(explicit, with_env, work) == explicit
    assert find_config_file(None, with_env, work) == from_env
    assert find_config_file(None, env, work) == local
    local.unlink()
    assert find_config_file(None, env, work) == user_file
    for found in (explicit, from_env, local, user_file):
        assert found.is_absolute()


def test_find_config_file_resolves_relative_paths_and_expands_tilde(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _isolated_env(tmp_path)
    relative = _write(tmp_path / "conf" / "mine.toml")
    assert find_config_file(Path("conf") / "mine.toml", env, tmp_path) == relative
    assert find_config_file(None, {**env, CONFIG_ENV_VAR: "conf/mine.toml"}, tmp_path) == relative
    home_var = "USERPROFILE" if os.name == "nt" else "HOME"
    monkeypatch.setenv(home_var, str(tmp_path))
    assert find_config_file("~/conf/mine.toml", env, tmp_path.parent) == relative


def test_find_config_file_rejects_a_missing_explicit_path(tmp_path: Path) -> None:
    missing = tmp_path / "missing.toml"
    error = _error(lambda: find_config_file(missing, {}, tmp_path))
    assert error.code is ConfigErrorCode.FILE_NOT_FOUND
    assert error.path == missing
    assert error.line is None
    assert str(missing) in error.message
    assert str(tmp_path / CONFIG_FILE_NAME) in error.message
    assert CONFIG_ENV_VAR in error.message
    assert str(error) == error.message
    assert isinstance(error, ValueError)


def test_find_config_file_rejects_a_directory_as_explicit_path(tmp_path: Path) -> None:
    error = _error(lambda: find_config_file(tmp_path, {}, tmp_path))
    assert error.code is ConfigErrorCode.FILE_NOT_FOUND
    assert error.path == tmp_path
    assert "not a file" in error.message


def test_find_config_file_rejects_a_missing_environment_path(tmp_path: Path) -> None:
    missing = tmp_path / "missing.toml"
    error = _error(lambda: find_config_file(None, {CONFIG_ENV_VAR: str(missing)}, tmp_path))
    assert error.code is ConfigErrorCode.FILE_NOT_FOUND
    assert error.path == missing
    assert CONFIG_ENV_VAR in error.message


@pytest.mark.parametrize("value", ["", "   "], ids=repr)
def test_find_config_file_rejects_an_empty_environment_path(value: str, tmp_path: Path) -> None:
    error = _error(lambda: find_config_file(None, {CONFIG_ENV_VAR: value}, tmp_path))
    assert error.code is ConfigErrorCode.FILE_NOT_FOUND
    assert error.path is None
    assert "empty" in error.message
    assert CONFIG_ENV_VAR in error.message


def test_environment_path_does_not_rescue_a_missing_explicit_path(tmp_path: Path) -> None:
    """The explicit path is checked first; a usable ``$DICOM_DOCS_MCP_CONFIG`` cannot replace it."""
    from_env = _write(tmp_path / "from-env.toml")
    missing = tmp_path / "missing.toml"
    error = _error(lambda: find_config_file(missing, {CONFIG_ENV_VAR: str(from_env)}, tmp_path))
    assert error.code is ConfigErrorCode.FILE_NOT_FOUND
    assert error.path == missing
    assert "given by the command line" in error.message


def test_find_config_file_reads_os_environ_and_the_cwd_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, value in _isolated_env(tmp_path).items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv(CONFIG_ENV_VAR, raising=False)
    local = _write(tmp_path / CONFIG_FILE_NAME)
    monkeypatch.chdir(tmp_path)
    assert find_config_file() == local
    other = _write(tmp_path / "other.toml")
    monkeypatch.setenv(CONFIG_ENV_VAR, str(other))
    assert find_config_file() == other
