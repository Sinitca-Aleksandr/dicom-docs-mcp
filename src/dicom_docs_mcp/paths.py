"""Configuration file lookup and path resolution (plan §5.2, §5.10).

:func:`find_config_file` decides which TOML file is loaded and :func:`resolve_path` turns the
relative directories of the configuration into absolute paths. Both take the environment and
the working directory as arguments, so the module keeps no global state.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Final, NoReturn

__all__ = [
    "CONFIG_DIR_NAME",
    "CONFIG_ENV_VAR",
    "CONFIG_FILE_NAME",
    "USER_CONFIG_FILE_NAME",
    "find_config_file",
    "resolve_path",
    "user_config_file",
]

CONFIG_DIR_NAME: Final = "dicom-docs-mcp"
"""Name of the configuration directory, here and under the per-user configuration folder."""

CONFIG_FILE_NAME: Final = "dicom-docs-mcp.toml"
"""Configuration file looked up in the working directory."""

USER_CONFIG_FILE_NAME: Final = "config.toml"
"""Configuration file looked up under ``%APPDATA%`` or ``$XDG_CONFIG_HOME``."""

CONFIG_ENV_VAR: Final = "DICOM_DOCS_MCP_CONFIG"
"""Environment variable that names the configuration file explicitly."""


def resolve_path(value: str | Path, base_dir: Path | None = None) -> Path:
    """Return ``value`` as an absolute path without touching the filesystem.

    ``~`` is expanded. A relative value is joined with ``base_dir`` (default: the current working
    directory); an absolute value is kept. ``..`` segments are kept as written, so symbolic links
    resolve exactly as the operating system would resolve them.
    """
    expanded = Path(value).expanduser()
    if expanded.is_absolute():
        return expanded
    root = Path.cwd() if base_dir is None else base_dir
    return root / expanded if root.is_absolute() else Path.cwd() / root / expanded


def user_config_file(env: Mapping[str, str] | None = None, *, windows: bool | None = None) -> Path:
    """Return the per-user configuration file of a platform.

    Windows: ``%APPDATA%/dicom-docs-mcp/config.toml``. Any other system, and Windows without
    ``%APPDATA%``: ``$XDG_CONFIG_HOME/dicom-docs-mcp/config.toml`` when the variable holds an
    absolute path, else ``~/.config/dicom-docs-mcp/config.toml``. ``env`` defaults to
    ``os.environ`` (``~`` comes from ``$HOME``, else ``%USERPROFILE%``); ``windows`` defaults to
    the current platform.
    """
    environ = os.environ if env is None else env
    on_windows = os.name == "nt" if windows is None else windows
    appdata = environ.get("APPDATA")
    if on_windows and appdata:
        return Path(appdata) / CONFIG_DIR_NAME / USER_CONFIG_FILE_NAME
    xdg = environ.get("XDG_CONFIG_HOME")
    home = environ.get("HOME") or environ.get("USERPROFILE")
    if xdg and Path(xdg).is_absolute():
        base = Path(xdg)
    elif home:
        base = Path(home) / ".config"
    else:
        base = Path("~/.config").expanduser()
    return base / CONFIG_DIR_NAME / USER_CONFIG_FILE_NAME


def find_config_file(
    explicit: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> Path | None:
    """Return the configuration file to load, or ``None`` when only the defaults apply.

    Lookup order (plan §5.10): ``explicit`` → ``$DICOM_DOCS_MCP_CONFIG`` →
    ``<cwd>/dicom-docs-mcp.toml`` → :func:`user_config_file`. The first two must name an existing
    file, otherwise ``ConfigError`` (``FILE_NOT_FOUND``) is raised; a relative path is taken from
    ``cwd``. ``env`` and ``cwd`` default to ``os.environ`` and the current working directory.
    """
    environ = os.environ if env is None else env
    here = Path.cwd() if cwd is None else cwd
    if not here.is_absolute():
        here = Path.cwd() / here
    if explicit is not None:
        return _existing_file(explicit, here, environ, "the command line")
    named = environ.get(CONFIG_ENV_VAR)
    if named is not None:
        if not named.strip():
            _not_found(
                f"Environment variable {CONFIG_ENV_VAR} is set but empty. "
                "Unset it or point it to an existing TOML file."
            )
        return _existing_file(named, here, environ, f"environment variable {CONFIG_ENV_VAR}")
    local = here / CONFIG_FILE_NAME
    if local.is_file():
        return local
    per_user = user_config_file(environ)
    return per_user if per_user.is_file() else None


def _existing_file(value: str | Path, here: Path, environ: Mapping[str, str], source: str) -> Path:
    """Return ``value`` as an absolute path when it is a file, else report why it is not."""
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = here / candidate
    if candidate.is_file():
        return candidate
    state = "does not exist" if not candidate.exists() else "is not a file"
    lookup = f"${CONFIG_ENV_VAR}, {here / CONFIG_FILE_NAME}, {user_config_file(environ)}"
    _not_found(
        f"Configuration file {candidate} (given by {source}) {state}. "
        f"Without it the lookup order is {lookup} and then the built-in defaults.",
        path=candidate,
    )


def _not_found(message: str, path: Path | None = None) -> NoReturn:
    """Raise ``ConfigError`` with the code ``FILE_NOT_FOUND``.

    ``ConfigError`` is imported inside the function: it lives in ``dicom_docs_mcp.config``, which
    imports this module.
    """
    from dicom_docs_mcp.config import ConfigError, ConfigErrorCode

    raise ConfigError(ConfigErrorCode.FILE_NOT_FOUND, message, path=path)
