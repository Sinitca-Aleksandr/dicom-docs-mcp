"""Unit tests of the It10 edition check (plan §5.12): the TTL, the change detection, the
never-raise contract and the atomic ``state.json``. The clock is injected, so no test waits."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import httpx
import pytest

from dicom_docs_mcp.config import LoadedConfig, load_config
from dicom_docs_mcp.source import check as check_module
from dicom_docs_mcp.source.check import EditionCheck, check_remote_edition, load_state, save_state
from dicom_docs_mcp.source.discovery import EditionInfo

BASE_URL: Final = "https://source.test/docbook"
NOW: Final = datetime(2026, 1, 15, 12, 0, 0, tzinfo=UTC)


def _isolated_env(tmp_path: Path) -> dict[str, str]:
    """Point every configuration location into ``tmp_path`` so that no real file is found."""
    return {
        "APPDATA": str(tmp_path / "appdata"),
        "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
        "HOME": str(tmp_path / "home"),
        "USERPROFILE": str(tmp_path / "home"),
    }


def _config(tmp_path: Path, *, interval_hours: int = 24) -> LoadedConfig:
    """Return a config whose cache and state live under ``tmp_path``."""
    return load_config(
        None,
        {
            "source.base_url": BASE_URL,
            "storage.cache_dir": ".cache",
            "update.check_interval_hours": interval_hours,
        },
        env=_isolated_env(tmp_path),
        cwd=tmp_path,
    )


def _fake_discover(
    monkeypatch: pytest.MonkeyPatch, *, edition: str = "2026e", error: Exception | None = None
) -> dict[str, int]:
    """Replace ``check.discover`` with a counter; it returns ``edition`` or raises ``error``."""
    calls = {"n": 0}

    def discover(base_url: str, client: httpx.Client) -> EditionInfo:
        calls["n"] += 1
        if error is not None:
            raise error
        return EditionInfo(
            edition=edition,
            base_url=base_url,
            files=(),
            release_notes_file=f"releasenotes_{edition}.xml",
            source="listing",
        )

    monkeypatch.setattr(check_module, "discover", discover)
    return calls


def _state(**values: Any) -> dict[str, Any]:
    """Return a state dictionary."""
    return dict(values)


# --------------------------------------------------------------------------- state file


def test_load_state_missing(tmp_path: Path) -> None:
    """A missing state file loads as an empty dictionary."""
    assert load_state(tmp_path / "state.json") == {}


def test_load_state_corrupt(tmp_path: Path) -> None:
    """A corrupt state file loads as empty without raising."""
    path = tmp_path / "state.json"
    path.write_text("{not json", encoding="utf-8")
    assert load_state(path) == {}


def test_save_state_round_trip(tmp_path: Path) -> None:
    """A saved state loads back, written atomically through a temporary file."""
    path = tmp_path / "state.json"
    save_state(path, {"edition": "2026e", "checked_at": NOW.isoformat()})
    assert load_state(path) == {"edition": "2026e", "checked_at": NOW.isoformat()}
    assert not (tmp_path / "state.json.tmp").exists()


# --------------------------------------------------------------------------- check logic


def test_check_first_check_is_changed_and_persists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no state the remote edition is new (``changed``) and the state is persisted."""
    config = _config(tmp_path)
    calls = _fake_discover(monkeypatch, edition="2026e")
    result = check_remote_edition(config, _state(), NOW)
    assert calls["n"] == 1
    assert result == EditionCheck(
        remote_edition="2026e", changed=True, checked_at=NOW.isoformat(), error=None
    )
    persisted = load_state(config.state_path)
    assert persisted["edition"] == "2026e"
    assert persisted["base_url"] == BASE_URL
    assert persisted["checked_at"] == NOW.isoformat()


def test_check_unchanged_edition(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When the remote edition equals the recorded one, ``changed`` is false."""
    config = _config(tmp_path)
    _fake_discover(monkeypatch, edition="2026e")
    result = check_remote_edition(config, _state(edition="2026e"), NOW)
    assert result.changed is False
    assert result.remote_edition == "2026e"


def test_check_changed_edition(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When the remote edition differs from the recorded one, ``changed`` is true."""
    config = _config(tmp_path)
    _fake_discover(monkeypatch, edition="2026e")
    result = check_remote_edition(config, _state(edition="2025d"), NOW)
    assert result.changed is True
    assert load_state(config.state_path)["edition"] == "2026e"


def test_check_ttl_hit_skips_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A cached check younger than the interval is returned without a network call."""
    config = _config(tmp_path, interval_hours=24)
    calls = _fake_discover(monkeypatch, edition="2099x")
    recent = (NOW - timedelta(hours=1)).isoformat()
    result = check_remote_edition(config, _state(edition="2026e", checked_at=recent), NOW)
    assert calls["n"] == 0
    assert result == EditionCheck(
        remote_edition="2026e", changed=False, checked_at=recent, error=None
    )


def test_check_ttl_expired_rediscovers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A cached check older than the interval triggers a fresh discovery."""
    config = _config(tmp_path, interval_hours=24)
    calls = _fake_discover(monkeypatch, edition="2026e")
    stale = (NOW - timedelta(hours=48)).isoformat()
    result = check_remote_edition(config, _state(edition="2026e", checked_at=stale), NOW)
    assert calls["n"] == 1
    assert result.changed is False
    assert result.checked_at == NOW.isoformat()


def test_check_corrupt_checked_at_rediscovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unparseable ``checked_at`` is treated as expired, so the source is checked again."""
    config = _config(tmp_path)
    calls = _fake_discover(monkeypatch, edition="2026e")
    result = check_remote_edition(config, _state(edition="2026e", checked_at="not-a-date"), NOW)
    assert calls["n"] == 1
    assert result.checked_at == NOW.isoformat()


def test_check_network_error_sets_error_and_does_not_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A discovery failure is reported through ``error``; the check never raises."""
    config = _config(tmp_path)
    _fake_discover(monkeypatch, error=httpx.ConnectError("boom"))
    result = check_remote_edition(config, _state(edition="2026e"), NOW)
    assert result.error is not None
    assert "boom" in result.error
    assert result.changed is False
    assert result.remote_edition == "2026e"


def test_check_network_error_keeps_previous_checked_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a failure the cached ``checked_at`` is kept; the next call re-checks."""
    config = _config(tmp_path)
    _fake_discover(monkeypatch, error=httpx.ConnectError("boom"))
    stale = (NOW - timedelta(hours=48)).isoformat()
    result = check_remote_edition(config, _state(edition="2026e", checked_at=stale), NOW)
    assert result.error is not None
    assert result.checked_at == stale


def test_check_persist_failure_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A state that cannot be written is reported through ``error`` without raising."""
    config = _config(tmp_path)
    _fake_discover(monkeypatch, edition="2026e")

    def boom(path: Path, state: dict[str, Any]) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(check_module, "save_state", boom)
    result = check_remote_edition(config, _state(), NOW)
    assert result.error is not None
    assert "persist" in result.error
    assert result.remote_edition == "2026e"


def test_state_file_is_valid_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The persisted state is valid JSON on disk."""
    config = _config(tmp_path)
    _fake_discover(monkeypatch, edition="2026e")
    check_remote_edition(config, _state(), NOW)
    data = json.loads(config.state_path.read_text(encoding="utf-8"))
    assert data["edition"] == "2026e"


def test_check_persist_type_error_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A state value JSON cannot serialise is reported through ``error`` without raising."""
    config = _config(tmp_path)
    _fake_discover(monkeypatch, edition="2026e")

    def boom(path: Path, state: dict[str, Any]) -> None:
        raise TypeError("not serialisable")

    monkeypatch.setattr(check_module, "save_state", boom)
    result = check_remote_edition(config, _state(), NOW)
    assert result.error is not None
    assert "persist" in result.error
    assert result.remote_edition == "2026e"
