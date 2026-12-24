"""Shared pytest configuration: the ``network`` marker gate of AGENTS.md."""

from __future__ import annotations

import os
from typing import Final

import pytest

NETWORK_ENV: Final = "DICOM_DOCS_TEST_NETWORK"
NETWORK_SKIP_REASON: Final = f"needs internet access; set {NETWORK_ENV}=1 to run it"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip tests marked ``network`` unless ``DICOM_DOCS_TEST_NETWORK=1`` is set."""
    if os.environ.get(NETWORK_ENV) == "1":
        return
    skip_network = pytest.mark.skip(reason=NETWORK_SKIP_REASON)
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip_network)
