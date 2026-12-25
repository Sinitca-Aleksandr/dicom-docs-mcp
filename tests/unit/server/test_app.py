"""Tests of the app factory, the §5.12 instructions and the server logging setup (It14).

The logging tests add handlers to the ``dicom_docs_mcp`` logger and remove them again afterwards,
so no rotating log file outlives a test and pytest's own handlers are untouched.
"""

from __future__ import annotations

import logging
import logging.handlers
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from dicom_docs_mcp.server.app import build_instructions, setup_server_logging

EXPECTED_INSTRUCTIONS = (
    "DICOM Standard documentation (edition 2026e). "
    "Use lookup_tag for data elements by tag or keyword, lookup_uid for UIDs, "
    "search_docs for natural-language questions (English or Russian; optional filters part, "
    "modality, iod) and read_section to read a whole section returned by a hit. "
    "Cite the url field."
)
"""The §5.12 instructions string with the edition substituted, verbatim."""


def test_build_instructions_is_verbatim() -> None:
    """``build_instructions`` returns the §5.12 string with the edition filled in."""
    assert build_instructions("2026e") == EXPECTED_INSTRUCTIONS


def test_build_instructions_unknown_edition() -> None:
    """A ``None`` edition renders as ``unknown`` in the instructions."""
    assert build_instructions(None).startswith("DICOM Standard documentation (edition unknown).")
    assert build_instructions(None).endswith("Cite the url field.")


@contextmanager
def _clean_logger() -> Iterator[logging.Logger]:
    """Yield the ``dicom_docs_mcp`` logger and restore its handlers, level and propagation."""
    logger = logging.getLogger("dicom_docs_mcp")
    handlers = list(logger.handlers)
    level = logger.level
    propagate = logger.propagate
    try:
        yield logger
    finally:
        for handler in logger.handlers:
            if handler not in handlers:
                logger.removeHandler(handler)
                handler.close()
        logger.handlers = handlers
        logger.setLevel(level)
        logger.propagate = propagate


def test_setup_server_logging_adds_stderr_and_rotating_file(tmp_path: Path) -> None:
    """The setup adds a stderr stream handler and a rotating file handler, and nothing on stdout."""
    log_dir = tmp_path / "logs"
    with _clean_logger() as logger:
        setup_server_logging(log_dir)
        assert logger.propagate is False, "records must not reach the root handlers again"
        stream_handlers = [
            handler
            for handler in logger.handlers
            if isinstance(handler, logging.StreamHandler)
            and not isinstance(handler, logging.handlers.RotatingFileHandler)
        ]
        file_handlers = [
            handler
            for handler in logger.handlers
            if isinstance(handler, logging.handlers.RotatingFileHandler)
        ]
        assert stream_handlers, "no stderr handler added"
        assert file_handlers, "no rotating file handler added"
        assert (log_dir / "dicom-docs-mcp.log").exists()
        for handler in stream_handlers:
            assert handler.stream is not sys.stdout
        for handler in file_handlers:
            assert Path(handler.baseFilename) == log_dir / "dicom-docs-mcp.log"


def test_setup_server_logging_is_idempotent(tmp_path: Path) -> None:
    """Calling the setup twice does not duplicate the stderr or the file handler."""
    log_dir = tmp_path / "logs"
    with _clean_logger() as logger:
        setup_server_logging(log_dir)
        first = len(logger.handlers)
        setup_server_logging(log_dir)
        assert len(logger.handlers) == first
