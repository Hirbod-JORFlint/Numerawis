"""Unit tests for Numerawis logging utilities."""

from __future__ import annotations

import logging

import pytest

from numerawis.utils.logging import (
    DEFAULT_DATE_FORMAT,
    DEFAULT_LOG_FORMAT,
    LOGGER_NAME,
    configure_logging,
    get_logger,
    set_level,
)


def test_logging_constants_are_non_empty_strings() -> None:
    """Public logging constants should be usable configuration values."""
    assert isinstance(
        LOGGER_NAME,
        str,
    )
    assert LOGGER_NAME

    assert isinstance(
        DEFAULT_LOG_FORMAT,
        str,
    )
    assert DEFAULT_LOG_FORMAT

    assert isinstance(
        DEFAULT_DATE_FORMAT,
        str,
    )
    assert DEFAULT_DATE_FORMAT


def test_get_logger_returns_logger() -> None:
    """The logger factory should return a standard library logger."""
    logger = get_logger()

    assert isinstance(
        logger,
        logging.Logger,
    )


def test_get_logger_returns_named_numerawis_logger() -> None:
    """The default logger should use the Numerawis logger namespace."""
    logger = get_logger()

    assert logger.name == LOGGER_NAME


def test_get_logger_accepts_child_name() -> None:
    """A child logger should remain under the Numerawis namespace."""
    logger = get_logger(
        "verification"
    )

    assert isinstance(
        logger,
        logging.Logger,
    )

    assert logger.name.startswith(
        LOGGER_NAME
        + "."
    )


@pytest.mark.parametrize(
    "level",
    (
        logging.DEBUG,
        logging.INFO,
        logging.WARNING,
        logging.ERROR,
        logging.CRITICAL,
    ),
)
def test_set_level_accepts_logging_levels(
    level: int,
) -> None:
    """The logging utility should accept standard logging levels."""
    set_level(
        level
    )

    logger = get_logger()

    assert logger.level == level


def test_set_level_accepts_level_name() -> None:
    """Named logging levels should be accepted."""
    set_level(
        "DEBUG"
    )

    logger = get_logger()

    assert logger.level == logging.DEBUG


def test_set_level_normalizes_case() -> None:
    """Logging level names should not depend on capitalization."""
    set_level(
        "warning"
    )

    logger = get_logger()

    assert logger.level == logging.WARNING


def test_configure_logging_returns_logger() -> None:
    """Logging configuration should return the configured logger."""
    logger = configure_logging()

    assert isinstance(
        logger,
        logging.Logger,
    )

    assert logger.name == LOGGER_NAME


def test_configure_logging_sets_requested_level() -> None:
    """Explicit configuration should set the requested log level."""
    logger = configure_logging(
        level="DEBUG",
    )

    assert logger.level == logging.DEBUG


def test_configure_logging_can_be_called_repeatedly() -> None:
    """Repeated configuration should remain safe and deterministic."""
    first = configure_logging(
        level="INFO",
    )

    second = configure_logging(
        level="INFO",
    )

    assert first is second


def test_configure_logging_does_not_duplicate_handlers() -> None:
    """Repeated configuration should not accumulate duplicate handlers."""
    configure_logging(
        level="INFO",
    )

    logger = get_logger()

    handler_count = len(
        logger.handlers
    )

    configure_logging(
        level="INFO",
    )

    assert len(
        logger.handlers
    ) == handler_count


def test_logger_can_emit_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Configured Numerawis loggers should emit ordinary log records."""
    configure_logging(
        level="INFO",
    )

    logger = get_logger(
        "test"
    )

    with caplog.at_level(
        logging.INFO,
        logger=logger.name,
    ):
        logger.info(
            "numerawis logging test"
        )

    assert any(
        record.getMessage()
        == "numerawis logging test"
        for record in caplog.records
    )


def test_set_level_updates_existing_logger() -> None:
    """Changing the level should affect the existing Numerawis logger."""
    logger = configure_logging(
        level="INFO",
    )

    assert logger.level == logging.INFO

    set_level(
        logging.DEBUG
    )

    assert logger.level == logging.DEBUG
