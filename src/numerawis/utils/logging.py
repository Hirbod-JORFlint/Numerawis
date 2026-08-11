"""Centralized logging utilities for Numerawis.

The logging layer provides consistent logger construction and configuration
without coupling mathematical engines or tools to a particular application
logging setup.
"""

from __future__ import annotations

import logging
import sys
from typing import TextIO


LOGGER_NAME = "numerawis"

DEFAULT_LOG_FORMAT = (
    "%(asctime)s | %(levelname)s | "
    "%(name)s | %(message)s"
)

DEFAULT_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S"


def get_logger(
    name: str | None = None,
) -> logging.Logger:
    """Return a Numerawis logger.

    Parameters
    ----------
    name:
        Optional child logger name. For example, ``"server"`` produces
        ``"numerawis.server"``.

    Returns
    -------
    logging.Logger
        Configured logger.
    """
    if name is None:
        return logging.getLogger(
            LOGGER_NAME
        )

    normalized = name.strip(
        "."
    )

    if not normalized:
        return logging.getLogger(
            LOGGER_NAME
        )

    if normalized.startswith(
        f"{LOGGER_NAME}."
    ):
        return logging.getLogger(
            normalized
        )

    return logging.getLogger(
        f"{LOGGER_NAME}.{normalized}"
    )


def configure_logging(
    *,
    level: int | str = logging.INFO,
    stream: TextIO | None = None,
    log_format: str = DEFAULT_LOG_FORMAT,
    date_format: str = DEFAULT_DATE_FORMAT,
) -> logging.Logger:
    """Configure the root Numerawis logger.

    Repeated calls replace the handlers previously installed by this utility,
    avoiding duplicate log messages during server initialization.

    Parameters
    ----------
    level:
        Logging level.
    stream:
        Output stream. Defaults to ``sys.stderr``.
    log_format:
        Formatter string.
    date_format:
        Timestamp format.

    Returns
    -------
    logging.Logger
        Configured root Numerawis logger.
    """
    logger = get_logger()

    logger.setLevel(
        _coerce_level(
            level
        )
    )

    logger.handlers.clear()

    handler = logging.StreamHandler(
        stream
        if stream is not None
        else sys.stderr
    )

    handler.setLevel(
        logger.level
    )

    handler.setFormatter(
        logging.Formatter(
            log_format,
            datefmt=date_format,
        )
    )

    logger.addHandler(
        handler
    )

    logger.propagate = False

    return logger


def set_level(
    level: int | str,
) -> None:
    """Change the Numerawis logger level."""
    logger = get_logger()

    normalized_level = _coerce_level(
        level
    )

    logger.setLevel(
        normalized_level
    )

    for handler in logger.handlers:
        handler.setLevel(
            normalized_level
        )


def _coerce_level(
    level: int | str,
) -> int:
    """Convert a logging level name or integer into a level."""
    if isinstance(
        level,
        int,
    ):
        return level

    if not isinstance(
        level,
        str,
    ):
        raise TypeError(
            "level must be an integer or string."
        )

    normalized = level.strip().upper()

    if not normalized:
        raise ValueError(
            "level must not be empty."
        )

    value = logging.getLevelNamesMapping().get(
        normalized
    )

    if value is None:
        raise ValueError(
            f"Unknown logging level: {level!r}."
        )

    return int(
        value
    )


__all__ = [
    "DEFAULT_DATE_FORMAT",
    "DEFAULT_LOG_FORMAT",
    "LOGGER_NAME",
    "configure_logging",
    "get_logger",
    "set_level",
]
