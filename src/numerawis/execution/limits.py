"""Execution resource limits for Numerawis.

This module defines immutable configuration objects used by the execution
subsystem to constrain computational workloads.

The limits are deliberately independent of the subprocess implementation so
that the runner and sandbox can share the same policy without duplicating
validation logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


class LimitValidationError(ValueError):
    """Raised when an execution limit is invalid."""


@dataclass(frozen=True, slots=True)
class ExecutionLimits:
    """Resource limits for one execution request.

    Parameters
    ----------
    timeout_seconds:
        Maximum wall-clock execution time.
    cpu_seconds:
        Optional CPU-time limit. On platforms that do not expose an
        appropriate process resource limit, this value is enforced only when
        a supported mechanism is available.
    memory_bytes:
        Optional maximum address-space size.
    max_output_bytes:
        Maximum combined stdout/stderr payload retained by the runner.
    max_input_bytes:
        Maximum source-code payload accepted by the runner.
    max_processes:
        Optional maximum number of processes permitted by supported POSIX
        resource controls.
    max_open_files:
        Optional maximum number of simultaneously open file descriptors on
        supported POSIX systems.
    """

    timeout_seconds: float = 30.0
    cpu_seconds: float | None = None
    memory_bytes: int | None = 512 * 1024 * 1024
    max_output_bytes: int = 1 * 1024 * 1024
    max_input_bytes: int = 1 * 1024 * 1024
    max_processes: int | None = 32
    max_open_files: int | None = 256

    def __post_init__(self) -> None:
        """Validate all configured limits."""
        _validate_positive_float(
            self.timeout_seconds,
            "timeout_seconds",
        )

        if self.cpu_seconds is not None:
            _validate_positive_float(
                self.cpu_seconds,
                "cpu_seconds",
            )

        if self.memory_bytes is not None:
            _validate_positive_int(
                self.memory_bytes,
                "memory_bytes",
            )

        _validate_positive_int(
            self.max_output_bytes,
            "max_output_bytes",
        )
        _validate_positive_int(
            self.max_input_bytes,
            "max_input_bytes",
        )

        if self.max_processes is not None:
            _validate_positive_int(
                self.max_processes,
                "max_processes",
            )

        if self.max_open_files is not None:
            _validate_positive_int(
                self.max_open_files,
                "max_open_files",
            )

    @classmethod
    def conservative(cls) -> "ExecutionLimits":
        """Return conservative defaults for LLM-generated code."""
        return cls(
            timeout_seconds=10.0,
            cpu_seconds=10.0,
            memory_bytes=256 * 1024 * 1024,
            max_output_bytes=512 * 1024,
            max_input_bytes=512 * 1024,
            max_processes=8,
            max_open_files=128,
        )

    @classmethod
    def unrestricted(cls) -> "ExecutionLimits":
        """Return limits suitable for trusted local execution.

        This does not disable the subprocess boundary or output/input
        validation. It only removes optional resource ceilings.
        """
        return cls(
            timeout_seconds=300.0,
            cpu_seconds=None,
            memory_bytes=None,
            max_output_bytes=16 * 1024 * 1024,
            max_input_bytes=16 * 1024 * 1024,
            max_processes=None,
            max_open_files=None,
        )

    def with_timeout(
        self,
        timeout_seconds: float,
    ) -> "ExecutionLimits":
        """Return a copy with a different wall-clock timeout."""
        return ExecutionLimits(
            timeout_seconds=timeout_seconds,
            cpu_seconds=self.cpu_seconds,
            memory_bytes=self.memory_bytes,
            max_output_bytes=self.max_output_bytes,
            max_input_bytes=self.max_input_bytes,
            max_processes=self.max_processes,
            max_open_files=self.max_open_files,
        )


def _validate_positive_float(
    value: float,
    name: str,
) -> None:
    """Validate a positive finite floating-point limit."""
    if isinstance(
        value,
        bool,
    ):
        raise LimitValidationError(
            f"{name} must be a positive finite number."
        )

    try:
        numeric = float(value)
    except (
        TypeError,
        ValueError,
    ) as exc:
        raise LimitValidationError(
            f"{name} must be a positive finite number."
        ) from exc

    if (
        not isfinite(numeric)
        or numeric <= 0
    ):
        raise LimitValidationError(
            f"{name} must be a positive finite number."
        )


def _validate_positive_int(
    value: int,
    name: str,
) -> None:
    """Validate a positive integer limit."""
    if (
        isinstance(
            value,
            bool,
        )
        or not isinstance(
            value,
            int,
        )
        or value <= 0
    ):
        raise LimitValidationError(
            f"{name} must be a positive integer."
        )


__all__ = [
    "ExecutionLimits",
    "LimitValidationError",
]
