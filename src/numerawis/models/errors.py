"""Structured error models for Numerawis.

This module defines backend-independent exceptions and error payloads used
across the Numerawis computational stack.

Errors are divided into two complementary concepts:

* ``NumerawisError`` subclasses provide normal Python exception semantics.
* ``ErrorInfo`` provides a structured, serialization-friendly representation
  suitable for API responses and computation results.

The module deliberately does not depend on any mathematical backend.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ErrorCode(str, Enum):
    """Canonical categories of Numerawis errors."""

    UNKNOWN = "unknown"
    INVALID_INPUT = "invalid_input"
    PARSE_ERROR = "parse_error"
    VALIDATION_ERROR = "validation_error"
    UNSUPPORTED_OPERATION = "unsupported_operation"
    MISSING_PARAMETER = "missing_parameter"
    TYPE_ERROR = "type_error"
    DOMAIN_ERROR = "domain_error"
    COMPUTATION_ERROR = "computation_error"
    NUMERICAL_ERROR = "numerical_error"
    SYMBOLIC_ERROR = "symbolic_error"
    VERIFICATION_ERROR = "verification_error"
    BACKEND_ERROR = "backend_error"
    TIMEOUT = "timeout"
    RESOURCE_LIMIT = "resource_limit"
    INTERNAL_ERROR = "internal_error"


class ErrorSeverity(str, Enum):
    """Severity classification for a structured error."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass(frozen=True)
class ErrorInfo:
    """Structured representation of a Numerawis error.

    Parameters
    ----------
    code:
        Canonical error category.
    message:
        Human-readable description of the error.
    severity:
        Severity assigned to the error.
    operation:
        Mathematical operation associated with the error.
    parameter:
        Input parameter responsible for the error, when applicable.
    details:
        Additional structured diagnostic information.
    cause:
        Optional textual description of the underlying cause.
    """

    code: ErrorCode
    message: str
    severity: ErrorSeverity = ErrorSeverity.ERROR
    operation: str | None = None
    parameter: str | None = None
    details: Mapping[str, Any] = field(
        default_factory=dict
    )
    cause: str | None = None

    def __post_init__(self) -> None:
        """Normalize and validate error metadata."""
        object.__setattr__(
            self,
            "code",
            _coerce_enum(
                self.code,
                ErrorCode,
                "error code",
            ),
        )

        object.__setattr__(
            self,
            "severity",
            _coerce_enum(
                self.severity,
                ErrorSeverity,
                "error severity",
            ),
        )

        object.__setattr__(
            self,
            "message",
            _normalize_required_string(
                self.message,
                "message",
            ),
        )

        object.__setattr__(
            self,
            "operation",
            _normalize_optional_string(
                self.operation,
                "operation",
            ),
        )

        object.__setattr__(
            self,
            "parameter",
            _normalize_optional_string(
                self.parameter,
                "parameter",
            ),
        )

        object.__setattr__(
            self,
            "cause",
            _normalize_optional_string(
                self.cause,
                "cause",
            ),
        )

        object.__setattr__(
            self,
            "details",
            dict(
                self.details
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a serialization-friendly dictionary."""
        result: dict[str, Any] = {
            "code": self.code.value,
            "message": self.message,
            "severity": self.severity.value,
        }

        if self.operation is not None:
            result["operation"] = self.operation

        if self.parameter is not None:
            result["parameter"] = self.parameter

        if self.cause is not None:
            result["cause"] = self.cause

        if self.details:
            result["details"] = dict(
                self.details
            )

        return result

    def model_dump(self) -> dict[str, Any]:
        """Return a model-dump-compatible representation."""
        return self.to_dict()


class NumerawisError(Exception):
    """Base exception for all expected Numerawis failures.

    Parameters
    ----------
    message:
        Human-readable error message.
    code:
        Canonical error code.
    operation:
        Operation associated with the error.
    parameter:
        Input parameter associated with the error.
    details:
        Additional structured diagnostic information.
    cause:
        Optional underlying cause.
    """

    default_code = ErrorCode.UNKNOWN

    def __init__(
        self,
        message: str,
        *,
        code: ErrorCode | str | None = None,
        operation: str | None = None,
        parameter: str | None = None,
        details: Mapping[str, Any] | None = None,
        cause: str | None = None,
    ) -> None:
        """Initialize a Numerawis exception."""
        normalized_message = _normalize_required_string(
            message,
            "message",
        )

        self.error_info = ErrorInfo(
            code=(
                self.default_code
                if code is None
                else code
            ),
            message=normalized_message,
            operation=operation,
            parameter=parameter,
            details=(
                {}
                if details is None
                else details
            ),
            cause=cause,
        )

        super().__init__(
            normalized_message
        )

    @property
    def code(self) -> ErrorCode:
        """Return the canonical error code."""
        return self.error_info.code

    @property
    def operation(self) -> str | None:
        """Return the associated operation."""
        return self.error_info.operation

    @property
    def parameter(self) -> str | None:
        """Return the associated parameter."""
        return self.error_info.parameter

    @property
    def details(self) -> Mapping[str, Any]:
        """Return structured diagnostic details."""
        return self.error_info.details

    def to_dict(self) -> dict[str, Any]:
        """Return the structured error representation."""
        return self.error_info.to_dict()


class InputError(NumerawisError):
    """Base exception for invalid user-provided input."""

    default_code = ErrorCode.INVALID_INPUT


class ParseError(InputError):
    """Raised when mathematical input cannot be parsed."""

    default_code = ErrorCode.PARSE_ERROR


class ValidationError(InputError):
    """Raised when parsed or structured input fails validation."""

    default_code = ErrorCode.VALIDATION_ERROR


class ModelValidationError(ValidationError):
    """Raised when a Numerawis model fails validation.

    This error is used by parsing, registry, and verification components
    when structured model input does not satisfy the model invariants.
    """

    default_code = ErrorCode.VALIDATION_ERROR


class MissingParameterError(InputError):
    """Raised when a required operation parameter is absent."""

    default_code = ErrorCode.MISSING_PARAMETER


class UnsupportedOperationError(NumerawisError):
    """Raised when an operation is not supported."""

    default_code = ErrorCode.UNSUPPORTED_OPERATION


class TypeValidationError(InputError):
    """Raised when an input has an incompatible type."""

    default_code = ErrorCode.TYPE_ERROR


class DomainError(NumerawisError):
    """Raised when an input violates a mathematical domain restriction."""

    default_code = ErrorCode.DOMAIN_ERROR


class ComputationError(NumerawisError):
    """Base exception for failures during mathematical computation."""

    default_code = ErrorCode.COMPUTATION_ERROR


class NumericalError(ComputationError):
    """Raised when numerical computation fails."""

    default_code = ErrorCode.NUMERICAL_ERROR


class SymbolicError(ComputationError):
    """Raised when symbolic computation fails."""

    default_code = ErrorCode.SYMBOLIC_ERROR


class VerificationError(NumerawisError):
    """Raised when a verification operation cannot be completed."""

    default_code = ErrorCode.VERIFICATION_ERROR


class BackendError(ComputationError):
    """Raised when a computational backend fails."""

    default_code = ErrorCode.BACKEND_ERROR


class TimeoutError(ComputationError):
    """Raised when an operation exceeds its execution limit."""

    default_code = ErrorCode.TIMEOUT


class ResourceLimitError(ComputationError):
    """Raised when an operation exceeds a configured resource limit."""

    default_code = ErrorCode.RESOURCE_LIMIT


class InternalError(NumerawisError):
    """Raised for unexpected internal Numerawis failures."""

    default_code = ErrorCode.INTERNAL_ERROR


def error_info_from_exception(
    exception: BaseException,
    *,
    operation: str | None = None,
) -> ErrorInfo:
    """Convert an exception into a structured ``ErrorInfo``.

    Parameters
    ----------
    exception:
        Exception to convert.
    operation:
        Optional operation name. This takes precedence over an operation
        already stored on a ``NumerawisError``.

    Returns
    -------
    ErrorInfo
        Structured representation of the exception.

    Notes
    -----
    Unexpected third-party exceptions are represented as ``INTERNAL_ERROR``.
    This prevents backend-specific exception types from leaking through the
    public API boundary.
    """
    if isinstance(
        exception,
        NumerawisError,
    ):
        existing = exception.error_info

        if operation is None:
            return existing

        return ErrorInfo(
            code=existing.code,
            message=existing.message,
            severity=existing.severity,
            operation=operation,
            parameter=existing.parameter,
            details=existing.details,
            cause=existing.cause,
        )

    message = str(
        exception
    ).strip()

    if not message:
        message = exception.__class__.__name__

    return ErrorInfo(
        code=ErrorCode.INTERNAL_ERROR,
        message=message,
        severity=ErrorSeverity.ERROR,
        operation=operation,
        details={
            "exception_type": (
                exception.__class__.__name__
            ),
        },
    )


def _coerce_enum(
    value: Any,
    enum_type: type[Enum],
    field_name: str,
) -> Enum:
    """Convert a value to a string-backed enum."""
    if isinstance(
        value,
        enum_type,
    ):
        return value

    try:
        return enum_type(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as exc:
        raise ValueError(
            f"Invalid {field_name}: {value!r}."
        ) from exc


def _normalize_required_string(
    value: str,
    field_name: str,
) -> str:
    """Normalize a required string."""
    if not isinstance(
        value,
        str,
    ):
        raise TypeError(
            f"{field_name} must be a string."
        )

    normalized = value.strip()

    if not normalized:
        raise ValueError(
            f"{field_name} must not be empty."
        )

    return normalized


def _normalize_optional_string(
    value: str | None,
    field_name: str,
) -> str | None:
    """Normalize an optional string."""
    if value is None:
        return None

    return _normalize_required_string(
        value,
        field_name,
    )


__all__ = [
    "BackendError",
    "ComputationError",
    "DomainError",
    "ErrorCode",
    "ErrorInfo",
    "ErrorSeverity",
    "InputError",
    "InternalError",
    "MissingParameterError",
    "ModelValidationError",
    "NumerawisError",
    "NumericalError",
    "ParseError",
    "ResourceLimitError",
    "SymbolicError",
    "TimeoutError",
    "TypeValidationError",
    "UnsupportedOperationError",
    "ValidationError",
    "VerificationError",
    "error_info_from_exception",
]
