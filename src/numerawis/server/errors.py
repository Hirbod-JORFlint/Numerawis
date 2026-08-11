"""Server-layer exceptions for Numerawis.

The server package uses these exceptions to distinguish transport, registry,
tool-dispatch, and configuration failures from mathematical errors produced
by the underlying Numerawis engines.

The exception hierarchy intentionally remains lightweight. Mathematical
components should not depend on this module; dependencies flow from the
server layer toward the mathematical/tool layers.
"""

from __future__ import annotations

from typing import Any


class NumerawisServerError(Exception):
    """Base exception for server-layer failures."""

    default_message = "A Numerawis server error occurred."

    def __init__(
        self,
        message: str | None = None,
        *,
        code: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Initialize a server error.

        Parameters
        ----------
        message:
            Human-readable error description.
        code:
            Optional machine-readable error code.
        details:
            Optional structured diagnostic information.
        """
        resolved_message = (
            message
            if message is not None
            else self.default_message
        )

        super().__init__(
            resolved_message
        )

        self.message = resolved_message
        self.code = code
        self.details = dict(
            details
            if details is not None
            else {}
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a serializable error representation."""
        result: dict[str, Any] = {
            "error": self.message,
        }

        if self.code is not None:
            result["code"] = self.code

        if self.details:
            result["details"] = dict(
                self.details
            )

        return result


class ServerConfigurationError(
    NumerawisServerError
):
    """Raised when server configuration is invalid."""

    default_message = (
        "Numerawis server configuration is invalid."
    )


class ServerInitializationError(
    NumerawisServerError
):
    """Raised when the server cannot be initialized."""

    default_message = (
        "Numerawis server initialization failed."
    )


class ToolDispatchError(
    NumerawisServerError
):
    """Raised when a tool cannot be dispatched."""

    default_message = (
        "Numerawis could not dispatch the requested tool."
    )


class ToolInvocationError(
    ToolDispatchError
):
    """Raised when a registered tool fails during invocation."""

    default_message = (
        "The requested Numerawis tool failed during invocation."
    )


class ToolSchemaError(
    ToolDispatchError
):
    """Raised when a tool schema is invalid."""

    default_message = (
        "The requested Numerawis tool has an invalid schema."
    )


class ToolRegistrationError(
    NumerawisServerError
):
    """Raised when a tool cannot be registered."""

    default_message = (
        "The Numerawis tool could not be registered."
    )


class TransportError(
    NumerawisServerError
):
    """Base exception for transport-level failures."""

    default_message = (
        "A Numerawis transport error occurred."
    )


class TransportInitializationError(
    TransportError
):
    """Raised when transport initialization fails."""

    default_message = (
        "Numerawis transport initialization failed."
    )


class RequestValidationError(
    NumerawisServerError
):
    """Raised when an incoming request is invalid."""

    default_message = (
        "The Numerawis request is invalid."
    )


class ResponseSerializationError(
    NumerawisServerError
):
    """Raised when a result cannot be serialized."""

    default_message = (
        "The Numerawis response could not be serialized."
    )


def error_to_dict(
    error: Exception,
) -> dict[str, Any]:
    """Convert an exception into a stable server error dictionary.

    Parameters
    ----------
    error:
        Exception to convert.

    Returns
    -------
    dict
        Serializable error representation.
    """
    if isinstance(
        error,
        NumerawisServerError,
    ):
        return error.to_dict()

    return {
        "error": str(
            error
        ),
        "code": "internal_error",
    }


__all__ = [
    "NumerawisServerError",
    "RequestValidationError",
    "ResponseSerializationError",
    "ServerConfigurationError",
    "ServerInitializationError",
    "ToolDispatchError",
    "ToolInvocationError",
    "ToolRegistrationError",
    "ToolSchemaError",
    "TransportError",
    "TransportInitializationError",
    "error_to_dict",
]
