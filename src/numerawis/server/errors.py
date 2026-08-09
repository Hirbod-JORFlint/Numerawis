"""Server-level exceptions used by Numerawis."""

from __future__ import annotations


class ServerError(Exception):
    """Base exception for Numerawis server failures."""


class ConfigurationError(ServerError):
    """Raised when server configuration is invalid."""


class ToolRegistrationError(ServerError):
    """Raised when a mathematical tool cannot be registered."""


class ToolNotFoundError(ServerError):
    """Raised when a requested tool is not registered."""


class ServerInitializationError(ServerError):
    """Raised when the MCP server cannot be initialized."""