"""Numerawis MCP server package.

This package contains the application boundary between the Model Context
Protocol runtime and Numerawis' mathematical tool system.
"""

from __future__ import annotations

from numerawis.server.config import ServerConfig
from numerawis.server.errors import (
    NumerawisServerError,
    ServerConfigurationError,
    ToolRegistrationError,
)
from numerawis.server.registry import ToolRegistry

__all__ = [
    "NumerawisServerError",
    "ServerConfig",
    "ServerConfigurationError",
    "ToolRegistry",
    "ToolRegistrationError",
]