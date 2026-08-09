"""Configuration for the Numerawis MCP server."""

from __future__ import annotations

from dataclasses import dataclass
from os import environ

from numerawis.server.errors import ConfigurationError


@dataclass(frozen=True, slots=True)
class ServerConfig:
    """Runtime configuration for the Numerawis MCP server.

    Parameters
    ----------
    transport:
        MCP transport. Supported values are ``"stdio"`` and
        ``"streamable-http"``.
    host:
        Network interface used by Streamable HTTP transport.
    port:
        TCP port used by Streamable HTTP transport.
    debug:
        Enable additional diagnostic behavior.
    log_level:
        Logging level used by the application.
    """

    transport: str = "stdio"
    host: str = "127.0.0.1"
    port: int = 8000
    debug: bool = False
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        """Validate configuration values."""
        if self.transport not in {"stdio", "streamable-http"}:
            raise ConfigurationError(
                f"Unsupported transport: {self.transport!r}. "
                "Expected 'stdio' or 'streamable-http'."
            )

        if not self.host.strip():
            raise ConfigurationError("Server host cannot be empty.")

        if not 1 <= self.port <= 65535:
            raise ConfigurationError(
                f"Server port must be between 1 and 65535, got {self.port}."
            )

        normalized_level = self.log_level.upper()
        valid_levels = {
            "CRITICAL",
            "ERROR",
            "WARNING",
            "INFO",
            "DEBUG",
        }

        if normalized_level not in valid_levels:
            raise ConfigurationError(
                f"Unsupported log level: {self.log_level!r}."
            )

        object.__setattr__(self, "log_level", normalized_level)

    @classmethod
    def from_environment(cls) -> ServerConfig:
        """Create configuration from environment variables.

        Returns
        -------
        ServerConfig
            Validated server configuration.

        Raises
        ------
        ConfigurationError
            If an environment variable contains an invalid value.
        """
        transport = environ.get("NUMERAWIS_TRANSPORT", "stdio")
        host = environ.get("NUMERAWIS_HOST", "127.0.0.1")
        log_level = environ.get("NUMERAWIS_LOG_LEVEL", "INFO")

        raw_port = environ.get("NUMERAWIS_PORT", "8000")

        try:
            port = int(raw_port)
        except ValueError as exc:
            raise ConfigurationError(
                f"NUMERAWIS_PORT must be an integer, got {raw_port!r}."
            ) from exc

        raw_debug = environ.get("NUMERAWIS_DEBUG", "false").strip().lower()

        if raw_debug in {"1", "true", "yes", "on"}:
            debug = True
        elif raw_debug in {"0", "false", "no", "off"}:
            debug = False
        else:
            raise ConfigurationError(
                "NUMERAWIS_DEBUG must be a boolean value "
                "(true/false, yes/no, 1/0, or on/off)."
            )

        return cls(
            transport=transport,
            host=host,
            port=port,
            debug=debug,
            log_level=log_level,
        )