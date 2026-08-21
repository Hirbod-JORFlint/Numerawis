"""Configuration for the Numerawis MCP server.

The configuration layer is deliberately independent of the MCP SDK's server
object. It provides validated application-level settings that can be
translated into MCP runtime settings by :mod:`numerawis.server.app`.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

from numerawis.server.errors import ServerConfigurationError

SUPPORTED_TRANSPORTS = frozenset(
    {
        "stdio",
        "streamable-http",
    }
)

_TRANSPORT_ALIASES = {
    "http": "streamable-http",
}


@dataclass(frozen=True)
class ServerConfig:
    """Runtime configuration for Numerawis.

    Parameters
    ----------
    name:
        Public server name.
    version:
        Public server version.
    host:
        Host used by network transports.
    port:
        Port used by network transports.
    transport:
        MCP transport. Supported values are ``stdio`` and
        ``streamable-http``.
    debug:
        Enable diagnostic behavior.
    expose_schemas:
        Whether public tool schemas should be exposed by the application
        discovery layer.
    max_request_size:
        Maximum Streamable HTTP request body size in bytes.
    log_level:
        MCP/server logging level.
    """

    name: str = "numerawis"
    version: str = "0.1.0"
    host: str = "127.0.0.1"
    port: int = 8000
    transport: str = "stdio"
    debug: bool = False
    expose_schemas: bool = True
    max_request_size: int = 4 * 1024 * 1024
    log_level: str = "INFO"

    def validate(self) -> None:
        """Validate the server configuration.

        Raises
        ------
        ServerConfigurationError
            If a configuration value is invalid.
        """
        if not isinstance(
            self.name,
            str,
        ) or not self.name.strip():
            raise ServerConfigurationError(
                "Server name must be a non-empty string.",
                code="invalid_server_name",
            )

        if not isinstance(
            self.version,
            str,
        ) or not self.version.strip():
            raise ServerConfigurationError(
                "Server version must be a non-empty string.",
                code="invalid_server_version",
            )

        if not isinstance(
            self.host,
            str,
        ) or not self.host.strip():
            raise ServerConfigurationError(
                "Server host must be a non-empty string.",
                code="invalid_server_host",
            )

        if (
            not isinstance(
                self.port,
                int,
            )
            or isinstance(
                self.port,
                bool,
            )
        ):
            raise ServerConfigurationError(
                "Server port must be an integer.",
                code="invalid_server_port",
            )

        if not 1 <= self.port <= 65_535:
            raise ServerConfigurationError(
                "Server port must be between 1 and 65535.",
                code="invalid_server_port",
            )

        if self.transport not in SUPPORTED_TRANSPORTS:
            raise ServerConfigurationError(
                "Unsupported transport "
                f"{self.transport!r}. Supported transports are: "
                f"{', '.join(sorted(SUPPORTED_TRANSPORTS))}.",
                code="unsupported_transport",
            )

        if not isinstance(
            self.debug,
            bool,
        ):
            raise ServerConfigurationError(
                "debug must be Boolean.",
                code="invalid_debug",
            )

        if not isinstance(
            self.expose_schemas,
            bool,
        ):
            raise ServerConfigurationError(
                "expose_schemas must be Boolean.",
                code="invalid_schema_setting",
            )

        if (
            not isinstance(
                self.max_request_size,
                int,
            )
            or isinstance(
                self.max_request_size,
                bool,
            )
        ):
            raise ServerConfigurationError(
                "max_request_size must be an integer.",
                code="invalid_request_size",
            )

        if self.max_request_size <= 0:
            raise ServerConfigurationError(
                "max_request_size must be positive.",
                code="invalid_request_size",
            )

        if self.log_level not in {
            "DEBUG",
            "INFO",
            "WARNING",
            "ERROR",
            "CRITICAL",
        }:
            raise ServerConfigurationError(
                "Unsupported log level "
                f"{self.log_level!r}.",
                code="invalid_log_level",
            )

    def to_dict(self) -> dict[str, object]:
        """Return the configuration as a serializable dictionary."""
        return {
            "name": self.name,
            "version": self.version,
            "host": self.host,
            "port": self.port,
            "transport": self.transport,
            "debug": self.debug,
            "expose_schemas": self.expose_schemas,
            "max_request_size": self.max_request_size,
            "log_level": self.log_level,
        }


def load_config(
    environ: Mapping[str, str] | None = None,
) -> ServerConfig:
    """Load and validate configuration from environment variables.

    Parameters
    ----------
    environ:
        Optional environment mapping. Defaults to ``os.environ``.

    Returns
    -------
    ServerConfig
        Validated server configuration.
    """
    source = (
        environ
        if environ is not None
        else os.environ
    )

    transport = source.get(
        "NUMERAWIS_TRANSPORT",
        "stdio",
    ).strip().lower()

    transport = _TRANSPORT_ALIASES.get(
        transport,
        transport,
    )

    config = ServerConfig(
        name=source.get(
            "NUMERAWIS_SERVER_NAME",
            "numerawis",
        ),
        version=source.get(
            "NUMERAWIS_VERSION",
            "0.6.2",
        ),
        host=source.get(
            "NUMERAWIS_HOST",
            "127.0.0.1",
        ),
        port=_parse_int(
            source.get(
                "NUMERAWIS_PORT",
                "8000",
            ),
            "NUMERAWIS_PORT",
        ),
        transport=transport,
        debug=_parse_bool(
            source.get(
                "NUMERAWIS_DEBUG",
                "false",
            ),
            "NUMERAWIS_DEBUG",
        ),
        expose_schemas=_parse_bool(
            source.get(
                "NUMERAWIS_EXPOSE_SCHEMAS",
                "true",
            ),
            "NUMERAWIS_EXPOSE_SCHEMAS",
        ),
        max_request_size=_parse_int(
            source.get(
                "NUMERAWIS_MAX_REQUEST_SIZE",
                str(4 * 1024 * 1024),
            ),
            "NUMERAWIS_MAX_REQUEST_SIZE",
        ),
        log_level=source.get(
            "NUMERAWIS_LOG_LEVEL",
            "INFO",
        ).strip().upper(),
    )

    config.validate()

    return config


def _parse_int(
    value: str,
    variable: str,
) -> int:
    """Parse an integer environment variable."""
    try:
        return int(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as exc:
        raise ServerConfigurationError(
            f"{variable} must contain an integer.",
            code="invalid_environment_value",
            details={
                "variable": variable,
            },
        ) from exc


def _parse_bool(
    value: str,
    variable: str,
) -> bool:
    """Parse a Boolean environment variable."""
    normalized = value.strip().lower()

    if normalized in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return True

    if normalized in {
        "0",
        "false",
        "no",
        "off",
    }:
        return False

    raise ServerConfigurationError(
        f"{variable} must contain a Boolean value.",
        code="invalid_environment_value",
        details={
            "variable": variable,
        },
    )


__all__ = [
    "SUPPORTED_TRANSPORTS",
    "ServerConfig",
    "load_config",
]
