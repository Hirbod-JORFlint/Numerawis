"""MCP application entry point for Numerawis.

This module composes the Numerawis mathematical tools with the MCP server.

The application layer owns protocol-facing registration and transport
startup. Mathematical implementations remain in ``tools/``, ``engines/``,
and ``verification/``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from mcp.server import MCPServer

from numerawis.server.config import ServerConfig, load_config
from numerawis.server.errors import (
    ServerInitializationError,
    ToolRegistrationError,
)
from numerawis.server.registry import (
    ToolDefinition,
    ToolRegistry,
)
from numerawis.tools import (
    add,
    divide,
    multiply,
    subtract,
    verify_claim,
)


class NumerawisServer:
    """Compose the Numerawis registry with an MCP v2 server."""

    def __init__(
        self,
        *,
        config: ServerConfig | None = None,
        registry: ToolRegistry | None = None,
    ) -> None:
        """Initialize the Numerawis server."""
        self.config = (
            config
            if config is not None
            else load_config()
        )

        self.config.validate()

        self.registry = (
            registry
            if registry is not None
            else ToolRegistry()
        )

        try:
            self.mcp = MCPServer(
                self.config.name,
                version=self.config.version,
                debug=self.config.debug,
                log_level=self.config.log_level,
            )
        except Exception as exc:
            raise ServerInitializationError(
                "Unable to initialize MCPServer.",
                code="mcp_initialization_failed",
                details={
                    "server_name": self.config.name,
                },
            ) from exc

        self._register_builtin_tools()

    def register_tool(
        self,
        name: str,
        tool: Callable[..., Any],
        *,
        description: str | None = None,
        replace: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> ToolDefinition:
        """Register a callable in the internal registry and MCP server."""
        definition = self.registry.register(
            name,
            tool,
            description=description,
            metadata=metadata,
            replace=replace,
        )

        try:
            self.mcp.add_tool(
                definition.callable,
                name=definition.name,
                description=definition.description,
                structured_output=True,
            )
        except Exception as exc:
            if not replace:
                try:
                    self.registry.unregister(
                        definition.name
                    )
                except Exception:
                    pass

            raise ToolRegistrationError(
                f"Unable to register MCP tool "
                f"{definition.name!r}.",
                code="mcp_tool_registration_failed",
                details={
                    "tool": definition.name,
                },
            ) from exc

        return definition

    def register_registered_tools(self) -> None:
        """Register all currently registered tools with MCP."""
        for definition in self.registry.list_tools():
            self._register_mcp_definition(
                definition
            )

    def _register_mcp_definition(
        self,
        definition: ToolDefinition,
    ) -> None:
        """Register one internal definition with MCP."""
        try:
            self.mcp.add_tool(
                definition.callable,
                name=definition.name,
                description=definition.description,
                structured_output=True,
            )
        except Exception as exc:
            raise ToolRegistrationError(
                f"Unable to register MCP tool "
                f"{definition.name!r}.",
                code="mcp_tool_registration_failed",
                details={
                    "tool": definition.name,
                },
            ) from exc

    def _register_builtin_tools(self) -> None:
        """Register the currently implemented public mathematical tools."""
        builtin_tools = (
            (
                "add",
                add,
                "Add two numbers.",
            ),
            (
                "subtract",
                subtract,
                "Subtract the second number from the first.",
            ),
            (
                "multiply",
                multiply,
                "Multiply two numbers.",
            ),
            (
                "divide",
                divide,
                "Divide the first number by the second.",
            ),
            (
                "verify_claim",
                verify_claim,
                (
                    "Independently verify a mathematical claim "
                    "using symbolic, numerical, precision, and "
                    "counterexample methods."
                ),
            ),
        )

        for name, tool, description in builtin_tools:
            self.register_tool(
                name,
                tool,
                description=description,
            )

    def run(
        self,
        *,
        transport: str | None = None,
    ) -> None:
        """Run the MCP server."""
        selected_transport = (
            transport
            if transport is not None
            else self.config.transport
        )

        if selected_transport == "http":
            selected_transport = "streamable-http"

        if selected_transport not in {
            "stdio",
            "streamable-http",
        }:
            raise ServerInitializationError(
                f"Unsupported MCP transport "
                f"{selected_transport!r}.",
                code="unsupported_transport",
            )

        if selected_transport == "stdio":
            self.mcp.run(
                transport="stdio"
            )
            return

        self.mcp.run(
            transport="streamable-http",
            host=self.config.host,
            port=self.config.port,
        )

    def streamable_http_app(self) -> Any:
        """Return the MCP Streamable HTTP ASGI application."""
        return self.mcp.streamable_http_app()

    def list_tools(self) -> list[dict[str, Any]]:
        """Return public Numerawis tool definitions."""
        return self.registry.list_schemas()

    def health(self) -> dict[str, Any]:
        """Return basic server health information."""
        return {
            "status": "ok",
            "server": self.config.name,
            "version": self.config.version,
            "transport": self.config.transport,
            "tool_count": len(
                self.registry
            ),
        }


def create_server(
    config: ServerConfig | None = None,
    registry: ToolRegistry | None = None,
) -> NumerawisServer:
    """Create a configured Numerawis server."""
    return NumerawisServer(
        config=config,
        registry=registry,
    )


_default_server: NumerawisServer | None = None


def get_server() -> NumerawisServer:
    """Return the lazily constructed default server."""
    global _default_server

    if _default_server is None:
        _default_server = create_server()

    return _default_server


server = get_server()
mcp = server.mcp
app = server.streamable_http_app()


def main() -> None:
    """Start Numerawis using the configured transport."""
    get_server().run()


if __name__ == "__main__":
    main()


__all__ = [
    "NumerawisServer",
    "app",
    "create_server",
    "get_server",
    "main",
    "mcp",
    "server",
]
