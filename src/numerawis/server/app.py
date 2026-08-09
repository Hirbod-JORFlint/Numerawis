"""MCP application construction for Numerawis."""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from numerawis.server.config import ServerConfig
from numerawis.server.errors import ServerInitializationError
from numerawis.server.registry import ToolRegistry


def create_server(
    config: ServerConfig | None = None,
    registry: ToolRegistry | None = None,
) -> FastMCP:
    """Create the Numerawis MCP server.

    Parameters
    ----------
    config:
        Optional server configuration. When omitted, configuration is loaded
        from environment variables and defaults.
    registry:
        Optional pre-populated tool registry. This is primarily useful for
        controlled initialization and testing.

    Returns
    -------
    FastMCP
        Configured Numerawis MCP server.

    Raises
    ------
    ServerInitializationError
        If MCP application initialization fails.
    """
    resolved_config = config or ServerConfig.from_environment()
    resolved_registry = registry or ToolRegistry()

    try:
        server = FastMCP(
            name="Numerawis",
            instructions=(
                "Numerawis is a computational mathematics and mathematical "
                "verification environment. Use its high-level mathematical "
                "tools for symbolic computation, numerical computation, "
                "statistics, simulation, formal reasoning, and independent "
                "verification."
            ),
            host=resolved_config.host,
            port=resolved_config.port,
            debug=resolved_config.debug,
        )
    except Exception as exc:
        raise ServerInitializationError(
            "Failed to initialize the Numerawis MCP server."
        ) from exc

    register_tools(server, resolved_registry)
    return server


def register_tools(
    server: FastMCP,
    registry: ToolRegistry,
) -> None:
    """Register all tools currently present in the registry.

    Parameters
    ----------
    server:
        FastMCP server instance.
    registry:
        Numerawis tool registry.

    Notes
    -----
    Mathematical tool modules will populate the registry in later
    implementation phases. Keeping registration centralized here prevents
    mathematical engines from becoming coupled to MCP transport details.
    """
    for tool in registry.values():
        server.tool(
            name=tool.name,
            description=tool.description,
        )(tool.function)