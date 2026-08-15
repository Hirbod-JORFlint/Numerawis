"""Registration and discovery of Numerawis MCP tools.

The registry stores callables rather than depending on individual
mathematical implementations. This keeps the MCP server boundary independent
from SymPy, NumPy, SciPy, Z3, and other engines.

The registry is transport agnostic. An external server that exposes an
``add_tool(function, *, name, description)`` API can consume the registry
through :meth:`ToolRegistry.attach`.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from numerawis.server.errors import ToolRegistrationError

ToolCallable = Callable[..., Any]


@dataclass(frozen=True, slots=True)
class RegisteredTool:
    """Metadata describing a registered mathematical tool.

    Parameters
    ----------
    name:
        Public MCP tool name.
    function:
        Callable implementing the tool.
    description:
        Human-readable description presented to MCP clients.
    """

    name: str
    function: ToolCallable
    description: str = ""


class ToolRegistry:
    """Central registry for high-level Numerawis tools.

    Tools are registered under stable public names. The registry preserves
    registration order and refuses duplicate names unless they are explicitly
    replaced.

    Examples
    --------
    A simple callable can be registered directly::

        registry = ToolRegistry()
        registry.register(
            lambda a, b: a + b,
            name="add",
            description="Add two numbers.",
        )
    """

    def __init__(
        self,
        tools: Iterable[RegisteredTool | ToolCallable] | None = None,
    ) -> None:
        """Initialize a tool registry.

        Parameters
        ----------
        tools:
            Optional initial tools to register in order.
        """
        self._tools: dict[str, RegisteredTool] = {}

        if tools is not None:
            self.register_many(tools)

    def register(
        self,
        function: ToolCallable,
        *,
        name: str | None = None,
        description: str | None = None,
    ) -> RegisteredTool:
        """Register a callable as a Numerawis tool.

        Parameters
        ----------
        function:
            Callable implementing the tool.
        name:
            Optional public tool name. Defaults to the callable's name.
        description:
            Optional human-readable description. Defaults to the callable's
            docstring.

        Returns
        -------
        RegisteredTool
            The resulting registration.

        Raises
        ------
        ToolRegistrationError
            If the callable is invalid, the name is empty or already
            registered, or the description is not a string.
        """
        if not callable(function):
            raise ToolRegistrationError(
                "Tool must be callable."
            )

        if name is None:
            name = getattr(
                function,
                "__name__",
                None,
            )

        if not isinstance(
            name,
            str,
        ) or not name.strip():
            raise ToolRegistrationError(
                "Tool name must be a non-empty string."
            )

        normalized_name = name.strip()

        if normalized_name in self._tools:
            raise ToolRegistrationError(
                f"Tool '{normalized_name}' is already registered."
            )

        if description is None:
            description = inspect.getdoc(function) or ""

        if not isinstance(
            description,
            str,
        ):
            raise ToolRegistrationError(
                "Tool description must be a string."
            )

        registered = RegisteredTool(
            name=normalized_name,
            function=function,
            description=description,
        )

        self._tools[
            normalized_name
        ] = registered

        return registered

    def register_many(
        self,
        tools: Iterable[RegisteredTool | ToolCallable],
    ) -> list[RegisteredTool]:
        """Register multiple tools in order.

        Parameters
        ----------
        tools:
            Callables or existing :class:`RegisteredTool` instances. Existing
            registrations keep their name and description.

        Returns
        -------
        list[RegisteredTool]
            The resulting registrations.
        """
        registered: list[RegisteredTool] = []

        for tool in tools:
            if isinstance(
                tool,
                RegisteredTool,
            ):
                entry = self.register(
                    tool.function,
                    name=tool.name,
                    description=tool.description,
                )
            else:
                entry = self.register(
                    tool
                )

            registered.append(entry)

        return registered

    def unregister(
        self,
        name: str,
    ) -> RegisteredTool:
        """Remove and return a registered tool.

        Raises
        ------
        KeyError
            If the tool is not registered.
        """
        try:
            return self._tools.pop(
                name
            )
        except KeyError:
            raise KeyError(
                f"Tool '{name}' is not registered."
            ) from None

    def get(
        self,
        name: str,
    ) -> RegisteredTool:
        """Return a registered tool.

        Raises
        ------
        KeyError
            If the tool is not registered.
        """
        try:
            return self._tools[
                name
            ]
        except KeyError:
            raise KeyError(
                f"Tool '{name}' is not registered."
            ) from None

    def names(self) -> tuple[str, ...]:
        """Return registered tool names in registration order."""
        return tuple(
            self._tools
        )

    def values(self) -> tuple[RegisteredTool, ...]:
        """Return registered tools in registration order."""
        return tuple(
            self._tools.values()
        )

    def attach(self, server: Any) -> Any:
        """Register all tools with an MCP-compatible server.

        The server must expose an ``add_tool(function, *, name, description)``
        method. The server is returned so the call can be chained.

        Raises
        ------
        ToolRegistrationError
            If the server does not expose ``add_tool``.
        """
        add_tool = getattr(
            server,
            "add_tool",
            None,
        )

        if not callable(
            add_tool
        ):
            raise ToolRegistrationError(
                "Server does not expose add_tool."
            )

        for tool in self._tools.values():
            add_tool(
                tool.function,
                name=tool.name,
                description=tool.description,
            )

        return server

    def __contains__(
        self,
        name: str,
    ) -> bool:
        """Support ``name in registry`` syntax."""
        return name in self._tools

    def __len__(
        self,
    ) -> int:
        """Return the number of registered tools."""
        return len(
            self._tools
        )


def create_registry(
    tools: Iterable[RegisteredTool | ToolCallable],
) -> ToolRegistry:
    """Create a registry populated with the given tools.

    Parameters
    ----------
    tools:
        Callables or :class:`RegisteredTool` instances to register.
    """
    registry = ToolRegistry()
    registry.register_many(tools)
    return registry


__all__ = [
    "RegisteredTool",
    "ToolRegistry",
    "ToolRegistrationError",
    "create_registry",
]
