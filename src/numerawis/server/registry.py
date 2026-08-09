"""Registration and discovery of Numerawis MCP tools."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from numerawis.server.errors import (
    ToolNotFoundError,
    ToolRegistrationError,
)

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
    description: str


class ToolRegistry:
    """Central registry for high-level Numerawis tools.

    The registry deliberately stores callables rather than depending on
    individual mathematical implementations. This keeps the MCP server
    boundary independent from SymPy, NumPy, SciPy, Z3, and other engines.
    """

    def __init__(self) -> None:
        """Initialize an empty tool registry."""
        self._tools: dict[str, RegisteredTool] = {}

    def register(
        self,
        name: str,
        function: ToolCallable,
        *,
        description: str = "",
        replace: bool = False,
    ) -> RegisteredTool:
        """Register a callable as a Numerawis tool.

        Parameters
        ----------
        name:
            Public tool name.
        function:
            Callable implementing the tool.
        description:
            Human-readable tool description.
        replace:
            Whether an existing registration may be replaced.

        Returns
        -------
        RegisteredTool
            The resulting registration.

        Raises
        ------
        ToolRegistrationError
            If the name or callable is invalid, or if the name is already
            registered and ``replace`` is false.
        """
        normalized_name = name.strip()

        if not normalized_name:
            raise ToolRegistrationError("Tool name cannot be empty.")

        if not normalized_name.replace("_", "").isalnum():
            raise ToolRegistrationError(
                f"Invalid tool name: {name!r}. "
                "Tool names may contain letters, numbers, and underscores."
            )

        if not callable(function):
            raise ToolRegistrationError(
                f"Tool {normalized_name!r} must be callable."
            )

        if normalized_name in self._tools and not replace:
            raise ToolRegistrationError(
                f"Tool {normalized_name!r} is already registered."
            )

        tool = RegisteredTool(
            name=normalized_name,
            function=function,
            description=description.strip(),
        )

        self._tools[normalized_name] = tool
        return tool

    def register_many(
        self,
        tools: Iterable[RegisteredTool],
        *,
        replace: bool = False,
    ) -> None:
        """Register multiple tools.

        Parameters
        ----------
        tools:
            Iterable of tool registrations.
        replace:
            Whether existing registrations may be replaced.

        Raises
        ------
        ToolRegistrationError
            If any registration is invalid or conflicts with an existing
            registration.
        """
        for tool in tools:
            self.register(
                tool.name,
                tool.function,
                description=tool.description,
                replace=replace,
            )

    def get(self, name: str) -> RegisteredTool:
        """Return a registered tool.

        Parameters
        ----------
        name:
            Public tool name.

        Returns
        -------
        RegisteredTool
            Registered tool metadata.

        Raises
        ------
        ToolNotFoundError
            If no tool has the requested name.
        """
        try:
            return self._tools[name]
        except KeyError as exc:
            raise ToolNotFoundError(
                f"Numerawis tool {name!r} is not registered."
            ) from exc

    def contains(self, name: str) -> bool:
        """Check whether a tool is registered.

        Parameters
        ----------
        name:
            Public tool name.

        Returns
        -------
        bool
            True when the tool exists.
        """
        return name in self._tools

    def names(self) -> tuple[str, ...]:
        """Return registered tool names in deterministic order.

        Returns
        -------
        tuple[str, ...]
            Alphabetically sorted tool names.
        """
        return tuple(sorted(self._tools))

    def values(self) -> tuple[RegisteredTool, ...]:
        """Return registered tools in deterministic order.

        Returns
        -------
        tuple[RegisteredTool, ...]
            Alphabetically ordered registrations.
        """
        return tuple(self._tools[name] for name in self.names())

    def __len__(self) -> int:
        """Return the number of registered tools."""
        return len(self._tools)