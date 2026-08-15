"""Integration tests for Numerawis tool registration and invocation.

These tests intentionally exercise the public server/registry boundary rather
than importing individual mathematical tool implementations. The tool layer
is independently implemented and may expose different mathematical
operations, while the registry contract remains stable.
"""

from __future__ import annotations

from typing import Any

import pytest

from numerawis.server.registry import (
    RegisteredTool,
    ToolRegistrationError,
    ToolRegistry,
)


class RecordingMCPServer:
    """Minimal MCP server double for tool-call integration tests."""

    def __init__(self) -> None:
        self.tools: dict[str, dict[str, Any]] = {}

    def add_tool(
        self,
        function: Any,
        *,
        name: str,
        description: str | None = None,
    ) -> None:
        """Register a callable."""
        self.tools[name] = {
            "function": function,
            "description": description,
        }

    def call_tool(
        self,
        name: str,
        **arguments: Any,
    ) -> Any:
        """Invoke a registered tool by public name."""
        try:
            entry = self.tools[name]
        except KeyError as exc:
            raise KeyError(
                f"Tool {name!r} is not registered."
            ) from exc

        function = entry["function"]

        return function(
            **arguments
        )


def add(
    left: float,
    right: float,
) -> float:
    """Return the sum of two values."""
    return left + right


def multiply(
    left: float,
    right: float,
) -> float:
    """Return the product of two values."""
    return left * right


def structured_result(
    value: float,
) -> dict[str, Any]:
    """Return a Numerawis-style structured result."""
    return {
        "status": "success",
        "result": value,
        "method": "test",
        "precision": "exact",
        "error_estimate": None,
        "assumptions": [],
        "warnings": [],
        "verification": {},
    }


def test_registry_attaches_callable_tools() -> None:
    """Registered tools should become callable MCP tools."""
    registry = ToolRegistry()

    registry.register(
        add,
        name="add",
        description="Add two values.",
    )

    registry.register(
        multiply,
        name="multiply",
        description="Multiply two values.",
    )

    server = RecordingMCPServer()

    registry.attach(
        server
    )

    assert set(
        server.tools
    ) == {
        "add",
        "multiply",
    }


def test_registered_tool_can_be_invoked_through_server_boundary() -> None:
    """A registered function should remain directly invocable."""
    registry = ToolRegistry()

    registry.register(
        add,
        name="add",
    )

    server = RecordingMCPServer()

    registry.attach(
        server
    )

    result = server.call_tool(
        "add",
        left=2.0,
        right=3.0,
    )

    assert result == 5.0


def test_multiple_tools_can_be_called_independently() -> None:
    """Multiple registered tools should retain independent behavior."""
    registry = ToolRegistry()

    registry.register(
        add,
        name="add",
    )

    registry.register(
        multiply,
        name="multiply",
    )

    server = RecordingMCPServer()

    registry.attach(
        server
    )

    assert server.call_tool(
        "add",
        left=4.0,
        right=5.0,
    ) == 9.0

    assert server.call_tool(
        "multiply",
        left=4.0,
        right=5.0,
    ) == 20.0


def test_tool_return_values_are_not_modified_by_registry() -> None:
    """Structured mathematical results should pass through unchanged."""
    expected = structured_result(
        42.0
    )

    registry = ToolRegistry()

    registry.register(
        structured_result,
        name="structured_result",
    )

    server = RecordingMCPServer()

    registry.attach(
        server
    )

    actual = server.call_tool(
        "structured_result",
        value=42.0,
    )

    assert actual == expected


def test_tool_description_is_preserved() -> None:
    """Tool descriptions should survive registration."""
    registry = ToolRegistry()

    registry.register(
        add,
        name="add",
        description="Add two values.",
    )

    server = RecordingMCPServer()

    registry.attach(
        server
    )

    assert server.tools[
        "add"
    ]["description"] == "Add two values."


def test_unknown_tool_is_rejected() -> None:
    """Calling an unknown public tool name should fail."""
    server = RecordingMCPServer()

    with pytest.raises(
        KeyError,
        match="not registered",
    ):
        server.call_tool(
            "missing",
        )


def test_registry_rejects_duplicate_public_names() -> None:
    """Two tools cannot share the same public MCP name."""
    registry = ToolRegistry()

    registry.register(
        add,
        name="calculate",
    )

    with pytest.raises(
        ToolRegistrationError,
        match="already registered",
    ):
        registry.register(
            multiply,
            name="calculate",
        )


def test_explicit_registered_tool_can_be_attached() -> None:
    """RegisteredTool metadata should integrate with the MCP boundary."""
    registration = RegisteredTool(
        name="add",
        function=add,
        description="Add two values.",
    )

    registry = ToolRegistry(
        (
            registration,
        )
    )

    server = RecordingMCPServer()

    registry.attach(
        server
    )

    assert server.call_tool(
        "add",
        left=10.0,
        right=5.0,
    ) == 15.0


def test_tool_exceptions_propagate_at_call_boundary() -> None:
    """The registry must not silently swallow tool execution failures."""

    def failing_tool() -> None:
        """Raise a deterministic test exception."""
        raise RuntimeError(
            "intentional tool failure"
        )

    registry = ToolRegistry()

    registry.register(
        failing_tool,
        name="failing_tool",
    )

    server = RecordingMCPServer()

    registry.attach(
        server
    )

    with pytest.raises(
        RuntimeError,
        match="intentional tool failure",
    ):
        server.call_tool(
            "failing_tool",
        )
