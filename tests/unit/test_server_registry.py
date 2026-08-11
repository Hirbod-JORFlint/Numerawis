"""Unit tests for the Numerawis MCP tool registry."""

from __future__ import annotations

from typing import Any

import pytest

from numerawis.server.registry import (
    RegisteredTool,
    ToolRegistrationError,
    ToolRegistry,
    create_registry,
)


class FakeMCPServer:
    """Minimal server double implementing the registry's required API."""

    def __init__(self) -> None:
        self.tools: dict[str, dict[str, Any]] = {}

    def add_tool(
        self,
        function: Any,
        *,
        name: str,
        description: str | None = None,
    ) -> None:
        """Record a tool registration."""
        self.tools[name] = {
            "function": function,
            "description": description,
        }


def add_numbers(
    left: float,
    right: float,
) -> float:
    """Add two numbers."""
    return left + right


def multiply_numbers(
    left: float,
    right: float,
) -> float:
    """Multiply two numbers."""
    return left * right


def test_empty_registry_has_no_tools() -> None:
    """A newly created registry should contain no registrations."""
    registry = ToolRegistry()

    assert len(registry) == 0
    assert registry.names() == ()
    assert registry.values() == ()


def test_register_callable() -> None:
    """A callable should be registered under its function name."""
    registry = ToolRegistry()

    registered = registry.register(
        add_numbers
    )

    assert isinstance(
        registered,
        RegisteredTool,
    )
    assert registered.name == "add_numbers"
    assert registered.function is add_numbers
    assert registered.description == "Add two numbers."
    assert registry.names() == (
        "add_numbers",
    )


def test_register_explicit_name_and_description() -> None:
    """Explicit metadata should override inferred metadata."""
    registry = ToolRegistry()

    registered = registry.register(
        add_numbers,
        name="sum",
        description="Compute a numerical sum.",
    )

    assert registered.name == "sum"
    assert registered.description == (
        "Compute a numerical sum."
    )
    assert registry.get(
        "sum"
    ) is registered


def test_duplicate_names_are_rejected() -> None:
    """Registering the same public name twice should fail."""
    registry = ToolRegistry()

    registry.register(
        add_numbers,
        name="calculate",
    )

    with pytest.raises(
        ToolRegistrationError,
        match="already registered",
    ):
        registry.register(
            multiply_numbers,
            name="calculate",
        )


def test_non_callable_registration_is_rejected() -> None:
    """Non-callable objects cannot become tools."""
    registry = ToolRegistry()

    with pytest.raises(
        ToolRegistrationError,
        match="must be callable",
    ):
        registry.register(
            42,  # type: ignore[arg-type]
        )


def test_empty_explicit_name_is_rejected() -> None:
    """Tool names must contain non-whitespace characters."""
    registry = ToolRegistry()

    with pytest.raises(
        ToolRegistrationError,
        match="non-empty string",
    ):
        registry.register(
            add_numbers,
            name="   ",
        )


def test_unregister_returns_removed_registration() -> None:
    """Unregistering a tool should return the removed metadata."""
    registry = ToolRegistry()

    registered = registry.register(
        add_numbers
    )

    removed = registry.unregister(
        registered.name
    )

    assert removed is registered
    assert len(registry) == 0
    assert registered.name not in registry


def test_unregister_missing_tool_raises_key_error() -> None:
    """Removing an unknown tool should produce a useful KeyError."""
    registry = ToolRegistry()

    with pytest.raises(
        KeyError,
        match="not registered",
    ):
        registry.unregister(
            "missing"
        )


def test_get_missing_tool_raises_key_error() -> None:
    """Looking up an unknown tool should produce a useful KeyError."""
    registry = ToolRegistry()

    with pytest.raises(
        KeyError,
        match="not registered",
    ):
        registry.get(
            "missing"
        )


def test_register_many_accepts_callables() -> None:
    """Multiple plain callables should be registered in order."""
    registry = ToolRegistry()

    registered = registry.register_many(
        (
            add_numbers,
            multiply_numbers,
        )
    )

    assert tuple(
        item.name
        for item in registered
    ) == (
        "add_numbers",
        "multiply_numbers",
    )

    assert registry.names() == (
        "add_numbers",
        "multiply_numbers",
    )


def test_register_many_accepts_registered_tools() -> None:
    """Existing registration metadata should be preserved."""
    registry = ToolRegistry()

    explicit = RegisteredTool(
        name="sum",
        function=add_numbers,
        description="Add values.",
    )

    registered = registry.register_many(
        (
            explicit,
        )
    )

    assert len(
        registered
    ) == 1

    result = registered[0]

    assert result.name == "sum"
    assert result.function is add_numbers
    assert result.description == "Add values."


def test_create_registry_populates_tools() -> None:
    """The convenience factory should create a populated registry."""
    registry = create_registry(
        (
            add_numbers,
            multiply_numbers,
        )
    )

    assert registry.names() == (
        "add_numbers",
        "multiply_numbers",
    )


def test_attach_registers_all_tools() -> None:
    """All registry entries should be attached to the MCP server."""
    registry = ToolRegistry()

    registry.register(
        add_numbers
    )

    registry.register(
        multiply_numbers,
        name="multiply",
        description="Multiply values.",
    )

    server = FakeMCPServer()

    returned = registry.attach(
        server
    )

    assert returned is server
    assert set(
        server.tools
    ) == {
        "add_numbers",
        "multiply",
    }

    assert server.tools[
        "add_numbers"
    ]["function"] is add_numbers

    assert server.tools[
        "multiply"
    ]["function"] is multiply_numbers

    assert server.tools[
        "multiply"
    ]["description"] == "Multiply values."


def test_attach_requires_add_tool() -> None:
    """Attaching to an incompatible server should fail clearly."""
    registry = ToolRegistry()

    registry.register(
        add_numbers
    )

    class InvalidServer:
        """Server without the MCP registration API."""

    with pytest.raises(
        ToolRegistrationError,
        match="does not expose add_tool",
    ):
        registry.attach(
            InvalidServer()
        )


def test_registered_tool_is_immutable() -> None:
    """Registration metadata should be immutable."""
    registered = RegisteredTool(
        name="sum",
        function=add_numbers,
    )

    with pytest.raises(
        AttributeError
    ):
        registered.name = "other"  # type: ignore[misc]
