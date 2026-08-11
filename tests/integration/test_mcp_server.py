"""Integration tests for the Numerawis server composition layer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from numerawis.server.registry import ToolRegistry


@dataclass
class FakeMCPServer:
    """Minimal MCP-compatible server double for composition testing."""

    name: str
    log_level: str
    debug: bool

    def __post_init__(self) -> None:
        self.tools: dict[str, dict[str, Any]] = {}

    def add_tool(
        self,
        function: Any,
        *,
        name: str,
        description: str | None = None,
    ) -> None:
        """Register a callable in the fake MCP server."""
        self.tools[name] = {
            "function": function,
            "description": description,
        }


def calculate(
    x: float,
    y: float,
) -> float:
    """Calculate a simple numerical result."""
    return x + y


def verify_positive(
    value: float,
) -> bool:
    """Return whether a value is positive."""
    return value > 0


def test_registry_to_mcp_boundary() -> None:
    """The registry should expose tools through the MCP boundary."""
    registry = ToolRegistry()

    registry.register(
        calculate,
        name="calculate",
        description="Calculate a numerical result.",
    )

    registry.register(
        verify_positive,
        name="verify_positive",
        description="Check whether a value is positive.",
    )

    server = FakeMCPServer(
        name="numerawis",
        log_level="INFO",
        debug=False,
    )

    registry.attach(
        server
    )

    assert set(
        server.tools
    ) == {
        "calculate",
        "verify_positive",
    }

    calculate_entry = server.tools[
        "calculate"
    ]

    assert calculate_entry[
        "function"
    ] is calculate

    assert calculate_entry[
        "description"
    ] == "Calculate a numerical result."

    verification_entry = server.tools[
        "verify_positive"
    ]

    assert verification_entry[
        "function"
    ] is verify_positive


def test_registered_tool_remains_normal_python_callable() -> None:
    """MCP registration must not alter the original callable."""
    registry = ToolRegistry()

    registry.register(
        calculate
    )

    server = FakeMCPServer(
        name="numerawis",
        log_level="INFO",
        debug=False,
    )

    registry.attach(
        server
    )

    registered_function = server.tools[
        "calculate"
    ]["function"]

    assert registered_function(
        2.0,
        3.0,
    ) == 5.0


def test_multiple_tools_preserve_registration_order() -> None:
    """The registry should retain deterministic registration order."""
    registry = ToolRegistry()

    registry.register(
        calculate
    )

    registry.register(
        verify_positive
    )

    server = FakeMCPServer(
        name="numerawis",
        log_level="INFO",
        debug=False,
    )

    registry.attach(
        server
    )

    assert tuple(
        server.tools
    ) == (
        "calculate",
        "verify_positive",
    )
