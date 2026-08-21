"""Integration tests for autodiff and method-comparison MCP tools.

These tests exercise the real server composition: the tools must be
registered on the Numerawis server with descriptions and their
registered callables must produce structured results end to end.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from numerawis.server.app import get_server

NEW_TOOLS = (
    "autodiff_gradient",
    "autodiff_hessian",
    "autodiff_jacobian",
    "autodiff_jvp",
    "autodiff_vjp",
    "compare_numerical_methods",
)


def _tool_map() -> dict[str, dict[str, Any]]:
    """Return the server's registered tools keyed by name."""
    return {
        tool["name"]: tool for tool in get_server().list_tools()
    }


def _registered_function(name: str) -> Any:
    """Return the callable registered under a public tool name."""
    return get_server().registry.get(name).function


class TestRegistration:
    """New tools must be registered with meaningful descriptions."""

    def test_all_new_tools_registered(self) -> None:
        names = _tool_map().keys()
        for tool_name in NEW_TOOLS:
            assert tool_name in names

    def test_new_tools_have_descriptions(self) -> None:
        tools = _tool_map()
        for tool_name in NEW_TOOLS:
            description = tools[tool_name]["description"]
            assert description
            assert len(description) > 20


class TestDispatch:
    """Registered callables must work through the server boundary."""

    def test_autodiff_gradient_end_to_end(self) -> None:
        function = _registered_function("autodiff_gradient")
        outcome = function(
            expression="x**2", variables=["x"], point=[3.0],
        )
        assert outcome["status"] == "success"
        assert outcome["result"]["gradient"][0] == pytest.approx(6.0)

    def test_compare_numerical_methods_end_to_end(self) -> None:
        function = _registered_function("compare_numerical_methods")
        outcome = function(
            problem_type="derivative",
            expression="sin(x)",
            variable="x",
            point=1.0,
        )
        assert outcome["status"] == "success"
        assert outcome["result"]["agreement"] is True
        values = [
            entry["result"]
            for entry in outcome["result"]["methods"]
            if entry["status"] == "success"
        ]
        assert values
        assert all(
            value == pytest.approx(math.cos(1.0)) for value in values
        )

    def test_unknown_tool_still_absent(self) -> None:
        assert "autodiff_laplacian" not in _tool_map()
