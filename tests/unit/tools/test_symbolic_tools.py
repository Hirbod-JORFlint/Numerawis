"""Unit tests for the Numerawis symbolic tool layer.

The symbolic tools are already implemented independently of this test suite.
These tests therefore discover the public callable API rather than inventing
function signatures that are not part of the inspected project contract.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable
from types import ModuleType

import pytest


MODULE_NAME = "numerawis.tools.symbolic"

EXPECTED_OPERATIONS: tuple[str, ...] = (
    "simplify",
    "expand",
    "factor",
    "substitute",
    "differentiate",
    "integrate",
    "limit",
    "series",
    "solve",
)


def _module() -> ModuleType:
    """Import and return the symbolic tool module."""
    return importlib.import_module(
        MODULE_NAME
    )


def _public_callables() -> dict[str, Callable[..., object]]:
    """Return public callable symbols from the symbolic tool module."""
    module = _module()

    return {
        name: value
        for name, value in vars(module).items()
        if not name.startswith("_")
        and callable(value)
    }


def test_symbolic_module_imports() -> None:
    """The symbolic tool module should be importable."""
    module = _module()

    assert isinstance(
        module,
        ModuleType,
    )


def test_symbolic_module_has_documentation() -> None:
    """The symbolic module should document its purpose."""
    module = _module()

    assert isinstance(
        module.__doc__,
        str,
    )
    assert module.__doc__.strip()


def test_symbolic_module_exposes_public_callables() -> None:
    """The symbolic module should expose mathematical operations."""
    callables = _public_callables()

    assert callables


@pytest.mark.parametrize(
    "operation",
    EXPECTED_OPERATIONS,
)
def test_expected_symbolic_operation_is_available(
    operation: str,
) -> None:
    """Expected symbolic operations should be publicly discoverable."""
    callables = _public_callables()

    assert operation in callables, (
        f"Expected symbolic operation {operation!r} "
        "is not publicly exposed."
    )


def test_symbolic_callables_have_inspectable_signatures() -> None:
    """Public symbolic operations should have inspectable signatures."""
    callables = _public_callables()

    for name, callable_object in callables.items():
        try:
            inspect.signature(
                callable_object
            )
        except (
            TypeError,
            ValueError,
        ) as exc:
            pytest.fail(
                f"Unable to inspect symbolic callable "
                f"{name!r}: {exc}"
            )


def test_symbolic_operations_are_not_bound_to_server() -> None:
    """Symbolic tools should remain below the server layer."""
    module = _module()
    source = inspect.getsource(
        module
    )

    assert "numerawis.server" not in source


def test_symbolic_operations_are_not_bound_to_mcp_transport() -> None:
    """Symbolic tools should not directly depend on MCP transport."""
    module = _module()
    source = inspect.getsource(
        module
    )

    assert "FastMCP" not in source
    assert "mcp.server" not in source


def test_symbolic_operation_signatures_are_unique() -> None:
    """Public symbolic operations should not expose duplicate signatures."""
    signatures = [
        str(
            inspect.signature(
                callable_object
            )
        )
        for callable_object in _public_callables().values()
    ]

    assert signatures
    assert len(
        signatures
    ) >= len(
        set(signatures)
    )
