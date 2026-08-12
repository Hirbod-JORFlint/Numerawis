"""Unit tests for the Numerawis calculus tool layer.

The calculus tools are already implemented independently of this test suite.
These tests verify the public module boundary and the availability of the
calculus operations required by the Numerawis architecture without assuming
undocumented argument names or call conventions.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable
from types import ModuleType

import pytest


MODULE_NAME = "numerawis.tools.calculus"


EXPECTED_OPERATIONS: tuple[str, ...] = (
    "differentiate",
    "integrate",
    "limit",
    "series",
)


def _module() -> ModuleType:
    """Import and return the calculus tool module."""
    return importlib.import_module(
        MODULE_NAME
    )


def _public_callables() -> dict[str, Callable[..., object]]:
    """Return public callable symbols from the calculus tool module."""
    module = _module()

    return {
        name: value
        for name, value in vars(module).items()
        if not name.startswith("_")
        and callable(value)
    }


def test_calculus_module_imports() -> None:
    """The calculus tool module should be importable."""
    module = _module()

    assert isinstance(
        module,
        ModuleType,
    )


def test_calculus_module_has_documentation() -> None:
    """The calculus module should document its purpose."""
    module = _module()

    assert isinstance(
        module.__doc__,
        str,
    )
    assert module.__doc__.strip()


def test_calculus_module_exposes_public_callables() -> None:
    """The calculus module should expose mathematical operations."""
    callables = _public_callables()

    assert callables


@pytest.mark.parametrize(
    "operation",
    EXPECTED_OPERATIONS,
)
def test_expected_calculus_operation_is_available(
    operation: str,
) -> None:
    """Required calculus operations should be publicly discoverable."""
    callables = _public_callables()

    assert operation in callables, (
        f"Expected calculus operation {operation!r} "
        "is not publicly exposed."
    )


def test_calculus_callables_have_inspectable_signatures() -> None:
    """Public calculus operations should have inspectable signatures."""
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
                f"Unable to inspect calculus callable "
                f"{name!r}: {exc}"
            )


def test_calculus_module_does_not_depend_on_server() -> None:
    """Calculus tools should remain below the MCP server layer."""
    module = _module()

    source = inspect.getsource(
        module
    )

    assert "numerawis.server" not in source


def test_calculus_module_does_not_depend_on_mcp_transport() -> None:
    """Calculus tools should not directly depend on MCP transport."""
    module = _module()

    source = inspect.getsource(
        module
    )

    assert "FastMCP" not in source
    assert "mcp.server" not in source


def test_calculus_operations_have_unique_public_names() -> None:
    """The calculus module should not expose duplicate operation names."""
    names = tuple(
        _public_callables()
    )

    assert len(
        names
    ) == len(
        set(names)
    )


def test_calculus_expected_operations_are_callable() -> None:
    """Every required calculus operation must actually be callable."""
    callables = _public_callables()

    for operation in EXPECTED_OPERATIONS:
        assert callable(
            callables[operation]
        )


def test_calculus_operations_are_not_private_aliases() -> None:
    """Required operations should be exposed under their public names."""
    module = _module()

    for operation in EXPECTED_OPERATIONS:
        assert hasattr(
            module,
            operation,
        )

        assert not operation.startswith(
            "_"
        )
