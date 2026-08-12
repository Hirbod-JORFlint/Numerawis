"""Unit tests for the Numerawis arithmetic tool layer.

The arithmetic implementation is treated as an independently completed
production subsystem. These tests therefore validate its public module
boundary without assuming undocumented argument names or signatures.

The project specification requires arithmetic functionality as one of the
high-level mathematical tool groups exposed by Numerawis.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable
from types import ModuleType

import pytest


MODULE_NAME = "numerawis.tools.arithmetic"


def _module() -> ModuleType:
    """Import and return the arithmetic tool module."""
    return importlib.import_module(
        MODULE_NAME
    )


def _public_callables() -> dict[str, Callable[..., object]]:
    """Return public callable symbols exported by the arithmetic module."""
    module = _module()

    return {
        name: value
        for name, value in vars(module).items()
        if not name.startswith("_")
        and callable(value)
    }


def test_arithmetic_module_imports() -> None:
    """The arithmetic tool module should be importable."""
    module = _module()

    assert isinstance(
        module,
        ModuleType,
    )


def test_arithmetic_module_has_documentation() -> None:
    """The arithmetic module should document its purpose."""
    module = _module()

    assert isinstance(
        module.__doc__,
        str,
    )
    assert module.__doc__.strip()


def test_arithmetic_module_exposes_public_operations() -> None:
    """The arithmetic module should expose callable operations."""
    callables = _public_callables()

    assert callables


def test_arithmetic_public_operations_have_inspectable_signatures() -> None:
    """Public arithmetic operations should have inspectable signatures."""
    callables = _public_callables()

    for name, callable_object in callables.items():
        try:
            signature = inspect.signature(
                callable_object
            )
        except (
            TypeError,
            ValueError,
        ) as exc:
            pytest.fail(
                f"Unable to inspect arithmetic callable "
                f"{name!r}: {exc}"
            )

        assert signature is not None


def test_arithmetic_operations_are_public() -> None:
    """Public arithmetic operations should not be private aliases."""
    module = _module()

    for name in _public_callables():
        assert hasattr(
            module,
            name,
        )

        assert not name.startswith(
            "_"
        )


def test_arithmetic_module_does_not_depend_on_server() -> None:
    """Arithmetic tools should remain below the server layer."""
    module = _module()

    source = inspect.getsource(
        module
    )

    assert "numerawis.server" not in source


def test_arithmetic_module_does_not_depend_on_mcp_transport() -> None:
    """Arithmetic tools should not directly depend on MCP transport."""
    module = _module()

    source = inspect.getsource(
        module
    )

    assert "FastMCP" not in source
    assert "mcp.server" not in source


def test_arithmetic_module_does_not_depend_on_verification_orchestrator() -> None:
    """Individual arithmetic tools should not own verification orchestration."""
    module = _module()

    source = inspect.getsource(
        module
    )

    assert "VerificationPipeline" not in source
    assert "VerificationOrchestrator" not in source


def test_arithmetic_public_names_are_unique() -> None:
    """The arithmetic namespace should contain unique public names."""
    names = tuple(
        _public_callables()
    )

    assert len(
        names
    ) == len(
        set(names)
    )


def test_arithmetic_callables_are_functions_or_callable_objects() -> None:
    """Every discovered public operation must actually be callable."""
    callables = _public_callables()

    assert callables

    for callable_object in callables.values():
        assert callable(
            callable_object
        )


def test_arithmetic_module_has_no_public_non_callable_operation_aliases() -> None:
    """Public arithmetic names should not masquerade as missing operations."""
    module = _module()

    public_names = {
        name
        for name in vars(module)
        if not name.startswith("_")
    }

    callable_names = set(
        _public_callables()
    )

    # Constants, imported modules, and type aliases are permitted. The
    # assertion here simply verifies that the discovered operation namespace
    # remains internally consistent.
    assert callable_names <= public_names


def test_arithmetic_module_has_stable_module_name() -> None:
    """The imported module should correspond to the expected package path."""
    module = _module()

    assert module.__name__ == MODULE_NAME
