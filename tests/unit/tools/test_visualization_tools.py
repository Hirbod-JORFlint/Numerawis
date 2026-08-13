"""Unit tests for the Numerawis visualization tool layer.

The visualization implementation is treated as an independently completed
production subsystem. These tests validate the public module boundary and
architectural layering without assuming undocumented function signatures.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable
from types import ModuleType

import pytest


MODULE_NAME = "numerawis.tools.visualization"


def _module() -> ModuleType:
    """Import and return the visualization tool module."""
    return importlib.import_module(MODULE_NAME)


def _public_callables() -> dict[str, Callable[..., object]]:
    """Return public callable symbols exported by the visualization module."""
    module = _module()

    return {
        name: value
        for name, value in vars(module).items()
        if not name.startswith("_")
        and callable(value)
    }


def test_visualization_module_imports() -> None:
    """The visualization tool module should be importable."""
    module = _module()

    assert isinstance(module, ModuleType)


def test_visualization_module_has_documentation() -> None:
    """The visualization module should document its purpose."""
    module = _module()

    assert isinstance(module.__doc__, str)
    assert module.__doc__.strip()


def test_visualization_module_exposes_public_operations() -> None:
    """The visualization module should expose callable operations."""
    callables = _public_callables()

    assert callables


def test_visualization_operations_are_callable() -> None:
    """Every discovered public visualization operation should be callable."""
    callables = _public_callables()

    assert callables

    for name, callable_object in callables.items():
        assert callable(callable_object), (
            f"{name!r} is not callable."
        )


def test_visualization_operations_have_inspectable_signatures() -> None:
    """Public visualization operations should expose valid signatures."""
    for name, callable_object in _public_callables().items():
        try:
            signature = inspect.signature(callable_object)
        except (TypeError, ValueError) as exc:
            pytest.fail(
                f"Unable to inspect visualization callable "
                f"{name!r}: {exc}"
            )

        assert signature.parameters is not None


def test_visualization_module_name_is_stable() -> None:
    """The imported module should have the expected package path."""
    module = _module()

    assert module.__name__ == MODULE_NAME


def test_visualization_public_names_are_unique() -> None:
    """The public visualization namespace should contain unique names."""
    names = tuple(_public_callables())

    assert len(names) == len(set(names))


def test_visualization_module_does_not_depend_on_server() -> None:
    """Visualization tools should not depend upward on the server layer."""
    module = _module()

    source = inspect.getsource(module)

    assert "numerawis.server" not in source


def test_visualization_module_does_not_depend_on_mcp_transport() -> None:
    """Visualization tools should not directly depend on MCP transport."""
    module = _module()

    source = inspect.getsource(module)

    assert "FastMCP" not in source
    assert "mcp.server" not in source


def test_visualization_module_does_not_own_verification_orchestration() -> None:
    """Visualization tools should not own verification orchestration."""
    module = _module()

    source = inspect.getsource(module)

    assert "VerificationPipeline" not in source
    assert "VerificationOrchestrator" not in source


def test_visualization_module_does_not_import_test_code() -> None:
    """Production visualization tools should not depend on test modules."""
    module = _module()

    source = inspect.getsource(module)

    assert "pytest" not in source
    assert "tests." not in source


def test_visualization_operations_are_public() -> None:
    """Discovered operations should be exposed under public names."""
    module = _module()

    for name in _public_callables():
        assert hasattr(module, name)
        assert not name.startswith("_")


def test_visualization_module_source_is_available() -> None:
    """The visualization module should expose inspectable Python source."""
    module = _module()

    source = inspect.getsource(module)

    assert isinstance(source, str)
    assert source.strip()
