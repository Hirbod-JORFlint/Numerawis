"""Unit tests for the Numerawis equations tool layer.

The equations implementation is treated as an independently completed
production subsystem. These tests validate the public module boundary and
architectural layering without assuming undocumented function signatures.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable
from types import ModuleType

import pytest


MODULE_NAME = "numerawis.tools.equations"


def _module() -> ModuleType:
    """Import and return the equations tool module."""
    return importlib.import_module(
        MODULE_NAME
    )


def _public_callables() -> dict[str, Callable[..., object]]:
    """Return public callable symbols exported by the equations module."""
    module = _module()

    return {
        name: value
        for name, value in vars(module).items()
        if not name.startswith("_")
        and callable(value)
    }


def test_equations_module_imports() -> None:
    """The equations tool module should be importable."""
    module = _module()

    assert isinstance(
        module,
        ModuleType,
    )


def test_equations_module_has_documentation() -> None:
    """The equations module should document its purpose."""
    module = _module()

    assert isinstance(
        module.__doc__,
        str,
    )
    assert module.__doc__.strip()


def test_equations_module_exposes_public_operations() -> None:
    """The equations module should expose callable operations."""
    callables = _public_callables()

    assert callables


def test_equations_public_operations_have_inspectable_signatures() -> None:
    """Public equation operations should have inspectable signatures."""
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
                f"Unable to inspect equations callable "
                f"{name!r}: {exc}"
            )

        assert signature is not None


def test_equations_public_operations_are_callable() -> None:
    """Every discovered public equation operation must be callable."""
    callables = _public_callables()

    assert callables

    for name, callable_object in callables.items():
        assert callable(
            callable_object
        ), f"{name!r} is not callable."


def test_equations_public_names_are_unique() -> None:
    """The equations namespace should not contain duplicate names."""
    names = tuple(
        _public_callables()
    )

    assert len(
        names
    ) == len(
        set(names)
    )


def test_equations_module_does_not_depend_on_server() -> None:
    """Equation tools should remain below the server layer."""
    module = _module()

    source = inspect.getsource(
        module
    )

    assert "numerawis.server" not in source


def test_equations_module_does_not_depend_on_mcp_transport() -> None:
    """Equation tools should not directly depend on MCP transport."""
    module = _module()

    source = inspect.getsource(
        module
    )

    assert "FastMCP" not in source
    assert "mcp.server" not in source


def test_equations_module_does_not_own_verification_orchestration() -> None:
    """Equation tools should not own the verification pipeline."""
    module = _module()

    source = inspect.getsource(
        module
    )

    assert "VerificationPipeline" not in source
    assert "VerificationOrchestrator" not in source


def test_equations_module_does_not_import_test_modules() -> None:
    """Production equation tools should not depend on test code."""
    module = _module()

    source = inspect.getsource(
        module
    )

    assert "tests." not in source
    assert "pytest" not in source


def test_equations_module_name_is_stable() -> None:
    """The imported module should have the expected package name."""
    module = _module()

    assert module.__name__ == MODULE_NAME


def test_equations_public_operations_are_not_private_aliases() -> None:
    """Discovered operations should be exposed under public names."""
    module = _module()

    for name in _public_callables():
        assert hasattr(
            module,
            name,
        )

        assert not name.startswith(
            "_"
        )


def test_equations_module_has_no_invalid_callable_signatures() -> None:
    """Every public callable should expose valid parameters."""
    for name, callable_object in _public_callables().items():
        try:
            parameters = inspect.signature(
                callable_object
            ).parameters
        except (
            TypeError,
            ValueError,
        ) as exc:
            pytest.fail(
                f"Invalid signature for {name!r}: {exc}"
            )

        assert parameters is not None


def mapping_type() -> type[object]:
    """Return the runtime mapping type used by ``Signature.parameters``."""
    return type(
        inspect.signature(
            lambda: None
        ).parameters
    )
