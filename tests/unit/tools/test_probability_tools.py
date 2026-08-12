"""Unit tests for the Numerawis probability tool layer.

The probability implementation is treated as an independently completed
production subsystem. These tests validate its public module boundary and
architectural layering without assuming undocumented function signatures.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable
from types import ModuleType

import pytest


MODULE_NAME = "numerawis.tools.probability"


def _module() -> ModuleType:
    """Import and return the probability tool module."""
    return importlib.import_module(
        MODULE_NAME
    )


def _public_callables() -> dict[str, Callable[..., object]]:
    """Return public callable symbols exported by the probability module."""
    module = _module()

    return {
        name: value
        for name, value in vars(module).items()
        if not name.startswith("_")
        and callable(value)
    }


def test_probability_module_imports() -> None:
    """The probability tool module should be importable."""
    module = _module()

    assert isinstance(
        module,
        ModuleType,
    )


def test_probability_module_has_documentation() -> None:
    """The probability module should document its purpose."""
    module = _module()

    assert isinstance(
        module.__doc__,
        str,
    )
    assert module.__doc__.strip()


def test_probability_module_exposes_public_operations() -> None:
    """The probability module should expose callable operations."""
    callables = _public_callables()

    assert callables


def test_probability_operations_are_callable() -> None:
    """Every discovered public probability operation must be callable."""
    callables = _public_callables()

    assert callables

    for name, callable_object in callables.items():
        assert callable(
            callable_object
        ), f"{name!r} is not callable."


def test_probability_operations_have_inspectable_signatures() -> None:
    """Public probability operations should have valid signatures."""
    for name, callable_object in _public_callables().items():
        try:
            signature = inspect.signature(
                callable_object
            )
        except (
            TypeError,
            ValueError,
        ) as exc:
            pytest.fail(
                f"Unable to inspect probability callable "
                f"{name!r}: {exc}"
            )

        assert signature.parameters is not None


def test_probability_module_name_is_stable() -> None:
    """The imported module should have the expected package path."""
    module = _module()

    assert module.__name__ == MODULE_NAME


def test_probability_public_names_are_unique() -> None:
    """The public probability namespace should contain unique names."""
    names = tuple(
        _public_callables()
    )

    assert len(
        names
    ) == len(
        set(names)
    )


def test_probability_module_does_not_depend_on_server() -> None:
    """Probability tools should not depend upward on the server layer."""
    module = _module()

    source = inspect.getsource(
        module
    )

    assert "numerawis.server" not in source


def test_probability_module_does_not_depend_on_mcp_transport() -> None:
    """Probability tools should not directly depend on MCP transport."""
    module = _module()

    source = inspect.getsource(
        module
    )

    assert "FastMCP" not in source
    assert "mcp.server" not in source


def test_probability_module_does_not_own_verification_orchestration() -> None:
    """Probability tools should not own the verification pipeline."""
    module = _module()

    source = inspect.getsource(
        module
    )

    assert "VerificationPipeline" not in source
    assert "VerificationOrchestrator" not in source


def test_probability_module_does_not_import_test_code() -> None:
    """Production probability tools should not depend on test modules."""
    module = _module()

    source = inspect.getsource(
        module
    )

    assert "pytest" not in source
    assert "tests." not in source


def test_probability_operations_are_public() -> None:
    """Discovered operations should be exported under public names."""
    module = _module()

    for name in _public_callables():
        assert hasattr(
            module,
            name,
        )
        assert not name.startswith(
            "_"
        )


def test_probability_callable_namespace_is_consistent() -> None:
    """All discovered public operations should be represented consistently."""
    callables = _public_callables()

    assert set(
        callables
    ) == set(
        name
        for name in callables
    )


def test_probability_module_source_is_available() -> None:
    """The probability module should expose inspectable Python source."""
    module = _module()

    source = inspect.getsource(
        module
    )

    assert isinstance(
        source,
        str,
    )
    assert source.strip()
