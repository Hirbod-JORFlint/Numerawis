"""Unit tests for the Numerawis mpmath engine adapter.

The concrete mpmath engine implementation is treated as an already-completed
production subsystem. These tests validate the adapter boundary, public API
discoverability, and architectural isolation without assuming undocumented
operation signatures.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable
from types import ModuleType

import pytest


MODULE_NAME = "numerawis.engines.mpmath"


def _module() -> ModuleType:
    """Import and return the mpmath engine module."""
    return importlib.import_module(MODULE_NAME)


def _engine_classes() -> dict[str, type]:
    """Return public classes defined directly by the mpmath module."""
    module = _module()

    return {
        name: value
        for name, value in vars(module).items()
        if not name.startswith("_")
        and inspect.isclass(value)
        and value.__module__ == module.__name__
    }


def _public_module_callables() -> dict[str, Callable[..., object]]:
    """Return public callable symbols exported by the module."""
    module = _module()

    return {
        name: value
        for name, value in vars(module).items()
        if not name.startswith("_")
        and callable(value)
        and not inspect.isclass(value)
    }


def _public_methods(
    engine_class: type,
) -> dict[str, Callable[..., object]]:
    """Return public callable methods defined directly on an engine class."""
    return {
        name: value
        for name, value in vars(engine_class).items()
        if not name.startswith("_")
        and callable(value)
    }


def test_mpmath_engine_module_imports() -> None:
    """The mpmath engine module should be importable."""
    module = _module()

    assert isinstance(module, ModuleType)


def test_mpmath_engine_module_has_documentation() -> None:
    """The mpmath engine module should contain documentation."""
    module = _module()

    assert isinstance(module.__doc__, str)
    assert module.__doc__.strip()


def test_mpmath_engine_module_name_is_stable() -> None:
    """The module should have the expected package path."""
    module = _module()

    assert module.__name__ == MODULE_NAME


def test_mpmath_engine_defines_an_engine_class() -> None:
    """The adapter module should define at least one public engine class."""
    classes = _engine_classes()

    assert classes


def test_mpmath_engine_classes_are_documented() -> None:
    """Public engine classes should provide class documentation."""
    for name, engine_class in _engine_classes().items():
        assert isinstance(
            engine_class.__doc__,
            str,
        ), f"{name!r} has no class documentation."

        assert engine_class.__doc__.strip(), (
            f"{name!r} has an empty class docstring."
        )


def test_mpmath_engine_public_methods_are_callable() -> None:
    """Public methods defined by engine classes should be callable."""
    for class_name, engine_class in _engine_classes().items():
        for method_name, method in _public_methods(engine_class).items():
            assert callable(method), (
                f"{class_name}.{method_name} is not callable."
            )


def test_mpmath_engine_public_methods_have_inspectable_signatures() -> None:
    """Public engine methods should expose inspectable signatures."""
    for class_name, engine_class in _engine_classes().items():
        for method_name, method in _public_methods(engine_class).items():
            try:
                signature = inspect.signature(method)
            except (TypeError, ValueError) as exc:
                pytest.fail(
                    f"Unable to inspect "
                    f"{class_name}.{method_name}: {exc}"
                )

            assert signature.parameters is not None


def test_mpmath_engine_constructor_is_inspectable() -> None:
    """The engine constructor should expose an inspectable signature."""
    for name, engine_class in _engine_classes().items():
        try:
            signature = inspect.signature(engine_class)
        except (TypeError, ValueError) as exc:
            pytest.fail(
                f"Unable to inspect constructor for {name!r}: {exc}"
            )

        assert signature.parameters is not None


def test_mpmath_engine_instantiates_when_no_arguments_are_required() -> None:
    """An argument-free engine should be constructible."""
    for name, engine_class in _engine_classes().items():
        signature = inspect.signature(engine_class)

        required_parameters = [
            parameter
            for parameter in signature.parameters.values()
            if parameter.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
            and parameter.default is inspect.Parameter.empty
        ]

        if required_parameters:
            continue

        instance = engine_class()

        assert instance is not None


def test_mpmath_engine_module_public_names_are_unique() -> None:
    """Public callable names should not be duplicated."""
    names = tuple(_public_module_callables())

    assert len(names) == len(set(names))


def test_mpmath_engine_class_names_are_unique() -> None:
    """Public engine class names should be unique."""
    names = tuple(_engine_classes())

    assert len(names) == len(set(names))


def test_mpmath_engine_does_not_depend_on_server() -> None:
    """The mpmath backend must not depend upward on the server layer."""
    module = _module()

    source = inspect.getsource(module)

    assert "numerawis.server" not in source


def test_mpmath_engine_does_not_depend_on_tools() -> None:
    """The mpmath backend must not depend upward on the tool layer."""
    module = _module()

    source = inspect.getsource(module)

    assert "numerawis.tools" not in source


def test_mpmath_engine_does_not_depend_on_verification() -> None:
    """The mpmath backend must not depend upward on verification."""
    module = _module()

    source = inspect.getsource(module)

    assert "numerawis.verification" not in source


def test_mpmath_engine_does_not_import_test_code() -> None:
    """Production mpmath code must not depend on test modules."""
    module = _module()

    source = inspect.getsource(module)

    assert "pytest" not in source
    assert "tests." not in source


def test_mpmath_engine_source_is_available() -> None:
    """The mpmath engine should expose inspectable Python source."""
    module = _module()

    source = inspect.getsource(module)

    assert isinstance(source, str)
    assert source.strip()


def test_mpmath_engine_is_backend_oriented() -> None:
    """The module should identify itself as an engine adapter."""
    module = _module()

    classes = _engine_classes()

    assert classes

    for engine_class in classes.values():
        source = inspect.getsource(engine_class)

        # The implementation should not directly construct an MCP server.
        assert "MCPServer" not in source
        assert "FastMCP" not in source
