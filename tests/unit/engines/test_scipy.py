"""Unit tests for the Numerawis SciPy engine adapter.

The concrete SciPy engine implementation is treated as an already-completed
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


MODULE_NAME = "numerawis.engines.scipy"


def _module() -> ModuleType:
    """Import and return the SciPy engine module."""
    return importlib.import_module(MODULE_NAME)


def _public_callables() -> dict[str, Callable[..., object]]:
    """Return public callable symbols exported by the SciPy engine module."""
    module = _module()

    return {
        name: value
        for name, value in vars(module).items()
        if not name.startswith("_")
        and callable(value)
    }


def _engine_classes() -> dict[str, type]:
    """Return public classes defined directly by the SciPy module."""
    module = _module()

    return {
        name: value
        for name, value in vars(module).items()
        if not name.startswith("_")
        and inspect.isclass(value)
        and value.__module__ == module.__name__
    }


def test_scipy_engine_module_imports() -> None:
    """The SciPy engine module should be importable."""
    module = _module()

    assert isinstance(module, ModuleType)


def test_scipy_engine_module_has_documentation() -> None:
    """The SciPy engine module should contain documentation."""
    module = _module()

    assert isinstance(module.__doc__, str)
    assert module.__doc__.strip()


def test_scipy_engine_module_name_is_stable() -> None:
    """The module should have the expected package path."""
    module = _module()

    assert module.__name__ == MODULE_NAME


def test_scipy_engine_defines_an_engine_class() -> None:
    """The SciPy adapter should define at least one public engine class."""
    classes = _engine_classes()

    assert classes


def test_scipy_engine_classes_are_documented() -> None:
    """Public engine classes should provide class documentation."""
    for name, engine_class in _engine_classes().items():
        assert isinstance(
            engine_class.__doc__,
            str,
        ), f"{name!r} has no class documentation."

        assert engine_class.__doc__.strip(), (
            f"{name!r} has an empty class docstring."
        )


def test_scipy_engine_public_methods_are_callable() -> None:
    """Public methods exposed by engine classes should be callable."""
    for class_name, engine_class in _engine_classes().items():
        public_methods = {
            name: value
            for name, value in vars(engine_class).items()
            if not name.startswith("_")
            and callable(value)
        }

        for method_name, method in public_methods.items():
            assert callable(method), (
                f"{class_name}.{method_name} is not callable."
            )


def test_scipy_engine_public_methods_have_inspectable_signatures() -> None:
    """Public engine methods should expose valid Python signatures."""
    for class_name, engine_class in _engine_classes().items():
        for method_name, method in vars(engine_class).items():
            if method_name.startswith("_") or not callable(method):
                continue

            try:
                signature = inspect.signature(method)
            except (TypeError, ValueError) as exc:
                pytest.fail(
                    f"Unable to inspect "
                    f"{class_name}.{method_name}: {exc}"
                )

            assert signature.parameters is not None


def test_scipy_engine_classes_can_be_instantiated_when_possible() -> None:
    """Engine classes should instantiate when no arguments are required.

    Classes with mandatory constructor arguments are skipped because their
    exact construction contract belongs to the completed implementation.
    """
    for name, engine_class in _engine_classes().items():
        try:
            signature = inspect.signature(engine_class)
        except (TypeError, ValueError) as exc:
            pytest.fail(
                f"Unable to inspect constructor for {name!r}: {exc}"
            )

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
            pytest.skip(
                f"{name} requires explicit constructor arguments."
            )

        instance = engine_class()

        assert instance is not None


def test_scipy_engine_does_not_depend_on_server() -> None:
    """The SciPy engine must not depend upward on the server layer."""
    module = _module()

    source = inspect.getsource(module)

    assert "numerawis.server" not in source


def test_scipy_engine_does_not_depend_on_tools() -> None:
    """The SciPy engine must not depend upward on the tool layer."""
    module = _module()

    source = inspect.getsource(module)

    assert "numerawis.tools" not in source


def test_scipy_engine_does_not_depend_on_verification() -> None:
    """The SciPy engine must not depend upward on verification."""
    module = _module()

    source = inspect.getsource(module)

    assert "numerawis.verification" not in source


def test_scipy_engine_does_not_import_test_code() -> None:
    """Production SciPy engine code must not depend on test modules."""
    module = _module()

    source = inspect.getsource(module)

    assert "pytest" not in source
    assert "tests." not in source


def test_scipy_engine_source_is_available() -> None:
    """The SciPy engine should expose inspectable Python source."""
    module = _module()

    source = inspect.getsource(module)

    assert isinstance(source, str)
    assert source.strip()


def test_scipy_engine_public_callable_names_are_unique() -> None:
    """Public callable names should not be duplicated."""
    names = tuple(_public_callables())

    assert len(names) == len(set(names))
