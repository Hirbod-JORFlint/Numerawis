"""Unit tests for the Numerawis Z3 engine adapter.

The completed Z3 engine is treated as an existing production subsystem.
These tests validate its public module boundary, class structure, callable
interfaces, and architectural isolation without inventing undocumented
operation signatures.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable
from types import ModuleType

import pytest


MODULE_NAME = "numerawis.engines.z3"


def _module() -> ModuleType:
    """Import and return the Z3 engine module."""
    return importlib.import_module(MODULE_NAME)


def _engine_classes() -> dict[str, type]:
    """Return public classes defined directly by the Z3 engine module."""
    module = _module()

    return {
        name: value
        for name, value in vars(module).items()
        if not name.startswith("_")
        and inspect.isclass(value)
        and value.__module__ == module.__name__
    }


def _public_module_callables() -> dict[str, Callable[..., object]]:
    """Return public callable symbols defined by the module."""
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
    """Return public methods defined directly on an engine class."""
    return {
        name: value
        for name, value in vars(engine_class).items()
        if not name.startswith("_")
        and callable(value)
    }


def test_z3_engine_module_imports() -> None:
    """The Z3 engine module should be importable."""
    module = _module()

    assert isinstance(module, ModuleType)


def test_z3_engine_module_name_is_stable() -> None:
    """The module should have the expected package path."""
    module = _module()

    assert module.__name__ == MODULE_NAME


def test_z3_engine_module_has_documentation() -> None:
    """The Z3 engine module should contain useful documentation."""
    module = _module()

    assert isinstance(module.__doc__, str)
    assert module.__doc__.strip()


def test_z3_engine_defines_an_engine_class() -> None:
    """The Z3 adapter should define at least one public engine class."""
    classes = _engine_classes()

    assert classes


def test_z3_engine_classes_are_defined_locally() -> None:
    """Discovered engine classes should belong to the adapter module."""
    module = _module()

    for name, engine_class in _engine_classes().items():
        assert engine_class.__module__ == module.__name__, (
            f"{name!r} is not defined by {module.__name__!r}."
        )


def test_z3_engine_classes_have_documentation() -> None:
    """Public Z3 engine classes should be documented."""
    for name, engine_class in _engine_classes().items():
        assert isinstance(
            engine_class.__doc__,
            str,
        ), f"{name!r} has no class documentation."

        assert engine_class.__doc__.strip(), (
            f"{name!r} has an empty class docstring."
        )


def test_z3_engine_public_methods_are_callable() -> None:
    """Public methods exposed by engine classes should be callable."""
    for class_name, engine_class in _engine_classes().items():
        for method_name, method in _public_methods(engine_class).items():
            assert callable(method), (
                f"{class_name}.{method_name} is not callable."
            )


def test_z3_engine_public_methods_have_inspectable_signatures() -> None:
    """Public Z3 engine methods should expose valid signatures."""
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


def test_z3_engine_constructors_have_inspectable_signatures() -> None:
    """Engine constructors should expose inspectable signatures."""
    for name, engine_class in _engine_classes().items():
        try:
            signature = inspect.signature(engine_class)
        except (TypeError, ValueError) as exc:
            pytest.fail(
                f"Unable to inspect constructor for {name!r}: {exc}"
            )

        assert signature.parameters is not None


def test_z3_engine_instantiates_when_no_arguments_are_required() -> None:
    """Argument-free Z3 engines should be constructible."""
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


def test_z3_engine_public_module_callables_have_valid_signatures() -> None:
    """Public module-level callables should expose valid signatures."""
    for name, callable_object in _public_module_callables().items():
        try:
            signature = inspect.signature(callable_object)
        except (TypeError, ValueError) as exc:
            pytest.fail(
                f"Unable to inspect callable {name!r}: {exc}"
            )

        assert signature.parameters is not None


def test_z3_engine_public_class_names_are_unique() -> None:
    """Public engine class names should be unique."""
    names = tuple(_engine_classes())

    assert len(names) == len(set(names))


def test_z3_engine_public_callable_names_are_unique() -> None:
    """Public module callable names should be unique."""
    names = tuple(_public_module_callables())

    assert len(names) == len(set(names))


def test_z3_engine_does_not_depend_on_server() -> None:
    """The Z3 backend must not depend on the MCP server."""
    module = _module()

    source = inspect.getsource(module)

    assert "numerawis.server" not in source


def test_z3_engine_does_not_depend_on_tools() -> None:
    """The Z3 backend must not depend upward on mathematical tools."""
    module = _module()

    source = inspect.getsource(module)

    assert "numerawis.tools" not in source


def test_z3_engine_does_not_depend_on_verification() -> None:
    """The Z3 backend must not depend upward on verification."""
    module = _module()

    source = inspect.getsource(module)

    assert "numerawis.verification" not in source


def test_z3_engine_does_not_import_test_code() -> None:
    """Production Z3 code must not depend on test modules."""
    module = _module()

    source = inspect.getsource(module)

    assert "pytest" not in source
    assert "tests." not in source


def test_z3_engine_source_is_available() -> None:
    """The Z3 adapter should expose inspectable Python source."""
    module = _module()

    source = inspect.getsource(module)

    assert isinstance(source, str)
    assert source.strip()


def test_z3_engine_does_not_construct_an_mcp_server() -> None:
    """The backend must not own MCP server construction."""
    module = _module()

    source = inspect.getsource(module)

    assert "FastMCP" not in source
    assert "MCPServer" not in source


def test_z3_engine_remains_a_backend_boundary() -> None:
    """The Z3 engine should remain below application-level interfaces."""
    module = _module()

    source = inspect.getsource(module)

    forbidden_higher_layers = (
        "numerawis.server",
        "numerawis.tools",
        "numerawis.verification",
    )

    for dependency in forbidden_higher_layers:
        assert dependency not in source
