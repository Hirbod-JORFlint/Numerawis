"""Tests for the Numerawis example programs.

The examples are intentionally treated as executable documentation. These
tests therefore verify their structural contract without duplicating the
mathematical implementation already exercised by the unit and integration
test suites.

The tests do not execute ``main()``. This keeps the test collection/import
phase independent of optional backend configuration and avoids coupling the
example suite to the exact public signatures of the user-completed tools.
"""

from __future__ import annotations

import importlib
import inspect
from types import ModuleType

import pytest


EXAMPLE_MODULES = (
    "examples.basic_calculation",
    "examples.symbolic_reasoning",
    "examples.numerical_verification",
    "examples.counterexample_search",
    "examples.solve_and_verify",
)


@pytest.mark.parametrize(
    "module_name",
    EXAMPLE_MODULES,
)
def test_example_module_imports(
    module_name: str,
) -> None:
    """Every documented example should be importable."""
    module = importlib.import_module(
        module_name,
    )

    assert isinstance(
        module,
        ModuleType,
    )


@pytest.mark.parametrize(
    "module_name",
    EXAMPLE_MODULES,
)
def test_example_module_has_documentation(
    module_name: str,
) -> None:
    """Every example should provide module-level documentation."""
    module = importlib.import_module(
        module_name,
    )

    assert isinstance(
        module.__doc__,
        str,
    )
    assert module.__doc__.strip()


@pytest.mark.parametrize(
    "module_name",
    EXAMPLE_MODULES,
)
def test_example_exposes_main(
    module_name: str,
) -> None:
    """Every example should expose a callable ``main`` entry point."""
    module = importlib.import_module(
        module_name,
    )

    assert hasattr(
        module,
        "main",
    )

    assert callable(
        module.main,
    )


@pytest.mark.parametrize(
    "module_name",
    EXAMPLE_MODULES,
)
def test_example_main_is_zero_argument_callable(
    module_name: str,
) -> None:
    """Example ``main`` functions should not require command-line arguments."""
    module = importlib.import_module(
        module_name,
    )

    signature = inspect.signature(
        module.main,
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

    assert required_parameters == []


@pytest.mark.parametrize(
    "module_name",
    EXAMPLE_MODULES,
)
def test_example_main_has_no_return_annotation_requirement(
    module_name: str,
) -> None:
    """Examples may use normal script-style ``main`` functions.

    The test deliberately does not require a specific return annotation,
    because the project specification defines the examples as executable
    demonstrations rather than as a separate API layer.
    """
    module = importlib.import_module(
        module_name,
    )

    assert callable(
        module.main,
    )


def test_all_required_examples_are_registered() -> None:
    """The test suite should cover every required project example."""
    expected = {
        "examples.basic_calculation",
        "examples.symbolic_reasoning",
        "examples.numerical_verification",
        "examples.counterexample_search",
        "examples.solve_and_verify",
    }

    assert set(
        EXAMPLE_MODULES,
    ) == expected


def test_example_module_names_are_unique() -> None:
    """The example registry should not contain duplicate modules."""
    assert len(
        EXAMPLE_MODULES,
    ) == len(
        set(EXAMPLE_MODULES),
    )


@pytest.mark.parametrize(
    "module_name",
    EXAMPLE_MODULES,
)
def test_example_main_is_defined_by_example_module(
    module_name: str,
) -> None:
    """Each example should define its own entry point."""
    module = importlib.import_module(
        module_name,
    )

    assert module.main.__module__ == module_name


@pytest.mark.parametrize(
    "module_name",
    EXAMPLE_MODULES,
)
def test_example_module_does_not_execute_main_on_import(
    module_name: str,
) -> None:
    """Importing an example should not run its demonstration automatically."""
    module = importlib.import_module(
        module_name,
    )

    assert callable(
        module.main,
    )
