"""Structural unit tests for the Numerawis mathematical tool layer.

These tests intentionally avoid assuming undocumented function signatures.
The tool subsystem is independently implemented, so the tests verify the
stable package-level contract required by the Numerawis architecture:

    MCP/server
        |
      tools
        |
     engines

The concrete behavior of individual operations can be tested separately once
their exact public signatures are part of the inspected project interface.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable
from types import ModuleType

import pytest

TOOL_MODULES: tuple[str, ...] = (
    "arithmetic",
    "analysis",
    "symbolic",
    "equations",
    "calculus",
    "linear_algebra",
    "probability",
    "statistics",
    "optimization",
    "differential_equations",
    "number_theory",
    "combinatorics",
    "geometry",
    "simulation",
    "logic",
    "visualization",
    "numerical_analysis",
    "verification",
)


EXPECTED_OPERATIONS: tuple[str, ...] = (
    "solve_equation",
    "differentiate",
    "integrate",
    "eigenvalues",
    "sample_distribution",
    "optimize",
    "solve_ode",
    "check_sat",
    "verify_claim",
    "analyze_expression",
)


def _load_tool_module(
    module_name: str,
) -> ModuleType:
    """Import a Numerawis tool module."""
    return importlib.import_module(
        f"numerawis.tools.{module_name}"
    )


def _public_callables(
    module: ModuleType,
) -> dict[str, Callable[..., object]]:
    """Return public callable attributes from a module."""
    return {
        name: value
        for name, value in vars(
            module
        ).items()
        if not name.startswith("_")
        and callable(value)
    }


@pytest.mark.parametrize(
    "module_name",
    TOOL_MODULES,
)
def test_required_tool_module_imports(
    module_name: str,
) -> None:
    """Every required mathematical tool module should import successfully."""
    module = _load_tool_module(
        module_name
    )

    assert isinstance(
        module,
        ModuleType,
    )


@pytest.mark.parametrize(
    "module_name",
    TOOL_MODULES,
)
def test_tool_module_has_documentation(
    module_name: str,
) -> None:
    """Each tool module should provide module-level documentation."""
    module = _load_tool_module(
        module_name
    )

    assert isinstance(
        module.__doc__,
        str,
    )
    assert module.__doc__.strip()


@pytest.mark.parametrize(
    "module_name",
    TOOL_MODULES,
)
def test_tool_module_exposes_public_callable(
    module_name: str,
) -> None:
    """Each tool module should expose at least one public callable."""
    module = _load_tool_module(
        module_name
    )

    callables = _public_callables(
        module
    )

    assert callables, (
        f"{module_name} exposes no public callable."
    )


@pytest.mark.parametrize(
    "module_name",
    TOOL_MODULES,
)
def test_public_tool_callables_are_functions_or_classes(
    module_name: str,
) -> None:
    """Public tool symbols should have inspectable callable signatures."""
    module = _load_tool_module(
        module_name
    )

    callables = _public_callables(
        module
    )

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
                f"Public callable {module_name}.{name} "
                f"has no inspectable signature: {exc}"
            )


@pytest.mark.parametrize(
    "operation",
    EXPECTED_OPERATIONS,
)
def test_representative_operation_is_discoverable(
    operation: str,
) -> None:
    """Representative high-level Numerawis operations should be discoverable."""
    found = False

    for module_name in TOOL_MODULES:
        module = _load_tool_module(
            module_name
        )

        if callable(
            getattr(
                module,
                operation,
                None,
            )
        ):
            found = True
            break

    assert found, (
        f"Required representative operation {operation!r} "
        "was not found in the tool layer."
    )


def test_tool_package_is_importable() -> None:
    """The top-level tools package should import successfully."""
    package = importlib.import_module(
        "numerawis.tools"
    )

    assert isinstance(
        package,
        ModuleType,
    )


def test_tool_package_has_documentation() -> None:
    """The top-level tools package should describe its purpose."""
    package = importlib.import_module(
        "numerawis.tools"
    )

    assert isinstance(
        package.__doc__,
        str,
    )
    assert package.__doc__.strip()


def test_tool_package_exports_public_symbols() -> None:
    """The tools package should expose a non-empty public API."""
    package = importlib.import_module(
        "numerawis.tools"
    )

    public_symbols = [
        name
        for name in vars(
            package
        )
        if not name.startswith("_")
    ]

    assert public_symbols


def test_tool_modules_do_not_import_server_as_a_required_dependency() -> None:
    """Tool modules should remain below the MCP/server layer."""
    for module_name in TOOL_MODULES:
        module = _load_tool_module(
            module_name
        )

        source = inspect.getsource(
            module
        )

        assert "numerawis.server" not in source, (
            f"Tool module {module_name!r} directly depends on "
            "the server layer."
        )


def test_tool_modules_do_not_import_mcp_transport_directly() -> None:
    """Mathematical tools should not couple themselves to MCP transport."""
    for module_name in TOOL_MODULES:
        module = _load_tool_module(
            module_name
        )

        source = inspect.getsource(
            module
        )

        assert "mcp.server" not in source
        assert "FastMCP" not in source


def test_tool_layer_preserves_high_level_architecture() -> None:
    """The representative operations reflect the intended tool abstraction."""
    discovered: set[str] = set()

    for module_name in TOOL_MODULES:
        module = _load_tool_module(
            module_name
        )

        discovered.update(
            name
            for name in EXPECTED_OPERATIONS
            if callable(
                getattr(
                    module,
                    name,
                    None,
                )
            )
        )

    assert {
        "solve_equation",
        "differentiate",
        "integrate",
        "eigenvalues",
        "sample_distribution",
        "optimize",
        "solve_ode",
        "check_sat",
    }.issubset(
        discovered
    )
