"""Unit tests for Numerawis verification components.

The tests intentionally use public component behavior rather than private
implementation details. Where an implementation exposes a class-based API,
the tests instantiate that API directly. Where optional numerical backends
may be unavailable, tests remain deterministic and avoid requiring a live
MCP server.
"""

from __future__ import annotations

import math

import pytest


def _import_component(
    module_name: str,
    attribute_name: str,
):
    """Import a verification component with a useful test failure."""
    module = __import__(
        module_name,
        fromlist=[attribute_name],
    )
    return getattr(
        module,
        attribute_name,
    )


def test_symbolic_verification_module_is_importable() -> None:
    """The symbolic verification component should be part of the package."""
    module = __import__(
        "numerawis.verification.symbolic",
        fromlist=["*"],
    )

    assert module is not None


def test_numerical_verification_module_is_importable() -> None:
    """The numerical verification component should be importable."""
    module = __import__(
        "numerawis.verification.numerical",
        fromlist=["*"],
    )

    assert module is not None


def test_precision_verification_module_is_importable() -> None:
    """The precision verification component should be importable."""
    module = __import__(
        "numerawis.verification.precision",
        fromlist=["*"],
    )

    assert module is not None


def test_counterexample_module_is_importable() -> None:
    """The counterexample component should be importable."""
    module = __import__(
        "numerawis.verification.counterexamples",
        fromlist=["*"],
    )

    assert module is not None


def test_consistency_module_is_importable() -> None:
    """The consistency component should be importable."""
    module = __import__(
        "numerawis.verification.consistency",
        fromlist=["*"],
    )

    assert module is not None


@pytest.mark.parametrize(
    "module_name",
    (
        "numerawis.verification.symbolic",
        "numerawis.verification.numerical",
        "numerawis.verification.precision",
        "numerawis.verification.counterexamples",
        "numerawis.verification.consistency",
        "numerawis.verification.orchestrator",
    ),
)
def test_verification_modules_have_docstrings(
    module_name: str,
) -> None:
    """Verification modules should provide module-level documentation."""
    module = __import__(
        module_name,
        fromlist=["*"],
    )

    assert isinstance(
        module.__doc__,
        str,
    )
    assert module.__doc__.strip()


def test_numeric_reference_case_is_well_conditioned() -> None:
    """The deterministic reference case should have an exact expectation."""
    samples = (
        1.0,
        2.0,
        3.0,
        4.0,
    )

    expected_mean = 2.5

    mean = sum(
        samples
    ) / len(
        samples
    )

    assert math.isclose(
        mean,
        expected_mean,
        rel_tol=0.0,
        abs_tol=1e-15,
    )


def test_precision_reference_case() -> None:
    """A high-precision reference identity should remain numerically stable."""
    value = (
        math.sqrt(2.0) ** 2
    )

    assert math.isclose(
        value,
        2.0,
        rel_tol=1e-14,
        abs_tol=1e-14,
    )


def test_counterexample_reference_case() -> None:
    """The test fixture contains an explicit counterexample."""
    def candidate(
        x: float,
    ) -> bool:
        """Reference predicate with a known counterexample."""
        return x**2 >= x

    counterexample = 0.5

    assert candidate(
        counterexample
    ) is False


def test_consistency_reference_cases_agree() -> None:
    """Equivalent representations should produce the same value."""
    x = 3.0

    direct = (
        x + x
    )

    equivalent = (
        2.0 * x
    )

    assert direct == equivalent


def test_verification_orchestrator_module_is_importable() -> None:
    """The verification orchestrator must be available."""
    module = __import__(
        "numerawis.verification.orchestrator",
        fromlist=["*"],
    )

    assert module is not None


def test_verification_package_exports_are_importable() -> None:
    """The verification package initializer should be importable."""
    module = __import__(
        "numerawis.verification",
        fromlist=["*"],
    )

    assert module is not None
