"""Unit tests for the automatic differentiation tool layer.

These tests validate the public module boundary: structured result
envelopes, expression parsing, input validation, and error
propagation from the engine.
"""

from __future__ import annotations

import math

import pytest

from numerawis.models.errors import (
    ModelValidationError,
    NumericalError,
)
from numerawis.tools.autodiff import (
    AutodiffTool,
    autodiff_gradient,
    autodiff_hessian,
    autodiff_jacobian,
    autodiff_jvp,
    autodiff_vjp,
    get_autodiff_tool,
)


class TestEnvelopeSchema:
    """Every result must carry the standard Numerawis envelope."""

    @pytest.mark.parametrize(
        ("call", "args"),
        [
            (autodiff_gradient, ("x**2*y", ["x", "y"], [1.0, 2.0])),
            (autodiff_hessian, ("x**2*y", ["x", "y"], [1.0, 2.0])),
            (
                autodiff_jacobian,
                (["x**2", "y**3"], ["x", "y"], [1.0, 2.0]),
            ),
            (
                autodiff_jvp,
                (["x**2"], ["x"], [1.0], [2.0]),
            ),
            (
                autodiff_vjp,
                (["x**2"], ["x"], [1.0], [2.0]),
            ),
        ],
    )
    def test_envelope_keys(self, call, args) -> None:
        outcome = call(*args)
        assert outcome["status"] == "success"
        for key in (
            "result",
            "method",
            "precision",
            "error_estimate",
            "assumptions",
            "warnings",
            "verification",
        ):
            assert key in outcome

    def test_precision_reports_machine_exact_ad(self) -> None:
        outcome = autodiff_gradient("x**2", ["x"], [3.0])
        assert outcome["precision"] == "machine_exact_ad"

    def test_limitations_documented(self) -> None:
        outcome = autodiff_gradient("sin(x)", ["x"], [1.0])
        assert outcome["limitations"]


class TestValues:
    """Computed values must be exact to machine precision."""

    def test_gradient_value(self) -> None:
        outcome = autodiff_gradient(
            "x**2 * y + sin(x)", ["x", "y"], [2.0, 3.0],
        )
        expected = 12.0 + math.cos(2.0)
        assert outcome["result"]["gradient"][0] == pytest.approx(expected)
        assert outcome["result"]["gradient"][1] == pytest.approx(4.0)

    def test_hessian_value(self) -> None:
        outcome = autodiff_hessian("x**3*y**2", ["x", "y"], [2.0, 1.5])
        assert outcome["result"]["hessian"] == [
            [27.0, 36.0],
            [36.0, 16.0],
        ]

    def test_jvp_value(self) -> None:
        outcome = autodiff_jvp(
            ["x**2", "y**3"], ["x", "y"], [1.0, 2.0], [3.0, 4.0],
        )
        assert outcome["result"]["product"][0] == pytest.approx(6.0)
        assert outcome["result"]["product"][1] == pytest.approx(48.0)

    def test_vjp_value(self) -> None:
        outcome = autodiff_vjp(
            ["x**2", "y**3"], ["x", "y"], [1.0, 2.0], [5.0, 7.0],
        )
        assert outcome["result"]["product"][0] == pytest.approx(10.0)
        assert outcome["result"]["product"][1] == pytest.approx(84.0)


class TestValidation:
    """Invalid inputs must raise ModelValidationError."""

    def test_empty_expression_rejected(self) -> None:
        with pytest.raises(ModelValidationError):
            autodiff_gradient("   ", ["x"], [1.0])

    def test_non_string_expression_rejected(self) -> None:
        with pytest.raises(ModelValidationError):
            autodiff_gradient(42, ["x"], [1.0])  # type: ignore[arg-type]

    def test_empty_variables_rejected(self) -> None:
        with pytest.raises(ModelValidationError):
            autodiff_gradient("x**2", [], [1.0])

    def test_duplicate_variables_rejected(self) -> None:
        with pytest.raises(ModelValidationError):
            autodiff_gradient("x**2", ["x", "x"], [1.0])

    def test_non_list_variables_rejected(self) -> None:
        with pytest.raises(ModelValidationError):
            autodiff_gradient("x**2", "x", [1.0])  # type: ignore[arg-type]

    def test_unparseable_expression_rejected(self) -> None:
        with pytest.raises(ModelValidationError):
            autodiff_gradient("this is not math(", ["x"], [1.0])


class TestErrorPropagation:
    """Engine failures must propagate as typed errors."""

    def test_domain_error_propagates(self) -> None:
        with pytest.raises(NumericalError):
            autodiff_gradient("log(x)", ["x"], [-1.0])

    def test_singleton_tool_is_stable(self) -> None:
        assert get_autodiff_tool() is get_autodiff_tool()
        assert isinstance(get_autodiff_tool(), AutodiffTool)
