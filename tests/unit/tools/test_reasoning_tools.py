"""Unit tests for the reasoning tool comparison workflows.

Covers :func:`compare_derivatives` (symbolic vs finite differences vs
automatic differentiation vs high precision) and the
:func:`compare_numerical_methods` dispatch harness.
"""

from __future__ import annotations

import math

import pytest

from numerawis.models.errors import ModelValidationError
from numerawis.tools.reasoning import (
    ReasoningTool,
    compare_derivatives,
    compare_numerical_methods,
    get_reasoning_tool,
)


class TestCompareDerivatives:
    """Multi-method derivative comparison with AD evidence."""

    def test_all_four_methods_succeed(self) -> None:
        outcome = compare_derivatives("sin(x)", "x", point=1.0)
        methods = {
            entry["method"]: entry
            for entry in outcome["result"]["methods"]
        }
        assert set(methods) == {
            "symbolic",
            "numerical",
            "high_precision",
            "autodiff",
        }
        assert all(
            entry["status"] == "success" for entry in methods.values()
        )

    def test_first_derivative_values_agree(self) -> None:
        outcome = compare_derivatives("sin(x)", "x", point=1.0)
        assert outcome["result"]["agreement"] is True
        for entry in outcome["result"]["methods"]:
            if entry["status"] == "success":
                assert entry["result"] == pytest.approx(math.cos(1.0))

    def test_autodiff_skipped_for_higher_order(self) -> None:
        outcome = compare_derivatives("sin(x)", "x", point=1.0, order=2)
        autodiff_entry = next(
            entry
            for entry in outcome["result"]["methods"]
            if entry["method"] == "autodiff"
        )
        assert autodiff_entry["status"] == "skipped"
        assert autodiff_entry["reason"]

    def test_high_precision_uses_mpmath_diff(self) -> None:
        outcome = compare_derivatives("exp(x)", "x", point=0.5)
        high_precision = next(
            entry
            for entry in outcome["result"]["methods"]
            if entry["method"] == "high_precision"
        )
        assert high_precision["status"] == "success"
        assert high_precision["result"] == pytest.approx(math.exp(0.5))
        assert high_precision["precision"] == "50 digits"

    def test_unsupported_ad_function_does_not_break_comparison(self) -> None:
        outcome = compare_derivatives("Max(x, 0)", "x", point=1.0)
        methods = {
            entry["method"]: entry
            for entry in outcome["result"]["methods"]
        }
        assert methods["autodiff"]["status"] == "failed"
        assert methods["symbolic"]["status"] == "success"
        assert outcome["status"] == "success"


class TestCompareNumericalMethods:
    """Dispatch harness across problem types."""

    def test_invalid_problem_type_rejected(self) -> None:
        with pytest.raises(ModelValidationError):
            compare_numerical_methods("quantum", "x**2")

    def test_problem_type_is_reported(self) -> None:
        outcome = compare_numerical_methods(
            "derivative", "sin(x)", variable="x", point=1.0,
        )
        assert outcome["result"]["problem_type"] == "derivative"

    def test_derivative_dispatch_agrees(self) -> None:
        outcome = compare_numerical_methods(
            "derivative", "sin(x)", variable="x", point=1.0,
        )
        assert outcome["result"]["agreement"] is True

    def test_integration_dispatch(self) -> None:
        outcome = compare_numerical_methods(
            "integration", "exp(-x**2)", lower=-1.0, upper=1.0,
        )
        result = outcome["result"]
        assert result["problem_type"] == "integration"
        trapezoid = result["trapezoid"]
        adaptive = result["adaptive_reference"]
        final_trapezoid = trapezoid[-1]["value"]
        assert final_trapezoid == pytest.approx(adaptive, rel=1e-4)
        errors = [entry["absolute_error"] for entry in trapezoid]
        assert errors[-1] < errors[0]

    def test_root_finding_dispatch(self) -> None:
        outcome = compare_numerical_methods(
            "root_finding", "x**2 - 2", initial_guess=1.0,
        )
        result = outcome["result"]
        assert result["problem_type"] == "root_finding"
        successful = [
            entry
            for entry in result["methods"]
            if entry["status"] == "success"
        ]
        assert successful
        for entry in successful:
            assert abs(entry["root"]) == pytest.approx(
                math.sqrt(2), rel=1e-5,
            )

    def test_ode_dispatch_requires_t_span(self) -> None:
        with pytest.raises(ModelValidationError):
            compare_numerical_methods("ode", "-y")

    def test_ode_dispatch_requires_initial_state(self) -> None:
        with pytest.raises(ModelValidationError):
            compare_numerical_methods(
                "ode", "-y", t_span=[0.0, 1.0],
            )

    def test_ode_dispatch_euler_converges_to_rk4(self) -> None:
        coarse = compare_numerical_methods(
            "ode", "-y",
            t_span=[0.0, 1.0], initial_state=[1.0], steps=10,
        )
        fine = compare_numerical_methods(
            "ode", "-y",
            t_span=[0.0, 1.0], initial_state=[1.0], steps=1000,
        )
        coarse_gap = coarse["result"]["final_value_difference"]
        fine_gap = fine["result"]["final_value_difference"]
        assert fine_gap < coarse_gap


class TestModuleInterface:
    """Public module boundary sanity."""

    def test_singleton_tool(self) -> None:
        assert get_reasoning_tool() is get_reasoning_tool()
        assert isinstance(get_reasoning_tool(), ReasoningTool)

    def test_envelope_schema(self) -> None:
        outcome = compare_numerical_methods(
            "derivative", "x**2", variable="x", point=2.0,
        )
        for key in (
            "status",
            "result",
            "method",
            "precision",
            "error_estimate",
            "assumptions",
            "warnings",
            "verification",
        ):
            assert key in outcome

    def test_envelopes_are_json_serializable(self) -> None:
        import json

        envelopes = [
            compare_derivatives("sin(x)", "x", point=1.0),
            compare_numerical_methods(
                "derivative", "sin(x)", variable="x", point=1.0,
            ),
            compare_numerical_methods(
                "integration", "exp(-x**2)", lower=-1.0, upper=1.0,
            ),
            compare_numerical_methods(
                "root_finding", "x**2 - 2", initial_guess=1.0,
            ),
            compare_numerical_methods(
                "ode", "-y",
                t_span=[0.0, 1.0], initial_state=[1.0], steps=10,
            ),
        ]
        for envelope in envelopes:
            json.dumps(envelope, allow_nan=False)
