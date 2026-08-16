"""Unit tests for the Numerawis high-level analysis tools.

These tests verify the actual mathematical behavior of the structured
analysis tools: ``analyze_expression``, ``analyze_matrix``,
``analyze_function``, ``analyze_distribution``, and
``analyze_dynamical_system``.
"""

from __future__ import annotations

import math

import pytest

from numerawis.models.errors import ModelValidationError
from numerawis.tools.analysis import (
    analyze_distribution,
    analyze_dynamical_system,
    analyze_expression,
    analyze_function,
    analyze_matrix,
)


class TestAnalyzeExpression:
    """Tests for the analyze_expression tool."""

    def test_polynomial_profile(self) -> None:
        result = analyze_expression("x**2 - 5*x + 6")
        assert result["status"] == "success"
        profile = result["result"]
        assert profile["type"] == "polynomial"
        assert profile["degree"] == 2
        roots = {entry["root"] for entry in profile["zeros"]}
        assert roots == {"2", "3"}
        assert profile["derivative"] != ""

    def test_domain_restrictions_for_rational(self) -> None:
        result = analyze_expression("1/x")
        assert result["status"] == "success"
        profile = result["result"]
        assert profile["type"] == "rational"
        assert any("x" in restriction for restriction in profile["domain"])

    def test_constant_classification(self) -> None:
        result = analyze_expression("42")
        assert result["status"] == "success"
        assert result["result"]["type"] == "constant"

    def test_logarithmic_domain_restriction(self) -> None:
        result = analyze_expression("log(x)")
        assert result["status"] == "success"
        assert any("> 0" in restriction for restriction in result["result"]["domain"])

    def test_numeric_characteristics(self) -> None:
        result = analyze_expression("x**2", numeric=True)
        assert result["status"] == "success"
        assert "numeric_characteristics" in result["result"]

    def test_rejects_empty_expression(self) -> None:
        with pytest.raises(ModelValidationError):
            analyze_expression("  ")


class TestAnalyzeMatrix:
    """Tests for the analyze_matrix tool."""

    def test_symmetric_matrix_profile(self) -> None:
        result = analyze_matrix([[1, 2], [2, 1]])
        assert result["status"] == "success"
        profile = result["result"]
        assert profile["dimensions"] == [2, 2]
        assert profile["square"] is True
        assert profile["symmetric"] is True
        assert profile["determinant"] == "-3"
        values = {
            entry["value"]
            for entry in profile["eigenvalues"]
        }
        assert values == {"3", "-1"}

    def test_numeric_diagnostics(self) -> None:
        result = analyze_matrix([[1, 0], [0, 2]])
        assert result["status"] == "success"
        profile = result["result"]
        assert "condition_number" in profile
        assert profile["positive_definite"] is True

    def test_non_square_matrix(self) -> None:
        result = analyze_matrix([[1, 2, 3], [4, 5, 6]])
        assert result["status"] == "success"
        profile = result["result"]
        assert profile["dimensions"] == [2, 3]
        assert profile["square"] is False
        assert "transpose" in profile

    def test_rejects_ragged_matrix(self) -> None:
        with pytest.raises(ModelValidationError):
            analyze_matrix([[1, 2], [3]])

    def test_rejects_empty_matrix(self) -> None:
        with pytest.raises(ModelValidationError):
            analyze_matrix([])

    def test_rejects_non_list_rows(self) -> None:
        with pytest.raises(ModelValidationError):
            analyze_matrix([1, 2, 3])


class TestAnalyzeFunction:
    """Tests for the analyze_function tool."""

    def test_cubic_function_profile(self) -> None:
        result = analyze_function("x**3 - 3*x + 2", "x")
        assert result["status"] == "success"
        profile = result["result"]
        assert profile["variable"] == "x"
        points = {
            entry["point"]
            for entry in profile["critical_points"]
        }
        assert points == {"-1", "1"}
        classifications = {
            entry["classification"]
            for entry in profile["extrema"]
        }
        assert classifications == {"local_maximum", "local_minimum"}

    def test_parity_even(self) -> None:
        result = analyze_function("x**2", "x")
        assert result["status"] == "success"
        assert result["result"]["parity"] == "even"

    def test_parity_odd(self) -> None:
        result = analyze_function("x**3", "x")
        assert result["status"] == "success"
        assert result["result"]["parity"] == "odd"

    def test_vertical_asymptote(self) -> None:
        result = analyze_function("1/x", "x")
        assert result["status"] == "success"
        assert result["result"]["asymptotes"]["vertical"]

    def test_numeric_sampling(self) -> None:
        result = analyze_function(
            "x**2",
            "x",
            start=-1.0,
            end=1.0,
            numeric=True,
        )
        assert result["status"] == "success"
        sampling = result["result"]["numeric_sampling"]
        assert sampling["finite_values"] > 0
        assert sampling["minimum"] == pytest.approx(0.0, abs=0.002)

    def test_rejects_variable_not_in_expression(self) -> None:
        with pytest.raises(ModelValidationError):
            analyze_function("x**2", "y")


class TestAnalyzeDistribution:
    """Tests for the analyze_distribution tool."""

    def test_standard_normal_moments(self) -> None:
        result = analyze_distribution(
            "normal",
            parameters={"mean": 0.0, "std": 1.0},
        )
        assert result["status"] == "success"
        profile = result["result"]
        assert profile["type"] == "continuous"
        assert profile["moments"]["mean"] == 0.0
        assert profile["moments"]["variance"] == 1.0

    def test_binomial_moments(self) -> None:
        result = analyze_distribution(
            "binomial",
            parameters={"n": 10, "p": 0.5},
        )
        assert result["status"] == "success"
        assert result["result"]["moments"]["mean"] == 5.0
        assert result["result"]["moments"]["variance"] == 2.5

    def test_alias_normalization(self) -> None:
        result = analyze_distribution("norm")
        assert result["status"] == "success"
        assert result["result"]["distribution"] == "normal"

    def test_entropy_for_normal(self) -> None:
        result = analyze_distribution("normal")
        assert result["status"] == "success"
        assert result["result"]["entropy"] == pytest.approx(
            0.5 * (1 + math.log(2 * math.pi))
        )

    def test_observation_moment_comparison(self) -> None:
        result = analyze_distribution(
            "normal",
            parameters={"mean": 0.0, "std": 1.0},
            observations=[0.1, -0.2, 0.05, 0.3, -0.1],
        )
        assert result["status"] == "success"
        assert "observations" in result["result"]
        assert "moment_comparison" in result["result"]

    def test_rejects_unsupported_distribution(self) -> None:
        with pytest.raises(ModelValidationError):
            analyze_distribution("cauchy")

    def test_rejects_invalid_parameter(self) -> None:
        with pytest.raises(ModelValidationError):
            analyze_distribution("normal", parameters={"std": -1.0})

    def test_rejects_missing_required_parameter(self) -> None:
        with pytest.raises(ModelValidationError):
            analyze_distribution("binomial", parameters={"n": 10})


class TestAnalyzeDynamicalSystem:
    """Tests for the analyze_dynamical_system tool."""

    def test_logistic_system_equilibria(self) -> None:
        result = analyze_dynamical_system(
            ["x*(1 - x)", "-y"],
            ["x", "y"],
        )
        assert result["status"] == "success"
        profile = result["result"]
        assert profile["dimension"] == 2
        points = {
            (entry["x"], entry["y"])
            for entry in profile["equilibria"]
        }
        assert points == {("0", "0"), ("1", "0")}

    def test_stability_label(self) -> None:
        result = analyze_dynamical_system(
            ["-x", "-2*y"],
            ["x", "y"],
        )
        assert result["status"] == "success"
        stability = {
            entry["stability"]
            for entry in result["result"]["linearization"]
        }
        assert stability == {"asymptotically_stable"}

    def test_trajectory_integration(self) -> None:
        result = analyze_dynamical_system(
            ["-x", "-y"],
            ["x", "y"],
            initial_state=[1.0, 1.0],
            t_span=[0.0, 1.0],
        )
        assert result["status"] == "success"
        trajectory = result["result"]["trajectory"]
        assert trajectory["success"] is True
        assert len(trajectory["final_state"]) == 2

    def test_rejects_empty_equations(self) -> None:
        with pytest.raises(ModelValidationError):
            analyze_dynamical_system([], ["x"])

    def test_rejects_length_mismatch(self) -> None:
        with pytest.raises(ModelValidationError):
            analyze_dynamical_system(
                ["x", "y"],
                ["x"],
            )

    def test_rejects_bad_initial_state_length(self) -> None:
        with pytest.raises(ModelValidationError):
            analyze_dynamical_system(
                ["x", "y"],
                ["x", "y"],
                initial_state=[1.0],
                t_span=[0.0, 1.0],
            )
