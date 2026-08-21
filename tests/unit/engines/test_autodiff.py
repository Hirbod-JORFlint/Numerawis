"""Unit tests for the automatic differentiation engine.

The AD engine is validated against symbolic derivatives computed
independently with SymPy, against closed-form values, and against its
documented failure modes (domain violations and unsupported functions).
"""

from __future__ import annotations

import math

import pytest
import sympy as sp

from numerawis.engines.autodiff import AutodiffEngine
from numerawis.models.errors import (
    ModelValidationError,
    NumericalError,
    UnsupportedOperationError,
)


@pytest.fixture()
def engine() -> AutodiffEngine:
    """Return a fresh AD engine."""
    return AutodiffEngine()


class TestGradient:
    """Gradient correctness against symbolic and closed-form values."""

    def test_polynomial_gradient(self, engine: AutodiffEngine) -> None:
        x, y = sp.symbols("x y")
        outcome = engine.gradient(x**2 * y + y**3, ["x", "y"], [2.0, 1.0])
        assert outcome["value"] == pytest.approx(5.0)
        assert outcome["gradient"][0] == pytest.approx(4.0)
        assert outcome["gradient"][1] == pytest.approx(7.0)

    def test_transcendental_gradient(self, engine: AutodiffEngine) -> None:
        x = sp.symbols("x")
        outcome = engine.gradient(sp.sin(x) * sp.exp(x), ["x"], [1.0])
        expected = math.cos(1.0) * math.exp(1.0) + math.sin(1.0) * math.exp(1.0)
        assert outcome["gradient"][0] == pytest.approx(expected)

    def test_general_power(self, engine: AutodiffEngine) -> None:
        x, y = sp.symbols("x y")
        outcome = engine.gradient(x**y, ["x", "y"], [2.0, 3.0])
        assert outcome["gradient"][0] == pytest.approx(12.0)
        assert outcome["gradient"][1] == pytest.approx(8.0 * math.log(2.0))

    def test_chain_rule_sqrt(self, engine: AutodiffEngine) -> None:
        x = sp.symbols("x")
        outcome = engine.gradient(sp.sqrt(x**2 + 1), ["x"], [3.0])
        assert outcome["gradient"][0] == pytest.approx(3.0 / math.sqrt(10.0))

    def test_matches_symbolic_derivative(
        self, engine: AutodiffEngine,
    ) -> None:
        x, y = sp.symbols("x y")
        expr = sp.log(x**2 + y) + sp.cos(x * y)
        point = [1.3, 0.7]
        outcome = engine.gradient(expr, ["x", "y"], point)
        for index, var in enumerate(("x", "y")):
            expected = float(
                sp.diff(expr, var).subs({x: point[0], y: point[1]}).evalf()
            )
            assert outcome["gradient"][index] == pytest.approx(expected)

    def test_domain_violation_raises(self, engine: AutodiffEngine) -> None:
        x = sp.symbols("x")
        with pytest.raises(NumericalError):
            engine.gradient(sp.log(x), ["x"], [-1.0])

    def test_negative_base_fractional_power_raises(
        self, engine: AutodiffEngine,
    ) -> None:
        x = sp.symbols("x")
        with pytest.raises(NumericalError):
            engine.gradient(x**0.5, ["x"], [-1.0])

    def test_invalid_point_length_raises(
        self, engine: AutodiffEngine,
    ) -> None:
        x, y = sp.symbols("x y")
        with pytest.raises(ModelValidationError):
            engine.gradient(x + y, ["x", "y"], [1.0])

    def test_unknown_variable_raises(self, engine: AutodiffEngine) -> None:
        x = sp.symbols("x")
        with pytest.raises(ModelValidationError):
            engine.gradient(x**2, ["z"], [1.0])

    def test_non_finite_output_raises(self, engine: AutodiffEngine) -> None:
        x = sp.symbols("x")
        with pytest.raises(NumericalError):
            engine.gradient(1 / x, ["x"], [0.0])


class TestHessian:
    """Hessian correctness including symmetry and cross terms."""

    def test_hessian_matches_closed_form(
        self, engine: AutodiffEngine,
    ) -> None:
        x, y = sp.symbols("x y")
        outcome = engine.hessian(x**3 * y**2, ["x", "y"], [2.0, 1.5])
        assert outcome["hessian"] == [
            [27.0, 36.0],
            [36.0, 16.0],
        ]

    def test_hessian_is_symmetric(self, engine: AutodiffEngine) -> None:
        x, y = sp.symbols("x y")
        expr = sp.exp(x * y) + x**2 * sp.sin(y)
        outcome = engine.hessian(expr, ["x", "y"], [0.8, 1.1])
        hessian = outcome["hessian"]
        assert hessian[0][1] == pytest.approx(hessian[1][0])

    def test_hessian_cross_term_matches_symbolic(
        self, engine: AutodiffEngine,
    ) -> None:
        x, y = sp.symbols("x y")
        expr = sp.exp(x * y)
        outcome = engine.hessian(expr, ["x", "y"], [1.0, 2.0])
        expected = 3.0 * math.exp(2.0)
        assert outcome["hessian"][0][1] == pytest.approx(expected)


class TestJacobian:
    """Jacobian matrix correctness."""

    def test_jacobian_rows_and_values(
        self, engine: AutodiffEngine,
    ) -> None:
        x, y = sp.symbols("x y")
        outcome = engine.jacobian(
            [x * sp.exp(y), x / y], ["x", "y"], [1.0, 2.0],
        )
        jacobian = outcome["jacobian"]
        assert len(jacobian) == 2
        assert all(len(row) == 2 for row in jacobian)
        assert jacobian[0][0] == pytest.approx(math.exp(2.0))
        assert jacobian[0][1] == pytest.approx(math.exp(2.0))
        assert jacobian[1][0] == pytest.approx(0.5)
        assert jacobian[1][1] == pytest.approx(-0.25)

    def test_jacobian_shape_mismatch_raises(
        self, engine: AutodiffEngine,
    ) -> None:
        x = sp.symbols("x")
        with pytest.raises(ModelValidationError):
            engine.jacobian([x**2], ["x", "y"], [1.0])


class TestProducts:
    """JVP and VJP directional derivative correctness."""

    def test_jvp_matches_jacobian_times_vector(
        self, engine: AutodiffEngine,
    ) -> None:
        x, y = sp.symbols("x y")
        expressions = [x**2, y**3]
        point = [1.0, 2.0]
        direction = [3.0, 4.0]
        jac = engine.jacobian(expressions, ["x", "y"], point)["jacobian"]
        jvp = engine.jacobian_vector_product(
            expressions, ["x", "y"], point, direction,
        )["product"]
        expected = [
            sum(jac[i][j] * direction[j] for j in range(2))
            for i in range(2)
        ]
        assert jvp[0] == pytest.approx(expected[0])
        assert jvp[1] == pytest.approx(expected[1])

    def test_vjp_matches_vector_times_jacobian(
        self, engine: AutodiffEngine,
    ) -> None:
        x, y = sp.symbols("x y")
        expressions = [x**2, y**3]
        point = [1.0, 2.0]
        vector = [5.0, 7.0]
        jac = engine.jacobian(expressions, ["x", "y"], point)["jacobian"]
        vjp = engine.vector_jacobian_product(
            expressions, ["x", "y"], point, vector,
        )["product"]
        expected = [
            sum(vector[i] * jac[i][j] for i in range(2))
            for j in range(2)
        ]
        assert vjp[0] == pytest.approx(expected[0])
        assert vjp[1] == pytest.approx(expected[1])

    def test_jvp_direction_length_mismatch_raises(
        self, engine: AutodiffEngine,
    ) -> None:
        x, y = sp.symbols("x y")
        with pytest.raises(ModelValidationError):
            engine.jacobian_vector_product(
                [x + y], ["x", "y"], [1.0, 2.0], [1.0],
            )

    def test_vjp_vector_length_mismatch_raises(
        self, engine: AutodiffEngine,
    ) -> None:
        x, y = sp.symbols("x y")
        with pytest.raises(ModelValidationError):
            engine.vector_jacobian_product(
                [x + y], ["x", "y"], [1.0, 2.0], [1.0, 2.0],
            )


class TestUnsupportedOperations:
    """Functions without known derivatives must be rejected explicitly."""

    def test_max_raises_unsupported(self, engine: AutodiffEngine) -> None:
        x, y = sp.symbols("x y")
        with pytest.raises(UnsupportedOperationError):
            engine.gradient(sp.Max(x, y), ["x", "y"], [1.0, 2.0])

    def test_error_names_offending_function(
        self, engine: AutodiffEngine,
    ) -> None:
        x, y = sp.symbols("x y")
        with pytest.raises(UnsupportedOperationError) as excinfo:
            engine.gradient(sp.Max(x, y), ["x", "y"], [1.0, 2.0])
        assert "Max" in str(excinfo.value)
