"""Unit tests for the Numerawis SymPy engine."""

from __future__ import annotations

import sympy as sp
import pytest

from numerawis.engines.sympy import SympyEngine
from numerawis.models.errors import ModelValidationError


@pytest.fixture
def engine() -> SympyEngine:
    """Return a fresh SymPy engine."""
    return SympyEngine()


def test_engine_name(
    engine: SympyEngine,
) -> None:
    """The backend exposes its stable engine identifier."""
    assert engine.name == "sympy"


def test_simplify_expression(
    engine: SympyEngine,
) -> None:
    """Simplification should return the mathematically simplified form."""
    result = engine.simplify(
        "x + x + 1"
    )

    x = sp.Symbol("x")

    assert result == 2 * x + 1


def test_expand_expression(
    engine: SympyEngine,
) -> None:
    """Expansion should distribute products correctly."""
    result = engine.expand(
        "(x + 1)**2"
    )

    x = sp.Symbol("x")

    assert result == x**2 + 2 * x + 1


def test_factor_expression(
    engine: SympyEngine,
) -> None:
    """Factoring should recover a polynomial's factors."""
    result = engine.factor(
        "x**2 - 1"
    )

    x = sp.Symbol("x")

    assert result == (x - 1) * (x + 1)


def test_differentiate_first_order(
    engine: SympyEngine,
) -> None:
    """First-order differentiation should produce the expected derivative."""
    result = engine.differentiate(
        "x**3 + 2*x",
        "x",
    )

    x = sp.Symbol("x")

    assert result == 3 * x**2 + 2


def test_differentiate_higher_order(
    engine: SympyEngine,
) -> None:
    """Higher derivative orders should be forwarded correctly."""
    result = engine.differentiate(
        "x**4",
        "x",
        order=2,
    )

    x = sp.Symbol("x")

    assert result == 12 * x**2


def test_differentiate_rejects_invalid_order(
    engine: SympyEngine,
) -> None:
    """Derivative order must be positive."""
    with pytest.raises(
        ModelValidationError,
        match="Derivative order",
    ):
        engine.differentiate(
            "x**2",
            "x",
            order=0,
        )


def test_integrate_indefinite(
    engine: SympyEngine,
) -> None:
    """Indefinite integration should return an equivalent antiderivative."""
    result = engine.integrate(
        "2*x",
        "x",
    )

    x = sp.Symbol("x")

    assert sp.diff(
        result,
        x,
    ) == 2 * x


def test_integrate_definite(
    engine: SympyEngine,
) -> None:
    """Definite integration should evaluate the requested interval."""
    result = engine.integrate(
        "x",
        "x",
        lower=0,
        upper=2,
    )

    assert result == 2


def test_integrate_requires_both_bounds(
    engine: SympyEngine,
) -> None:
    """Supplying only one integration bound should be rejected."""
    with pytest.raises(
        ModelValidationError,
        match="Both lower and upper",
    ):
        engine.integrate(
            "x",
            "x",
            lower=0,
        )


def test_substitute_expression(
    engine: SympyEngine,
) -> None:
    """Symbol substitution should produce the expected expression."""
    result = engine.substitute(
        "x**2 + y",
        {
            "x": 3,
            "y": 4,
        },
    )

    assert result == 13


def test_solve_equation(
    engine: SympyEngine,
) -> None:
    """Symbolic equation solving should return the expected roots."""
    result = engine.solve(
        "x**2 - 4",
        "x",
    )

    x = sp.Symbol("x")

    assert {
        solution[x]
        for solution in result
    } == {
        -2,
        2,
    }


def test_solve_requires_variables(
    engine: SympyEngine,
) -> None:
    """At least one solving variable must be supplied."""
    with pytest.raises(
        ModelValidationError,
        match="At least one solving variable",
    ):
        engine.solve(
            "x**2 - 1",
            [],
        )


def test_limit(
    engine: SympyEngine,
) -> None:
    """Symbolic limits should be evaluated exactly."""
    result = engine.limit(
        "sin(x)/x",
        "x",
        0,
    )

    assert result == 1


def test_series(
    engine: SympyEngine,
) -> None:
    """Series expansion should contain the expected leading terms."""
    result = engine.series(
        "exp(x)",
        "x",
        order=4,
    )

    x = sp.Symbol("x")

    expected = (
        1
        + x
        + x**2 / 2
        + x**3 / 6
        + sp.Order(x**4)
    )

    assert result == expected


def test_series_rejects_invalid_order(
    engine: SympyEngine,
) -> None:
    """Series order must be positive."""
    with pytest.raises(
        ModelValidationError,
        match="Series order",
    ):
        engine.series(
            "exp(x)",
            "x",
            order=0,
        )


def test_parse_delegates_to_parser(
    engine: SympyEngine,
) -> None:
    """The engine should expose the shared expression parser."""
    parsed = engine.parse(
        "x + 1"
    )

    assert parsed is not None


def test_symbolic_expression_can_be_passed_directly(
    engine: SympyEngine,
) -> None:
    """Engine methods should accept existing SymPy expressions."""
    x = sp.Symbol("x")
    expression = x**2 + 2 * x + 1

    result = engine.factor(
        expression
    )

    assert result == (x + 1)**2
