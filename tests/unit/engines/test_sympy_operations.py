"""Behavioral tests for the Numerawis SymPy backend.

These tests exercise the concrete public API of ``SympyEngine`` while keeping
the tests independent from the higher-level tools and MCP server.

The backend is expected to:

- accept textual mathematical expressions;
- return SymPy objects for symbolic operations;
- preserve exact symbolic arithmetic;
- validate invalid operation parameters through the canonical
  ``ValidationError`` model.
"""

from __future__ import annotations

import sympy as sp
import pytest

from numerawis.engines.sympy import SympyEngine
from numerawis.models.errors import ValidationError


@pytest.fixture()
def engine() -> SympyEngine:
    """Return a fresh SymPy engine for a test."""
    return SympyEngine()


def test_engine_has_stable_name(
    engine: SympyEngine,
) -> None:
    """The backend should expose its stable identifier."""
    assert engine.name == "sympy"


def test_parse_returns_parsed_expression(
    engine: SympyEngine,
) -> None:
    """Parsing should use the Numerawis expression parser."""
    parsed = engine.parse(
        "x^2 + 1"
    )

    assert parsed.symbolic == (
        sp.Symbol("x") ** 2 + 1
    )


def test_simplify_reduces_expression(
    engine: SympyEngine,
) -> None:
    """Symbolic simplification should produce the expected expression."""
    result = engine.simplify(
        "(x + 1)^2 - x^2 - 2*x"
    )

    assert sp.simplify(
        result
    ) == 1


def test_simplify_accepts_sympy_expression(
    engine: SympyEngine,
) -> None:
    """The backend should accept an existing SymPy expression."""
    x = sp.Symbol("x")

    result = engine.simplify(
        (x + 1) ** 2
    )

    assert result == (
        x**2 + 2*x + 1
    )


def test_expand_expands_polynomial(
    engine: SympyEngine,
) -> None:
    """Polynomial expansion should be exact."""
    result = engine.expand(
        "(x + 2)^3"
    )

    x = sp.Symbol("x")

    assert result == (
        x**3
        + 6*x**2
        + 12*x
        + 8
    )


def test_factor_factors_polynomial(
    engine: SympyEngine,
) -> None:
    """Polynomial factorization should recover the factorized form."""
    result = engine.factor(
        "x^2 - 5*x + 6"
    )

    x = sp.Symbol("x")

    assert result == (
        (x - 2)
        * (x - 3)
    )


def test_differentiate_first_order(
    engine: SympyEngine,
) -> None:
    """First-order differentiation should be exact."""
    result = engine.differentiate(
        "x^3 + 2*x",
        "x",
    )

    x = sp.Symbol("x")

    assert result == (
        3*x**2 + 2
    )


def test_differentiate_higher_order(
    engine: SympyEngine,
) -> None:
    """Higher-order differentiation should honor the requested order."""
    result = engine.differentiate(
        "x^4",
        "x",
        order=2,
    )

    x = sp.Symbol("x")

    assert result == (
        12*x**2
    )


def test_differentiate_accepts_sympy_symbol(
    engine: SympyEngine,
) -> None:
    """Differentiation should accept a SymPy Symbol."""
    x = sp.Symbol("x")

    result = engine.differentiate(
        x**3,
        x,
    )

    assert result == (
        3*x**2
    )


def test_differentiate_rejects_non_positive_order(
    engine: SympyEngine,
) -> None:
    """Derivative order must be positive."""
    with pytest.raises(
        ValidationError,
        match="at least 1",
    ):
        engine.differentiate(
            "x^2",
            "x",
            order=0,
        )


def test_integrate_indefinite(
    engine: SympyEngine,
) -> None:
    """Indefinite integration should return the symbolic antiderivative."""
    result = engine.integrate(
        "2*x",
        "x",
    )

    x = sp.Symbol("x")

    assert sp.diff(
        result,
        x,
    ) == 2*x


def test_integrate_definite(
    engine: SympyEngine,
) -> None:
    """Definite integration should honor both bounds."""
    result = engine.integrate(
        "x^2",
        "x",
        lower=0,
        upper=2,
    )

    assert result == sp.Rational(
        8,
        3,
    )


def test_integrate_rejects_single_bound(
    engine: SympyEngine,
) -> None:
    """Exactly one integration bound should be rejected."""
    with pytest.raises(
        ValidationError,
        match="Both lower and upper bounds",
    ):
        engine.integrate(
            "x^2",
            "x",
            lower=0,
        )


def test_integrate_accepts_symbolic_bounds(
    engine: SympyEngine,
) -> None:
    """Integration bounds may be symbolic values."""
    result = engine.integrate(
        "x",
        "x",
        lower="0",
        upper="a",
    )

    a = sp.Symbol("a")

    assert result == (
        a**2 / 2
    )


def test_substitute_replaces_symbol(
    engine: SympyEngine,
) -> None:
    """Substitution should replace symbolic variables."""
    result = engine.substitute(
        "x^2 + y",
        {
            "x": 3,
            "y": 4,
        },
    )

    assert result == 13


def test_substitute_accepts_symbol_keys(
    engine: SympyEngine,
) -> None:
    """Substitution should accept SymPy symbols as mapping keys."""
    x = sp.Symbol("x")

    result = engine.substitute(
        x**2,
        {
            x: 5,
        },
    )

    assert result == 25


def test_substitute_accepts_symbolic_values(
    engine: SympyEngine,
) -> None:
    """Substitution values may themselves be symbolic."""
    result = engine.substitute(
        "x + y",
        {
            "x": "a",
            "y": 2,
        },
    )

    a = sp.Symbol("a")

    assert result == (
        a + 2
    )


def test_solve_single_variable(
    engine: SympyEngine,
) -> None:
    """Solving a polynomial should return exact symbolic solutions."""
    result = engine.solve(
        "x^2 - 4",
        "x",
    )

    x = sp.Symbol("x")

    assert result == [
        {
            x: -2,
        },
        {
            x: 2,
        },
    ]


def test_solve_accepts_multiple_variables(
    engine: SympyEngine,
) -> None:
    """The solver should accept multiple solving variables."""
    result = engine.solve(
        "x + y - 3",
        [
            "x",
            "y",
        ],
    )

    assert len(
        result
    ) == 1

    solution = result[0]

    x = sp.Symbol("x")
    y = sp.Symbol("y")

    assert solution[x] == (
        3 - y
    )


def test_solve_rejects_empty_variable_sequence(
    engine: SympyEngine,
) -> None:
    """At least one solving variable must be supplied."""
    with pytest.raises(
        ValidationError,
        match="At least one solving variable",
    ):
        engine.solve(
            "x + 1",
            [],
        )


def test_limit(
    engine: SympyEngine,
) -> None:
    """Limits should be evaluated symbolically."""
    result = engine.limit(
        "sin(x) / x",
        "x",
        0,
    )

    assert result == 1


def test_limit_accepts_direction(
    engine: SympyEngine,
) -> None:
    """One-sided limits should honor the requested direction."""
    result = engine.limit(
        "1 / x",
        "x",
        0,
        direction="+",
    )

    assert result == sp.oo


def test_series_expansion(
    engine: SympyEngine,
) -> None:
    """Series expansion should honor the requested order."""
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


def test_series_supports_nonzero_expansion_point(
    engine: SympyEngine,
) -> None:
    """Series expansion should support an explicit expansion point."""
    result = engine.series(
        "x^2",
        "x",
        point=1,
        order=3,
    )

    x = sp.Symbol("x")

    assert result.removeO() == (
        1
        + 2*(x - 1)
        + (x - 1)**2
    )


def test_series_rejects_invalid_order(
    engine: SympyEngine,
) -> None:
    """Series order must be positive."""
    with pytest.raises(
        ValidationError,
        match="at least 1",
    ):
        engine.series(
            "exp(x)",
            "x",
            order=0,
        )


@pytest.mark.parametrize(
    "operation",
    (
        "simplify",
        "expand",
        "factor",
        "differentiate",
        "integrate",
        "substitute",
        "solve",
        "limit",
        "series",
    ),
)
def test_symbolic_operations_return_sympy_objects_or_structures(
    engine: SympyEngine,
    operation: str,
) -> None:
    """All core symbolic operations should return backend-native results."""
    if operation == "simplify":
        result = engine.simplify(
            "x + x"
        )
    elif operation == "expand":
        result = engine.expand(
            "(x + 1)^2"
        )
    elif operation == "factor":
        result = engine.factor(
            "x^2 - 1"
        )
    elif operation == "differentiate":
        result = engine.differentiate(
            "x^2",
            "x",
        )
    elif operation == "integrate":
        result = engine.integrate(
            "x",
            "x",
        )
    elif operation == "substitute":
        result = engine.substitute(
            "x + 1",
            {
                "x": 2,
            },
        )
    elif operation == "solve":
        result = engine.solve(
            "x - 1",
            "x",
        )
    elif operation == "limit":
        result = engine.limit(
            "x",
            "x",
            0,
        )
    else:
        result = engine.series(
            "exp(x)",
            "x",
        )

    if operation == "solve":
        assert isinstance(
            result,
            list,
        )
    else:
        assert isinstance(
            result,
            sp.Basic,
        )
