"""Behavioral tests for the Numerawis SymPy engine.

These tests target the public API of the completed ``SympyEngine`` adapter.
They intentionally exercise representative symbolic operations rather than
testing SymPy itself.
"""

from __future__ import annotations

import pytest
import sympy as sp

from numerawis.engines.sympy import SympyEngine
from numerawis.models.errors import ValidationError


@pytest.fixture
def engine() -> SympyEngine:
    """Return a fresh SymPy engine instance."""
    return SympyEngine()


def test_engine_name() -> None:
    """The engine should expose its stable backend identifier."""
    assert SympyEngine.name == "sympy"


def test_parse_returns_parsed_expression(
    engine: SympyEngine,
) -> None:
    """The engine should delegate textual parsing to Numerawis parsing."""
    parsed = engine.parse("x**2 + 2*x + 1")

    assert parsed is not None
    assert parsed.symbolic == (
        sp.Symbol("x") ** 2 + 2*sp.Symbol("x") + 1
    )


def test_simplify(
    engine: SympyEngine,
) -> None:
    """Simplification should return the mathematically simplified form."""
    result = engine.simplify("x**2 + 2*x + 1")

    assert result == (
        sp.Symbol("x") ** 2 + 2*sp.Symbol("x") + 1
    )


def test_expand(
    engine: SympyEngine,
) -> None:
    """Expansion should produce the expanded polynomial."""
    x = sp.Symbol("x")

    result = engine.expand("(x + 1)**2")

    assert result == x**2 + 2*x + 1


def test_factor(
    engine: SympyEngine,
) -> None:
    """Factorization should recover the polynomial factors."""
    x = sp.Symbol("x")

    result = engine.factor("x**2 + 2*x + 1")

    assert result == (x + 1) ** 2


def test_differentiate(
    engine: SympyEngine,
) -> None:
    """Differentiation should produce the expected derivative."""
    x = sp.Symbol("x")

    result = engine.differentiate(
        "x**3 + 2*x",
        "x",
    )

    assert result == 3*x**2 + 2


def test_differentiate_higher_order(
    engine: SympyEngine,
) -> None:
    """Higher-order derivatives should honor the requested order."""
    x = sp.Symbol("x")

    result = engine.differentiate(
        "x**4",
        x,
        order=2,
    )

    assert result == 12*x**2


def test_differentiate_rejects_non_positive_order(
    engine: SympyEngine,
) -> None:
    """Derivative order must be positive."""
    with pytest.raises(ValidationError):
        engine.differentiate(
            "x**2",
            "x",
            order=0,
        )


def test_integrate_indefinite(
    engine: SympyEngine,
) -> None:
    """Indefinite integration should return an antiderivative."""
    x = sp.Symbol("x")

    result = engine.integrate(
        "2*x",
        "x",
    )

    assert sp.diff(result, x) == 2*x


def test_integrate_definite(
    engine: SympyEngine,
) -> None:
    """Definite integration should evaluate between both supplied bounds."""
    result = engine.integrate(
        "x",
        "x",
        lower=0,
        upper=2,
    )

    assert result == 2


def test_integrate_rejects_partial_bounds(
    engine: SympyEngine,
) -> None:
    """Exactly one integration bound should be rejected."""
    with pytest.raises(ValidationError):
        engine.integrate(
            "x",
            "x",
            lower=0,
        )


def test_substitute(
    engine: SympyEngine,
) -> None:
    """Substitution should replace symbolic variables with supplied values."""
    result = engine.substitute(
        "x**2 + y",
        {
            "x": 3,
            "y": 4,
        },
    )

    assert result == 13


def test_substitute_symbol_keys(
    engine: SympyEngine,
) -> None:
    """Substitution should accept SymPy symbols as mapping keys."""
    x = sp.Symbol("x")

    result = engine.substitute(
        x**2,
        {x: 5},
    )

    assert result == 25


def test_solve(
    engine: SympyEngine,
) -> None:
    """Equation solving should return the expected symbolic roots."""
    result = engine.solve(
        "x**2 - 4",
        "x",
    )

    assert {solution[sp.Symbol("x")] for solution in result} == {
        -2,
        2,
    }


def test_solve_multiple_variables(
    engine: SympyEngine,
) -> None:
    """Solving should accept multiple variables."""
    x = sp.Symbol("x")
    y = sp.Symbol("y")

    result = engine.solve(
        "x + y - 3",
        [x, y],
    )

    assert result
    assert result[0][x] == 3 - y


def test_solve_rejects_empty_variables(
    engine: SympyEngine,
) -> None:
    """At least one solving variable must be supplied."""
    with pytest.raises(ValidationError):
        engine.solve(
            "x**2 - 1",
            [],
        )


def test_limit(
    engine: SympyEngine,
) -> None:
    """Limits should be evaluated symbolically."""
    result = engine.limit(
        "sin(x)/x",
        "x",
        0,
    )

    assert result == 1


def test_limit_direction(
    engine: SympyEngine,
) -> None:
    """The requested one-sided direction should be passed through."""
    result = engine.limit(
        "1/x",
        "x",
        0,
        direction="+",
    )

    assert result == sp.oo


def test_series(
    engine: SympyEngine,
) -> None:
    """Series expansion should honor the requested order."""
    x = sp.Symbol("x")

    result = engine.series(
        "exp(x)",
        "x",
        0,
        order=4,
    )

    assert result.removeO() == (
        1 + x + x**2 / 2 + x**3 / 6
    )


def test_series_rejects_non_positive_order(
    engine: SympyEngine,
) -> None:
    """Series order must be positive."""
    with pytest.raises(ValidationError):
        engine.series(
            "exp(x)",
            "x",
            order=0,
        )


def test_expression_input_can_be_sympy_object(
    engine: SympyEngine,
) -> None:
    """Public symbolic operations should accept SymPy expressions."""
    x = sp.Symbol("x")

    result = engine.expand(
        (x + 1) ** 2,
    )

    assert result == x**2 + 2*x + 1


def test_invalid_expression_type_raises_validation_error(
    engine: SympyEngine,
) -> None:
    """Unsupported expression types should use the canonical error."""
    with pytest.raises(ValidationError):
        engine.simplify([1, 2, 3])  # type: ignore[arg-type]


def test_invalid_variable_raises_validation_error(
    engine: SympyEngine,
) -> None:
    """Invalid symbolic variables should use the canonical error."""
    with pytest.raises(ValidationError):
        engine.differentiate(
            "x**2",
            "",
        )


def test_invalid_symbolic_value_raises_validation_error(
    engine: SympyEngine,
) -> None:
    """Unparseable textual values should use the canonical error."""
    with pytest.raises(ValidationError):
        engine.substitute(
            "x + 1",
            {"x": "this is not a valid symbolic value ???"},
        )


def test_parse_preserves_symbolic_expression(
    engine: SympyEngine,
) -> None:
    """Parsing should produce the symbolic representation used downstream."""
    parsed = engine.parse("x + 1")

    assert parsed.symbolic == sp.Symbol("x") + 1


def test_backend_does_not_depend_on_higher_layers() -> None:
    """The SymPy backend should remain below tools and verification."""
    import inspect

    from numerawis.engines import sympy

    source = inspect.getsource(sympy)

    assert "numerawis.tools" not in source
    assert "numerawis.verification" not in source
    assert "numerawis.server" not in source
