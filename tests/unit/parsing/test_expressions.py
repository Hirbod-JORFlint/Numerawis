"""Unit tests for Numerawis expression parsing."""

from __future__ import annotations

import sympy as sp
import pytest

from numerawis.models.errors import ValidationError
from numerawis.parsing.expressions import (
    ParsedExpression,
    parse_expression,
)


def test_parse_expression_returns_model() -> None:
    """Parsing should return the canonical ParsedExpression model."""
    result = parse_expression(
        "x + 1"
    )

    assert isinstance(
        result,
        ParsedExpression,
    )


def test_parse_simple_expression() -> None:
    """A simple expression should be converted into a SymPy expression."""
    result = parse_expression(
        "x + 1"
    )

    assert result.expression == (
        sp.Symbol("x") + 1
    )


def test_parse_polynomial_expression() -> None:
    """Polynomial syntax should be interpreted correctly."""
    result = parse_expression(
        "x**2 + 2*x + 1"
    )

    x = sp.Symbol("x")

    assert result.expression == (
        x**2 + 2 * x + 1
    )


def test_parse_multiple_symbols() -> None:
    """Expressions containing multiple symbols should preserve them."""
    result = parse_expression(
        "x*y + z"
    )

    symbols = result.expression.free_symbols

    assert symbols == {
        sp.Symbol("x"),
        sp.Symbol("y"),
        sp.Symbol("z"),
    }


def test_parse_numeric_expression() -> None:
    """Pure numeric expressions should also be accepted."""
    result = parse_expression(
        "2 + 3"
    )

    assert result.expression == 5


def test_parse_function_expression() -> None:
    """Standard mathematical functions should be recognized."""
    result = parse_expression(
        "sin(x)"
    )

    x = sp.Symbol("x")

    assert result.expression == sp.sin(x)


def test_parse_expression_preserves_original_text() -> None:
    """The parsed model should retain its source representation."""
    source = "x**2 + 1"

    result = parse_expression(
        source
    )

    assert result.source == source


def test_parse_whitespace_normalization() -> None:
    """Leading and trailing whitespace should not alter the expression."""
    result = parse_expression(
        "   x + 1   "
    )

    assert result.expression == (
        sp.Symbol("x") + 1
    )


@pytest.mark.parametrize(
    "source",
    (
        "",
        "   ",
    ),
)
def test_parse_empty_expression_rejected(
    source: str,
) -> None:
    """Empty expressions should fail validation."""
    with pytest.raises(
        ValidationError
    ):
        parse_expression(
            source
        )


def test_parse_invalid_expression_rejected() -> None:
    """Malformed mathematical syntax should produce a validation error."""
    with pytest.raises(
        ValidationError
    ):
        parse_expression(
            "x +* 2"
        )


def test_parse_expression_is_deterministic() -> None:
    """Repeated parsing of identical input should produce equivalent results."""
    first = parse_expression(
        "x**2 + 2*x + 1"
    )

    second = parse_expression(
        "x**2 + 2*x + 1"
    )

    assert first.expression == second.expression
    assert first.source == second.source
