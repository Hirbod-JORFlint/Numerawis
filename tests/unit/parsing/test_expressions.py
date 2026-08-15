"""Unit tests for the Numerawis expression parser."""

from __future__ import annotations

import pytest
import sympy as sp

from numerawis.models.errors import ValidationError
from numerawis.parsing.expressions import (
    ParsedExpression,
    parse_expression,
)


def test_parse_expression_returns_parsed_expression() -> None:
    """A valid expression should produce a ParsedExpression."""
    result = parse_expression(
        "x + 1"
    )

    assert isinstance(
        result,
        ParsedExpression,
    )


def test_parse_expression_preserves_original_expression() -> None:
    """The parsed representation should retain the source expression."""
    result = parse_expression(
        "x + 1"
    )

    assert result.original == "x + 1"


def test_parse_expression_builds_symbolic_expression() -> None:
    """The parser should construct the expected SymPy expression."""
    result = parse_expression(
        "x + 1"
    )

    assert result.symbolic == (
        sp.Symbol("x") + 1
    )


def test_parse_polynomial_expression() -> None:
    """Polynomial expressions should be parsed symbolically."""
    x = sp.Symbol("x")

    result = parse_expression(
        "x**2 + 2*x + 1"
    )

    assert result.symbolic == (
        x**2 + 2*x + 1
    )


def test_parse_expression_with_multiple_symbols() -> None:
    """Expressions containing multiple variables should parse correctly."""
    x = sp.Symbol("x")
    y = sp.Symbol("y")

    result = parse_expression(
        "x**2 + x*y + y**2"
    )

    assert result.symbolic == (
        x**2 + x*y + y**2
    )


def test_parse_numeric_expression() -> None:
    """Pure numeric expressions should also be accepted."""
    result = parse_expression(
        "2 + 3"
    )

    assert result.symbolic == 5


def test_parse_fractional_expression() -> None:
    """Rational expressions should retain exact symbolic arithmetic."""
    result = parse_expression(
        "1/3 + 1/6"
    )

    assert result.symbolic == sp.Rational(
        1,
        2,
    )


def test_parse_function_expression() -> None:
    """Common symbolic functions should be parsed."""
    x = sp.Symbol("x")

    result = parse_expression(
        "sin(x) + cos(x)"
    )

    assert result.symbolic == (
        sp.sin(x) + sp.cos(x)
    )


def test_parse_exponential_expression() -> None:
    """Exponential expressions should be represented symbolically."""
    x = sp.Symbol("x")

    result = parse_expression(
        "exp(x)"
    )

    assert result.symbolic == sp.exp(x)


def test_parse_expression_with_whitespace() -> None:
    """Permitted surrounding whitespace should not alter the expression."""
    result = parse_expression(
        "   x + 1   "
    )

    assert result.symbolic == (
        sp.Symbol("x") + 1
    )


def test_parse_expression_is_deterministic() -> None:
    """Parsing the same expression twice should produce equivalent results."""
    first = parse_expression(
        "x**2 + 1"
    )
    second = parse_expression(
        "x**2 + 1"
    )

    assert first.original == second.original
    assert first.symbolic == second.symbolic


@pytest.mark.parametrize(
    "expression",
    [
        "",
        "   ",
    ],
)
def test_empty_expression_is_rejected(
    expression: str,
) -> None:
    """Empty expressions should fail validation."""
    with pytest.raises(
        ValidationError,
    ):
        parse_expression(
            expression
        )


@pytest.mark.parametrize(
    "expression",
    [
        "x +",
        "* x",
        "x **",
        "(",
        "x + (1",
    ],
)
def test_malformed_expression_is_rejected(
    expression: str,
) -> None:
    """Malformed symbolic expressions should fail validation."""
    with pytest.raises(
        ValidationError,
    ):
        parse_expression(
            expression
        )


def test_non_string_expression_is_rejected() -> None:
    """The parser should reject values that are not textual expressions."""
    with pytest.raises(
        ValidationError,
    ):
        parse_expression(
            123  # type: ignore[arg-type]
        )


def test_expression_error_is_validation_error() -> None:
    """Parser failures should use the canonical Numerawis error type."""
    with pytest.raises(
        ValidationError,
    ) as exc_info:
        parse_expression(
            "x +"
        )

    error = exc_info.value

    assert isinstance(
        error,
        ValidationError,
    )


def test_parsed_expression_has_symbolic_field() -> None:
    """ParsedExpression should expose the symbolic representation."""
    result = parse_expression(
        "x**2"
    )

    assert hasattr(
        result,
        "symbolic",
    )

    assert result.symbolic == sp.Symbol("x") ** 2


def test_parsed_expression_has_original_field() -> None:
    """ParsedExpression should expose the original source expression."""
    result = parse_expression(
        "x + 2"
    )

    assert hasattr(
        result,
        "original",
    )

    assert result.original == "x + 2"


def test_parsed_expression_is_reusable_with_sympy() -> None:
    """The parsed symbolic value should be directly usable by SymPy."""
    result = parse_expression(
        "x**2 + 2*x + 1"
    )

    simplified = sp.factor(
        result.symbolic
    )

    assert simplified == (
        sp.Symbol("x") + 1
    ) ** 2
