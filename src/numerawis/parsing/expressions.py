"""Parsing of textual mathematical expressions and equations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from numerawis.models.equations import Equation
from numerawis.models.errors import ModelValidationError
from numerawis.models.expressions import Expression
from numerawis.parsing.normalization import (
    normalize_equation,
    normalize_expression,
    split_equation,
)

_TRANSFORMATIONS = standard_transformations + (
    convert_xor,
    implicit_multiplication_application,
)

_ALLOWED_FUNCTION_NAMES = {
    "Abs",
    "E",
    "I",
    "Integer",
    "Rational",
    "Float",
    "pi",
    "oo",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "sinh",
    "cosh",
    "tanh",
    "exp",
    "log",
    "sqrt",
    "floor",
    "ceiling",
    "factorial",
    "gamma",
    "erf",
    "Min",
    "Max",
}


@dataclass(frozen=True, slots=True)
class ParsedExpression:
    """Result of parsing a mathematical expression.

    Parameters
    ----------
    original:
        Original user-supplied expression.
    normalized:
        Normalized textual representation.
    symbolic:
        Parsed SymPy representation.
    variables:
        Symbol names detected in the expression.
    """

    original: str
    normalized: str
    symbolic: sp.Basic
    variables: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the parsed expression."""
        return {
            "original": self.original,
            "normalized": self.normalized,
            "symbolic": str(self.symbolic),
            "variables": list(self.variables),
        }


def _identifier_tokens(expression: str) -> tuple[str, ...]:
    """Extract identifier-like tokens from an expression.

    Parameters
    ----------
    expression:
        Expression represented as text.

    Returns
    -------
    tuple[str, ...]
        Unique identifiers in first-occurrence order.
    """
    tokens = re.findall(
        r"\b[A-Za-z_][A-Za-z0-9_]*\b",
        expression,
    )

    return tuple(dict.fromkeys(tokens))


def _build_local_namespace(expression: str) -> dict[str, Any]:
    """Build a restricted SymPy namespace for expression parsing.

    Parameters
    ----------
    expression:
        Expression being parsed.

    Returns
    -------
    dict[str, Any]
        Explicitly permitted functions and symbols.
    """
    namespace: dict[str, Any] = {
        name: getattr(sp, name)
        for name in _ALLOWED_FUNCTION_NAMES
        if hasattr(sp, name)
    }

    for token in _identifier_tokens(expression):
        if token not in namespace and token.isidentifier():
            namespace[token] = sp.Symbol(token)

    return namespace


def parse_expression(expression: str) -> ParsedExpression:
    """Parse a textual mathematical expression into a SymPy expression.

    Parameters
    ----------
    expression:
        Mathematical expression represented as text.

    Returns
    -------
    ParsedExpression
        Normalized and symbolically parsed expression.

    Raises
    ------
    ModelValidationError
        If parsing fails.
    """
    normalized = normalize_expression(expression)
    namespace = _build_local_namespace(normalized)

    try:
        symbolic = parse_expr(
            normalized,
            local_dict=namespace,
            transformations=_TRANSFORMATIONS,
            evaluate=True,
        )
    except (SyntaxError, TypeError, ValueError, sp.SympifyError) as exc:
        raise ModelValidationError(
            f"Unable to parse mathematical expression: {expression!r}."
        ) from exc

    if not isinstance(symbolic, sp.Basic):
        raise ModelValidationError(
            "Parsed expression is not a valid SymPy expression."
        )

    variables = tuple(
        sorted(str(symbol) for symbol in symbolic.free_symbols)
    )

    return ParsedExpression(
        original=expression,
        normalized=normalized,
        symbolic=symbolic,
        variables=variables,
    )


def parse_equation(equation: str) -> Equation:
    """Parse an equation into a Numerawis equation model.

    Parameters
    ----------
    equation:
        Equation represented as text.

    Returns
    -------
    Equation
        Backend-neutral equation model.

    Raises
    ------
    ModelValidationError
        If the equation cannot be parsed.
    """
    normalized = normalize_equation(equation)
    left_text, right_text = split_equation(normalized)

    left = parse_expression(left_text)
    right = parse_expression(right_text)

    variables = tuple(
        sorted(set(left.variables) | set(right.variables))
    )

    return Equation(
        left=Expression(
            expression=left.normalized,
            variables=left.variables,
            syntax="plain",
        ),
        right=Expression(
            expression=right.normalized,
            variables=right.variables,
            syntax="plain",
        ),
        variables=variables,
    )