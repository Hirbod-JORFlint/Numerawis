"""LaTeX-to-expression conversion for Numerawis."""

from __future__ import annotations

import re

import sympy as sp

from numerawis.models.errors import ModelValidationError
from numerawis.models.expressions import Expression
from numerawis.models.equations import Equation


def _strip_math_delimiters(value: str) -> str:
    """Remove common LaTeX display delimiters.

    Parameters
    ----------
    value:
        LaTeX expression.

    Returns
    -------
    str
        LaTeX without surrounding math delimiters.
    """
    result = value.strip()

    delimiters = (
        ("\\(", "\\)"),
        ("\\[", "\\]"),
        ("$$", "$$"),
        ("$", "$"),
    )

    for opening, closing in delimiters:
        if result.startswith(opening) and result.endswith(closing):
            return result[len(opening):-len(closing)].strip()

    return result


def _parse_latex(latex: str) -> sp.Basic:
    """Parse LaTeX using SymPy's dedicated LaTeX parser.

    Parameters
    ----------
    latex:
        LaTeX expression without outer math delimiters.

    Returns
    -------
    sympy.Basic
        Parsed symbolic expression.

    Raises
    ------
    ModelValidationError
        If the parser cannot be imported or parsing fails.
    """
    try:
        from sympy.parsing.latex import parse_latex
    except ImportError as exc:
        raise ModelValidationError(
            "LaTeX parsing requires SymPy's LaTeX parser dependencies."
        ) from exc

    try:
        symbolic = parse_latex(latex)
    except Exception as exc:
        raise ModelValidationError(
            f"Unable to parse LaTeX expression: {latex!r}."
        ) from exc

    if not isinstance(symbolic, sp.Basic):
        raise ModelValidationError(
            "LaTeX parser returned an invalid symbolic object."
        )

    return symbolic


def latex_to_expression(latex: str) -> Expression:
    """Convert a LaTeX mathematical expression into an Expression model.

    Parameters
    ----------
    latex:
        Mathematical expression represented in LaTeX.

    Returns
    -------
    Expression
        Parsed expression model.

    Raises
    ------
    ModelValidationError
        If the LaTeX expression cannot be converted.
    """
    if not isinstance(latex, str) or not latex.strip():
        raise ModelValidationError(
            "LaTeX expression cannot be empty."
        )

    cleaned = _strip_math_delimiters(latex)

    if not cleaned:
        raise ModelValidationError(
            "LaTeX expression cannot be empty."
        )

    symbolic = _parse_latex(cleaned)

    variables = tuple(
        sorted(str(symbol) for symbol in symbolic.free_symbols)
    )

    return Expression(
        expression=str(symbolic),
        variables=variables,
        syntax="latex",
    )


def latex_to_equation(latex: str) -> Equation:
    """Convert a LaTeX equation into an Equation model.

    Parameters
    ----------
    latex:
        Equation represented in LaTeX.

    Returns
    -------
    Equation
        Parsed equation.

    Raises
    ------
    ModelValidationError
        If the equation is malformed or cannot be parsed.
    """
    if not isinstance(latex, str) or not latex.strip():
        raise ModelValidationError(
            "LaTeX equation cannot be empty."
        )

    cleaned = _strip_math_delimiters(latex)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if "=" not in cleaned:
        raise ModelValidationError(
            "LaTeX equation must contain an equality sign '='."
        )

    left_latex, right_latex = cleaned.split("=", maxsplit=1)

    if not left_latex.strip() or not right_latex.strip():
        raise ModelValidationError(
            "Both sides of a LaTeX equation must contain expressions."
        )

    left = latex_to_expression(left_latex)
    right = latex_to_expression(right_latex)

    variables = tuple(
        sorted(set(left.variables) | set(right.variables))
    )

    return Equation(
        left=left,
        right=right,
        variables=variables,
    )