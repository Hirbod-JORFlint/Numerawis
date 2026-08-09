"""Normalization of mathematical expressions before computation."""

from __future__ import annotations

import re

from numerawis.models.errors import ModelValidationError

_WHITESPACE_RE = re.compile(r"\s+")
_MULTIPLICATION_RE = re.compile(r"(?<=[0-9A-Za-z_)])(?=[A-Za-z_(])")
_EQUALITY_RE = re.compile(r"(?<![<>=!])=(?!=)")
_UNICODE_MINUS = "\u2212"
_UNICODE_TIMES = "\u00d7"
_UNICODE_DIVISION = "\u00f7"


def normalize_expression(expression: str) -> str:
    """Normalize common textual mathematical notation.

    The normalization is intentionally conservative. It does not attempt
    to determine mathematical meaning; symbolic interpretation is delegated
    to the parsing/backend layer.

    Parameters
    ----------
    expression:
        Mathematical expression represented as text.

    Returns
    -------
    str
        Normalized expression.

    Raises
    ------
    ModelValidationError
        If the supplied expression is empty.
    """
    if not isinstance(expression, str):
        raise ModelValidationError(
            "Expression must be provided as a string."
        )

    normalized = expression.strip()

    if not normalized:
        raise ModelValidationError(
            "Expression cannot be empty."
        )

    normalized = normalized.replace(_UNICODE_MINUS, "-")
    normalized = normalized.replace(_UNICODE_TIMES, "*")
    normalized = normalized.replace(_UNICODE_DIVISION, "/")

    normalized = _WHITESPACE_RE.sub(" ", normalized)

    # Remove unnecessary whitespace immediately inside delimiters.
    normalized = re.sub(r"\(\s+", "(", normalized)
    normalized = re.sub(r"\s+\)", ")", normalized)
    normalized = re.sub(r"\[\s+", "[", normalized)
    normalized = re.sub(r"\s+\]", "]", normalized)

    # Normalize a common textual exponent notation.
    normalized = normalized.replace("^", "**")

    return normalized


def normalize_equation(equation: str) -> str:
    """Normalize an equation represented as text.

    Parameters
    ----------
    equation:
        Equation containing an equality sign.

    Returns
    -------
    str
        Normalized equation.

    Raises
    ------
    ModelValidationError
        If the input is empty or does not contain an equality.
    """
    normalized = normalize_expression(equation)

    if not _EQUALITY_RE.search(normalized):
        raise ModelValidationError(
            "Equation must contain an equality sign '='."
        )

    return normalized


def split_equation(equation: str) -> tuple[str, str]:
    """Split a normalized equation into left and right expressions.

    Parameters
    ----------
    equation:
        Equation represented as text.

    Returns
    -------
    tuple[str, str]
        Left-hand-side and right-hand-side expressions.

    Raises
    ------
    ModelValidationError
        If the equation does not contain exactly one equality sign.
    """
    normalized = normalize_equation(equation)

    parts = normalized.split("=")

    if len(parts) != 2:
        raise ModelValidationError(
            "Equation must contain exactly one equality sign '='."
        )

    left, right = (part.strip() for part in parts)

    if not left or not right:
        raise ModelValidationError(
            "Both sides of an equation must contain an expression."
        )

    return left, right