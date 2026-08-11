"""LaTeX mathematical expression parsing for Numerawis.

This module converts LaTeX mathematical expressions into the canonical
``ParsedExpression`` representation used throughout Numerawis.

The parser is deliberately isolated from the textual expression parser.
LaTeX-specific syntax is accepted at this boundary and translated into
SymPy, after which downstream components operate on the same canonical
expression model.

The module does not evaluate arbitrary Python code and does not expose a
Python execution environment to the input.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import sympy as sp

from numerawis.models.errors import ModelValidationError
from numerawis.models.expressions import (
    ParsedExpression,
    expression_from_symbolic,
)

try:
    from sympy.parsing.latex import parse_latex
except ImportError:  # pragma: no cover - depends on optional SymPy support
    parse_latex = None


_MAX_LATEX_LENGTH = 100_000


# LaTeX commands that are useful for ordinary mathematical expressions and
# should be allowed through the lexical validation layer.
_ALLOWED_COMMANDS = frozenset(
    {
        "arccos",
        "arcsin",
        "arctan",
        "arg",
        "cos",
        "cosh",
        "cot",
        "coth",
        "csc",
        "deg",
        "det",
        "dim",
        "exp",
        "gcd",
        "hom",
        "inf",
        "ker",
        "lg",
        "lim",
        "ln",
        "log",
        "max",
        "min",
        "Pr",
        "sec",
        "sin",
        "sinh",
        "sqrt",
        "tan",
        "tanh",
        "sup",
    }
)


# Commands that introduce text, formatting, or TeX execution-like behavior
# rather than mathematical structure.
_FORBIDDEN_COMMANDS = frozenset(
    {
        "input",
        "include",
        "write",
        "openout",
        "closeout",
        "newcommand",
        "renewcommand",
        "def",
        "edef",
        "xdef",
        "gdef",
        "let",
        "futurelet",
        "csname",
        "endcsname",
        "catcode",
        "special",
    }
)


_COMMAND_PATTERN = re.compile(
    r"\\([A-Za-z]+)"
)


def parse_latex_expression(
    expression: str,
    *,
    evaluate: bool = True,
) -> ParsedExpression:
    """Parse a LaTeX mathematical expression.

    Parameters
    ----------
    expression:
        LaTeX representation of a mathematical expression.
    evaluate:
        Whether the underlying SymPy LaTeX parser should evaluate the
        resulting symbolic expression.

    Returns
    -------
    ParsedExpression
        Canonical Numerawis representation.

    Raises
    ------
    ModelValidationError
        If the LaTeX input is invalid, unsafe, unsupported, or cannot be
        parsed by the configured SymPy LaTeX backend.

    Examples
    --------
    ``r"\\frac{x^2 + 1}{x + 1}"`` is converted into a symbolic expression.

    ``r"\\sin^2(x) + \\cos^2(x)"`` is also supported.
    """
    source = _validate_source(
        expression
    )

    _require_backend()

    normalized_source = _normalize_latex_surface(
        source
    )

    try:
        symbolic = parse_latex(
            normalized_source
        )
    except (
        SyntaxError,
        TypeError,
        ValueError,
        RuntimeError,
        NotImplementedError,
    ) as exc:
        raise ModelValidationError(
            "Unable to parse LaTeX mathematical expression."
        ) from exc

    if not isinstance(
        symbolic,
        sp.Basic,
    ):
        raise ModelValidationError(
            "LaTeX parser did not produce a valid symbolic expression."
        )

    if not evaluate:
        # SymPy's LaTeX backend does not expose a stable evaluate=False
        # contract across supported parser backends. The argument remains in
        # the public API for future backend support, but we reject the mode
        # instead of silently pretending it was honored.
        raise ModelValidationError(
            "evaluate=False is not supported by the current LaTeX backend."
        )

    return expression_from_symbolic(
        symbolic,
        source=source,
        format="latex",
        parser="sympy_latex",
    )


def parse_latex_equation(
    expression: str,
) -> tuple[ParsedExpression, ParsedExpression]:
    """Parse a simple LaTeX equation into two expressions.

    Parameters
    ----------
    expression:
        LaTeX equation containing exactly one equality relation.

    Returns
    -------
    tuple[ParsedExpression, ParsedExpression]
        Left-hand and right-hand expressions.

    Raises
    ------
    ModelValidationError
        If the input does not contain exactly one supported equality.

    Notes
    -----
    Equation modeling is intentionally kept separate from this parser.
    This function therefore returns two ordinary expressions rather than
    constructing an equation model.

    This allows ``models.equations`` to define equation semantics without
    making the parser responsible for domain constraints, solution sets, or
    equation metadata.
    """
    source = _validate_source(
        expression
    )

    left, right = _split_equation(
        source
    )

    return (
        parse_latex_expression(left),
        parse_latex_expression(right),
    )


def latex_to_sympy(
    expression: str,
) -> sp.Basic:
    """Convert LaTeX directly into a SymPy expression.

    Parameters
    ----------
    expression:
        LaTeX mathematical expression.

    Returns
    -------
    sympy.Basic
        Parsed symbolic representation.

    Notes
    -----
    This is a lower-level convenience function. Application code should
    generally prefer ``parse_latex_expression`` so that canonical Numerawis
    metadata is retained.
    """
    return parse_latex_expression(
        expression
    ).symbolic


def latex_variables(
    expression: str,
) -> tuple[str, ...]:
    """Extract free variables from a LaTeX expression.

    Parameters
    ----------
    expression:
        LaTeX mathematical expression.

    Returns
    -------
    tuple[str, ...]
        Sorted symbolic variable names.
    """
    return parse_latex_expression(
        expression
    ).variables


def latex_normalized_text(
    expression: str,
) -> str:
    """Return SymPy's canonical textual representation of LaTeX input.

    Parameters
    ----------
    expression:
        LaTeX mathematical expression.

    Returns
    -------
    str
        Canonical symbolic text.
    """
    return parse_latex_expression(
        expression
    ).normalized


def _validate_source(
    expression: str,
) -> str:
    """Validate and normalize raw LaTeX source."""
    if not isinstance(
        expression,
        str,
    ):
        raise ModelValidationError(
            "LaTeX expression must be a string."
        )

    source = expression.strip()

    if not source:
        raise ModelValidationError(
            "LaTeX expression must not be empty."
        )

    if len(source) > _MAX_LATEX_LENGTH:
        raise ModelValidationError(
            "LaTeX expression exceeds the maximum allowed length."
        )

    commands = _COMMAND_PATTERN.findall(
        source
    )

    for command in commands:
        if command in _FORBIDDEN_COMMANDS:
            raise ModelValidationError(
                f"Forbidden LaTeX command: \\{command}."
            )

    # Unknown commands are not rejected wholesale because SymPy's LaTeX
    # parser supports a larger command vocabulary than the explicit list
    # above. The parser itself remains authoritative for semantic support.
    #
    # Control characters other than whitespace are rejected because they do
    # not belong to the mathematical input language and can complicate
    # parser behavior.
    if any(
        ord(character) < 32
        and character not in "\t\n\r"
        for character in source
    ):
        raise ModelValidationError(
            "LaTeX expression contains unsupported control characters."
        )

    _validate_balanced_delimiters(
        source
    )

    return source


def _normalize_latex_surface(
    source: str,
) -> str:
    """Normalize harmless LaTeX surface syntax before parsing."""
    normalized = source

    # Display-math delimiters are presentation syntax, not mathematical
    # structure.
    if normalized.startswith(
        "\\["
    ) and normalized.endswith(
        "\\]"
    ):
        normalized = normalized[
            2:-2
        ].strip()

    if normalized.startswith(
        "$"
    ) and normalized.endswith(
        "$"
    ):
        normalized = normalized[
            1:-1
        ].strip()

    # ``\left`` and ``\right`` are delimiter-sizing commands. Removing them
    # preserves the mathematical expression.
    normalized = normalized.replace(
        r"\left",
        "",
    )
    normalized = normalized.replace(
        r"\right",
        "",
    )

    # Common spacing commands are presentation-only.
    normalized = re.sub(
        r"\\[,;:!]",
        "",
        normalized,
    )

    normalized = re.sub(
        r"\\quad\b",
        " ",
        normalized,
    )

    normalized = re.sub(
        r"\\qquad\b",
        " ",
        normalized,
    )

    # LaTeX's explicit multiplication marker can be represented by ordinary
    # multiplication without changing the mathematical meaning.
    normalized = normalized.replace(
        r"\cdot",
        "*",
    )
    normalized = normalized.replace(
        r"\times",
        "*",
    )

    # Unicode minus occasionally appears in LLM-generated LaTeX.
    normalized = normalized.replace(
        "\u2212",
        "-",
    )

    return normalized.strip()


def _validate_balanced_delimiters(
    source: str,
) -> None:
    """Validate basic grouping delimiter balance."""
    pairs = {
        ")": "(",
        "]": "[",
        "}": "{",
    }

    opening = set(
        pairs.values()
    )

    stack: list[str] = []

    escaped = False

    for character in source:
        if escaped:
            escaped = False
            continue

        if character == "\\":
            escaped = True
            continue

        if character in opening:
            stack.append(
                character
            )
            continue

        if character in pairs:
            if not stack or stack[-1] != pairs[
                character
            ]:
                raise ModelValidationError(
                    "LaTeX expression contains unbalanced delimiters."
                )

            stack.pop()

    if stack:
        raise ModelValidationError(
            "LaTeX expression contains unbalanced delimiters."
        )


def _split_equation(
    source: str,
) -> tuple[str, str]:
    """Split a simple LaTeX equality at top level."""
    positions: list[int] = []

    depth = {
        "(": 0,
        "[": 0,
        "{": 0,
    }

    escaped = False

    index = 0

    while index < len(source):
        character = source[index]

        if escaped:
            escaped = False
            index += 1
            continue

        if character == "\\":
            escaped = True
            index += 1
            continue

        if character in depth:
            depth[
                character
            ] += 1
            index += 1
            continue

        if character == ")":
            depth["("] -= 1
        elif character == "]":
            depth["["] -= 1
        elif character == "}":
            depth["{"] -= 1

        if (
            character == "="
            and all(
                value == 0
                for value in depth.values()
            )
        ):
            # ``<=`` and ``>=`` are not equality equations.
            previous = (
                source[index - 1]
                if index > 0
                else ""
            )
            next_character = (
                source[index + 1]
                if index + 1 < len(source)
                else ""
            )

            if previous not in "<>!" and next_character != "=":
                positions.append(
                    index
                )

        index += 1

    if len(positions) != 1:
        raise ModelValidationError(
            "LaTeX equation must contain exactly one top-level equality."
        )

    position = positions[0]

    left = source[
        :position
    ].strip()

    right = source[
        position + 1:
    ].strip()

    if not left or not right:
        raise ModelValidationError(
            "Both sides of a LaTeX equation must be non-empty."
        )

    return left, right


def _require_backend() -> None:
    """Ensure that the configured SymPy LaTeX backend is available."""
    if parse_latex is None:
        raise ModelValidationError(
            "The SymPy LaTeX parser is unavailable. "
            "Install a SymPy distribution with LaTeX parser support."
        )


__all__ = [
    "ParsedExpression",
    "latex_normalized_text",
    "latex_to_sympy",
    "latex_variables",
    "parse_latex_equation",
    "parse_latex_expression",
]
