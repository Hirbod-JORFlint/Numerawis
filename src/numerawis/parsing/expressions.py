"""Safe textual mathematical expression parser.

This module converts mathematical text into Numerawis's canonical
``ParsedExpression`` representation.

The parser is intentionally narrower than Python. Mathematical input such
as ``x^2 + 2*x + 1`` is accepted, while Python-oriented constructs such as
attribute access, imports, lambdas, comprehensions, and dunder names are
rejected.

The resulting SymPy object is suitable for the symbolic engines without
requiring callers to know anything about SymPy internals.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from tokenize import TokenError
from typing import Any

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from numerawis.models.errors import ModelValidationError
from numerawis.models.expressions import (
    ParsedExpression,
    expression_from_symbolic,
)

_TRANSFORMATIONS = (
    *standard_transformations,
    convert_xor,
    implicit_multiplication_application,
)


# Names deliberately exposed to mathematical expressions.
_ALLOWED_FUNCTIONS: Mapping[str, Any] = {
    "abs": sp.Abs,
    "acos": sp.acos,
    "acosh": sp.acosh,
    "asin": sp.asin,
    "asinh": sp.asinh,
    "atan": sp.atan,
    "atan2": sp.atan2,
    "atanh": sp.atanh,
    "ceiling": sp.ceiling,
    "cos": sp.cos,
    "cosh": sp.cosh,
    "exp": sp.exp,
    "factorial": sp.factorial,
    "floor": sp.floor,
    "gamma": sp.gamma,
    "log": sp.log,
    "log10": sp.log,
    "Max": sp.Max,
    "Min": sp.Min,
    "sqrt": sp.sqrt,
    "sin": sp.sin,
    "sinh": sp.sinh,
    "tan": sp.tan,
    "tanh": sp.tanh,
}


_ALLOWED_CONSTANTS: Mapping[str, Any] = {
    "E": sp.E,
    "I": sp.I,
    "oo": sp.oo,
    "pi": sp.pi,
    "zoo": sp.zoo,
}


# Mathematical identifiers may contain ASCII letters, digits, and
# underscores, but must begin with a letter or underscore. Dunder names are
# explicitly rejected by the lexical validator below.
_IDENTIFIER_PATTERN = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*"
)


_FORBIDDEN_TOKENS = (
    "__",
    "import",
    "lambda",
    "exec",
    "eval",
    "open",
    "globals",
    "locals",
    "getattr",
    "setattr",
    "delattr",
    "compile",
    "classmethod",
    "staticmethod",
)


def parse_expression(
    expression: str,
    *,
    local_symbols: Mapping[str, sp.Symbol] | None = None,
    evaluate: bool = True,
) -> ParsedExpression:
    """Parse a mathematical expression.

    Parameters
    ----------
    expression:
        Mathematical expression represented as text.
    local_symbols:
        Optional mapping of additional allowed symbol names to SymPy
        symbols.
    evaluate:
        Whether SymPy should perform its standard expression evaluation.

    Returns
    -------
    ParsedExpression
        Canonical Numerawis expression model.

    Raises
    ------
    ModelValidationError
        If the input is invalid or cannot be parsed safely.

    Examples
    --------
    ``x^2 + 2*x + 1`` becomes a canonical symbolic expression.

    ``sin(x)^2 + cos(x)^2`` is also supported.
    """
    if not isinstance(
        expression,
        str,
    ):
        raise ModelValidationError(
            "Expression must be a string."
        )

    source = expression.strip()

    if not source:
        raise ModelValidationError(
            "Expression must not be empty."
        )

    _validate_source(
        source
    )

    symbols = _build_symbol_table(
        source,
        local_symbols=local_symbols,
    )

    try:
        symbolic = parse_expr(
            source,
            local_dict=symbols,
            global_dict=_safe_global_dict(),
            transformations=_TRANSFORMATIONS,
            evaluate=evaluate,
        )
    except (
        SyntaxError,
        TokenError,
        TypeError,
        ValueError,
        NameError,
        AttributeError,
        sp.SympifyError,
    ) as exc:
        raise ModelValidationError(
            f"Unable to parse mathematical expression: {source!r}."
        ) from exc

    if not isinstance(
        symbolic,
        sp.Basic,
    ):
        raise ModelValidationError(
            "Parser did not produce a valid symbolic expression."
        )

    return expression_from_symbolic(
        symbolic,
        source=source,
        format="text",
        parser="sympy",
    )


def parse_symbol(
    name: str,
    *,
    assumptions: Mapping[str, Any] | None = None,
) -> sp.Symbol:
    """Create a validated SymPy symbol.

    Parameters
    ----------
    name:
        Symbol name.
    assumptions:
        Optional SymPy assumptions.

    Returns
    -------
    sympy.Symbol
        Symbol corresponding to ``name``.

    Raises
    ------
    ModelValidationError
        If the symbol name is invalid.
    """
    if not isinstance(
        name,
        str,
    ):
        raise ModelValidationError(
            "Symbol name must be a string."
        )

    normalized = name.strip()

    if not normalized:
        raise ModelValidationError(
            "Symbol name must not be empty."
        )

    if normalized in _ALLOWED_FUNCTIONS:
        raise ModelValidationError(
            f"{normalized!r} is reserved as a mathematical function."
        )

    if normalized in _ALLOWED_CONSTANTS:
        raise ModelValidationError(
            f"{normalized!r} is reserved as a mathematical constant."
        )

    if "__" in normalized:
        raise ModelValidationError(
            "Dunder names are not valid mathematical symbols."
        )

    if not _IDENTIFIER_PATTERN.fullmatch(
        normalized
    ):
        raise ModelValidationError(
            f"Invalid mathematical symbol name: {normalized!r}."
        )

    return sp.Symbol(
        normalized,
        **dict(
            assumptions
            if assumptions is not None
            else {}
        ),
    )


def extract_symbols(
    expression: str | ParsedExpression,
) -> tuple[str, ...]:
    """Extract free symbol names from an expression.

    Parameters
    ----------
    expression:
        Textual expression or parsed expression.

    Returns
    -------
    tuple[str, ...]
        Sorted symbol names.
    """
    parsed = (
        expression
        if isinstance(
            expression,
            ParsedExpression,
        )
        else parse_expression(
            expression
        )
    )

    return tuple(
        sorted(
            str(symbol)
            for symbol in parsed.free_symbols
        )
    )


def _validate_source(
    source: str,
) -> None:
    """Apply lexical safety checks before symbolic parsing."""
    lowered = source.lower()

    for token in _FORBIDDEN_TOKENS:
        if token in lowered:
            raise ModelValidationError(
                f"Forbidden token {token!r} found in expression."
            )

    # Attribute access is not part of the mathematical expression language.
    if "." in source:
        # Decimal literals are valid, so only reject dots that are not part
        # of a numeric decimal representation.
        without_decimals = re.sub(
            r"(?<!\d)\.\d+|\d+\.\d+",
            "",
            source,
        )

        if "." in without_decimals:
            raise ModelValidationError(
                "Attribute access is not allowed in mathematical expressions."
            )

    # Assignment is not a mathematical expression operation.
    if "=" in source:
        # Equality is intentionally supported later as a dedicated equation
        # parser. A bare expression parser should reject it rather than
        # silently reinterpret it.
        raise ModelValidationError(
            "Equality expressions must be handled by the equation parser."
        )

    # Reject characters outside the intended mathematical lexical alphabet.
    if re.search(
        r"[^A-Za-z0-9_+\-*/^%(),<>=!.\s\[\]]",
        source,
    ):
        raise ModelValidationError(
            "Expression contains unsupported characters."
        )


def _build_symbol_table(
    source: str,
    *,
    local_symbols: Mapping[str, sp.Symbol] | None,
) -> dict[str, Any]:
    """Build the explicit symbol/function namespace."""
    table: dict[str, Any] = {}

    table.update(
        _ALLOWED_FUNCTIONS
    )
    table.update(
        _ALLOWED_CONSTANTS
    )

    if local_symbols is not None:
        for name, symbol in local_symbols.items():
            if not isinstance(
                name,
                str,
            ) or not name.strip():
                raise ModelValidationError(
                    "Local symbol names must be non-empty strings."
                )

            if not isinstance(
                symbol,
                sp.Symbol,
            ):
                raise ModelValidationError(
                    f"Local symbol {name!r} must be a SymPy Symbol."
                )

            table[
                name.strip()
            ] = symbol

    identifiers = set(
        _IDENTIFIER_PATTERN.findall(
            source
        )
    )

    reserved = (
        set(
            _ALLOWED_FUNCTIONS
        )
        | set(
            _ALLOWED_CONSTANTS
        )
    )

    for identifier in sorted(
        identifiers - reserved
    ):
        if identifier not in table:
            table[
                identifier
            ] = parse_symbol(
                identifier
            )

    return table


def _safe_global_dict() -> dict[str, Any]:
    """Return the restricted global namespace used by SymPy parsing.

    SymPy's parser requires selected internal mathematical constructors in
    its global namespace. We provide only the constructors necessary for the
    expression grammar rather than exposing the caller's Python globals.
    """
    return {
        "__builtins__": {},
        "Abs": sp.Abs,
        "Add": sp.Add,
        "Float": sp.Float,
        "Integer": sp.Integer,
        "Max": sp.Max,
        "Min": sp.Min,
        "Mul": sp.Mul,
        "Pow": sp.Pow,
        "Rational": sp.Rational,
        "Symbol": sp.Symbol,
        "Tuple": sp.Tuple,
        "acos": sp.acos,
        "acosh": sp.acosh,
        "asin": sp.asin,
        "asinh": sp.asinh,
        "atan": sp.atan,
        "atan2": sp.atan2,
        "atanh": sp.atanh,
        "ceiling": sp.ceiling,
        "cos": sp.cos,
        "cosh": sp.cosh,
        "exp": sp.exp,
        "factorial": sp.factorial,
        "floor": sp.floor,
        "gamma": sp.gamma,
        "log": sp.log,
        "oo": sp.oo,
        "pi": sp.pi,
        "sin": sp.sin,
        "sinh": sp.sinh,
        "sqrt": sp.sqrt,
        "tan": sp.tan,
        "tanh": sp.tanh,
    }


__all__ = [
    "ParsedExpression",
    "extract_symbols",
    "parse_expression",
    "parse_symbol",
]
