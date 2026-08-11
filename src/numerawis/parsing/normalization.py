"""Mathematical expression normalization utilities.

Normalization converts mathematically equivalent symbolic expressions into
stable canonical representations suitable for comparison, verification,
caching, and downstream symbolic operations.

Parsing and normalization are intentionally separate concerns:

* ``parsing.expressions`` converts external text into a symbolic object.
* this module transforms an already parsed symbolic object into a canonical
  mathematical representation.

The normalizer does not attempt to prove arbitrary mathematical equivalence.
It applies deterministic symbolic transformations and can optionally perform
stronger simplification when explicitly requested.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import sympy as sp

from numerawis.models.errors import ModelValidationError
from numerawis.models.expressions import (
    ParsedExpression,
    expression_from_symbolic,
)
from numerawis.parsing.expressions import parse_expression


NormalizationLevel = Literal[
    "basic",
    "canonical",
    "aggressive",
]


@dataclass(frozen=True)
class NormalizationResult:
    """Result of mathematical expression normalization.

    Parameters
    ----------
    expression:
        Original parsed expression.
    normalized:
        Normalized parsed expression.
    level:
        Normalization strength used.
    changed:
        Whether the symbolic representation changed.
    transformations:
        Names of transformations that were applied.
    """

    expression: ParsedExpression
    normalized: ParsedExpression
    level: NormalizationLevel
    changed: bool
    transformations: tuple[str, ...]

    @property
    def symbolic(self) -> sp.Basic:
        """Return the normalized symbolic expression."""
        return self.normalized.symbolic

    @property
    def text(self) -> str:
        """Return the normalized textual representation."""
        return self.normalized.normalized

    def to_dict(self) -> dict[str, object]:
        """Return a serializable normalization result."""
        return {
            "source": self.expression.source,
            "normalized": self.normalized.normalized,
            "level": self.level,
            "changed": self.changed,
            "transformations": list(
                self.transformations
            ),
            "variables": list(
                self.normalized.variables
            ),
        }


def normalize_expression(
    expression: str | ParsedExpression | sp.Basic,
    *,
    level: NormalizationLevel = "canonical",
) -> NormalizationResult:
    """Normalize a mathematical expression.

    Parameters
    ----------
    expression:
        Textual, parsed, or SymPy mathematical expression.
    level:
        Normalization strength.

        ``"basic"``
            Apply deterministic structural cleanup.

        ``"canonical"``
            Apply standard symbolic canonicalization suitable for
            mathematical comparison.

        ``"aggressive"``
            Apply stronger simplification operations that may be more
            computationally expensive.

    Returns
    -------
    NormalizationResult
        Original expression, normalized expression, and transformation
        diagnostics.

    Raises
    ------
    ModelValidationError
        If the expression or normalization level is invalid.
    """
    if level not in {
        "basic",
        "canonical",
        "aggressive",
    }:
        raise ModelValidationError(
            "Normalization level must be "
            "'basic', 'canonical', or 'aggressive'."
        )

    parsed = _coerce_expression(
        expression
    )

    symbolic = parsed.symbolic
    transformations: list[str] = []

    normalized = _basic_normalize(
        symbolic,
        transformations,
    )

    if level in {
        "canonical",
        "aggressive",
    }:
        normalized = _canonical_normalize(
            normalized,
            transformations,
        )

    if level == "aggressive":
        normalized = _aggressive_normalize(
            normalized,
            transformations,
        )

    normalized = _finalize_normalized_expression(
        normalized
    )

    changed = not _symbolically_equal(
        symbolic,
        normalized,
    )

    result_expression = expression_from_symbolic(
        normalized,
        source=parsed.source,
        format=(
            parsed.metadata.format
            if parsed.metadata is not None
            else "text"
        ),
        parser=(
            parsed.metadata.parser
            if parsed.metadata is not None
            else "sympy"
        ),
        assumptions=(
            parsed.metadata.assumptions
            if parsed.metadata is not None
            else ()
        ),
    )

    # Preserve the original source and avoid reporting a transformation
    # merely because the same operation was considered more than once.
    unique_transformations = tuple(
        dict.fromkeys(
            transformations
        )
    )

    return NormalizationResult(
        expression=parsed,
        normalized=result_expression,
        level=level,
        changed=changed,
        transformations=unique_transformations,
    )


def canonicalize(
    expression: str | ParsedExpression | sp.Basic,
) -> ParsedExpression:
    """Return the canonical representation of an expression.

    This is a convenience wrapper around ``normalize_expression`` using the
    standard canonical normalization level.

    Parameters
    ----------
    expression:
        Mathematical expression.

    Returns
    -------
    ParsedExpression
        Canonically normalized expression.
    """
    return normalize_expression(
        expression,
        level="canonical",
    ).normalized


def normalize_basic(
    expression: str | ParsedExpression | sp.Basic,
) -> ParsedExpression:
    """Apply lightweight deterministic normalization.

    Parameters
    ----------
    expression:
        Mathematical expression.

    Returns
    -------
    ParsedExpression
        Basic normalized expression.
    """
    return normalize_expression(
        expression,
        level="basic",
    ).normalized


def normalize_aggressive(
    expression: str | ParsedExpression | sp.Basic,
) -> ParsedExpression:
    """Apply stronger symbolic normalization.

    Parameters
    ----------
    expression:
        Mathematical expression.

    Returns
    -------
    ParsedExpression
        Aggressively normalized expression.
    """
    return normalize_expression(
        expression,
        level="aggressive",
    ).normalized


def normalized_text(
    expression: str | ParsedExpression | sp.Basic,
    *,
    level: NormalizationLevel = "canonical",
) -> str:
    """Return normalized mathematical text.

    Parameters
    ----------
    expression:
        Mathematical expression.
    level:
        Normalization strength.

    Returns
    -------
    str
        Stable textual representation of the normalized expression.
    """
    return normalize_expression(
        expression,
        level=level,
    ).text


def equivalent(
    left: str | ParsedExpression | sp.Basic,
    right: str | ParsedExpression | sp.Basic,
    *,
    level: NormalizationLevel = "canonical",
) -> bool:
    """Determine whether two expressions normalize to the same form.

    Parameters
    ----------
    left:
        First mathematical expression.
    right:
        Second mathematical expression.
    level:
        Normalization strength.

    Returns
    -------
    bool
        Whether the normalized expressions are symbolically equivalent under
        the selected normalization strategy.

    Notes
    -----
    This function is intentionally not presented as a complete theorem
    prover. Failure to normalize two equivalent expressions to the same form
    does not imply mathematical inequivalence.
    """
    left_normalized = normalize_expression(
        left,
        level=level,
    ).symbolic

    right_normalized = normalize_expression(
        right,
        level=level,
    ).symbolic

    return _symbolically_equal(
        left_normalized,
        right_normalized,
    )


def difference(
    left: str | ParsedExpression | sp.Basic,
    right: str | ParsedExpression | sp.Basic,
    *,
    level: NormalizationLevel = "canonical",
) -> ParsedExpression:
    """Return the normalized symbolic difference of two expressions.

    Parameters
    ----------
    left:
        First mathematical expression.
    right:
        Second mathematical expression.
    level:
        Normalization strength applied to the resulting difference.

    Returns
    -------
    ParsedExpression
        Normalized ``left - right`` expression.
    """
    left_symbolic = _coerce_expression(
        left
    ).symbolic

    right_symbolic = _coerce_expression(
        right
    ).symbolic

    return canonicalize(
        left_symbolic - right_symbolic
    ) if level == "canonical" else normalize_expression(
        left_symbolic - right_symbolic,
        level=level,
    ).normalized


def _coerce_expression(
    expression: str | ParsedExpression | sp.Basic,
) -> ParsedExpression:
    """Convert supported expression input into the canonical model."""
    if isinstance(
        expression,
        ParsedExpression,
    ):
        return expression

    if isinstance(
        expression,
        sp.Basic,
    ):
        return expression_from_symbolic(
            expression
        )

    if isinstance(
        expression,
        str,
    ):
        return parse_expression(
            expression
        )

    raise ModelValidationError(
        "Expression must be a string, ParsedExpression, "
        "or SymPy expression."
    )


def _basic_normalize(
    expression: sp.Basic,
    transformations: list[str],
) -> sp.Basic:
    """Apply lightweight deterministic structural normalization."""
    normalized = expression

    # SymPy's constructor-level canonicalization has already occurred during
    # parsing. Rebuilding through ``sympify`` ensures that expressions created
    # by external callers receive the same basic treatment.
    rebuilt = sp.sympify(
        normalized
    )

    if rebuilt != normalized:
        transformations.append(
            "structural_rebuild"
        )

    normalized = rebuilt

    # Remove superficial additive/multiplicative wrappers where SymPy can
    # safely canonicalize them without invoking broad simplification.
    expanded = sp.expand(
        normalized,
        deep=True,
    )

    if expanded != normalized:
        transformations.append(
            "expand"
        )

    return expanded


def _canonical_normalize(
    expression: sp.Basic,
    transformations: list[str],
) -> sp.Basic:
    """Apply standard canonical symbolic normalization."""
    normalized = expression

    # ``cancel`` gives rational expressions a canonical numerator/denominator
    # form without applying the broader heuristics of ``simplify``.
    try:
        cancelled = sp.cancel(
            normalized
        )
    except (
        TypeError,
        ValueError,
        sp.PolynomialError,
    ):
        cancelled = normalized

    if cancelled != normalized:
        transformations.append(
            "cancel"
        )

    normalized = cancelled

    # Factorization can be useful for canonical polynomial comparison after
    # rational cancellation.
    try:
        factored = sp.factor(
            normalized
        )
    except (
        TypeError,
        ValueError,
        sp.PolynomialError,
    ):
        factored = normalized

    if factored != normalized:
        transformations.append(
            "factor"
        )

    normalized = factored

    # A final deterministic simplification handles identities that are not
    # exposed by the preceding algebraic transformations.
    simplified = sp.simplify(
        normalized
    )

    if simplified != normalized:
        transformations.append(
            "simplify"
        )

    return simplified


def _aggressive_normalize(
    expression: sp.Basic,
    transformations: list[str],
) -> sp.Basic:
    """Apply stronger symbolic canonicalization."""
    normalized = expression

    # ``together`` combines rational terms into a common denominator.
    try:
        together = sp.together(
            normalized
        )
    except (
        TypeError,
        ValueError,
    ):
        together = normalized

    if together != normalized:
        transformations.append(
            "together"
        )

    normalized = together

    # ``powsimp`` combines powers where mathematically valid under SymPy's
    # symbolic assumptions.
    try:
        powers = sp.powsimp(
            normalized,
            deep=True,
            force=False,
        )
    except (
        TypeError,
        ValueError,
    ):
        powers = normalized

    if powers != normalized:
        transformations.append(
            "powsimp"
        )

    normalized = powers

    # ``trigsimp`` targets trigonometric identities without requiring the
    # caller to invoke a trigonometric-specific operation.
    try:
        trigonometric = sp.trigsimp(
            normalized,
            deep=True,
        )
    except (
        TypeError,
        ValueError,
    ):
        trigonometric = normalized

    if trigonometric != normalized:
        transformations.append(
            "trigsimp"
        )

    return trigonometric


def _finalize_normalized_expression(
    expression: sp.Basic,
) -> sp.Basic:
    """Produce a deterministic final symbolic representation."""
    # ``evaluate=False`` is intentionally not used here. The canonical
    # representation should be mathematically simplified rather than merely
    # preserving the parser's original syntax tree.
    return sp.sympify(
        expression
    )


def _symbolically_equal(
    left: sp.Basic,
    right: sp.Basic,
) -> bool:
    """Check symbolic equality without numerical approximation."""
    if left == right:
        return True

    try:
        difference_expression = sp.simplify(
            left - right
        )
    except (
        TypeError,
        ValueError,
    ):
        return False

    return difference_expression == 0


__all__ = [
    "NormalizationLevel",
    "NormalizationResult",
    "canonicalize",
    "difference",
    "equivalent",
    "normalize_aggressive",
    "normalize_basic",
    "normalize_expression",
    "normalized_text",
]
