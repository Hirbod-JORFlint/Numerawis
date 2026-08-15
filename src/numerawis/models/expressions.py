"""Canonical mathematical expression models used throughout Numerawis.

The models in this module are deliberately independent of any particular
symbolic backend. SymPy objects may be stored as the canonical symbolic
representation, but callers should interact with the model through its
stable metadata and serialization interface.

The parser layer constructs these models, while symbolic engines consume
them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import sympy as sp


@dataclass(frozen=True)
class ExpressionMetadata:
    """Metadata describing how an expression was parsed.

    Parameters
    ----------
    source:
        Original expression supplied by the caller.
    normalized:
        Canonical textual representation.
    format:
        Input format, such as ``"text"`` or ``"latex"``.
    parser:
        Parser implementation used to construct the expression.
    assumptions:
        Symbol assumptions known at parse time.
    """

    source: str
    normalized: str
    format: str = "text"
    parser: str = "sympy"
    assumptions: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return metadata as a serializable dictionary."""
        return {
            "source": self.source,
            "normalized": self.normalized,
            "format": self.format,
            "parser": self.parser,
            "assumptions": list(
                self.assumptions
            ),
        }


@dataclass(frozen=True)
class ParsedExpression:
    """Canonical parsed mathematical expression.

    Parameters
    ----------
    source:
        Original textual expression.
    symbolic:
        Canonical symbolic representation.
    variables:
        Symbol names occurring in the expression.
    metadata:
        Parsing and normalization metadata.
    """

    source: str
    symbolic: sp.Basic
    variables: tuple[str, ...] = ()
    metadata: ExpressionMetadata | None = None

    def __post_init__(self) -> None:
        """Validate the expression model."""
        if not isinstance(
            self.source,
            str,
        ) or not self.source.strip():
            raise ValueError(
                "Expression source must be a non-empty string."
            )

        if not isinstance(
            self.symbolic,
            sp.Basic,
        ):
            raise TypeError(
                "symbolic must be a SymPy Basic instance."
            )

        normalized_variables = tuple(
            sorted(
                {
                    variable.strip()
                    for variable in self.variables
                    if variable.strip()
                }
            )
        )

        object.__setattr__(
            self,
            "variables",
            normalized_variables,
        )

    @property
    def original(self) -> str:
        """Return the original source expression."""
        return self.source

    @property
    def normalized(self) -> str:
        """Return the canonical textual representation."""
        if self.metadata is not None:
            return self.metadata.normalized

        return str(
            self.symbolic
        )

    @property
    def is_boolean(self) -> bool:
        """Return whether the expression is Boolean-valued."""
        return isinstance(
            self.symbolic,
            sp.logic.boolalg.Boolean
        )

    @property
    def free_symbols(self) -> frozenset[sp.Symbol]:
        """Return free symbolic variables."""
        return frozenset(
            self.symbolic.free_symbols
        )

    def substitute(
        self,
        substitutions: Mapping[str | sp.Symbol, Any],
    ) -> ParsedExpression:
        """Create a new expression after symbolic substitution.

        Parameters
        ----------
        substitutions:
            Symbol-to-value or symbol-to-expression mappings.

        Returns
        -------
        ParsedExpression
            New substituted expression.
        """
        normalized: dict[sp.Symbol, Any] = {}

        for key, value in substitutions.items():
            if isinstance(
                key,
                sp.Symbol,
            ):
                symbol = key
            elif isinstance(
                key,
                str,
            ) and key.strip():
                symbol = sp.Symbol(
                    key.strip()
                )
            else:
                raise TypeError(
                    "Substitution keys must be strings or SymPy symbols."
                )

            normalized[
                symbol
            ] = value

        symbolic = self.symbolic.subs(
            normalized
        )

        metadata = ExpressionMetadata(
            source=self.source,
            normalized=str(
                symbolic
            ),
            format=(
                self.metadata.format
                if self.metadata is not None
                else "text"
            ),
            parser=(
                self.metadata.parser
                if self.metadata is not None
                else "sympy"
            ),
            assumptions=(
                self.metadata.assumptions
                if self.metadata is not None
                else ()
            ),
        )

        return ParsedExpression(
            source=self.source,
            symbolic=symbolic,
            variables=tuple(
                sorted(
                    str(symbol)
                    for symbol in symbolic.free_symbols
                )
            ),
            metadata=metadata,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation."""
        result: dict[str, Any] = {
            "source": self.source,
            "normalized": self.normalized,
            "symbolic": str(
                self.symbolic
            ),
            "variables": list(
                self.variables
            ),
            "is_boolean": self.is_boolean,
        }

        if self.metadata is not None:
            result["metadata"] = (
                self.metadata.to_dict()
            )

        return result

    def __str__(self) -> str:
        """Return the normalized expression."""
        return self.normalized


def expression_from_symbolic(
    symbolic: sp.Basic,
    *,
    source: str | None = None,
    format: str = "text",
    parser: str = "sympy",
    assumptions: tuple[str, ...] = (),
) -> ParsedExpression:
    """Construct a ``ParsedExpression`` from a SymPy object.

    Parameters
    ----------
    symbolic:
        SymPy expression.
    source:
        Optional original source representation.
    format:
        Source format.
    parser:
        Parser identifier.
    assumptions:
        Optional symbolic assumptions.

    Returns
    -------
    ParsedExpression
        Canonical expression model.
    """
    if not isinstance(
        symbolic,
        sp.Basic,
    ):
        raise TypeError(
            "symbolic must be a SymPy Basic instance."
        )

    normalized = str(
        symbolic
    )

    resolved_source = (
        source
        if source is not None
        else normalized
    )

    metadata = ExpressionMetadata(
        source=resolved_source,
        normalized=normalized,
        format=format,
        parser=parser,
        assumptions=assumptions,
    )

    return ParsedExpression(
        source=resolved_source,
        symbolic=symbolic,
        variables=tuple(
            sorted(
                str(symbol)
                for symbol in symbolic.free_symbols
            )
        ),
        metadata=metadata,
    )


__all__ = [
    "ExpressionMetadata",
    "ParsedExpression",
    "expression_from_symbolic",
]
