"""Canonical mathematical equation and inequality models.

This module defines the representation of mathematical relations used by
Numerawis.

An equation is deliberately modeled separately from an expression. An
expression represents a mathematical object such as ``x**2 + 1`` whereas an
equation or inequality represents a relation between two expressions.

The model is backend-independent at the API level while using SymPy as the
canonical symbolic relation representation.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

import sympy as sp

from numerawis.models.errors import ModelValidationError
from numerawis.models.expressions import (
    ParsedExpression,
    expression_from_symbolic,
)
from numerawis.parsing.expressions import parse_expression


class Relation(str, Enum):
    """Supported mathematical relation operators."""

    EQUAL = "="
    NOT_EQUAL = "!="
    LESS_THAN = "<"
    LESS_EQUAL = "<="
    GREATER_THAN = ">"
    GREATER_EQUAL = ">="


@dataclass(frozen=True)
class EquationDomain:
    """Optional domain constraints associated with an equation.

    Parameters
    ----------
    description:
        Human-readable domain description.
    constraints:
        Symbolic constraints restricting the admissible solution set.
    """

    description: str | None = None
    constraints: tuple[
        ParsedExpression,
        ...,
    ] = ()

    def __post_init__(self) -> None:
        """Validate domain metadata."""
        if self.description is not None:
            if not isinstance(
                self.description,
                str,
            ):
                raise TypeError(
                    "Domain description must be a string or None."
                )

            if not self.description.strip():
                raise ValueError(
                    "Domain description must not be empty."
                )

    def to_dict(self) -> dict[str, Any]:
        """Return a serializable domain representation."""
        return {
            "description": self.description,
            "constraints": [
                constraint.normalized
                for constraint in self.constraints
            ],
        }


@dataclass(frozen=True)
class Equation:
    """Canonical mathematical relation between two expressions.

    Parameters
    ----------
    lhs:
        Left-hand mathematical expression.
    rhs:
        Right-hand mathematical expression.
    relation:
        Relation connecting the two sides.
    domain:
        Optional domain information.
    assumptions:
        Optional symbolic assumptions associated with the relation.

    Examples
    --------
    An ordinary equation is represented as

    ``Equation.from_strings("x^2", "4")``.

    An inequality can be represented as

    ``Equation.from_strings("x", "4", relation=Relation.LESS_EQUAL)``.
    """

    lhs: ParsedExpression
    rhs: ParsedExpression
    relation: Relation = Relation.EQUAL
    domain: EquationDomain | None = None
    assumptions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate and normalize equation metadata."""
        if not isinstance(
            self.lhs,
            ParsedExpression,
        ):
            raise TypeError(
                "lhs must be a ParsedExpression."
            )

        if not isinstance(
            self.rhs,
            ParsedExpression,
        ):
            raise TypeError(
                "rhs must be a ParsedExpression."
            )

        if not isinstance(
            self.relation,
            Relation,
        ):
            try:
                normalized_relation = Relation(
                    self.relation
                )
            except (
                TypeError,
                ValueError,
            ) as exc:
                raise ModelValidationError(
                    f"Unsupported relation: {self.relation!r}."
                ) from exc

            object.__setattr__(
                self,
                "relation",
                normalized_relation,
            )

        normalized_assumptions = tuple(
            assumption.strip()
            for assumption in self.assumptions
            if isinstance(
                assumption,
                str,
            )
            and assumption.strip()
        )

        object.__setattr__(
            self,
            "assumptions",
            normalized_assumptions,
        )

    @classmethod
    def from_strings(
        cls,
        lhs: str,
        rhs: str,
        *,
        relation: Relation = Relation.EQUAL,
        domain: EquationDomain | None = None,
        assumptions: Iterable[str] = (),
    ) -> Equation:
        """Construct an equation from textual expressions.

        Parameters
        ----------
        lhs:
            Left-hand expression.
        rhs:
            Right-hand expression.
        relation:
            Mathematical relation.
        domain:
            Optional domain constraints.
        assumptions:
            Optional symbolic assumptions.

        Returns
        -------
        Equation
            Canonical equation model.
        """
        return cls(
            lhs=parse_expression(
                lhs
            ),
            rhs=parse_expression(
                rhs
            ),
            relation=relation,
            domain=domain,
            assumptions=tuple(
                assumptions
            ),
        )

    @classmethod
    def from_symbolic(
        cls,
        relation: sp.Basic,
        *,
        source: str | None = None,
        domain: EquationDomain | None = None,
        assumptions: Iterable[str] = (),
    ) -> Equation:
        """Construct an equation from a SymPy relational object.

        Parameters
        ----------
        relation:
            SymPy equality or inequality.
        source:
            Optional source representation.
        domain:
            Optional domain constraints.
        assumptions:
            Optional symbolic assumptions.

        Returns
        -------
        Equation
            Canonical equation model.

        Raises
        ------
        ModelValidationError
            If ``relation`` is not a supported SymPy relational object.
        """
        if not isinstance(
            relation,
            sp.Relational,
        ):
            raise ModelValidationError(
                "Expected a SymPy relational expression."
            )

        relation_type = _relation_from_sympy(
            relation
        )

        lhs_source = (
            source
            if source is not None
            else str(
                relation.lhs
            )
        )

        lhs = expression_from_symbolic(
            relation.lhs,
            source=lhs_source,
        )

        rhs = expression_from_symbolic(
            relation.rhs,
            source=str(
                relation.rhs
            ),
        )

        return cls(
            lhs=lhs,
            rhs=rhs,
            relation=relation_type,
            domain=domain,
            assumptions=tuple(
                assumptions
            ),
        )

    @property
    def variables(self) -> tuple[str, ...]:
        """Return all free variable names occurring in the relation."""
        return tuple(
            sorted(
                {
                    *self.lhs.variables,
                    *self.rhs.variables,
                }
            )
        )

    @property
    def free_symbols(self) -> frozenset[sp.Symbol]:
        """Return all free SymPy symbols occurring in the relation."""
        return frozenset(
            {
                *self.lhs.free_symbols,
                *self.rhs.free_symbols,
            }
        )

    @property
    def is_equality(self) -> bool:
        """Return whether the relation is an equality."""
        return self.relation is Relation.EQUAL

    @property
    def is_inequality(self) -> bool:
        """Return whether the relation is an inequality."""
        return self.relation is not Relation.EQUAL

    @property
    def residual(self) -> sp.Basic:
        """Return the symbolic left-minus-right residual.

        For equality relations, a solution satisfies the relation when this
        residual is zero. For inequalities, the sign of the residual must be
        interpreted together with ``relation``.
        """
        return sp.expand(
            self.lhs.symbolic
            - self.rhs.symbolic
        )

    def to_sympy(self) -> sp.Relational:
        """Convert the relation into its SymPy representation.

        Returns
        -------
        sympy.Relational
            SymPy equality or inequality.
        """
        relation_constructor = {
            Relation.EQUAL: sp.Eq,
            Relation.NOT_EQUAL: sp.Ne,
            Relation.LESS_THAN: sp.Lt,
            Relation.LESS_EQUAL: sp.Le,
            Relation.GREATER_THAN: sp.Gt,
            Relation.GREATER_EQUAL: sp.Ge,
        }[
            self.relation
        ]

        return relation_constructor(
            self.lhs.symbolic,
            self.rhs.symbolic,
        )

    def contains_variable(
        self,
        variable: str | sp.Symbol,
    ) -> bool:
        """Return whether a variable occurs in the relation.

        Parameters
        ----------
        variable:
            Variable name or SymPy symbol.

        Returns
        -------
        bool
            Whether the variable occurs on either side.
        """
        name = (
            str(variable)
            if isinstance(
                variable,
                sp.Symbol,
            )
            else variable.strip()
        )

        if not name:
            return False

        return name in self.variables

    def with_relation(
        self,
        relation: Relation,
    ) -> Equation:
        """Return a copy with a different relation operator."""
        return Equation(
            lhs=self.lhs,
            rhs=self.rhs,
            relation=relation,
            domain=self.domain,
            assumptions=self.assumptions,
        )

    def substitute(
        self,
        substitutions: Mapping[
            str | sp.Symbol,
            Any,
        ],
    ) -> Equation:
        """Substitute values into both sides of the relation.

        Parameters
        ----------
        substitutions:
            Symbol-to-value or symbol-to-expression mappings.

        Returns
        -------
        Equation
            New substituted equation.
        """
        lhs_symbolic = self.lhs.symbolic.subs(
            _normalize_substitutions(
                substitutions
            )
        )

        rhs_symbolic = self.rhs.symbolic.subs(
            _normalize_substitutions(
                substitutions
            )
        )

        return Equation(
            lhs=expression_from_symbolic(
                lhs_symbolic,
                source=self.lhs.source,
            ),
            rhs=expression_from_symbolic(
                rhs_symbolic,
                source=self.rhs.source,
            ),
            relation=self.relation,
            domain=self.domain,
            assumptions=self.assumptions,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a serializable equation representation."""
        result: dict[str, Any] = {
            "lhs": self.lhs.normalized,
            "rhs": self.rhs.normalized,
            "relation": self.relation.value,
            "variables": list(
                self.variables
            ),
            "assumptions": list(
                self.assumptions
            ),
        }

        if self.domain is not None:
            result["domain"] = (
                self.domain.to_dict()
            )

        return result

    def __str__(self) -> str:
        """Return a readable mathematical representation."""
        return (
            f"{self.lhs.normalized} "
            f"{self.relation.value} "
            f"{self.rhs.normalized}"
        )


def equation_from_string(
    expression: str,
) -> Equation:
    """Parse a simple textual equation or inequality.

    Parameters
    ----------
    expression:
        Text containing exactly one top-level relation.

    Returns
    -------
    Equation
        Canonical equation model.

    Raises
    ------
    ModelValidationError
        If the input contains no supported top-level relation or contains
        multiple relations.
    """
    if not isinstance(
        expression,
        str,
    ):
        raise ModelValidationError(
            "Equation must be a string."
        )

    source = expression.strip()

    if not source:
        raise ModelValidationError(
            "Equation must not be empty."
        )

    relation = _find_relation(
        source
    )

    if relation is None:
        raise ModelValidationError(
            "No supported top-level equation or inequality relation found."
        )

    operator, position = relation

    lhs_source = source[
        :position
    ].strip()

    rhs_source = source[
        position + len(operator):
    ].strip()

    if not lhs_source or not rhs_source:
        raise ModelValidationError(
            "Both sides of an equation must be non-empty."
        )

    return Equation.from_strings(
        lhs_source,
        rhs_source,
        relation=Relation(
            operator
        ),
    )


def equation_from_latex_parts(
    lhs: ParsedExpression,
    rhs: ParsedExpression,
    *,
    relation: Relation = Relation.EQUAL,
) -> Equation:
    """Construct an equation from already parsed LaTeX expression parts.

    Parameters
    ----------
    lhs:
        Parsed left-hand expression.
    rhs:
        Parsed right-hand expression.
    relation:
        Mathematical relation.

    Returns
    -------
    Equation
        Canonical equation model.
    """
    return Equation(
        lhs=lhs,
        rhs=rhs,
        relation=relation,
    )


def _relation_from_sympy(
    relation: sp.Relational,
) -> Relation:
    """Map a SymPy relational class to a Numerawis relation."""
    mapping = {
        sp.Equality: Relation.EQUAL,
        sp.Unequality: Relation.NOT_EQUAL,
        sp.StrictLessThan: Relation.LESS_THAN,
        sp.LessThan: Relation.LESS_EQUAL,
        sp.StrictGreaterThan: Relation.GREATER_THAN,
        sp.GreaterThan: Relation.GREATER_EQUAL,
    }

    for symbolic_type, normalized in mapping.items():
        if isinstance(
            relation,
            symbolic_type,
        ):
            return normalized

    raise ModelValidationError(
        f"Unsupported SymPy relation type: "
        f"{type(relation).__name__}."
    )


def _normalize_substitutions(
    substitutions: Mapping[
        str | sp.Symbol,
        Any,
    ],
) -> dict[sp.Symbol, Any]:
    """Normalize substitution keys and values."""
    normalized: dict[
        sp.Symbol,
        Any,
    ] = {}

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
            raise ModelValidationError(
                "Substitution keys must be strings or SymPy symbols."
            )

        if isinstance(
            value,
            ParsedExpression,
        ):
            normalized[
                symbol
            ] = value.symbolic
        elif isinstance(
            value,
            sp.Basic,
        ):
            normalized[
                symbol
            ] = value
        elif isinstance(
            value,
            str,
        ):
            try:
                normalized[
                    symbol
                ] = parse_expression(
                    value
                ).symbolic
            except ModelValidationError as exc:
                raise ModelValidationError(
                    f"Unable to parse substitution value {value!r}."
                ) from exc
        else:
            normalized[
                symbol
            ] = value

    return normalized


def _find_relation(
    source: str,
) -> tuple[str, int] | None:
    """Find exactly one supported top-level relation."""
    operators = (
        ">=",
        "<=",
        "!=",
        "=",
        ">",
        "<",
    )

    matches: list[
        tuple[str, int]
    ] = []

    stack: list[str] = []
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

        if character in "([{":
            stack.append(
                character
            )
            index += 1
            continue

        if character in ")]}":
            if stack:
                stack.pop()

            index += 1
            continue

        if stack:
            index += 1
            continue

        matched = False

        for operator in operators:
            if source.startswith(
                operator,
                index,
            ):
                # Avoid treating ``==`` as two independent equalities.
                if operator == "=":
                    if (
                        index > 0
                        and source[index - 1] in "<>!="
                    ):
                        continue

                    if (
                        index + 1 < len(source)
                        and source[index + 1] == "="
                    ):
                        continue

                matches.append(
                    (
                        operator,
                        index,
                    )
                )

                index += len(
                    operator
                )

                matched = True
                break

        if not matched:
            index += 1

    if len(matches) != 1:
        if not matches:
            return None

        raise ModelValidationError(
            "Equation must contain exactly one top-level relation."
        )

    return matches[0]


__all__ = [
    "Equation",
    "EquationDomain",
    "Relation",
    "equation_from_latex_parts",
    "equation_from_string",
]
