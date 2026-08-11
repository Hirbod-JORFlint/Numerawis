"""SymPy backend adapter for symbolic mathematical computation.

The engine provides a stable Numerawis-facing interface over SymPy. Higher
layers should use this adapter for symbolic operations rather than importing
and manipulating SymPy directly whenever a corresponding engine operation
exists.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import sympy as sp

from numerawis.models.errors import ModelValidationError
from numerawis.models.expressions import ParsedExpression
from numerawis.parsing.expressions import parse_expression


class SympyEngine:
    """Backend adapter for SymPy symbolic computation.

    The engine exposes mathematical operations rather than exposing the
    SymPy module directly to higher application layers.
    """

    name = "sympy"

    def parse(
        self,
        expression: str,
    ) -> ParsedExpression:
        """Parse an expression using the Numerawis parser.

        Parameters
        ----------
        expression:
            Mathematical expression represented as text.

        Returns
        -------
        ParsedExpression
            Parsed symbolic expression.
        """
        return parse_expression(
            expression
        )

    def simplify(
        self,
        expression: str | ParsedExpression | sp.Basic,
    ) -> sp.Basic:
        """Simplify a symbolic expression.

        Parameters
        ----------
        expression:
            Textual, canonical, or SymPy expression.

        Returns
        -------
        sympy.Basic
            Simplified symbolic expression.
        """
        symbolic = self._coerce_expression(
            expression
        )
        return sp.simplify(
            symbolic
        )

    def expand(
        self,
        expression: str | ParsedExpression | sp.Basic,
    ) -> sp.Basic:
        """Expand a symbolic expression.

        Parameters
        ----------
        expression:
            Textual, canonical, or SymPy expression.

        Returns
        -------
        sympy.Basic
            Expanded expression.
        """
        symbolic = self._coerce_expression(
            expression
        )
        return sp.expand(
            symbolic
        )

    def factor(
        self,
        expression: str | ParsedExpression | sp.Basic,
    ) -> sp.Basic:
        """Factor a symbolic expression.

        Parameters
        ----------
        expression:
            Textual, canonical, or SymPy expression.

        Returns
        -------
        sympy.Basic
            Factored expression.
        """
        symbolic = self._coerce_expression(
            expression
        )
        return sp.factor(
            symbolic
        )

    def differentiate(
        self,
        expression: str | ParsedExpression | sp.Basic,
        variable: str | sp.Symbol,
        *,
        order: int = 1,
    ) -> sp.Basic:
        """Differentiate an expression.

        Parameters
        ----------
        expression:
            Expression to differentiate.
        variable:
            Differentiation variable.
        order:
            Derivative order.

        Returns
        -------
        sympy.Basic
            Differentiated expression.

        Raises
        ------
        ModelValidationError
            If ``order`` is not positive.
        """
        if order < 1:
            raise ModelValidationError(
                "Derivative order must be at least 1."
            )

        symbolic = self._coerce_expression(
            expression
        )
        symbol = self._coerce_symbol(
            variable
        )

        return sp.diff(
            symbolic,
            symbol,
            order,
        )

    def integrate(
        self,
        expression: str | ParsedExpression | sp.Basic,
        variable: str | sp.Symbol,
        *,
        lower: Any | None = None,
        upper: Any | None = None,
    ) -> sp.Basic:
        """Integrate an expression.

        Parameters
        ----------
        expression:
            Expression to integrate.
        variable:
            Integration variable.
        lower:
            Optional lower integration bound.
        upper:
            Optional upper integration bound.

        Returns
        -------
        sympy.Basic
            Symbolic indefinite or definite integral.
        """
        symbolic = self._coerce_expression(
            expression
        )
        symbol = self._coerce_symbol(
            variable
        )

        if (lower is None) != (
            upper is None
        ):
            raise ModelValidationError(
                "Both lower and upper bounds must be supplied together."
            )

        if lower is None:
            return sp.integrate(
                symbolic,
                symbol,
            )

        return sp.integrate(
            symbolic,
            (
                symbol,
                self.coerce_value(
                    lower
                ),
                self.coerce_value(
                    upper
                ),
            ),
        )

    def substitute(
        self,
        expression: str | ParsedExpression | sp.Basic,
        substitutions: Mapping[
            str | sp.Symbol,
            Any,
        ],
    ) -> sp.Basic:
        """Substitute values or expressions into a symbolic expression.

        Parameters
        ----------
        expression:
            Expression being evaluated.
        substitutions:
            Symbol-to-value or symbol-to-expression mappings.

        Returns
        -------
        sympy.Basic
            Substituted expression.
        """
        symbolic = self._coerce_expression(
            expression
        )

        normalized: dict[
            sp.Symbol,
            Any,
        ] = {}

        for key, value in substitutions.items():
            symbol = self._coerce_symbol(
                key
            )
            normalized[
                symbol
            ] = self.coerce_value(
                value
            )

        return symbolic.subs(
            normalized
        )

    def solve(
        self,
        expression: str | ParsedExpression | sp.Basic,
        variables: str
        | sp.Symbol
        | Sequence[str | sp.Symbol],
    ) -> Any:
        """Solve an equation or symbolic constraint.

        Parameters
        ----------
        expression:
            Equation or expression interpreted by SymPy.
        variables:
            One or more solving variables.

        Returns
        -------
        Any
            SymPy solution representation.
        """
        symbolic = self._coerce_expression(
            expression
        )

        if isinstance(
            variables,
            (str, sp.Symbol),
        ):
            normalized_variables = [
                self._coerce_symbol(
                    variables
                )
            ]
        else:
            normalized_variables = [
                self._coerce_symbol(
                    variable
                )
                for variable in variables
            ]

        if not normalized_variables:
            raise ModelValidationError(
                "At least one solving variable is required."
            )

        return sp.solve(
            symbolic,
            normalized_variables,
            dict=True,
        )

    def limit(
        self,
        expression: str | ParsedExpression | sp.Basic,
        variable: str | sp.Symbol,
        point: Any,
        *,
        direction: str = "+-",
    ) -> sp.Basic:
        """Compute a symbolic limit.

        Parameters
        ----------
        expression:
            Expression whose limit is required.
        variable:
            Limit variable.
        point:
            Point at which the limit is evaluated.
        direction:
            Direction accepted by SymPy, such as ``"+"``, ``"-"``, or
            ``"+-"``.

        Returns
        -------
        sympy.Basic
            Symbolic limit.
        """
        symbolic = self._coerce_expression(
            expression
        )
        symbol = self._coerce_symbol(
            variable
        )

        return sp.limit(
            symbolic,
            symbol,
            self.coerce_value(
                point
            ),
            dir=direction,
        )

    def series(
        self,
        expression: str | ParsedExpression | sp.Basic,
        variable: str | sp.Symbol,
        point: Any = 0,
        *,
        order: int = 6,
    ) -> sp.Basic:
        """Compute a Taylor or Laurent series.

        Parameters
        ----------
        expression:
            Expression to expand.
        variable:
            Expansion variable.
        point:
            Expansion point.
        order:
            Number of terms requested by SymPy.

        Returns
        -------
        sympy.Basic
            Series representation.

        Raises
        ------
        ModelValidationError
            If ``order`` is not positive.
        """
        if order < 1:
            raise ModelValidationError(
                "Series order must be at least 1."
            )

        symbolic = self._coerce_expression(
            expression
        )
        symbol = self._coerce_symbol(
            variable
        )

        return sp.series(
            symbolic,
            symbol,
            self.coerce_value(
                point
            ),
            order,
        )

    def coerce_expression(
        self,
        expression: str | ParsedExpression | sp.Basic,
    ) -> sp.Basic:
        """Convert supported input into a SymPy expression.

        Parameters
        ----------
        expression:
            Textual, canonical, or SymPy expression.

        Returns
        -------
        sympy.Basic
            SymPy expression.
        """
        return self._coerce_expression(
            expression
        )

    def coerce_symbol(
        self,
        variable: str | sp.Symbol,
    ) -> sp.Symbol:
        """Convert supported input into a SymPy symbol.

        Parameters
        ----------
        variable:
            Symbol name or SymPy symbol.

        Returns
        -------
        sympy.Symbol
            SymPy symbol.
        """
        return self._coerce_symbol(
            variable
        )

    def coerce_value(
        self,
        value: Any,
    ) -> Any:
        """Convert a common external value into a SymPy-compatible value.

        Parameters
        ----------
        value:
            SymPy object, textual mathematical value, or native numeric
            value.

        Returns
        -------
        Any
            SymPy-compatible representation.

        Raises
        ------
        ModelValidationError
            If a textual value cannot be interpreted symbolically.
        """
        if isinstance(
            value,
            sp.Basic,
        ):
            return value

        if isinstance(
            value,
            ParsedExpression,
        ):
            return value.symbolic

        if isinstance(
            value,
            str,
        ):
            try:
                return parse_expression(
                    value
                ).symbolic
            except ModelValidationError:
                try:
                    return sp.sympify(
                        value
                    )
                except (
                    sp.SympifyError,
                    TypeError,
                    ValueError,
                ) as exc:
                    raise ModelValidationError(
                        f"Unable to interpret symbolic value {value!r}."
                    ) from exc

        return value

    @staticmethod
    def _coerce_expression(
        expression: str
        | ParsedExpression
        | sp.Basic,
    ) -> sp.Basic:
        """Internal expression coercion implementation."""
        if isinstance(
            expression,
            ParsedExpression,
        ):
            return expression.symbolic

        if isinstance(
            expression,
            sp.Basic,
        ):
            return expression

        if not isinstance(
            expression,
            str,
        ):
            raise ModelValidationError(
                "Expression must be a string, ParsedExpression, "
                "or SymPy expression."
            )

        return parse_expression(
            expression
        ).symbolic

    @staticmethod
    def _coerce_symbol(
        variable: str | sp.Symbol,
    ) -> sp.Symbol:
        """Internal symbol coercion implementation."""
        if isinstance(
            variable,
            sp.Symbol,
        ):
            return variable

        if not isinstance(
            variable,
            str,
        ) or not variable.strip():
            raise ModelValidationError(
                "Variable must be a non-empty string or SymPy symbol."
            )

        return sp.Symbol(
            variable.strip()
        )

    def _coerce_value(
        self,
        value: Any,
    ) -> Any:
        """Backward-compatible private alias for ``coerce_value``."""
        return self.coerce_value(
            value
        )


__all__ = [
    "SympyEngine",
]
