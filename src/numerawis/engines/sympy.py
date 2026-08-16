"""SymPy backend adapter for symbolic mathematical computation.

The SymPy adapter provides symbolic operations behind a backend-oriented
interface. Higher-level Numerawis tools should depend on this adapter rather
than importing SymPy directly.

This module depends on the parsing and model layers but never on the
higher-level tools or verification layers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import sympy as sp

from numerawis.models.errors import ValidationError
from numerawis.parsing.expressions import (
    ParsedExpression,
    parse_expression,
)


class SympyEngine:
    """Backend adapter for SymPy symbolic computation.

    The engine exposes mathematical operations rather than exposing the
    SymPy module directly to higher application layers.

    Attributes
    ----------
    name:
        Stable backend identifier.
    """

    name = "sympy"

    def parse(
        self,
        expression: str,
    ) -> ParsedExpression:
        """Parse a mathematical expression.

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
        expression: str | sp.Basic | int | float,
    ) -> sp.Basic:
        """Simplify a symbolic expression.

        Parameters
        ----------
        expression:
            Textual, symbolic, or numeric expression.

        Returns
        -------
        sympy.Basic
            Simplified symbolic expression.
        """
        if isinstance(expression, (int, float)):
            symbolic = self._coerce_value(expression)
        elif isinstance(expression, sp.Basic):
            symbolic = expression
        else:
            symbolic = self._coerce_expression(
                expression
            )

        return sp.simplify(
            symbolic
        )

    def expand(
        self,
        expression: str | sp.Basic,
    ) -> sp.Basic:
        """Expand a symbolic expression.

        Parameters
        ----------
        expression:
            Textual or symbolic expression.

        Returns
        -------
        sympy.Basic
            Expanded symbolic expression.
        """
        symbolic = self._coerce_expression(
            expression
        )

        return sp.expand(
            symbolic
        )

    def factor(
        self,
        expression: str | sp.Basic,
    ) -> sp.Basic:
        """Factor a symbolic expression.

        Parameters
        ----------
        expression:
            Textual or symbolic expression.

        Returns
        -------
        sympy.Basic
            Factored symbolic expression.
        """
        symbolic = self._coerce_expression(
            expression
        )

        return sp.factor(
            symbolic
        )

    def differentiate(
        self,
        expression: str | sp.Basic,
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
        ValidationError
            If ``order`` is not positive.
        """
        if order < 1:
            raise ValidationError(
                "Derivative order must be at least 1.",
                operation="differentiate",
                parameter="order",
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
        expression: str | sp.Basic,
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

        Raises
        ------
        ValidationError
            If exactly one integration bound is supplied.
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
            raise ValidationError(
                "Both lower and upper bounds must be supplied together.",
                operation="integrate",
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
                self._coerce_value(
                    lower
                ),
                self._coerce_value(
                    upper
                ),
            ),
        )

    def substitute(
        self,
        expression: str | sp.Basic,
        substitutions: Mapping[
            str | sp.Symbol,
            Any,
        ],
    ) -> sp.Basic:
        """Substitute values into a symbolic expression.

        Parameters
        ----------
        expression:
            Expression being evaluated.
        substitutions:
            Symbol-to-value substitutions.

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

            normalized[symbol] = (
                self._coerce_value(
                    value
                )
            )

        return symbolic.subs(
            normalized
        )

    def solve(
        self,
        expression: str | sp.Basic,
        variables: str
        | Sequence[str | sp.Symbol],
    ) -> Any:
        """Solve an equation or expression.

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

        Raises
        ------
        ValidationError
            If no solving variables are supplied.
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
            raise ValidationError(
                "At least one solving variable is required.",
                operation="solve",
                parameter="variables",
            )

        return sp.solve(
            symbolic,
            normalized_variables,
            dict=True,
        )

    def limit(
        self,
        expression: str | sp.Basic,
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
            Direction accepted by SymPy, such as ``"+"``, ``"-"``,
            or ``"+-"``.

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
            self._coerce_value(
                point
            ),
            dir=direction,
        )

    def series(
        self,
        expression: str | sp.Basic,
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
        ValidationError
            If ``order`` is not positive.
        """
        if order < 1:
            raise ValidationError(
                "Series order must be at least 1.",
                operation="series",
                parameter="order",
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
            self._coerce_value(
                point
            ),
            order,
        )

    def remove_series_order(
        self,
        series: sp.Basic,
    ) -> sp.Basic:
        """Remove the big-``O`` remainder term from a series.

        Parameters
        ----------
        series:
            Series expansion produced by :meth:`series`.

        Returns
        -------
        sympy.Basic
            Polynomial part of the series with the ``O(...)`` term
            removed.  If the input has no order term, it is returned
            unchanged.
        """
        if isinstance(
            series,
            sp.Order,
        ):
            return sp.S.Zero

        return series.removeO()

    def evaluate(
        self,
        expression: str,
    ) -> Any:
        """Evaluate a mathematical expression and return a result.

        Parameters
        ----------
        expression:
            Mathematical expression represented as text.

        Returns
        -------
        Any
            Evaluated result.  Exact symbolic values are preserved;
            irrational or transcendental expressions are evaluated to
            floating-point when a numeric result is obtainable.
        """
        symbolic = self._coerce_expression(
            expression
        )

        if symbolic.is_number:
            return symbolic

        return symbolic.evalf()

    def compare(
        self,
        left: str,
        right: str,
    ) -> str:
        """Compare two mathematical expressions symbolically.

        Parameters
        ----------
        left:
            Left-hand expression.
        right:
            Right-hand expression.

        Returns
        -------
        str
            One of ``"equal"``, ``"not_equal"``, or
            ``"indeterminate"``.
        """
        left_expr = self._coerce_expression(
            left
        )
        right_expr = self._coerce_expression(
            right
        )

        difference = sp.simplify(
            left_expr - right_expr
        )

        if self._is_zero(difference):
            return "equal"

        if difference.is_zero is False:
            return "not_equal"

        return "indeterminate"

    @staticmethod
    def _is_zero(
        expression: sp.Basic,
    ) -> bool:
        """Determine whether an expression is provably zero."""
        if expression == sp.S.Zero:
            return True

        if expression.is_zero is True:
            return True

        try:
            simplified = sp.simplify(
                expression
            )
        except Exception:
            return False

        if simplified == sp.S.Zero:
            return True

        if simplified.is_zero is True:
            return True

        return False

    @staticmethod
    def _coerce_expression(
        expression: str | sp.Basic,
    ) -> sp.Basic:
        """Convert supported input into a SymPy expression.

        Parameters
        ----------
        expression:
            String or SymPy expression.

        Returns
        -------
        sympy.Basic
            SymPy expression.

        Raises
        ------
        ValidationError
            If the expression has an unsupported type.
        """
        if isinstance(
            expression,
            sp.Basic,
        ):
            return expression

        if not isinstance(
            expression,
            str,
        ):
            raise ValidationError(
                "Expression must be a string or SymPy expression.",
                operation="symbolic_expression",
                parameter="expression",
            )

        return parse_expression(
            expression
        ).symbolic

    @staticmethod
    def _coerce_symbol(
        variable: str | sp.Symbol,
    ) -> sp.Symbol:
        """Convert supported input into a SymPy symbol.

        Parameters
        ----------
        variable:
            String or SymPy symbol.

        Returns
        -------
        sympy.Symbol
            SymPy symbol.

        Raises
        ------
        ValidationError
            If the variable is invalid.
        """
        if isinstance(
            variable,
            sp.Symbol,
        ):
            return variable

        if (
            not isinstance(
                variable,
                str,
            )
            or not variable.strip()
        ):
            raise ValidationError(
                "Variable must be a non-empty string or SymPy symbol.",
                operation="symbolic_expression",
                parameter="variable",
            )

        return sp.Symbol(
            variable.strip()
        )

    def coerce_symbol(
        self,
        variable: str | sp.Symbol,
    ) -> sp.Symbol:
        """Public wrapper to coerce input into a SymPy symbol.

        Parameters
        ----------
        variable:
            String or SymPy symbol.

        Returns
        -------
        sympy.Symbol
            SymPy symbol.
        """
        return self._coerce_symbol(variable)

    def coerce_value(
        self,
        value: Any,
    ) -> Any:
        """Public wrapper to coerce input into a SymPy value.

        Parameters
        ----------
        value:
            Value to convert.

        Returns
        -------
        Any
            SymPy-compatible value.
        """
        return self._coerce_value(value)

    def cancel(
        self,
        expression: str | sp.Basic,
    ) -> sp.Basic:
        """Cancel common factors in a rational expression."""
        symbolic = self._coerce_expression(expression)
        return sp.cancel(symbolic)

    def apart(
        self,
        expression: str | sp.Basic,
        *,
        variable: str | None = None,
    ) -> sp.Basic:
        """Perform partial-fraction decomposition."""
        symbolic = self._coerce_expression(expression)
        if variable is not None:
            sym = self._coerce_symbol(variable)
            return sp.apart(symbolic, sym)
        return sp.apart(symbolic)

    def together(
        self,
        expression: str | sp.Basic,
    ) -> sp.Basic:
        """Combine rational terms into a common denominator."""
        symbolic = self._coerce_expression(expression)
        return sp.together(symbolic)

    def symbols(
        self,
        expression: str | sp.Basic,
    ) -> set[sp.Symbol]:
        """Extract free symbolic variables from an expression."""
        symbolic = self._coerce_expression(expression)
        return symbolic.free_symbols

    def to_latex(
        self,
        expression: str | sp.Basic,
    ) -> str:
        """Convert a symbolic expression to LaTeX."""
        symbolic = self._coerce_expression(expression)
        return sp.latex(symbolic)

    def matrix(
        self,
        data: list[list[Any]],
    ) -> sp.Matrix:
        """Create a SymPy Matrix from nested lists."""
        return sp.Matrix(data)

    def matrix_shape(
        self,
        data: list[list[Any]],
    ) -> tuple[int, int]:
        """Return (rows, columns) of a matrix."""
        mat = self.matrix(data)
        return mat.rows, mat.cols

    def determinant(
        self,
        data: list[list[Any]],
    ) -> Any:
        """Compute the determinant of a square matrix."""
        return self.matrix(data).det()

    def inverse(
        self,
        data: list[list[Any]],
    ) -> sp.Matrix:
        """Compute the inverse of a nonsingular matrix."""
        return self.matrix(data).inv()

    def solve_linear_system(
        self,
        matrix_data: list[list[Any]],
        vector_data: list[Any],
    ) -> Any:
        """Solve the linear system A x = b."""
        A = self.matrix(matrix_data)
        b = sp.Matrix(vector_data)
        return A.solve(b)

    def eigenvalues(
        self,
        data: list[list[Any]],
    ) -> dict[Any, int]:
        """Compute eigenvalues and algebraic multiplicities."""
        return self.matrix(data).eigenvals()

    def eigenvectors(
        self,
        data: list[list[Any]],
    ) -> list:
        """Compute eigenvalues and eigenvector bases."""
        return self.matrix(data).eigenvects()

    def rank(
        self,
        data: list[list[Any]],
    ) -> int:
        """Compute the rank of a matrix."""
        return self.matrix(data).rank()

    def trace(
        self,
        data: list[list[Any]],
    ) -> Any:
        """Compute the trace of a square matrix."""
        return self.matrix(data).trace()

    def transpose(
        self,
        data: list[list[Any]],
    ) -> sp.Matrix:
        """Transpose a matrix."""
        return self.matrix(data).T

    def matrix_multiply(
        self,
        left: list[list[Any]],
        right: list[list[Any]],
    ) -> sp.Matrix:
        """Multiply two compatible matrices."""
        return self.matrix(left) * self.matrix(right)

    def binomial_pmf(
        self,
        n: int,
        variable: str,
        p: Any,
    ) -> Any:
        """Return the symbolic binomial PMF."""
        k = self._coerce_symbol(variable)
        return sp.binomial(n, k) * p**k * (1 - p) ** (n - k)

    @staticmethod
    def _coerce_value(
        value: Any,
    ) -> Any:
        """Convert common textual values to SymPy values.

        Parameters
        ----------
        value:
            Value to convert.

        Returns
        -------
        Any
            SymPy-compatible value.

        Raises
        ------
        ValidationError
            If a textual value cannot be interpreted by SymPy.
        """
        if isinstance(
            value,
            sp.Basic,
        ):
            return value

        if isinstance(
            value,
            str,
        ):
            try:
                return sp.sympify(
                    value
                )
            except (
                sp.SympifyError,
                TypeError,
            ) as exc:
                raise ValidationError(
                    f"Unable to interpret symbolic value {value!r}.",
                    operation="symbolic_value",
                    parameter="value",
                    cause=str(exc),
                ) from exc

        return value


__all__ = [
    "SympyEngine",
]
