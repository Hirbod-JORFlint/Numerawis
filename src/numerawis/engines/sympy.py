"""SymPy backend adapter for symbolic mathematical computation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import sympy as sp

from numerawis.models.errors import ModelValidationError
from numerawis.parsing.expressions import ParsedExpression, parse_expression


class SympyEngine:
    """Backend adapter for SymPy symbolic computation.

    The engine exposes mathematical operations rather than exposing the
    SymPy module directly to higher application layers.
    """

    name = "sympy"

    def parse(self, expression: str) -> ParsedExpression:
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
        return parse_expression(expression)

    def evaluate(
        self,
        expression: str | sp.Basic,
    ) -> sp.Basic:
        """Evaluate and simplify a symbolic expression.

        Parameters
        ----------
        expression:
            Mathematical expression.

        Returns
        -------
        sympy.Basic
            Evaluated symbolic result.
        """
        symbolic = self._coerce_expression(expression)
        return sp.simplify(symbolic)

    def simplify(self, expression: str | sp.Basic) -> sp.Basic:
        """Simplify a symbolic expression."""
        symbolic = self._coerce_expression(expression)
        return sp.simplify(symbolic)

    def expand(self, expression: str | sp.Basic) -> sp.Basic:
        """Expand a symbolic expression."""
        symbolic = self._coerce_expression(expression)
        return sp.expand(symbolic)

    def factor(self, expression: str | sp.Basic) -> sp.Basic:
        """Factor a symbolic expression."""
        symbolic = self._coerce_expression(expression)
        return sp.factor(symbolic)

    def cancel(self, expression: str | sp.Basic) -> sp.Basic:
        """Cancel common factors in a rational expression."""
        symbolic = self._coerce_expression(expression)
        return sp.cancel(symbolic)

    def apart(
        self,
        expression: str | sp.Basic,
        *,
        variable: str | sp.Symbol | None = None,
    ) -> sp.Basic:
        """Decompose a rational expression into partial fractions."""
        symbolic = self._coerce_expression(expression)

        if variable is None:
            return sp.apart(symbolic)

        return sp.apart(
            symbolic,
            self._coerce_symbol(variable),
        )

    def together(self, expression: str | sp.Basic) -> sp.Basic:
        """Combine rational terms over a common denominator."""
        symbolic = self._coerce_expression(expression)
        return sp.together(symbolic)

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
        ModelValidationError
            If ``order`` is not positive.
        """
        if order < 1:
            raise ModelValidationError(
                "Derivative order must be at least 1."
            )

        symbolic = self._coerce_expression(expression)
        symbol = self._coerce_symbol(variable)

        return sp.diff(symbolic, symbol, order)

    def integrate(
        self,
        expression: str | sp.Basic,
        variable: str | sp.Symbol,
        *,
        lower: Any | None = None,
        upper: Any | None = None,
    ) -> sp.Basic:
        """Integrate an expression."""
        symbolic = self._coerce_expression(expression)
        symbol = self._coerce_symbol(variable)

        if (lower is None) != (upper is None):
            raise ModelValidationError(
                "Both lower and upper bounds must be supplied together."
            )

        if lower is None:
            return sp.integrate(symbolic, symbol)

        return sp.integrate(
            symbolic,
            (
                symbol,
                self._coerce_value(lower),
                self._coerce_value(upper),
            ),
        )

    def limit(
        self,
        expression: str | sp.Basic,
        variable: str | sp.Symbol,
        point: Any,
        *,
        direction: str = "+-",
    ) -> sp.Basic:
        """Compute a symbolic limit."""
        if direction not in {"+", "-", "+-"}:
            raise ModelValidationError(
                "direction must be '+', '-', or '+-'."
            )

        symbolic = self._coerce_expression(expression)
        symbol = self._coerce_symbol(variable)

        return sp.limit(
            symbolic,
            symbol,
            self._coerce_value(point),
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
        """
        if order < 1:
            raise ModelValidationError(
                "Series order must be at least 1."
            )

        symbolic = self._coerce_expression(expression)
        symbol = self._coerce_symbol(variable)

        return sp.series(
            symbolic,
            symbol,
            self._coerce_value(point),
            order,
        )

    def substitute(
        self,
        expression: str | sp.Basic,
        substitutions: Mapping[str | sp.Symbol, Any],
    ) -> sp.Basic:
        """Substitute values or expressions into a symbolic expression."""
        symbolic = self._coerce_expression(expression)

        if not substitutions:
            raise ModelValidationError(
                "At least one substitution is required."
            )

        normalized: dict[sp.Symbol, Any] = {}

        for key, value in substitutions.items():
            symbol = self._coerce_symbol(key)
            normalized[symbol] = self._coerce_value(value)

        return symbolic.subs(normalized)

    def compare(
        self,
        left: str | sp.Basic,
        right: str | sp.Basic,
    ) -> bool | None:
        """Determine symbolic equivalence between two expressions.

        Returns
        -------
        bool | None
            ``True`` when the expressions are provably equivalent,
            ``False`` when they are provably different, and ``None`` when
            SymPy cannot determine equivalence directly.
        """
        left_expression = self._coerce_expression(left)
        right_expression = self._coerce_expression(right)

        difference = sp.simplify(
            left_expression - right_expression
        )

        if difference == 0:
            return True

        if difference.is_zero is False:
            return False

        return None

    def symbols(
        self,
        expression: str | sp.Basic,
    ) -> set[sp.Symbol]:
        """Return free symbols appearing in an expression."""
        symbolic = self._coerce_expression(expression)
        return set(symbolic.free_symbols)

    def to_latex(
        self,
        expression: str | sp.Basic,
    ) -> str:
        """Convert an expression to LaTeX."""
        symbolic = self._coerce_expression(expression)
        return sp.latex(symbolic)

    def solve(
        self,
        expression: str | sp.Basic,
        variables: str | Sequence[str | sp.Symbol],
    ) -> Any:
        """Solve an equation or expression for specified variables."""
        symbolic = self._coerce_expression(expression)

        if isinstance(variables, (str, sp.Symbol)):
            normalized_variables = [
                self._coerce_symbol(variables)
            ]
        else:
            normalized_variables = [
                self._coerce_symbol(variable)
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

    def solve_equation(
        self,
        equation: str | sp.Basic,
        *,
        variable: str | sp.Symbol | None = None,
    ) -> Any:
        """Solve a single equation.

        If ``variable`` is omitted, all free symbols are used.
        """
        symbolic = self._coerce_equation(equation)

        if variable is None:
            variables = sorted(
                symbolic.free_symbols,
                key=lambda symbol: symbol.name,
            )
        else:
            variables = [self._coerce_symbol(variable)]

        if not variables:
            return []

        return sp.solve(
            symbolic,
            variables,
            dict=True,
        )

    def solve_system(
        self,
        equations: Sequence[str | sp.Basic],
        *,
        variables: Sequence[str | sp.Symbol] | None = None,
    ) -> Any:
        """Solve a system of equations."""
        if not equations:
            raise ModelValidationError(
                "At least one equation is required."
            )

        normalized_equations = [
            self._coerce_equation(equation)
            for equation in equations
        ]

        if variables is None:
            symbol_set: set[sp.Symbol] = set()

            for equation in normalized_equations:
                symbol_set.update(equation.free_symbols)

            normalized_variables = sorted(
                symbol_set,
                key=lambda symbol: symbol.name,
            )
        else:
            normalized_variables = [
                self._coerce_symbol(variable)
                for variable in variables
            ]

        if not normalized_variables:
            raise ModelValidationError(
                "At least one solving variable is required."
            )

        return sp.solve(
            normalized_equations,
            normalized_variables,
            dict=True,
        )

    def solve_inequality(
        self,
        inequality: str | sp.Relational,
        *,
        variable: str | sp.Symbol | None = None,
    ) -> Any:
        """Solve a symbolic inequality."""
        relation = self._coerce_relation(inequality)

        if variable is None:
            variables = sorted(
                relation.free_symbols,
                key=lambda symbol: symbol.name,
            )

            if len(variables) != 1:
                raise ModelValidationError(
                    "A single variable must be specified when the inequality "
                    "does not contain exactly one free symbol."
                )

            symbol = variables[0]
        else:
            symbol = self._coerce_symbol(variable)

        return sp.solve_univariate_inequality(
            relation,
            symbol,
        )

    def solve_polynomial(
        self,
        polynomial: str | sp.Basic,
        variable: str | sp.Symbol,
    ) -> Any:
        """Solve a polynomial equation."""
        symbolic = self._coerce_expression(polynomial)
        symbol = self._coerce_symbol(variable)

        try:
            polynomial_object = sp.Poly(
                symbolic,
                symbol,
            )
        except sp.PolynomialError as exc:
            raise ModelValidationError(
                f"Expression is not a polynomial in {symbol}."
            ) from exc

        if polynomial_object.is_zero:
            raise ModelValidationError(
                "The zero polynomial has infinitely many roots."
            )

        return sp.solve(
            polynomial_object.as_expr(),
            symbol,
        )

    def solve_numeric(
        self,
        equation: str | sp.Basic,
        variable: str | sp.Symbol,
        initial_guess: Any,
    ) -> Any:
        """Find a numerical root near an initial guess."""
        symbolic = self._coerce_equation(equation)
        symbol = self._coerce_symbol(variable)
        guess = self._coerce_value(initial_guess)

        try:
            return sp.nsolve(
                symbolic,
                symbol,
                guess,
            )
        except (
            ValueError,
            TypeError,
            ArithmeticError,
        ) as exc:
            raise ModelValidationError(
                "Numerical root solving failed for the supplied initial guess."
            ) from exc

    def check_solution(
        self,
        equation: str | sp.Basic,
        variable: str | sp.Symbol,
        candidate: Any,
    ) -> bool:
        """Check whether a candidate satisfies an equation."""
        symbolic = self._coerce_equation(equation)
        symbol = self._coerce_symbol(variable)
        candidate_value = self._coerce_value(candidate)

        residual = sp.simplify(
            symbolic.subs(symbol, candidate_value)
        )

        if residual == 0:
            return True

        if residual.is_zero is False:
            return False

        return bool(sp.simplify(residual) == 0)

    @staticmethod
    def _coerce_expression(
        expression: str | sp.Basic,
    ) -> sp.Basic:
        """Convert supported input into a SymPy expression."""
        if isinstance(expression, sp.Basic):
            return expression

        if not isinstance(expression, str):
            raise ModelValidationError(
                "Expression must be a string or SymPy expression."
            )

        try:
            return parse_expression(expression).symbolic
        except (ValueError, TypeError, sp.SympifyError) as exc:
            raise ModelValidationError(
                f"Unable to parse expression {expression!r}."
            ) from exc

    @classmethod
    def _coerce_equation(
        cls,
        equation: str | sp.Basic,
    ) -> sp.Basic:
        """Convert an equation into an expression equal to zero."""
        if isinstance(equation, sp.Equality):
            return sp.expand(
                equation.lhs - equation.rhs
            )

        if isinstance(equation, sp.Relational):
            return equation

        if not isinstance(equation, str):
            return cls._coerce_expression(equation)

        text = equation.strip()

        if text.count("=") == 1:
            left, right = text.split("=", 1)

            if not left.strip() or not right.strip():
                raise ModelValidationError(
                    "Both sides of an equation must be non-empty."
                )

            left_expression = cls._coerce_expression(left)
            right_expression = cls._coerce_expression(right)

            return sp.expand(
                left_expression - right_expression
            )

        return cls._coerce_expression(text)

    @classmethod
    def _coerce_relation(
        cls,
        relation: str | sp.Relational,
    ) -> sp.Relational:
        """Convert textual or symbolic inequality input."""
        if isinstance(relation, sp.Relational):
            return relation

        if not isinstance(relation, str):
            raise ModelValidationError(
                "Inequality must be a string or SymPy relation."
            )

        text = relation.strip()

        try:
            symbolic = sp.sympify(
                text,
                evaluate=False,
            )
        except (sp.SympifyError, TypeError) as exc:
            raise ModelValidationError(
                f"Unable to parse inequality {relation!r}."
            ) from exc

        if not isinstance(symbolic, sp.Relational):
            raise ModelValidationError(
                "Input must contain a valid symbolic inequality."
            )

        return symbolic

    @staticmethod
    def _coerce_symbol(
        variable: str | sp.Symbol,
    ) -> sp.Symbol:
        """Convert supported input into a SymPy symbol."""
        if isinstance(variable, sp.Symbol):
            return variable

        if not isinstance(variable, str) or not variable.strip():
            raise ModelValidationError(
                "Variable must be a non-empty string or SymPy symbol."
            )

        return sp.Symbol(variable.strip())

    @staticmethod
    def _coerce_value(value: Any) -> Any:
        """Convert common textual values to SymPy values."""
        if isinstance(value, sp.Basic):
            return value

        if isinstance(value, str):
            try:
                return sp.sympify(value)
            except (sp.SympifyError, TypeError) as exc:
                raise ModelValidationError(
                    f"Unable to interpret symbolic value {value!r}."
                ) from exc

        return value
