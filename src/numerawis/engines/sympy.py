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

    def coerce_value(self, value: Any) -> Any:
        """Convert a common Python or textual value to a SymPy value.

        Parameters
        ----------
        value:
            Numeric, symbolic, or textual value.

        Returns
        -------
        Any
            SymPy-compatible value.

        Raises
        ------
        ModelValidationError
            If a textual value cannot be interpreted by SymPy.
        """
        return self._coerce_value(value)

    def coerce_symbol(
        self,
        variable: str | sp.Symbol,
    ) -> sp.Symbol:
        """Convert a variable representation to a SymPy symbol."""
        return self._coerce_symbol(variable)

    def simplify(self, expression: str | sp.Basic) -> sp.Basic:
        """Simplify a symbolic expression."""
        return sp.simplify(
            self._coerce_expression(expression)
        )

    def expand(self, expression: str | sp.Basic) -> sp.Basic:
        """Expand a symbolic expression."""
        return sp.expand(
            self._coerce_expression(expression)
        )

    def factor(self, expression: str | sp.Basic) -> sp.Basic:
        """Factor a symbolic expression."""
        return sp.factor(
            self._coerce_expression(expression)
        )

    def cancel(self, expression: str | sp.Basic) -> sp.Basic:
        """Cancel common factors in a rational expression."""
        return sp.cancel(
            self._coerce_expression(expression)
        )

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
        return sp.together(
            self._coerce_expression(expression)
        )

    def differentiate(
        self,
        expression: str | sp.Basic,
        variable: str | sp.Symbol,
        *,
        order: int = 1,
    ) -> sp.Basic:
        """Differentiate an expression."""
        if order < 1:
            raise ModelValidationError(
                "Derivative order must be at least 1."
            )

        return sp.diff(
            self._coerce_expression(expression),
            self._coerce_symbol(variable),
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

        return sp.limit(
            self._coerce_expression(expression),
            self._coerce_symbol(variable),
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
        """Compute a Taylor or Laurent series."""
        if order < 1:
            raise ModelValidationError(
                "Series order must be at least 1."
            )

        return sp.series(
            self._coerce_expression(expression),
            self._coerce_symbol(variable),
            self._coerce_value(point),
            order,
        )

    def remove_series_order(
        self,
        series: sp.Basic,
    ) -> sp.Basic:
        """Remove the big-O remainder from a SymPy series."""
        if not isinstance(series, sp.Basic):
            raise ModelValidationError(
                "series must be a SymPy expression."
            )

        return series.removeO()

    def directional_derivative(
        self,
        expression: str | sp.Basic,
        variables: Sequence[str],
        direction: Sequence[Any],
    ) -> sp.Basic:
        """Compute a directional derivative."""
        if len(variables) != len(direction):
            raise ModelValidationError(
                "variables and direction must have the same length."
            )

        if not variables:
            raise ModelValidationError(
                "At least one variable is required."
            )

        symbolic = self._coerce_expression(expression)
        result = sp.Integer(0)

        for variable, component in zip(
            variables,
            direction,
            strict=True,
        ):
            result += (
                sp.diff(
                    symbolic,
                    self._coerce_symbol(variable),
                )
                * self._coerce_value(component)
            )

        return sp.simplify(result)

    def substitute(
        self,
        expression: str | sp.Basic,
        substitutions: Mapping[str | sp.Symbol, Any],
    ) -> sp.Basic:
        """Substitute values or expressions."""
        if not substitutions:
            raise ModelValidationError(
                "At least one substitution is required."
            )

        symbolic = self._coerce_expression(expression)

        normalized = {
            self._coerce_symbol(key): self._coerce_value(value)
            for key, value in substitutions.items()
        }

        return symbolic.subs(normalized)

    def compare(
        self,
        left: str | sp.Basic,
        right: str | sp.Basic,
    ) -> bool | None:
        """Determine symbolic equivalence."""
        difference = sp.simplify(
            self._coerce_expression(left)
            - self._coerce_expression(right)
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
        """Return free symbols."""
        return set(
            self._coerce_expression(expression).free_symbols
        )

    def to_latex(
        self,
        expression: str | sp.Basic,
    ) -> str:
        """Convert an expression to LaTeX."""
        return sp.latex(
            self._coerce_expression(expression)
        )

    def solve(
        self,
        expression: str | sp.Basic,
        variables: str | Sequence[str | sp.Symbol],
    ) -> Any:
        """Solve an expression for one or more variables."""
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
        """Solve a single equation."""
        symbolic = self._coerce_equation(equation)

        if variable is None:
            variables = sorted(
                symbolic.free_symbols,
                key=lambda symbol: symbol.name,
            )
        else:
            variables = [
                self._coerce_symbol(variable)
            ]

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
                symbol_set.update(
                    equation.free_symbols
                )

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
        """Solve a single-variable symbolic inequality."""
        relation = self._coerce_relation(inequality)

        if variable is None:
            variables = sorted(
                relation.free_symbols,
                key=lambda symbol: symbol.name,
            )

            if len(variables) != 1:
                raise ModelValidationError(
                    "A single variable must be specified when the "
                    "inequality does not contain exactly one free symbol."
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
        try:
            return sp.nsolve(
                self._coerce_equation(equation),
                self._coerce_symbol(variable),
                self._coerce_value(initial_guess),
            )
        except (
            ValueError,
            TypeError,
            ArithmeticError,
        ) as exc:
            raise ModelValidationError(
                "Numerical root solving failed for the supplied "
                "initial guess."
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

        return bool(
            sp.simplify(residual) == 0
        )

    # ------------------------------------------------------------------
    # Linear algebra
    # ------------------------------------------------------------------

    def matrix(
        self,
        values: Sequence[Sequence[Any]],
    ) -> sp.MatrixBase:
        """Construct a SymPy matrix from nested row data."""
        if not values:
            raise ModelValidationError(
                "Matrix data cannot be empty."
            )

        rows = [list(row) for row in values]

        if not rows[0]:
            raise ModelValidationError(
                "Matrix rows cannot be empty."
            )

        width = len(rows[0])

        if any(len(row) != width for row in rows):
            raise ModelValidationError(
                "All matrix rows must have the same length."
            )

        return sp.Matrix(
            [
                [
                    self._coerce_value(value)
                    for value in row
                ]
                for row in rows
            ]
        )

    def matrix_shape(
        self,
        matrix: Sequence[Sequence[Any]] | sp.MatrixBase,
    ) -> tuple[int, int]:
        """Return matrix dimensions."""
        return self._coerce_matrix(matrix).shape

    def determinant(
        self,
        matrix: Sequence[Sequence[Any]] | sp.MatrixBase,
    ) -> sp.Basic:
        """Compute a matrix determinant."""
        symbolic = self._coerce_matrix(matrix)

        if symbolic.rows != symbolic.cols:
            raise ModelValidationError(
                "Determinant requires a square matrix."
            )

        return sp.simplify(symbolic.det())

    def inverse(
        self,
        matrix: Sequence[Sequence[Any]] | sp.MatrixBase,
    ) -> sp.MatrixBase:
        """Compute an exact symbolic matrix inverse."""
        symbolic = self._coerce_matrix(matrix)

        if symbolic.rows != symbolic.cols:
            raise ModelValidationError(
                "Matrix inverse requires a square matrix."
            )

        try:
            return symbolic.inv()
        except (
            ValueError,
            sp.NonSquareMatrixError,
            sp.NonInvertibleMatrixError,
        ) as exc:
            raise ModelValidationError(
                "Matrix is not invertible."
            ) from exc

    def solve_linear_system(
        self,
        matrix: Sequence[Sequence[Any]] | sp.MatrixBase,
        vector: Sequence[Any] | sp.MatrixBase,
    ) -> sp.MatrixBase:
        """Solve ``A x = b`` exactly."""
        coefficient_matrix = self._coerce_matrix(matrix)
        right_hand_side = self._coerce_vector(vector)

        if coefficient_matrix.rows != coefficient_matrix.cols:
            raise ModelValidationError(
                "The coefficient matrix must be square."
            )

        if right_hand_side.rows != coefficient_matrix.rows:
            raise ModelValidationError(
                "The right-hand side dimension must match the "
                "coefficient matrix."
            )

        try:
            return coefficient_matrix.inv() * right_hand_side
        except (
            ValueError,
            sp.NonInvertibleMatrixError,
        ) as exc:
            raise ModelValidationError(
                "Linear system does not have a unique solution."
            ) from exc

    def eigenvalues(
        self,
        matrix: Sequence[Sequence[Any]] | sp.MatrixBase,
    ) -> dict[str, int]:
        """Compute exact eigenvalues and algebraic multiplicities."""
        symbolic = self._coerce_matrix(matrix)

        if symbolic.rows != symbolic.cols:
            raise ModelValidationError(
                "Eigenvalues require a square matrix."
            )

        return {
            str(value): int(multiplicity)
            for value, multiplicity in symbolic.eigenvals().items()
        }

    def eigenvectors(
        self,
        matrix: Sequence[Sequence[Any]] | sp.MatrixBase,
    ) -> list[dict[str, Any]]:
        """Compute exact eigenvalues and eigenvector bases."""
        symbolic = self._coerce_matrix(matrix)

        if symbolic.rows != symbolic.cols:
            raise ModelValidationError(
                "Eigenvectors require a square matrix."
            )

        result: list[dict[str, Any]] = []

        for eigenvalue, multiplicity, vectors in (
            symbolic.eigenvects()
        ):
            result.append(
                {
                    "eigenvalue": str(eigenvalue),
                    "algebraic_multiplicity": int(multiplicity),
                    "geometric_multiplicity": len(vectors),
                    "basis": [
                        [str(component) for component in vector]
                        for vector in vectors
                    ],
                }
            )

        return result

    def rank(
        self,
        matrix: Sequence[Sequence[Any]] | sp.MatrixBase,
    ) -> int:
        """Compute exact matrix rank."""
        return int(self._coerce_matrix(matrix).rank())

    def trace(
        self,
        matrix: Sequence[Sequence[Any]] | sp.MatrixBase,
    ) -> sp.Basic:
        """Compute the trace of a square matrix."""
        symbolic = self._coerce_matrix(matrix)

        if symbolic.rows != symbolic.cols:
            raise ModelValidationError(
                "Trace requires a square matrix."
            )

        return sp.simplify(symbolic.trace())

    def transpose(
        self,
        matrix: Sequence[Sequence[Any]] | sp.MatrixBase,
    ) -> sp.MatrixBase:
        """Transpose a matrix."""
        return self._coerce_matrix(matrix).T

    def matrix_multiply(
        self,
        left: Sequence[Sequence[Any]] | sp.MatrixBase,
        right: Sequence[Sequence[Any]] | sp.MatrixBase,
    ) -> sp.MatrixBase:
        """Multiply two matrices."""
        left_matrix = self._coerce_matrix(left)
        right_matrix = self._coerce_matrix(right)

        if left_matrix.cols != right_matrix.rows:
            raise ModelValidationError(
                "Matrix dimensions are incompatible for multiplication."
            )

        return left_matrix * right_matrix

    def _coerce_matrix(
        self,
        matrix: Sequence[Sequence[Any]] | sp.MatrixBase,
    ) -> sp.MatrixBase:
        """Convert supported matrix representations."""
        if isinstance(matrix, sp.MatrixBase):
            return matrix

        if isinstance(matrix, (str, bytes)):
            raise ModelValidationError(
                "Matrix must be nested numeric or symbolic sequences."
            )

        try:
            rows = [list(row) for row in matrix]
        except TypeError as exc:
            raise ModelValidationError(
                "Matrix must be a two-dimensional sequence."
            ) from exc

        return self.matrix(rows)

    def _coerce_vector(
        self,
        vector: Sequence[Any] | sp.MatrixBase,
    ) -> sp.MatrixBase:
        """Convert vector data into a column matrix."""
        if isinstance(vector, sp.MatrixBase):
            if vector.cols == 1:
                return vector

            if vector.rows == 1:
                return vector.T

            raise ModelValidationError(
                "Vector matrix must have exactly one dimension equal to 1."
            )

        try:
            values = list(vector)
        except TypeError as exc:
            raise ModelValidationError(
                "Vector must be a one-dimensional sequence."
            ) from exc

        return sp.Matrix(
            [
                self._coerce_value(value)
                for value in values
            ]
        )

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
        except (
            ValueError,
            TypeError,
            sp.SympifyError,
        ) as exc:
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

            return sp.expand(
                cls._coerce_expression(left)
                - cls._coerce_expression(right)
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

        try:
            symbolic = sp.sympify(
                relation.strip(),
                evaluate=False,
            )
        except (
            sp.SympifyError,
            TypeError,
        ) as exc:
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
        """Convert common textual values into SymPy values."""
        if isinstance(value, sp.Basic):
            return value

        if isinstance(value, str):
            try:
                return sp.sympify(value)
            except (
                sp.SympifyError,
                TypeError,
            ) as exc:
                raise ModelValidationError(
                    f"Unable to interpret symbolic value {value!r}."
                ) from exc

        return value
