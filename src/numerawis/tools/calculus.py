"""High-level calculus operations for Numerawis."""

from __future__ import annotations

from typing import Any

from numerawis.engines import SympyEngine
from numerawis.models.errors import ModelValidationError


class CalculusTool:
    """Reasoning-oriented interface for symbolic calculus."""

    name = "calculus"

    def __init__(
        self,
        *,
        engine: SympyEngine | None = None,
    ) -> None:
        """Initialize the calculus tool."""
        self.engine = engine or SympyEngine()

    def differentiate(
        self,
        expression: str,
        variable: str,
        *,
        order: int = 1,
        simplify: bool = True,
    ) -> dict[str, Any]:
        """Differentiate an expression."""
        self._validate_expression(expression)
        self._validate_variable(variable)

        if order < 1:
            raise ModelValidationError(
                "order must be at least 1."
            )

        result = self.engine.differentiate(
            expression,
            variable,
            order=order,
        )

        if simplify:
            result = self.engine.simplify(result)

        return self._result(
            result=str(result),
            method="sympy.diff",
            verification={"symbolic": True},
        )

    def gradient(
        self,
        expression: str,
        variables: list[str],
        *,
        simplify: bool = True,
    ) -> dict[str, Any]:
        """Compute the symbolic gradient of a scalar expression."""
        self._validate_expression(expression)

        if not variables:
            raise ModelValidationError(
                "At least one variable is required."
            )

        normalized_variables: list[str] = []

        for variable in variables:
            self._validate_variable(variable)

            if variable in normalized_variables:
                raise ModelValidationError(
                    f"Duplicate gradient variable: {variable!r}."
                )

            normalized_variables.append(variable)

        gradient: dict[str, str] = {}

        for variable in normalized_variables:
            derivative = self.engine.differentiate(
                expression,
                variable,
            )

            if simplify:
                derivative = self.engine.simplify(derivative)

            gradient[variable] = str(derivative)

        return self._result(
            result=gradient,
            method="sympy.gradient",
            verification={"symbolic": True},
        )

    def hessian(
        self,
        expression: str,
        variables: list[str],
        *,
        simplify: bool = True,
    ) -> dict[str, Any]:
        """Compute the symbolic Hessian matrix."""
        self._validate_expression(expression)

        if not variables:
            raise ModelValidationError(
                "At least one variable is required."
            )

        for variable in variables:
            self._validate_variable(variable)

        if len(set(variables)) != len(variables):
            raise ModelValidationError(
                "Hessian variables must be unique."
            )

        matrix: list[list[str]] = []

        for row_variable in variables:
            row: list[str] = []

            for column_variable in variables:
                first_derivative = self.engine.differentiate(
                    expression,
                    row_variable,
                )

                second_derivative = self.engine.differentiate(
                    first_derivative,
                    column_variable,
                )

                if simplify:
                    second_derivative = self.engine.simplify(
                        second_derivative
                    )

                row.append(str(second_derivative))

            matrix.append(row)

        return self._result(
            result={
                "variables": variables,
                "matrix": matrix,
            },
            method="sympy.hessian",
            verification={"symbolic": True},
        )

    def integrate(
        self,
        expression: str,
        variable: str,
        *,
        lower: str | int | float | None = None,
        upper: str | int | float | None = None,
        simplify: bool = True,
    ) -> dict[str, Any]:
        """Compute an indefinite or definite integral."""
        self._validate_expression(expression)
        self._validate_variable(variable)

        if (lower is None) != (upper is None):
            raise ModelValidationError(
                "Both lower and upper must be provided for a "
                "definite integral."
            )

        result = self.engine.integrate(
            expression,
            variable,
            lower=lower,
            upper=upper,
        )

        if simplify:
            result = self.engine.simplify(result)

        method = (
            "sympy.integrate.definite"
            if lower is not None
            else "sympy.integrate.indefinite"
        )

        return self._result(
            result=str(result),
            method=method,
            verification={"symbolic": True},
        )

    def limit(
        self,
        expression: str,
        variable: str,
        point: str | int | float,
        *,
        direction: str = "+-",
        simplify: bool = True,
    ) -> dict[str, Any]:
        """Compute a symbolic limit."""
        self._validate_expression(expression)
        self._validate_variable(variable)

        if direction not in {"+", "-", "+-"}:
            raise ModelValidationError(
                "direction must be '+', '-', or '+-'."
            )

        result = self.engine.limit(
            expression,
            variable,
            point,
            direction=direction,
        )

        if simplify:
            result = self.engine.simplify(result)

        return self._result(
            result=str(result),
            method="sympy.limit",
            verification={"symbolic": True},
        )

    def series(
        self,
        expression: str,
        variable: str,
        *,
        point: str | int | float = 0,
        order: int = 6,
    ) -> dict[str, Any]:
        """Compute a Taylor or Laurent series."""
        self._validate_expression(expression)
        self._validate_variable(variable)

        if order < 1:
            raise ModelValidationError(
                "order must be at least 1."
            )

        result = self.engine.series(
            expression,
            variable,
            point,
            order=order,
        )

        return self._result(
            result=str(result),
            method="sympy.series",
            verification={"symbolic": True},
        )

    def taylor_polynomial(
        self,
        expression: str,
        variable: str,
        *,
        point: str | int | float = 0,
        degree: int = 5,
    ) -> dict[str, Any]:
        """Compute a Taylor polynomial through the requested degree."""
        self._validate_expression(expression)
        self._validate_variable(variable)

        if degree < 0:
            raise ModelValidationError(
                "degree must be non-negative."
            )

        series = self.engine.series(
            expression,
            variable,
            point,
            order=degree + 1,
        )

        polynomial = self.engine.remove_series_order(series)

        return self._result(
            result=str(polynomial),
            method="sympy.series",
            verification={
                "symbolic": True,
                "remainder": (
                    f"O(({variable} - ({point}))**{degree + 1})"
                ),
            },
        )

    def directional_derivative(
        self,
        expression: str,
        variables: list[str],
        direction: list[str | int | float],
    ) -> dict[str, Any]:
        """Compute a symbolic directional derivative."""
        self._validate_expression(expression)

        if not variables:
            raise ModelValidationError(
                "At least one variable is required."
            )

        if len(variables) != len(direction):
            raise ModelValidationError(
                "variables and direction must have the same length."
            )

        for variable in variables:
            self._validate_variable(variable)

        derivative = self.engine.directional_derivative(
            expression,
            variables,
            direction,
        )

        return self._result(
            result=str(derivative),
            method="sympy.directional_derivative",
            verification={"symbolic": True},
        )

    def stationary_points(
        self,
        expression: str,
        variable: str,
    ) -> dict[str, Any]:
        """Find symbolic stationary points of a one-variable function."""
        self._validate_expression(expression)
        self._validate_variable(variable)

        derivative = self.engine.differentiate(
            expression,
            variable,
        )

        solutions = self.engine.solve(
            derivative,
            variable,
        )

        return self._result(
            result={
                "derivative": str(
                    self.engine.simplify(derivative)
                ),
                "stationary_points": self._serialize(solutions),
            },
            method="sympy.diff+solve",
            verification={"symbolic": True},
        )

    @staticmethod
    def _validate_expression(expression: str) -> None:
        """Validate an expression string."""
        if not isinstance(expression, str):
            raise ModelValidationError(
                "expression must be a string."
            )

        if not expression.strip():
            raise ModelValidationError(
                "expression cannot be empty."
            )

    @staticmethod
    def _validate_variable(variable: str) -> None:
        """Validate a symbolic variable name."""
        if not isinstance(variable, str):
            raise ModelValidationError(
                "variable must be a string."
            )

        if not variable.strip():
            raise ModelValidationError(
                "variable cannot be empty."
            )

    @staticmethod
    def _serialize(value: Any) -> Any:
        """Convert symbolic structures into JSON-friendly structures."""
        if value is None or isinstance(
            value,
            (str, int, float, bool),
        ):
            return value

        if isinstance(value, dict):
            return {
                str(key): CalculusTool._serialize(item)
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple, set)):
            return [
                CalculusTool._serialize(item)
                for item in value
            ]

        return str(value)

    @staticmethod
    def _result(
        *,
        result: Any,
        method: str,
        precision: str = "exact",
        error_estimate: Any = None,
        assumptions: list[str] | None = None,
        warnings: list[str] | None = None,
        verification: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Construct the standard Numerawis result envelope."""
        return {
            "status": "success",
            "result": result,
            "method": method,
            "precision": precision,
            "error_estimate": error_estimate,
            "assumptions": assumptions or [],
            "warnings": warnings or [],
            "verification": verification or {},
        }


# ----------------------------------------------------------------------
# Public module-level interface
# ----------------------------------------------------------------------


_default_tool: CalculusTool | None = None


def get_calculus_tool() -> CalculusTool:
    """Return the lazily initialized default calculus tool."""
    global _default_tool

    if _default_tool is None:
        _default_tool = CalculusTool()

    return _default_tool


def differentiate(
    expression: str,
    variable: str,
    *,
    order: int = 1,
    simplify: bool = True,
) -> dict[str, Any]:
    """Differentiate an expression."""
    return get_calculus_tool().differentiate(
        expression,
        variable,
        order=order,
        simplify=simplify,
    )


def integrate(
    expression: str,
    variable: str,
    *,
    lower: str | int | float | None = None,
    upper: str | int | float | None = None,
    simplify: bool = True,
) -> dict[str, Any]:
    """Integrate an expression."""
    return get_calculus_tool().integrate(
        expression,
        variable,
        lower=lower,
        upper=upper,
        simplify=simplify,
    )


def limit(
    expression: str,
    variable: str,
    point: str | int | float,
    *,
    direction: str = "+-",
    simplify: bool = True,
) -> dict[str, Any]:
    """Compute a limit."""
    return get_calculus_tool().limit(
        expression,
        variable,
        point,
        direction=direction,
        simplify=simplify,
    )


def series(
    expression: str,
    variable: str,
    *,
    point: str | int | float = 0,
    order: int = 6,
) -> dict[str, Any]:
    """Compute a power series expansion."""
    return get_calculus_tool().series(
        expression,
        variable,
        point=point,
        order=order,
    )


def gradient(
    expression: str,
    variables: list[str],
    *,
    simplify: bool = True,
) -> dict[str, Any]:
    """Compute the symbolic gradient of a scalar expression."""
    return get_calculus_tool().gradient(
        expression,
        variables,
        simplify=simplify,
    )


def hessian(
    expression: str,
    variables: list[str],
    *,
    simplify: bool = True,
) -> dict[str, Any]:
    """Compute the symbolic Hessian matrix."""
    return get_calculus_tool().hessian(
        expression,
        variables,
        simplify=simplify,
    )


def taylor_polynomial(
    expression: str,
    variable: str,
    *,
    point: str | int | float = 0,
    degree: int = 5,
) -> dict[str, Any]:
    """Compute a Taylor polynomial through the requested degree."""
    return get_calculus_tool().taylor_polynomial(
        expression,
        variable,
        point=point,
        degree=degree,
    )


def directional_derivative(
    expression: str,
    variables: list[str],
    direction: list[str | int | float],
) -> dict[str, Any]:
    """Compute a symbolic directional derivative."""
    return get_calculus_tool().directional_derivative(
        expression,
        variables,
        direction,
    )


def stationary_points(
    expression: str,
    variable: str,
) -> dict[str, Any]:
    """Find symbolic stationary points of a one-variable function."""
    return get_calculus_tool().stationary_points(
        expression,
        variable,
    )


__all__ = [
    "CalculusTool",
    "differentiate",
    "directional_derivative",
    "get_calculus_tool",
    "gradient",
    "hessian",
    "integrate",
    "limit",
    "series",
    "stationary_points",
    "taylor_polynomial",
]
