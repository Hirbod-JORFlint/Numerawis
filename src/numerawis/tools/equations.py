"""High-level equation-solving operations for Numerawis."""

from __future__ import annotations

from typing import Any

from numerawis.engines import SympyEngine
from numerawis.models.errors import ModelValidationError


class EquationTool:
    """Reasoning-oriented interface for symbolic equation solving."""

    name = "equations"

    def __init__(
        self,
        *,
        engine: SympyEngine | None = None,
    ) -> None:
        """Initialize the equation tool."""
        self.engine = engine or SympyEngine()

    def solve_equation(
        self,
        equation: str,
        *,
        variable: str | None = None,
    ) -> dict[str, Any]:
        """Solve a symbolic equation.

        Parameters
        ----------
        equation:
            Equation represented as an expression such as
            ``x**2 - 4 = 0``.
        variable:
            Optional variable to solve for. If omitted, the engine infers the
            relevant symbolic variable when possible.

        Returns
        -------
        dict[str, Any]
            Structured solution result.
        """
        self._validate_equation(equation)

        result = self.engine.solve_equation(
            equation,
            variable=variable,
        )

        return self._result(
            result=self._serialize(result),
            method="sympy.solve",
            verification={
                "symbolic": True,
                "numerical": False,
            },
        )

    def solve_system(
        self,
        equations: list[str],
        variables: list[str] | None = None,
    ) -> dict[str, Any]:
        """Solve a system of symbolic equations.

        Parameters
        ----------
        equations:
            Equations comprising the system.
        variables:
            Optional variables to solve for.

        Returns
        -------
        dict[str, Any]
            Structured system solution.
        """
        if not equations:
            raise ModelValidationError(
                "At least one equation is required."
            )

        for equation in equations:
            self._validate_equation(equation)

        if variables is not None and not variables:
            raise ModelValidationError(
                "variables cannot be empty when supplied."
            )

        result = self.engine.solve_system(
            equations,
            variables=variables,
        )

        return self._result(
            result=self._serialize(result),
            method="sympy.solve_system",
            verification={
                "symbolic": True,
            },
        )

    def solve_inequality(
        self,
        inequality: str,
        *,
        variable: str | None = None,
    ) -> dict[str, Any]:
        """Solve a symbolic inequality."""
        self._validate_equation(inequality)

        result = self.engine.solve_inequality(
            inequality,
            variable=variable,
        )

        return self._result(
            result=self._serialize(result),
            method="sympy.solve_univariate_inequality",
            verification={
                "symbolic": True,
            },
        )

    def solve_polynomial(
        self,
        polynomial: str,
        variable: str,
    ) -> dict[str, Any]:
        """Solve a polynomial equation for a specified variable.

        Parameters
        ----------
        polynomial:
            Polynomial expression interpreted as equal to zero.
        variable:
            Polynomial variable.
        """
        self._validate_equation(polynomial)

        if not isinstance(variable, str) or not variable.strip():
            raise ModelValidationError(
                "variable must be a non-empty string."
            )

        result = self.engine.solve_polynomial(
            polynomial,
            variable,
        )

        return self._result(
            result=self._serialize(result),
            method="sympy.polys",
            verification={
                "symbolic": True,
            },
        )

    def solve_numeric(
        self,
        equation: str,
        variable: str,
        initial_guess: float,
    ) -> dict[str, Any]:
        """Find a numerical root near an initial guess.

        Parameters
        ----------
        equation:
            Scalar equation.
        variable:
            Unknown variable.
        initial_guess:
            Initial root estimate.

        Returns
        -------
        dict[str, Any]
            Structured numerical root result.
        """
        self._validate_equation(equation)

        if not isinstance(variable, str) or not variable.strip():
            raise ModelValidationError(
                "variable must be a non-empty string."
            )

        result = self.engine.solve_numeric(
            equation,
            variable,
            initial_guess,
        )

        return self._result(
            result=self._serialize(result),
            method="sympy.nsolve",
            precision="floating-point",
            verification={
                "symbolic": False,
                "numerical": True,
            },
        )

    def check_solution(
        self,
        equation: str,
        variable: str,
        candidate: str,
    ) -> dict[str, Any]:
        """Check whether a candidate satisfies an equation.

        Parameters
        ----------
        equation:
            Original equation.
        variable:
            Variable being solved.
        candidate:
            Candidate value or symbolic expression.

        Returns
        -------
        dict[str, Any]
            Structured validity result.
        """
        self._validate_equation(equation)

        if not isinstance(variable, str) or not variable.strip():
            raise ModelValidationError(
                "variable must be a non-empty string."
            )

        if not isinstance(candidate, str) or not candidate.strip():
            raise ModelValidationError(
                "candidate must be a non-empty string."
            )

        result = self.engine.check_solution(
            equation,
            variable,
            candidate,
        )

        return self._result(
            result=bool(result),
            method="sympy.substitution",
            precision="exact",
            verification={
                "symbolic": True,
            },
        )

    @staticmethod
    def _validate_equation(equation: str) -> None:
        """Validate equation-like input."""
        if not isinstance(equation, str):
            raise ModelValidationError(
                "Equation must be a string."
            )

        if not equation.strip():
            raise ModelValidationError(
                "Equation cannot be empty."
            )

    @staticmethod
    def _serialize(value: Any) -> Any:
        """Convert symbolic backend values into serializable structures."""
        if value is None or isinstance(
            value,
            (str, int, float, bool),
        ):
            return value

        if isinstance(value, dict):
            return {
                str(key): EquationTool._serialize(item)
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple, set)):
            return [
                EquationTool._serialize(item)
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


_default_tool: EquationTool | None = None


def get_equation_tool() -> EquationTool:
    """Return the lazily initialized default equation tool."""
    global _default_tool

    if _default_tool is None:
        _default_tool = EquationTool()

    return _default_tool


def solve_equation(
    equation: str,
    *,
    variable: str | None = None,
) -> dict[str, Any]:
    """Solve a symbolic equation."""
    return get_equation_tool().solve_equation(
        equation,
        variable=variable,
    )


def solve_system(
    equations: list[str],
    variables: list[str] | None = None,
) -> dict[str, Any]:
    """Solve a system of symbolic equations."""
    return get_equation_tool().solve_system(
        equations,
        variables=variables,
    )


def solve_inequality(
    inequality: str,
    *,
    variable: str | None = None,
) -> dict[str, Any]:
    """Solve a symbolic inequality."""
    return get_equation_tool().solve_inequality(
        inequality,
        variable=variable,
    )


def solve_polynomial(
    polynomial: str,
    variable: str,
) -> dict[str, Any]:
    """Solve a polynomial equation for a specified variable."""
    return get_equation_tool().solve_polynomial(
        polynomial,
        variable,
    )


def solve_numeric(
    equation: str,
    variable: str,
    initial_guess: float,
) -> dict[str, Any]:
    """Find a numerical root near an initial guess."""
    return get_equation_tool().solve_numeric(
        equation,
        variable,
        initial_guess,
    )


def check_solution(
    equation: str,
    variable: str,
    candidate: str,
) -> dict[str, Any]:
    """Check whether a candidate satisfies an equation."""
    return get_equation_tool().check_solution(
        equation,
        variable,
        candidate,
    )


__all__ = [
    "EquationTool",
    "check_solution",
    "get_equation_tool",
    "solve_equation",
    "solve_inequality",
    "solve_numeric",
    "solve_polynomial",
    "solve_system",
]
