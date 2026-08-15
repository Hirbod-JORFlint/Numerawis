"""High-level symbolic mathematics operations for Numerawis."""

from __future__ import annotations

from typing import Any

from numerawis.engines import SympyEngine
from numerawis.models.errors import ModelValidationError


class SymbolicTool:
    """Reasoning-oriented symbolic mathematics interface."""

    name = "symbolic"

    def __init__(
        self,
        *,
        engine: SympyEngine | None = None,
    ) -> None:
        """Initialize the symbolic tool."""
        self.engine = engine or SympyEngine()

    def simplify(
        self,
        expression: str,
    ) -> dict[str, Any]:
        """Simplify a symbolic expression.

        Parameters
        ----------
        expression:
            Mathematical expression.

        Returns
        -------
        dict[str, Any]
            Structured simplification result.
        """
        self._validate_expression(expression)

        result = self.engine.simplify(expression)

        return self._result(
            result=str(result),
            method="sympy.simplify",
        )

    def expand(
        self,
        expression: str,
    ) -> dict[str, Any]:
        """Expand products and powers in an expression."""
        self._validate_expression(expression)

        result = self.engine.expand(expression)

        return self._result(
            result=str(result),
            method="sympy.expand",
        )

    def factor(
        self,
        expression: str,
    ) -> dict[str, Any]:
        """Factor an algebraic expression."""
        self._validate_expression(expression)

        result = self.engine.factor(expression)

        return self._result(
            result=str(result),
            method="sympy.factor",
        )

    def cancel(
        self,
        expression: str,
    ) -> dict[str, Any]:
        """Cancel common symbolic factors in a rational expression."""
        self._validate_expression(expression)

        result = self.engine.cancel(expression)

        return self._result(
            result=str(result),
            method="sympy.cancel",
        )

    def apart(
        self,
        expression: str,
        *,
        variable: str | None = None,
    ) -> dict[str, Any]:
        """Perform partial-fraction decomposition."""
        self._validate_expression(expression)

        result = self.engine.apart(
            expression,
            variable=variable,
        )

        return self._result(
            result=str(result),
            method="sympy.apart",
        )

    def together(
        self,
        expression: str,
    ) -> dict[str, Any]:
        """Combine rational terms into a common denominator."""
        self._validate_expression(expression)

        result = self.engine.together(expression)

        return self._result(
            result=str(result),
            method="sympy.together",
        )

    def substitute(
        self,
        expression: str,
        substitutions: dict[str, str],
    ) -> dict[str, Any]:
        """Perform symbolic substitution.

        Parameters
        ----------
        expression:
            Input expression.
        substitutions:
            Mapping from symbol names to replacement expressions.

        Returns
        -------
        dict[str, Any]
            Structured substitution result.
        """
        self._validate_expression(expression)

        if not substitutions:
            raise ModelValidationError(
                "At least one substitution is required."
            )

        result = self.engine.substitute(
            expression,
            substitutions,
        )

        return self._result(
            result=str(result),
            method="sympy.substitution",
        )

    def compare(
        self,
        left: str,
        right: str,
    ) -> dict[str, Any]:
        """Determine whether two expressions are symbolically equivalent.

        Parameters
        ----------
        left:
            First expression.
        right:
            Second expression.

        Returns
        -------
        dict[str, Any]
            Structured equivalence result.
        """
        self._validate_expression(left)
        self._validate_expression(right)

        result = self.engine.compare(
            left,
            right,
        )

        return self._result(
            result=result,
            method="sympy.simplify",
            verification={
                "symbolic": True,
                "numerical": False,
            },
        )

    def symbols(
        self,
        expression: str,
    ) -> dict[str, Any]:
        """Extract free symbolic variables from an expression."""
        self._validate_expression(expression)

        result = self.engine.symbols(expression)

        return self._result(
            result=sorted(str(symbol) for symbol in result),
            method="sympy",
            precision="exact",
        )

    def to_latex(
        self,
        expression: str,
    ) -> dict[str, Any]:
        """Convert a symbolic expression to LaTeX."""
        self._validate_expression(expression)

        result = self.engine.to_latex(expression)

        return self._result(
            result=result,
            method="sympy.latex",
            precision="exact",
        )

    def normalize(
        self,
        expression: str,
    ) -> dict[str, Any]:
        """Produce a canonical simplified symbolic representation."""
        self._validate_expression(expression)

        result = self.engine.simplify(
            self.engine.expand(expression)
        )

        return self._result(
            result=str(result),
            method="sympy.expand+simplify",
            precision="exact",
            verification={
                "symbolic": True,
            },
        )

    def differentiate(
        self,
        expression: str,
        variable: str,
        *,
        order: int = 1,
    ) -> dict[str, Any]:
        """Differentiate a symbolic expression.

        Parameters
        ----------
        expression:
            Mathematical expression.
        variable:
            Differentiation variable.
        order:
            Optional differentiation order.

        Returns
        -------
        dict[str, Any]
            Structured derivative result.
        """
        self._validate_expression(expression)

        if not isinstance(variable, str) or not variable.strip():
            raise ModelValidationError(
                "variable must be a non-empty string."
            )

        result = self.engine.differentiate(
            expression,
            variable,
            order=order,
        )

        return self._result(
            result=str(result),
            method="sympy.diff",
        )

    def integrate(
        self,
        expression: str,
        variable: str,
        *,
        lower: Any | None = None,
        upper: Any | None = None,
    ) -> dict[str, Any]:
        """Integrate a symbolic expression.

        Parameters
        ----------
        expression:
            Mathematical expression.
        variable:
            Integration variable.
        lower:
            Optional lower integration bound.
        upper:
            Optional upper integration bound.

        Returns
        -------
        dict[str, Any]
            Structured integral result.
        """
        self._validate_expression(expression)

        if not isinstance(variable, str) or not variable.strip():
            raise ModelValidationError(
                "variable must be a non-empty string."
            )

        result = self.engine.integrate(
            expression,
            variable,
            lower=lower,
            upper=upper,
        )

        return self._result(
            result=str(result),
            method="sympy.integrate",
        )

    def limit(
        self,
        expression: str,
        variable: str,
        point: Any,
        *,
        direction: str = "+-",
    ) -> dict[str, Any]:
        """Compute a symbolic limit.

        Parameters
        ----------
        expression:
            Mathematical expression.
        variable:
            Limit variable.
        point:
            Limit point.
        direction:
            Optional one-sided direction.

        Returns
        -------
        dict[str, Any]
            Structured limit result.
        """
        self._validate_expression(expression)

        if not isinstance(variable, str) or not variable.strip():
            raise ModelValidationError(
                "variable must be a non-empty string."
            )

        result = self.engine.limit(
            expression,
            variable,
            point,
            direction=direction,
        )

        return self._result(
            result=str(result),
            method="sympy.limit",
        )

    def series(
        self,
        expression: str,
        variable: str,
        *,
        point: Any = 0,
        order: int = 6,
    ) -> dict[str, Any]:
        """Expand a symbolic expression as a power series.

        Parameters
        ----------
        expression:
            Mathematical expression.
        variable:
            Expansion variable.
        point:
            Expansion point.
        order:
            Expansion order.

        Returns
        -------
        dict[str, Any]
            Structured series result.
        """
        self._validate_expression(expression)

        if not isinstance(variable, str) or not variable.strip():
            raise ModelValidationError(
                "variable must be a non-empty string."
            )

        result = self.engine.series(
            expression,
            variable,
            point=point,
            order=order,
        )

        return self._result(
            result=str(result),
            method="sympy.series",
        )

    def solve(
        self,
        expression: str,
        variable: str,
    ) -> dict[str, Any]:
        """Solve a symbolic equation for a variable.

        Parameters
        ----------
        expression:
            Equation or expression equal to zero.
        variable:
            Variable to solve for.

        Returns
        -------
        dict[str, Any]
            Structured solution result.
        """
        self._validate_expression(expression)

        if not isinstance(variable, str) or not variable.strip():
            raise ModelValidationError(
                "variable must be a non-empty string."
            )

        result = self.engine.solve(
            expression,
            variable,
        )

        if isinstance(result, dict):
            serialized = {
                str(key): str(item)
                for key, item in result.items()
            }
        elif isinstance(result, (list, tuple, set)):
            serialized = [
                str(item)
                for item in result
            ]
        else:
            serialized = str(result)

        return self._result(
            result=serialized,
            method="sympy.solve",
        )

    @staticmethod
    def _validate_expression(expression: str) -> None:
        """Validate an expression string."""
        if not isinstance(expression, str):
            raise ModelValidationError(
                "Expression must be a string."
            )

        if not expression.strip():
            raise ModelValidationError(
                "Expression cannot be empty."
            )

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


_default_tool: SymbolicTool | None = None


def get_symbolic_tool() -> SymbolicTool:
    """Return the lazily initialized default symbolic tool."""
    global _default_tool

    if _default_tool is None:
        _default_tool = SymbolicTool()

    return _default_tool


def simplify(expression: str) -> dict[str, Any]:
    """Simplify a symbolic expression."""
    return get_symbolic_tool().simplify(expression)


def expand(expression: str) -> dict[str, Any]:
    """Expand products and powers in an expression."""
    return get_symbolic_tool().expand(expression)


def factor(expression: str) -> dict[str, Any]:
    """Factor an algebraic expression."""
    return get_symbolic_tool().factor(expression)


def substitute(
    expression: str,
    substitutions: dict[str, str],
) -> dict[str, Any]:
    """Perform symbolic substitution."""
    return get_symbolic_tool().substitute(
        expression,
        substitutions,
    )


def differentiate(
    expression: str,
    variable: str,
    *,
    order: int = 1,
) -> dict[str, Any]:
    """Differentiate a symbolic expression."""
    return get_symbolic_tool().differentiate(
        expression,
        variable,
        order=order,
    )


def integrate(
    expression: str,
    variable: str,
    *,
    lower: Any | None = None,
    upper: Any | None = None,
) -> dict[str, Any]:
    """Integrate a symbolic expression."""
    return get_symbolic_tool().integrate(
        expression,
        variable,
        lower=lower,
        upper=upper,
    )


def limit(
    expression: str,
    variable: str,
    point: Any,
    *,
    direction: str = "+-",
) -> dict[str, Any]:
    """Compute a symbolic limit."""
    return get_symbolic_tool().limit(
        expression,
        variable,
        point,
        direction=direction,
    )


def series(
    expression: str,
    variable: str,
    *,
    point: Any = 0,
    order: int = 6,
) -> dict[str, Any]:
    """Expand a symbolic expression as a power series."""
    return get_symbolic_tool().series(
        expression,
        variable,
        point=point,
        order=order,
    )


def solve(expression: str, variable: str) -> dict[str, Any]:
    """Solve a symbolic equation for a variable."""
    return get_symbolic_tool().solve(
        expression,
        variable,
    )


def cancel(expression: str) -> dict[str, Any]:
    """Cancel common symbolic factors in a rational expression."""
    return get_symbolic_tool().cancel(expression)


def apart(
    expression: str,
    *,
    variable: str | None = None,
) -> dict[str, Any]:
    """Perform partial-fraction decomposition."""
    return get_symbolic_tool().apart(
        expression,
        variable=variable,
    )


def together(expression: str) -> dict[str, Any]:
    """Combine rational terms into a common denominator."""
    return get_symbolic_tool().together(expression)


def compare_expressions(
    left: str,
    right: str,
) -> dict[str, Any]:
    """Determine whether two expressions are symbolically equivalent."""
    return get_symbolic_tool().compare(left, right)


def expression_symbols(expression: str) -> dict[str, Any]:
    """Extract free symbolic variables from an expression."""
    return get_symbolic_tool().symbols(expression)


def expression_to_latex(expression: str) -> dict[str, Any]:
    """Convert a symbolic expression to LaTeX."""
    return get_symbolic_tool().to_latex(expression)


__all__ = [
    "SymbolicTool",
    "apart",
    "cancel",
    "compare_expressions",
    "differentiate",
    "expand",
    "expression_symbols",
    "expression_to_latex",
    "factor",
    "get_symbolic_tool",
    "integrate",
    "limit",
    "series",
    "simplify",
    "solve",
    "substitute",
    "together",
]
