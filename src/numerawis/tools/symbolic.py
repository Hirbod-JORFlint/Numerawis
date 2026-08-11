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
