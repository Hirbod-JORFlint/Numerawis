"""High-level arithmetic operations for Numerawis."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import sympy as sp

from numerawis.engines import MpmathEngine, SympyEngine
from numerawis.models.errors import ModelValidationError


class ArithmeticTool:
    """Reasoning-oriented interface for arithmetic computation.

    The tool keeps arithmetic semantics above the backend engines and returns
    structured dictionaries suitable for MCP serialization.
    """

    name = "arithmetic"

    def __init__(
        self,
        *,
        symbolic_engine: SympyEngine | None = None,
        precision_engine: MpmathEngine | None = None,
    ) -> None:
        """Initialize the arithmetic tool."""
        self.symbolic_engine = symbolic_engine or SympyEngine()
        self.precision_engine = precision_engine or MpmathEngine()

    def calculate(
        self,
        expression: str,
        *,
        precision: int | None = None,
    ) -> dict[str, Any]:
        """Evaluate an arithmetic expression.

        Parameters
        ----------
        expression:
            Mathematical expression to evaluate.
        precision:
            Optional decimal precision for arbitrary-precision evaluation.

        Returns
        -------
        dict[str, Any]
            Structured arithmetic result.
        """
        self._validate_expression(expression)

        if precision is not None:
            if precision < 1:
                raise ModelValidationError(
                    "precision must be a positive integer."
                )

            parsed = self.symbolic_engine.parse(
                expression
            )
            free_symbols = sorted(
                parsed.free_symbols,
                key=lambda s: s.name,
            )

            def _evalf(
                *args: Any,
            ) -> Any:
                subs = dict(
                    zip(
                        free_symbols,
                        args,
                    )
                )
                return parsed.symbolic.subs(
                    subs
                ).evalf()

            if free_symbols:
                result = self.precision_engine.evaluate(
                    _evalf,
                    *(
                        sp.Float(1)
                        for _ in free_symbols
                    ),
                    digits=precision,
                )
            else:
                result = self.precision_engine.evaluate(
                    lambda: parsed.symbolic.evalf(),
                    digits=precision,
                )

            return self._result(
                result=self._serialize_value(
                    result
                ),
                method="mpmath",
                precision=f"{precision} decimal digits",
            )

        result = self.symbolic_engine.evaluate(expression)

        return self._result(
            result=self._serialize_value(result),
            method="sympy",
            precision="exact",
        )

    def add(self, left: str, right: str) -> dict[str, Any]:
        """Add two mathematical expressions."""
        return self.calculate(
            f"({left}) + ({right})"
        )

    def subtract(self, left: str, right: str) -> dict[str, Any]:
        """Subtract one mathematical expression from another."""
        return self.calculate(
            f"({left}) - ({right})"
        )

    def multiply(self, left: str, right: str) -> dict[str, Any]:
        """Multiply two mathematical expressions."""
        return self.calculate(
            f"({left}) * ({right})"
        )

    def divide(self, numerator: str, denominator: str) -> dict[str, Any]:
        """Divide two mathematical expressions."""
        self._validate_expression(denominator)

        return self.calculate(
            f"({numerator}) / ({denominator})"
        )

    def power(self, base: str, exponent: str) -> dict[str, Any]:
        """Raise an expression to a power."""
        return self.calculate(
            f"({base}) ** ({exponent})"
        )

    def rational(
        self,
        numerator: int,
        denominator: int,
    ) -> dict[str, Any]:
        """Construct an exact rational number.

        Parameters
        ----------
        numerator:
            Integer numerator.
        denominator:
            Non-zero integer denominator.

        Returns
        -------
        dict[str, Any]
            Structured exact rational result.
        """
        if denominator == 0:
            raise ModelValidationError(
                "A rational denominator cannot be zero."
            )

        value = Fraction(numerator, denominator)

        return self._result(
            result=str(value),
            method="python.fractions",
            precision="exact",
        )

    def compare(
        self,
        left: str,
        right: str,
    ) -> dict[str, Any]:
        """Compare two mathematical expressions symbolically.

        The result distinguishes equality, inequality, and indeterminate
        symbolic relationships.
        """
        self._validate_expression(left)
        self._validate_expression(right)

        comparison = self.symbolic_engine.compare(
            left,
            right,
        )

        return self._result(
            result=comparison,
            method="sympy",
            precision="exact",
            verification={
                "symbolic": True,
                "numerical": False,
            },
        )

    def is_integer(
        self,
        expression: str,
    ) -> dict[str, Any]:
        """Determine whether an expression simplifies to an integer."""
        self._validate_expression(expression)

        value = self.symbolic_engine.evaluate(expression)

        is_integer = bool(
            getattr(value, "is_Integer", False)
        )

        return self._result(
            result=is_integer,
            method="sympy",
            precision="exact",
        )

    def modulo(
        self,
        dividend: int,
        divisor: int,
    ) -> dict[str, Any]:
        """Compute an integer remainder."""
        if divisor == 0:
            raise ModelValidationError(
                "Modulo divisor cannot be zero."
            )

        return self._result(
            result=dividend % divisor,
            method="python.integer_arithmetic",
            precision="exact",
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
    def _serialize_value(value: Any) -> Any:
        """Convert backend objects into MCP-friendly values."""
        if value is None or isinstance(
            value,
            (str, int, float, bool),
        ):
            return value

        if isinstance(value, Fraction):
            return str(value)

        return str(value)

    @staticmethod
    def _result(
        *,
        result: Any,
        method: str,
        precision: str,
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


_default_tool: ArithmeticTool | None = None


def get_arithmetic_tool() -> ArithmeticTool:
    """Return the lazily initialized default arithmetic tool."""
    global _default_tool

    if _default_tool is None:
        _default_tool = ArithmeticTool()

    return _default_tool


def calculate(
    expression: str,
    *,
    precision: int | None = None,
) -> dict[str, Any]:
    """Evaluate an arithmetic expression."""
    return get_arithmetic_tool().calculate(
        expression,
        precision=precision,
    )


def add(left: str, right: str) -> dict[str, Any]:
    """Add two mathematical expressions."""
    return get_arithmetic_tool().add(
        left,
        right,
    )


def subtract(left: str, right: str) -> dict[str, Any]:
    """Subtract one mathematical expression from another."""
    return get_arithmetic_tool().subtract(
        left,
        right,
    )


def multiply(left: str, right: str) -> dict[str, Any]:
    """Multiply two mathematical expressions."""
    return get_arithmetic_tool().multiply(
        left,
        right,
    )


def divide(
    numerator: str,
    denominator: str,
) -> dict[str, Any]:
    """Divide two mathematical expressions."""
    return get_arithmetic_tool().divide(
        numerator,
        denominator,
    )


__all__ = [
    "ArithmeticTool",
    "add",
    "calculate",
    "divide",
    "get_arithmetic_tool",
    "multiply",
    "subtract",
]
