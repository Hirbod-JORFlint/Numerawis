"""Automatic-differentiation tools for Numerawis.

This module exposes exact derivative computation via forward-mode
automatic differentiation.  The backend is the dependency-free
:class:`numerawis.engines.autodiff.AutodiffEngine`, which propagates
truncated Taylor arithmetic through expression trees.

Automatic differentiation is exact to machine precision (unlike finite
differences) and independent of symbolic differentiation, which makes
it valuable as cross-evidence in verification workflows such as
:func:`numerawis.tools.reasoning.compare_derivatives`.
"""

from __future__ import annotations

from typing import Any

import sympy as sp

from numerawis.engines.autodiff import AutodiffEngine
from numerawis.models.errors import ModelValidationError
from numerawis.parsing.expressions import parse_expression


class AutodiffTool:
    """Reasoning-oriented interface for automatic differentiation."""

    name = "autodiff"

    def __init__(self) -> None:
        self._engine = AutodiffEngine()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_single(
        expression: str,
        variables: list[str],
    ) -> sp.Expr:
        """Parse one scalar output expression."""
        if not isinstance(expression, str) or not expression.strip():
            raise ModelValidationError(
                "Expression must be a non-empty string."
            )
        parsed = parse_expression(expression)
        return parsed.symbolic

    @staticmethod
    def _validate_variables(variables: list[str]) -> list[str]:
        if (
            not isinstance(variables, list)
            or not variables
            or not all(isinstance(v, str) for v in variables)
        ):
            raise ModelValidationError(
                "variables must be a non-empty list of strings."
            )
        if len(set(variables)) != len(variables):
            raise ModelValidationError(
                "variables must not contain duplicates."
            )
        return list(variables)

    def _parse_outputs(
        self,
        expressions: list[str],
        variables: list[str],
    ) -> list[Any]:
        if (
            not isinstance(expressions, list)
            or not expressions
            or not all(isinstance(e, str) for e in expressions)
        ):
            raise ModelValidationError(
                "expressions must be a non-empty list of strings."
            )
        return [self._parse_single(e, variables) for e in expressions]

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
        limitations: list[str] | None = None,
    ) -> dict[str, Any]:
        """Construct the standard Numerawis result envelope."""
        envelope: dict[str, Any] = {
            "status": "success",
            "result": result,
            "method": method,
            "precision": precision,
            "error_estimate": error_estimate,
            "assumptions": assumptions or [],
            "warnings": warnings or [],
            "verification": verification or {},
        }
        if limitations:
            envelope["limitations"] = limitations
        return envelope

    # ------------------------------------------------------------------
    # Derivative operations
    # ------------------------------------------------------------------

    def gradient(
        self,
        expression: str,
        variables: list[str],
        point: list[float],
    ) -> dict[str, Any]:
        """Compute the exact gradient of an expression via AD.

        Parameters
        ----------
        expression:
            Scalar expression of the declared variables, e.g.
            ``'x**2 * y + sin(x)'``.
        variables:
            Variable names, e.g. ``['x', 'y']``.
        point:
            Evaluation coordinates, one per variable.

        Returns
        -------
        dict
            Envelope with the function ``value`` and exact
            ``gradient`` (machine-precision partial derivatives).
        """
        variables = self._validate_variables(variables)
        symbolic = self._parse_single(expression, variables)
        outcome = self._engine.gradient(symbolic, variables, point)
        return self._result(
            result=outcome,
            method="forward-mode automatic differentiation",
            precision="machine_exact_ad",
            assumptions=[
                "Derivatives are exact up to floating-point rounding; "
                "no truncation error is introduced.",
            ],
            limitations=[
                "Supported operations: arithmetic, powers, and common "
                "univariate functions (sin, cos, tan, exp, log, sqrt, "
                "inverse trigonometric, hyperbolic).",
            ],
        )

    def hessian(
        self,
        expression: str,
        variables: list[str],
        point: list[float],
    ) -> dict[str, Any]:
        """Compute value, gradient, and exact Hessian via AD.

        Parameters
        ----------
        expression:
            Scalar expression of the declared variables.
        variables:
            Variable names.
        point:
            Evaluation coordinates, one per variable.

        Returns
        -------
        dict
            Envelope with ``value``, ``gradient``, and symmetric
            ``hessian`` matrix, all exact to machine precision.
        """
        variables = self._validate_variables(variables)
        symbolic = self._parse_single(expression, variables)
        outcome = self._engine.hessian(symbolic, variables, point)
        return self._result(
            result=outcome,
            method="forward-mode automatic differentiation "
                   "(second-order carriers)",
            precision="machine_exact_ad",
            assumptions=[
                "Hessian entries are exact up to floating-point "
                "rounding; no finite-difference truncation is used.",
            ],
            limitations=[
                "Supported operations: arithmetic, powers, and common "
                "univariate functions.",
            ],
        )

    def jacobian(
        self,
        expressions: list[str],
        variables: list[str],
        point: list[float],
    ) -> dict[str, Any]:
        """Compute the Jacobian matrix of vector-valued output.

        Parameters
        ----------
        expressions:
            Output expressions, e.g. ``['x*exp(y)', 'x/y']``.
        variables:
            Input variable names.
        point:
            Evaluation coordinates, one per variable.

        Returns
        -------
        dict
            Envelope with output ``values`` and the ``jacobian``
            matrix (rows indexed by outputs, columns by inputs).
        """
        variables = self._validate_variables(variables)
        symbolic = self._parse_outputs(expressions, variables)
        outcome = self._engine.jacobian(symbolic, variables, point)
        return self._result(
            result=outcome,
            method="forward-mode automatic differentiation",
            precision="machine_exact_ad",
            assumptions=[
                "Jacobian entries are exact up to floating-point "
                "rounding.",
            ],
            limitations=[
                "Supported operations: arithmetic, powers, and common "
                "univariate functions.",
            ],
        )

    def jacobian_vector_product(
        self,
        expressions: list[str],
        variables: list[str],
        point: list[float],
        direction: list[float],
    ) -> dict[str, Any]:
        """Compute the Jacobian-vector product ``J @ v`` exactly.

        Parameters
        ----------
        expressions:
            Output expressions defining the vector function.
        variables:
            Input variable names.
        point:
            Evaluation coordinates, one per variable.
        direction:
            Direction vector ``v`` (one component per variable).

        Returns
        -------
        dict
            Envelope with ``product`` holding the directional
            derivative of each output.
        """
        variables = self._validate_variables(variables)
        symbolic = self._parse_outputs(expressions, variables)
        outcome = self._engine.jacobian_vector_product(
            symbolic, variables, point, direction,
        )
        return self._result(
            result=outcome,
            method="forward-mode automatic differentiation "
                   "(directional seeding)",
            precision="machine_exact_ad",
            assumptions=[
                "The product equals J @ v exactly up to floating-point "
                "rounding.",
            ],
            limitations=[
                "Supported operations: arithmetic, powers, and common "
                "univariate functions.",
            ],
        )

    def vector_jacobian_product(
        self,
        expressions: list[str],
        variables: list[str],
        point: list[float],
        vector: list[float],
    ) -> dict[str, Any]:
        """Compute the vector-Jacobian product ``v^T @ J`` exactly.

        Parameters
        ----------
        expressions:
            Output expressions defining the vector function.
        variables:
            Input variable names.
        point:
            Evaluation coordinates, one per variable.
        vector:
            Weight vector ``v`` (one component per output).

        Returns
        -------
        dict
            Envelope with ``product`` holding the input-gradient
            combination ``v^T J``.
        """
        variables = self._validate_variables(variables)
        symbolic = self._parse_outputs(expressions, variables)
        outcome = self._engine.vector_jacobian_product(
            symbolic, variables, point, vector,
        )
        return self._result(
            result=outcome,
            method="forward-mode automatic differentiation "
                   "(weighted-output gradient)",
            precision="machine_exact_ad",
            assumptions=[
                "The product equals v^T @ J exactly up to "
                "floating-point rounding.",
            ],
            limitations=[
                "Supported operations: arithmetic, powers, and common "
                "univariate functions.",
            ],
        )


# ----------------------------------------------------------------------
# Public module-level interface
# ----------------------------------------------------------------------

_default_tool: AutodiffTool | None = None


def get_autodiff_tool() -> AutodiffTool:
    """Return the lazily initialized default autodiff tool."""
    global _default_tool
    if _default_tool is None:
        _default_tool = AutodiffTool()
    return _default_tool


def autodiff_gradient(
    expression: str,
    variables: list[str],
    point: list[float],
) -> dict[str, Any]:
    """Compute the exact gradient of an expression via AD."""
    return get_autodiff_tool().gradient(expression, variables, point)


def autodiff_hessian(
    expression: str,
    variables: list[str],
    point: list[float],
) -> dict[str, Any]:
    """Compute value, gradient, and exact Hessian via AD."""
    return get_autodiff_tool().hessian(expression, variables, point)


def autodiff_jacobian(
    expressions: list[str],
    variables: list[str],
    point: list[float],
) -> dict[str, Any]:
    """Compute the Jacobian matrix of vector-valued output via AD."""
    return get_autodiff_tool().jacobian(expressions, variables, point)


def autodiff_jvp(
    expressions: list[str],
    variables: list[str],
    point: list[float],
    direction: list[float],
) -> dict[str, Any]:
    """Compute the Jacobian-vector product J @ v via AD."""
    return get_autodiff_tool().jacobian_vector_product(
        expressions, variables, point, direction,
    )


def autodiff_vjp(
    expressions: list[str],
    variables: list[str],
    point: list[float],
    vector: list[float],
) -> dict[str, Any]:
    """Compute the vector-Jacobian product v^T @ J via AD."""
    return get_autodiff_tool().vector_jacobian_product(
        expressions, variables, point, vector,
    )


__all__ = [
    "AutodiffTool",
    "autodiff_gradient",
    "autodiff_hessian",
    "autodiff_jacobian",
    "autodiff_jvp",
    "autodiff_vjp",
    "get_autodiff_tool",
]
