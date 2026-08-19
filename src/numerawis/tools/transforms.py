"""Transform mathematics tools for Numerawis.

This module provides symbolic and numerical implementations of common
integral and discrete transforms: Fourier, Laplace, and Z-transforms,
along with their inverses.

Results follow the standard Numerawis tool-result convention.
"""

from __future__ import annotations

from typing import Any

import sympy as sp

from numerawis.parsing.expressions import parse_expression


class TransformsTool:
    """Symbolic transform operations for mathematical expressions."""

    name = "transforms"

    @staticmethod
    def _parse(expression: str) -> sp.Basic:
        parsed = parse_expression(expression)
        return parsed.symbolic if hasattr(parsed, "symbolic") else sp.sympify(expression)

    @staticmethod
    def _result(
        *,
        result: Any,
        method: str,
        precision: str = "symbolic",
        assumptions: list[str] | None = None,
        warnings: list[str] | None = None,
    ) -> dict[str, Any]:
        return {
            "status": "success",
            "result": result,
            "method": method,
            "precision": precision,
            "assumptions": assumptions or [],
            "warnings": warnings or [],
        }

    # ------------------------------------------------------------------
    # Fourier Transform
    # ------------------------------------------------------------------

    def fourier_transform(
        self,
        expression: str,
        variable: str,
        frequency: str = "w",
    ) -> dict[str, Any]:
        """Compute the Fourier transform of a function.

        Uses SymPy's fourier_transform which computes the continuous
        Fourier transform F(ω) = ∫ f(t) e^{-iωt} dt.
        """
        expr = self._parse(expression)
        t = sp.Symbol(variable)
        w = sp.Symbol(frequency)

        try:
            ft = sp.fourier_transform(expr, t, w)
            ft_simplified = sp.simplify(ft)
        except Exception as exc:
            return self._result(
                result={"transform": None, "error": str(exc)},
                method="sympy.fourier_transform",
                warnings=[f"Fourier transform failed: {exc}"],
            )

        return self._result(
            result={
                "transform": str(ft_simplified),
                "input_variable": variable,
                "output_variable": frequency,
                "input_expression": expression,
            },
            method="sympy.fourier_transform",
            assumptions=[
                "Continuous Fourier transform: F(ω) = ∫_{-∞}^{∞} f(t) e^{-iωt} dt.",
                "Result assumes the integral converges.",
            ],
        )

    def inverse_fourier_transform(
        self,
        expression: str,
        frequency: str,
        variable: str = "t",
    ) -> dict[str, Any]:
        """Compute the inverse Fourier transform.

        Computes f(t) = (1/2π) ∫ F(ω) e^{iωt} dω.
        """
        expr = self._parse(expression)
        w = sp.Symbol(frequency)
        t = sp.Symbol(variable)

        try:
            ft = sp.inverse_fourier_transform(expr, w, t)
            ft_simplified = sp.simplify(ft)
        except Exception as exc:
            return self._result(
                result={"transform": None, "error": str(exc)},
                method="sympy.inverse_fourier_transform",
                warnings=[f"Inverse Fourier transform failed: {exc}"],
            )

        return self._result(
            result={
                "transform": str(ft_simplified),
                "input_variable": frequency,
                "output_variable": variable,
                "input_expression": expression,
            },
            method="sympy.inverse_fourier_transform",
            assumptions=[
                "Inverse Fourier transform: f(t) = (1/2π) ∫ F(ω) e^{iωt} dω.",
            ],
        )

    # ------------------------------------------------------------------
    # Laplace Transform
    # ------------------------------------------------------------------

    def laplace_transform(
        self,
        expression: str,
        variable: str,
        s_variable: str = "s",
    ) -> dict[str, Any]:
        """Compute the unilateral Laplace transform.

        Uses SymPy's laplace_transform which computes
        F(s) = ∫_0^∞ f(t) e^{-st} dt.
        """
        expr = self._parse(expression)
        t = sp.Symbol(variable, positive=True)
        s = sp.Symbol(s_variable)

        try:
            lt, _, _ = sp.laplace_transform(expr, t, s, noconds=True)
            lt_simplified = sp.simplify(lt)
        except Exception as exc:
            return self._result(
                result={"transform": None, "error": str(exc)},
                method="sympy.laplace_transform",
                warnings=[f"Laplace transform failed: {exc}"],
            )

        return self._result(
            result={
                "transform": str(lt_simplified),
                "input_variable": variable,
                "output_variable": s_variable,
                "input_expression": expression,
            },
            method="sympy.laplace_transform",
            assumptions=[
                "Unilateral Laplace transform: F(s) = ∫_0^∞ f(t) e^{-st} dt.",
                "Assumes t > 0 (unilateral transform).",
            ],
        )

    def inverse_laplace_transform(
        self,
        expression: str,
        s_variable: str,
        variable: str = "t",
    ) -> dict[str, Any]:
        """Compute the inverse Laplace transform.

        Computes f(t) = (1/2πi) ∫ F(s) e^{st} ds along the Bromwich contour.
        """
        expr = self._parse(expression)
        s = sp.Symbol(s_variable)
        t = sp.Symbol(variable, positive=True)

        try:
            ft = sp.inverse_laplace_transform(expr, s, t)
            ft_simplified = sp.simplify(ft)
        except Exception as exc:
            return self._result(
                result={"transform": None, "error": str(exc)},
                method="sympy.inverse_laplace_transform",
                warnings=[f"Inverse Laplace transform failed: {exc}"],
            )

        return self._result(
            result={
                "transform": str(ft_simplified),
                "input_variable": s_variable,
                "output_variable": variable,
                "input_expression": expression,
            },
            method="sympy.inverse_laplace_transform",
            assumptions=[
                "Inverse Laplace transform via Bromwich integral.",
                "Result is defined for t > 0.",
            ],
        )

    # ------------------------------------------------------------------
    # Z-Transform
    # ------------------------------------------------------------------

    def z_transform(
        self,
        expression: str,
        variable: str,
        z_variable: str = "z",
    ) -> dict[str, Any]:
        """Compute the Z-transform of a discrete-time sequence.

        Uses SymPy's ztransform which computes
        F(z) = Σ_{n=0}^{∞} f(n) z^{-n}.
        """
        expr = self._parse(expression)
        n = sp.Symbol(variable, integer=True, nonnegative=True)
        z = sp.Symbol(z_variable)

        try:
            Z = sp.ztransform(expr, n, z)
            Z_simplified = sp.simplify(Z)
        except Exception as exc:
            return self._result(
                result={"transform": None, "error": str(exc)},
                method="sympy.ztransform",
                warnings=[f"Z-transform failed: {exc}"],
            )

        return self._result(
            result={
                "transform": str(Z_simplified),
                "input_variable": variable,
                "output_variable": z_variable,
                "input_expression": expression,
            },
            method="sympy.ztransform",
            assumptions=[
                "Z-transform: F(z) = Σ_{n=0}^{∞} f(n) z^{-n}.",
                "Assumes n is a nonnegative integer.",
            ],
        )

    def inverse_z_transform(
        self,
        expression: str,
        z_variable: str,
        variable: str = "n",
    ) -> dict[str, Any]:
        """Compute the inverse Z-transform.

        Computes f(n) via contour integration or partial fraction expansion.
        """
        expr = self._parse(expression)
        z = sp.Symbol(z_variable)
        n = sp.Symbol(variable, integer=True, nonnegative=True)

        try:
            fn = sp.inverse_ztransform(expr, z, n)
            fn_simplified = sp.simplify(fn)
        except Exception as exc:
            return self._result(
                result={"transform": None, "error": str(exc)},
                method="sympy.inverse_ztransform",
                warnings=[f"Inverse Z-transform failed: {exc}"],
            )

        return self._result(
            result={
                "transform": str(fn_simplified),
                "input_variable": z_variable,
                "output_variable": variable,
                "input_expression": expression,
            },
            method="sympy.inverse_ztransform",
            assumptions=[
                "Inverse Z-transform: f(n) = (1/2πi) ∮ F(z) z^{n-1} dz.",
                "Result is defined for nonnegative integer n.",
            ],
        )


# ----------------------------------------------------------------------
# Module-level convenience functions
# ----------------------------------------------------------------------

_default_tool: TransformsTool | None = None


def _get_tool() -> TransformsTool:
    global _default_tool
    if _default_tool is None:
        _default_tool = TransformsTool()
    return _default_tool


def get_transforms_tool() -> TransformsTool:
    """Return the default TransformsTool instance."""
    return _get_tool()


def fourier_transform(
    expression: str,
    variable: str,
    frequency: str = "w",
) -> dict[str, Any]:
    """Compute the Fourier transform of a function."""
    return _get_tool().fourier_transform(expression, variable, frequency)


def inverse_fourier_transform(
    expression: str,
    frequency: str,
    variable: str = "t",
) -> dict[str, Any]:
    """Compute the inverse Fourier transform."""
    return _get_tool().inverse_fourier_transform(expression, frequency, variable)


def laplace_transform(
    expression: str,
    variable: str,
    s_variable: str = "s",
) -> dict[str, Any]:
    """Compute the unilateral Laplace transform."""
    return _get_tool().laplace_transform(expression, variable, s_variable)


def inverse_laplace_transform(
    expression: str,
    s_variable: str,
    variable: str = "t",
) -> dict[str, Any]:
    """Compute the inverse Laplace transform."""
    return _get_tool().inverse_laplace_transform(expression, s_variable, variable)


def z_transform(
    expression: str,
    variable: str,
    z_variable: str = "z",
) -> dict[str, Any]:
    """Compute the Z-transform of a discrete-time sequence."""
    return _get_tool().z_transform(expression, variable, z_variable)


def inverse_z_transform(
    expression: str,
    z_variable: str,
    variable: str = "n",
) -> dict[str, Any]:
    """Compute the inverse Z-transform."""
    return _get_tool().inverse_z_transform(expression, z_variable, variable)


__all__ = [
    "TransformsTool",
    "fourier_transform",
    "get_transforms_tool",
    "inverse_fourier_transform",
    "inverse_laplace_transform",
    "inverse_z_transform",
    "laplace_transform",
    "z_transform",
]
