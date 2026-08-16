"""High-level complex analysis operations for Numerawis.

This module provides a coherent interface for working with complex
numbers, complex functions, residues, poles, and related operations.
All symbolic computation is performed through SymPy.
"""

from __future__ import annotations

from typing import Any

import sympy as sp

from numerawis.models.errors import ModelValidationError
from numerawis.parsing.expressions import parse_expression


class ComplexAnalysisTool:
    """Reasoning-oriented interface for complex analysis operations."""

    name = "complex_analysis"

    # ------------------------------------------------------------------
    # Complex number operations
    # ------------------------------------------------------------------

    def complex_simplify(
        self,
        expression: str,
    ) -> dict[str, Any]:
        """Simplify a complex expression.

        Parameters
        ----------
        expression: complex expression string, e.g. ``'(1+2*I)*(3-I)'``.

        Returns
        -------
        dict with ``simplified``, ``real_part``, ``imaginary_part``.
        """
        symbolic = self._parse(expression)
        simplified = sp.simplify(symbolic)
        real_part = sp.re(simplified)
        imag_part = sp.im(simplified)

        return self._result(
            result={
                "simplified": str(simplified),
                "real_part": str(real_part),
                "imaginary_part": str(imag_part),
            },
            method="sympy_simplify",
            precision="exact",
        )

    def complex_conjugate(
        self,
        expression: str,
    ) -> dict[str, Any]:
        """Compute the complex conjugate.

        Parameters
        ----------
        expression: complex expression, e.g. ``'3 + 4*I'``.

        Returns
        -------
        dict with ``conjugate`` and ``modulus``.
        """
        symbolic = self._parse(expression)
        conj = sp.conjugate(symbolic)
        modulus = sp.Abs(symbolic)

        return self._result(
            result={
                "conjugate": str(conj),
                "modulus": str(sp.simplify(modulus)),
            },
            method="sympy_conjugate",
            precision="exact",
        )

    def complex_polar_form(
        self,
        expression: str,
    ) -> dict[str, Any]:
        """Convert a complex number to polar form r * exp(i*theta).

        Parameters
        ----------
        expression: complex number, e.g. ``'1 + sqrt(3)*I'``.

        Returns
        -------
        dict with ``modulus``, ``argument``, ``polar_form``.
        """
        symbolic = self._parse(expression)
        modulus = sp.Abs(symbolic)
        argument = sp.arg(symbolic)

        return self._result(
            result={
                "modulus": str(sp.simplify(modulus)),
                "argument": str(sp.simplify(argument)),
                "argument_degrees": str(
                    sp.simplify(argument * 180 / sp.pi)
                ),
                "polar_form": (
                    f"{sp.simplify(modulus)} * exp(I * {sp.simplify(argument)})"
                ),
            },
            method="sympy_polar",
            precision="exact",
        )

    def complex_roots(
        self,
        expression: str,
        variable: str,
        *,
        n: int | None = None,
    ) -> dict[str, Any]:
        """Find all roots of a polynomial or expression.

        Parameters
        ----------
        expression: polynomial expression, e.g. ``'z**3 - 1'``.
        variable: the variable, e.g. ``'z'``.
        n: degree hint for root extraction.

        Returns
        -------
        dict with ``roots`` list and ``count``.
        """
        symbolic = self._parse(expression)
        sym = self._symbol(variable)

        roots = sp.solve(symbolic, sym)

        root_info: list[dict[str, str]] = []
        for r in roots:
            r_simplified = sp.simplify(r)
            root_info.append({
                "exact": str(r_simplified),
                "numeric": str(r_simplified.evalf()),
                "modulus": str(sp.simplify(sp.Abs(r_simplified))),
            })

        return self._result(
            result={"roots": root_info, "count": len(root_info)},
            method="sympy_solve",
            precision="exact",
        )

    # ------------------------------------------------------------------
    # Singularity and residue operations
    # ------------------------------------------------------------------

    def residue(
        self,
        expression: str,
        variable: str,
        point: str = "0",
    ) -> dict[str, Any]:
        """Compute the residue of a function at a specified point.

        Parameters
        ----------
        expression: function, e.g. ``'1/(z**2 + 1)'``.
        variable: complex variable, e.g. ``'z'``.
        point: the point at which to compute the residue.

        Returns
        -------
        dict with ``residue`` and ``point``.
        """
        symbolic = self._parse(expression)
        sym = self._symbol(variable)
        pt = self._parse(point)

        res = sp.residue(symbolic, sym, pt)

        return self._result(
            result={
                "residue": str(res),
                "point": str(pt),
            },
            method="sympy_residue",
            precision="exact",
        )

    def find_singularities(
        self,
        expression: str,
        variable: str,
    ) -> dict[str, Any]:
        """Find singularities (poles) of a function.

        Parameters
        ----------
        expression: function of a complex variable.
        variable: the variable.

        Returns
        -------
        dict with ``singularities`` list and ``classification``.
        """
        symbolic = self._parse(expression)
        sym = self._symbol(variable)

        # Find poles by solving the denominator
        singularities: list[dict[str, Any]] = []

        try:
            poles = sp.singularities(symbolic, sym)
        except (NotImplementedError, ValueError):
            poles = set()

        for pole in poles:
            pole_simplified = sp.simplify(pole)
            singularities.append({
                "point": str(pole_simplified),
                "numeric": str(pole_simplified.evalf()),
            })

        # Also check if denominator has zeros
        denom = sp.together(symbolic).as_numer_denom()[1]
        denom_roots = sp.solve(denom, sym)

        found_points = {str(s["point"]) for s in singularities}
        for root in denom_roots:
            root_str = str(sp.simplify(root))
            if root_str not in found_points:
                singularities.append({
                    "point": root_str,
                    "numeric": str(sp.simplify(root).evalf()),
                })

        return self._result(
            result={
                "singularities": singularities,
                "count": len(singularities),
            },
            method="symbolic_pole_finding",
            precision="exact",
        )

    def classify_singularity(
        self,
        expression: str,
        variable: str,
        point: str = "0",
    ) -> dict[str, Any]:
        """Classify the type of singularity at a given point.

        Parameters
        ----------
        expression: function with a singularity.
        variable: the complex variable.
        point: the point to classify.

        Returns
        -------
        dict with ``classification``, ``order``, ``residue``.
        """
        symbolic = self._parse(expression)
        sym = self._symbol(variable)
        pt = self._parse(point)

        # Compute Laurent series around the point
        try:
            series_expansion = sp.series(symbolic, sym, pt, n=5)
            principal_part = series_expansion.principal_part()
            has_principal = principal_part != 0 and not principal_part.is_zero
        except Exception:
            has_principal = False

        res = sp.residue(symbolic, sym, pt)

        # Determine classification
        if not has_principal:
            classification = "removable"
            order = 0
        elif res != 0:
            # Check if it's a pole by looking at the order
            try:
                for k in range(1, 20):
                    test = sp.simplify((sym - pt) ** k * symbolic)
                    limit_val = sp.limit(test, sym, pt)
                    if limit_val.is_finite and limit_val != 0:
                        classification = "pole"
                        order = k
                        break
                else:
                    classification = "essential"
                    order = -1
            except Exception:
                classification = "pole"
                order = 1
        else:
            classification = "essential"
            order = -1

        return self._result(
            result={
                "classification": classification,
                "order": order,
                "residue": str(res),
                "point": str(pt),
            },
            method="laurent_classification",
            precision="exact",
        )

    def vertical_asymptotes(
        self,
        expression: str,
        variable: str,
    ) -> dict[str, Any]:
        """Find vertical asymptotes of a real-valued function.

        Parameters
        ----------
        expression: function expression.
        variable: the variable.

        Returns
        -------
        dict with ``asymptotes`` list.
        """
        symbolic = self._parse(expression)
        sym = self._symbol(variable)

        denom = sp.together(symbolic).as_numer_denom()[1]
        poles = sp.solve(denom, sym)

        asymptotes: list[dict[str, str]] = []
        for pole in poles:
            pole_simplified = sp.simplify(pole)
            if pole_simplified.is_real:
                asymptotes.append({
                    "location": str(pole_simplified),
                    "type": "vertical",
                })

        return self._result(
            result={"asymptotes": asymptotes, "count": len(asymptotes)},
            method="denominator_analysis",
            precision="exact",
        )

    def horizontal_asymptotes(
        self,
        expression: str,
        variable: str,
    ) -> dict[str, Any]:
        """Find horizontal asymptotes by computing limits at ±∞.

        Parameters
        ----------
        expression: function expression.
        variable: the variable.

        Returns
        -------
        dict with ``asymptotes`` list.
        """
        symbolic = self._parse(expression)
        sym = self._symbol(variable)

        asymptotes: list[dict[str, str]] = []

        for direction, label in [(sp.oo, "+∞"), (-sp.oo, "-∞")]:
            try:
                lim = sp.limit(symbolic, sym, direction)
                if lim.is_finite:
                    asymptotes.append({
                        "location": f"y = {lim}",
                        "direction": label,
                        "type": "horizontal",
                    })
            except Exception:
                continue

        return self._result(
            result={"asymptotes": asymptotes, "count": len(asymptotes)},
            method="limit_analysis",
            precision="exact",
        )

    def oblique_asymptotes(
        self,
        expression: str,
        variable: str,
    ) -> dict[str, Any]:
        """Find oblique (slant) asymptotes for rational functions.

        Parameters
        ----------
        expression: function expression.
        variable: the variable.

        Returns
        -------
        dict with ``asymptotes`` list.
        """
        symbolic = self._parse(expression)
        sym = self._symbol(variable)

        asymptotes: list[dict[str, str]] = []

        try:
            lim_plus = sp.limit(symbolic / sym, sym, sp.oo)
            if lim_plus.is_finite and lim_plus != 0:
                m = lim_plus
                c = sp.limit(symbolic - m * sym, sym, sp.oo)
                if c.is_finite:
                    asymptotes.append({
                        "equation": f"y = {m}*{sym} + {c}",
                        "slope": str(m),
                        "intercept": str(c),
                        "direction": "+∞",
                        "type": "oblique",
                    })
        except Exception:
            pass

        try:
            lim_minus = sp.limit(symbolic / sym, sym, -sp.oo)
            if lim_minus.is_finite and lim_minus != 0:
                m = lim_minus
                c = sp.limit(symbolic - m * sym, sym, -sp.oo)
                if c.is_finite:
                    eq_str = f"y = {m}*{sym} + {c}"
                    existing = [a["equation"] for a in asymptotes]
                    if eq_str not in existing:
                        asymptotes.append({
                            "equation": eq_str,
                            "slope": str(m),
                            "intercept": str(c),
                            "direction": "-∞",
                            "type": "oblique",
                        })
        except Exception:
            pass

        return self._result(
            result={"asymptotes": asymptotes, "count": len(asymptotes)},
            method="limit_analysis",
            precision="exact",
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse(expression: str) -> sp.Basic:
        """Parse a string into a SymPy expression."""
        if not expression or not expression.strip():
            raise ModelValidationError(
                "Expression must be a non-empty string."
            )
        parsed = parse_expression(expression)
        return parsed.symbolic

    @staticmethod
    def _symbol(name: str) -> sp.Symbol:
        """Create a SymPy symbol from a string."""
        if not name or not name.strip():
            raise ModelValidationError(
                "Variable must be a non-empty string."
            )
        return sp.Symbol(name.strip())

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

_default_tool: ComplexAnalysisTool | None = None


def get_complex_analysis_tool() -> ComplexAnalysisTool:
    """Return the lazily initialized default tool."""
    global _default_tool
    if _default_tool is None:
        _default_tool = ComplexAnalysisTool()
    return _default_tool


def complex_simplify(expression: str) -> dict[str, Any]:
    """Simplify a complex expression."""
    return get_complex_analysis_tool().complex_simplify(expression)


def complex_conjugate(expression: str) -> dict[str, Any]:
    """Compute the complex conjugate."""
    return get_complex_analysis_tool().complex_conjugate(expression)


def complex_polar_form(expression: str) -> dict[str, Any]:
    """Convert to polar form."""
    return get_complex_analysis_tool().complex_polar_form(expression)


def complex_roots(
    expression: str,
    variable: str,
    *,
    n: int | None = None,
) -> dict[str, Any]:
    """Find all roots of a polynomial."""
    return get_complex_analysis_tool().complex_roots(
        expression, variable, n=n,
    )


def residue(
    expression: str,
    variable: str,
    point: str = "0",
) -> dict[str, Any]:
    """Compute the residue at a point."""
    return get_complex_analysis_tool().residue(
        expression, variable, point,
    )


def find_singularities(
    expression: str,
    variable: str,
) -> dict[str, Any]:
    """Find singularities of a function."""
    return get_complex_analysis_tool().find_singularities(
        expression, variable,
    )


def classify_singularity(
    expression: str,
    variable: str,
    point: str = "0",
) -> dict[str, Any]:
    """Classify the type of singularity at a point."""
    return get_complex_analysis_tool().classify_singularity(
        expression, variable, point,
    )


def vertical_asymptotes(
    expression: str,
    variable: str,
) -> dict[str, Any]:
    """Find vertical asymptotes."""
    return get_complex_analysis_tool().vertical_asymptotes(
        expression, variable,
    )


def horizontal_asymptotes(
    expression: str,
    variable: str,
) -> dict[str, Any]:
    """Find horizontal asymptotes."""
    return get_complex_analysis_tool().horizontal_asymptotes(
        expression, variable,
    )


def oblique_asymptotes(
    expression: str,
    variable: str,
) -> dict[str, Any]:
    """Find oblique (slant) asymptotes."""
    return get_complex_analysis_tool().oblique_asymptotes(
        expression, variable,
    )


__all__ = [
    "ComplexAnalysisTool",
    "classify_singularity",
    "complex_conjugate",
    "complex_polar_form",
    "complex_roots",
    "complex_simplify",
    "find_singularities",
    "get_complex_analysis_tool",
    "horizontal_asymptotes",
    "oblique_asymptotes",
    "residue",
    "vertical_asymptotes",
]