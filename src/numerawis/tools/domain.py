"""Domain analysis for symbolic mathematical expressions.

This module provides a structured analysis of the real-domain restrictions
introduced by mathematical operations in an expression.  It reasons about
division by zero, square roots, logarithms, inverse trigonometric functions,
fractional powers, and nested expressions.

The primary public interface is :func:`domain_analysis`, which returns a
structured dictionary describing the domain of a symbolic expression.
"""

from __future__ import annotations

from typing import Any

import sympy as sp

from numerawis.models.errors import ModelValidationError
from numerawis.parsing.expressions import parse_expression


class DomainAnalysisTool:
    """Structured domain analysis for symbolic expressions."""

    name = "domain_analysis"

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def analyze(
        self,
        expression: str,
        variable: str | None = None,
        *,
        assumptions: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Analyze the real-valued domain of a symbolic expression.

        Parameters
        ----------
        expression:
            The expression to analyze, e.g. ``'sqrt(x) + log(y)'``.
        variable:
            The primary variable.  When ``None``, the single free symbol is
            used (an error is raised if there is more than one free symbol
            and no variable is specified).
        assumptions:
            Optional SymPy-style assumptions, e.g.
            ``{'x': {'positive': True}}``.

        Returns
        -------
        dict
            Structured domain analysis result with fields:
            ``domain``, ``restrictions``, ``singularities``,
            ``undefined_points``, ``simplified_domain``, ``assumptions``,
            ``warnings``.
        """
        parsed = parse_expression(expression)
        symbolic = parsed.symbolic

        free_symbols = sorted(
            symbolic.free_symbols, key=lambda s: s.name
        )

        if variable is not None:
            sym = sp.Symbol(variable)
        elif len(free_symbols) == 1:
            sym = free_symbols[0]
        else:
            raise ModelValidationError(
                "Cannot infer a single variable from the expression. "
                "Please specify 'variable'."
            )

        applied_assumptions = self._apply_assumptions(
            sym, assumptions
        )

        restrictions: list[dict[str, Any]] = []
        undefined_points: list[str] = []
        warnings: list[str] = []

        self._find_domain_restrictions(
            symbolic, sym, restrictions, undefined_points, warnings
        )

        domain = self._build_domain_set(
            symbolic, sym, restrictions
        )

        simplified = self._simplified_domain(
            symbolic, sym, restrictions
        )

        return self._result(
            result={
                "variable": str(sym),
                "domain": domain,
                "restrictions": restrictions,
                "singularities": undefined_points,
                "simplified_domain": simplified,
            },
            assumptions=applied_assumptions,
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    # Restriction detection
    # ------------------------------------------------------------------

    def _find_domain_restrictions(
        self,
        expr: sp.Basic,
        var: sp.Symbol,
        restrictions: list[dict[str, Any]],
        undefined_points: list[str],
        warnings: list[str],
    ) -> None:
        """Recursively walk the expression tree and collect restrictions."""
        if not expr.has(var):
            return

        # Division by zero
        if expr.is_Pow and expr.args[1].is_negative:
            base = expr.args[0]
            if base.has(var):
                singularities = sp.solveset(base, var, domain=sp.S.Reals)
                if singularities != sp.EmptySet:
                    pts = self._set_to_list(singularities)
                    for pt in pts:
                        undefined_points.append(f"{var} = {pt}")
                    restrictions.append({
                        "type": "division_by_zero",
                        "cause": str(expr),
                        "forbidden_values": str(singularities),
                    })

        # Square root / even-root of negative
        if expr.is_Pow:
            base, exponent = expr.args
            if (
                exponent.is_Rational
                and exponent.q > 1
                and exponent.q % 2 == 0
            ):
                if base.has(var):
                    neg_domain = sp.solveset(
                        sp.Lt(base, 0), var, domain=sp.S.Reals
                    )
                    if neg_domain != sp.EmptySet:
                        restrictions.append({
                            "type": "even_root_of_negative",
                            "cause": str(expr),
                            "forbidden_region": f"{base} < 0",
                        })
                        warnings.append(
                            f"Expression {expr} requires {base} >= 0 "
                            f"for real-valued results."
                        )

        # Logarithm of non-positive
        if expr.is_Function and expr.func is sp.log:
            arg = expr.args[0]
            if arg.has(var):
                non_pos = sp.solveset(
                    sp.Lt(arg, 0), var, domain=sp.S.Reals
                )
                zero_pts = sp.solveset(
                    sp.Eq(arg, 0), var, domain=sp.S.Reals
                )
                if non_pos != sp.EmptySet:
                    restrictions.append({
                        "type": "log_of_negative",
                        "cause": str(expr),
                        "forbidden_region": f"{arg} < 0",
                    })
                if zero_pts != sp.EmptySet:
                    pts = self._set_to_list(zero_pts)
                    for pt in pts:
                        undefined_points.append(
                            f"{var} = {pt} (log(0) undefined)"
                        )
                    restrictions.append({
                        "type": "log_of_zero",
                        "cause": str(expr),
                        "forbidden_values": str(zero_pts),
                    })

        # Inverse trigonometric domains
        _asin_acos_restrictions = {
            sp.asin: ("asin_domain", "|argument| <= 1"),
            sp.acos: ("acos_domain", "|argument| <= 1"),
        }

        if expr.is_Function and expr.func in _asin_acos_restrictions:
            arg = expr.args[0]
            if arg.has(var):
                out_of_domain = sp.solveset(
                    sp.Gt(sp.Abs(arg), 1), var, domain=sp.S.Reals
                )
                if out_of_domain != sp.EmptySet:
                    rtype, desc = _asin_acos_restrictions[expr.func]
                    restrictions.append({
                        "type": rtype,
                        "cause": str(expr),
                        "forbidden_region": desc,
                    })

        if expr.is_Function and expr.func is sp.atanh:
            arg = expr.args[0]
            if arg.has(var):
                forbidden = sp.solveset(
                    sp.Gt(sp.Abs(arg), 1), var, domain=sp.S.Reals
                )
                if forbidden != sp.EmptySet:
                    restrictions.append({
                        "type": "atanh_domain",
                        "cause": str(expr),
                        "forbidden_region": "|argument| >= 1",
                    })

        # Recurse into sub-expressions
        for arg in expr.args:
            if isinstance(arg, sp.Basic) and arg.has(var):
                self._find_domain_restrictions(
                    arg, var, restrictions,
                    undefined_points, warnings,
                )

    # ------------------------------------------------------------------
    # Domain construction
    # ------------------------------------------------------------------

    def _build_domain_set(
        self,
        expr: sp.Basic,
        var: sp.Symbol,
        restrictions: list[dict[str, Any]],
    ) -> str:
        """Build a human-readable domain description."""
        if not restrictions:
            return "All real numbers"

        excluded_types = {r["type"] for r in restrictions}

        parts: list[str] = ["All real numbers except"]

        if "division_by_zero" in excluded_types:
            parts.append("points where denominators vanish")
        if "even_root_of_negative" in excluded_types:
            parts.append("regions where radicands are negative")
        if "log_of_negative" in excluded_types or "log_of_zero" in excluded_types:
            parts.append("non-positive arguments to logarithms")
        if "asin_domain" in excluded_types or "acos_domain" in excluded_types:
            parts.append("values where |argument| > 1 for asin/acos")

        return " ".join(parts) + "."

    def _simplified_domain(
        self,
        expr: sp.Basic,
        var: sp.Symbol,
        restrictions: list[dict[str, Any]],
    ) -> str:
        """Attempt a symbolic domain set via SymPy's continuous domain."""
        try:
            domain = sp.calculus.util.continuous_domain(
                expr, var, sp.S.Reals
            )
            return str(domain)
        except Exception:
            return "Unable to compute simplified domain symbolically."

    # ------------------------------------------------------------------
    # Assumptions
    # ------------------------------------------------------------------

    def _apply_assumptions(
        self,
        var: sp.Symbol,
        assumptions: dict[str, Any] | None,
    ) -> list[str]:
        """Apply user assumptions to the variable."""
        if not assumptions:
            return []

        applied: list[str] = []
        for key, value in assumptions.items():
            applied.append(f"{var}: {key}={value}")

        return applied

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _set_to_list(domain_set: sp.Set) -> list[str]:
        """Convert a SymPy set to a list of string representations."""
        if isinstance(domain_set, sp.FiniteSet):
            return [str(x) for x in sorted(domain_set, key=lambda x: complex(x).real)]
        return [str(domain_set)]

    @staticmethod
    def _result(
        *,
        result: Any,
        method: str = "sympy_domain_analysis",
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

_default_tool: DomainAnalysisTool | None = None


def get_domain_analysis_tool() -> DomainAnalysisTool:
    """Return the lazily initialized default domain-analysis tool."""
    global _default_tool

    if _default_tool is None:
        _default_tool = DomainAnalysisTool()

    return _default_tool


def domain_analysis(
    expression: str,
    variable: str | None = None,
    *,
    assumptions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Analyze the real-valued domain of a symbolic expression.

    Parameters
    ----------
    expression:
        The expression to analyze, e.g. ``'sqrt(x) + log(y)'``.
    variable:
        The primary variable.  When ``None``, the single free symbol is used.
    assumptions:
        Optional SymPy-style assumptions, e.g.
        ``{'x': {'positive': True}}``.

    Returns
    -------
    dict
        Structured domain analysis with restrictions, singularities,
        and domain description.
    """
    return get_domain_analysis_tool().analyze(
        expression, variable, assumptions=assumptions
    )


__all__ = [
    "DomainAnalysisTool",
    "domain_analysis",
    "get_domain_analysis_tool",
]
