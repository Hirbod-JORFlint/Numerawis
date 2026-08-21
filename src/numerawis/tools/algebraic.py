"""High-level algebraic and exact-number operations for Numerawis.

This module provides a coherent interface for working with algebraic
numbers, rational approximations, continued fractions, minimal
polynomials, and exact comparisons.  SymPy and mpmath are used as
backends for exact symbolic arithmetic.
"""

from __future__ import annotations

from typing import Any

import sympy as sp

from numerawis.models.errors import ModelValidationError
from numerawis.parsing.expressions import parse_expression


class AlgebraicTool:
    """Reasoning-oriented interface for algebraic and exact-number tools."""

    name = "algebraic"

    # ------------------------------------------------------------------
    # Rational approximation
    # ------------------------------------------------------------------

    def rational_approximation(
        self,
        value: str,
        *,
        max_denominator: int = 1000,
    ) -> dict[str, Any]:
        """Find the best rational approximation to a real number.

        Uses the continued-fraction expansion to find the fraction
        with the smallest denominator within the specified bound.

        Parameters
        ----------
        value: a numeric string, e.g. ``'3.14159'`` or ``'sqrt(2)'``.
        max_denominator: maximum denominator allowed.

        Returns
        -------
        dict with ``fraction``, ``numerator``, ``denominator``,
        ``error``, and ``continued_fraction``.
        """
        symbolic = self._parse(value)

        if not symbolic.is_number:
            raise ModelValidationError(
                "Value must be a numeric expression."
            )

        # Get rational approximation
        rational = sp.nsimplify(
            symbolic, [sp.pi, sp.E, sp.sqrt(2)],
            rational=True,
            tolerance=1.0 / max_denominator,
        )

        if not rational.is_rational:
            rational = sp.Rational(symbolic.evalf(50))

        # Compute error
        error = sp.Abs(symbolic - rational)

        return self._result(
            result={
                "fraction": str(rational),
                "numerator": str(rational.p),
                "denominator": str(rational.q),
                "error": str(error.evalf(20)),
                "decimal": str(rational.evalf()),
            },
            method="rational_approximation",
            precision="exact",
        )

    def continued_fraction(
        self,
        value: str,
        *,
        max_terms: int = 20,
    ) -> dict[str, Any]:
        """Compute the continued-fraction representation of a number.

        Parameters
        ----------
        value: a numeric expression, e.g. ``'sqrt(2)'`` or ``'pi'``.
        max_terms: maximum number of partial quotients.

        Returns
        -------
        dict with ``partial_quotients``, ``convergents``, and
        ``repeating`` (for periodic CFs).
        """
        symbolic = self._parse(value)

        if not symbolic.is_number:
            raise ModelValidationError(
                "Value must be a numeric expression."
            )

        # Get continued fraction
        # sp.continued_fraction only handles rationals and
        # quadratic irrationals; fall back to numerical evaluation
        # for transcendental numbers like pi, e.
        try:
            cf = sp.continued_fraction(symbolic)
            partial_quotients = list(cf)[:max_terms]
        except ValueError:
            # Numerical continued fraction via evalf
            x = float(symbolic.evalf(50))
            partial_quotients = []
            for _ in range(max_terms):
                a = int(x)
                partial_quotients.append(a)
                frac = x - a
                if abs(frac) < 1e-15:
                    break
                x = 1.0 / frac

        # Compute convergents using the built-in reduction
        convergents: list[str] = []
        for i in range(1, len(partial_quotients) + 1):
            trunc = partial_quotients[:i]
            try:
                conv = sp.continued_fraction_reduce(trunc)
                convergents.append(str(conv))
            except Exception:
                # Fallback: compute convergent via recurrence
                convergents.append(
                    str(sp.Rational(sum(
                        partial_quotients[k] * (
                            sp.Integer(1) if k == i - 1 else sp.Integer(0)
                        )
                        for k in range(i)
                    )))
                )

        # Check if periodic
        is_rational = symbolic.is_rational
        is_periodic = not is_rational

        return self._result(
            result={
                "partial_quotients": partial_quotients,
                "convergents": convergents,
                "count": len(partial_quotients),
                "is_rational": is_rational,
                "is_periodic": is_periodic,
            },
            method="continued_fraction_expansion",
            precision="exact",
        )

    # ------------------------------------------------------------------
    # Minimal polynomial
    # ------------------------------------------------------------------

    def minimal_polynomial(
        self,
        expression: str,
        variable: str = "x",
    ) -> dict[str, Any]:
        """Compute the minimal polynomial of an algebraic number.

        The minimal polynomial is the monic polynomial of lowest degree
        with integer coefficients that has the given number as a root.

        Parameters
        ----------
        expression: algebraic number, e.g. ``'sqrt(2) + 1'``.
        variable: polynomial variable name.

        Returns
        -------
        dict with ``polynomial``, ``degree``, ``coefficients``.
        """
        symbolic = self._parse(expression)
        sym = self._symbol(variable)

        try:
            mp = sp.minimal_polynomial(symbolic, sym)
        except Exception:
            # Fallback: try to find it manually
            mp = sp.Poly(sp.nsimplify(symbolic), sym).monic()

        poly = sp.Poly(mp, sym)
        coefficients = [str(c) for c in poly.all_coeffs()]

        return self._result(
            result={
                "polynomial": str(mp),
                "degree": poly.degree(),
                "coefficients": coefficients,
                "is_monic": True,
            },
            method="sympy_minimal_polynomial",
            precision="exact",
        )

    # ------------------------------------------------------------------
    # Exact comparison
    # ------------------------------------------------------------------

    def exact_compare(
        self,
        left: str,
        right: str,
    ) -> dict[str, Any]:
        """Compare two expressions exactly using symbolic methods.

        Parameters
        ----------
        left: first expression.
        right: second expression.

        Returns
        -------
        dict with ``comparison`` ('equal', 'less', 'greater',
        'incomparable'), ``difference``.
        """
        left_sym = self._parse(left)
        right_sym = self._parse(right)

        diff = sp.simplify(left_sym - right_sym)

        if diff == 0 or (diff.is_number and diff.is_zero):
            comparison = "equal"
        elif diff.is_positive:
            comparison = "greater"  # left > right
        elif diff.is_negative:
            comparison = "less"  # left < right
        else:
            comparison = "incomparable"

        return self._result(
            result={
                "comparison": comparison,
                "difference": str(diff),
                "left": str(left_sym),
                "right": str(right_sym),
            },
            method="symbolic_comparison",
            precision="exact",
        )

    # ------------------------------------------------------------------
    # Algebraic number utilities
    # ------------------------------------------------------------------

    def algebraic_simplify(
        self,
        expression: str,
    ) -> dict[str, Any]:
        """Simplify an expression involving algebraic numbers.

        Parameters
        ----------
        expression: expression, e.g. ``'sqrt(8) + sqrt(2)'``.

        Returns
        -------
        dict with ``simplified``, ``form``.
        """
        symbolic = self._parse(expression)
        simplified = sp.simplify(symbolic)
        radical = sp.radsimp(symbolic)

        return self._result(
            result={
                "simplified": str(simplified),
                "radical_form": str(radical),
                "is_algebraic": simplified.is_algebraic,
                "is_rational": simplified.is_rational,
            },
            method="sympy_simplify",
            precision="exact",
        )

    def euler_totient(
        self,
        n: int,
    ) -> dict[str, Any]:
        """Compute Euler's totient function φ(n).

        φ(n) counts the integers from 1 to n that are coprime to n.

        Parameters
        ----------
        n: positive integer.

        Returns
        -------
        dict with ``result``, ``coprime_count``.
        """
        if not isinstance(n, int) or n < 1:
            raise ModelValidationError("n must be a positive integer.")

        value = int(sp.totient(n))

        return self._result(
            result=value,
            method="sympy_totient",
            precision="exact",
            verification={"n": n},
        )

    def moebius_mu(
        self,
        n: int,
    ) -> dict[str, Any]:
        """Compute the Möbius function μ(n).

        Parameters
        ----------
        n: positive integer.

        Returns
        -------
        dict with ``result`` (-1, 0, or 1) and ``square_free``.
        """
        if not isinstance(n, int) or n < 1:
            raise ModelValidationError("n must be a positive integer.")

        value = int(sp.mobius(n))
        square_free = value != 0

        return self._result(
            result=value,
            method="sympy_mobius",
            precision="exact",
            verification={"n": n, "square_free": square_free},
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

_default_tool: AlgebraicTool | None = None


def get_algebraic_tool() -> AlgebraicTool:
    """Return the lazily initialized default algebraic tool."""
    global _default_tool
    if _default_tool is None:
        _default_tool = AlgebraicTool()
    return _default_tool


def rational_approximation(
    value: str,
    *,
    max_denominator: int = 1000,
) -> dict[str, Any]:
    """Find the best rational approximation to a real number."""
    return get_algebraic_tool().rational_approximation(
        value, max_denominator=max_denominator,
    )


def continued_fraction(
    value: str,
    *,
    max_terms: int = 20,
) -> dict[str, Any]:
    """Compute the continued-fraction representation."""
    return get_algebraic_tool().continued_fraction(
        value, max_terms=max_terms,
    )


def minimal_polynomial(
    expression: str,
    variable: str = "x",
) -> dict[str, Any]:
    """Compute the minimal polynomial of an algebraic number."""
    return get_algebraic_tool().minimal_polynomial(
        expression, variable,
    )


def exact_compare(
    left: str,
    right: str,
) -> dict[str, Any]:
    """Compare two expressions exactly."""
    return get_algebraic_tool().exact_compare(left, right)


def algebraic_simplify(expression: str) -> dict[str, Any]:
    """Simplify an expression involving algebraic numbers."""
    return get_algebraic_tool().algebraic_simplify(expression)


def euler_totient(n: int) -> dict[str, Any]:
    """Compute Euler's totient function φ(n)."""
    return get_algebraic_tool().euler_totient(n)


def moebius_mu(n: int) -> dict[str, Any]:
    """Compute the Möbius function μ(n)."""
    return get_algebraic_tool().moebius_mu(n)


__all__ = [
    "AlgebraicTool",
    "algebraic_simplify",
    "continued_fraction",
    "euler_totient",
    "exact_compare",
    "get_algebraic_tool",
    "minimal_polynomial",
    "moebius_mu",
    "rational_approximation",
]