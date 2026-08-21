"""Interval-arithmetic backend adapter for certified bounds.

The interval adapter provides rigorous interval computations on top of
mpmath's interval context (:mod:`mpmath.iv`). Interval results are
guaranteed enclosures: the true value is mathematically contained in
the reported bounds (up to the documented precision of the underlying
implementation).

Higher-level Numerawis tools should depend on this adapter rather than
importing mpmath directly.

This module depends on the model layer but never on the higher-level
tools or verification layers.
"""

from __future__ import annotations

from typing import Any, Sequence

import mpmath
import sympy as sp
from mpmath import iv

from numerawis.models.errors import ModelValidationError

# Number of significant digits used by the interval context.
_INTERVAL_DPS = 30

# Functions exposed to lambdified expressions as interval-aware callables.
# Only functions implemented by mpmath's interval context are included;
# anything else would silently fall back to non-interval math.
_INTERVAL_FUNCTIONS: dict[str, Any] = {
    "sin": iv.sin,
    "cos": iv.cos,
    "tan": iv.tan,
    "exp": iv.exp,
    "log": iv.log,
    "sqrt": iv.sqrt,
    "abs": abs,
    "Abs": abs,
    "pi": iv.pi,
    "E": iv.e,
}


class IntervalEngine:
    """Backend adapter for interval arithmetic and certified bounds.

    Attributes
    ----------
    name:
        Stable backend identifier.
    """

    name = "interval"

    def __init__(self) -> None:
        iv.dps = _INTERVAL_DPS

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _as_interval(
        value: float | Sequence[float],
    ) -> Any:
        """Convert a number or ``[lower, upper]`` pair to an interval."""
        if isinstance(value, (int, float)):
            return iv.mpf([float(value), float(value)])
        if isinstance(value, (list, tuple)) and len(value) == 2:
            lower, upper = float(value[0]), float(value[1])
            if lower > upper:
                raise ModelValidationError(
                    f"Interval lower bound {lower} exceeds upper "
                    f"bound {upper}."
                )
            return iv.mpf([lower, upper])
        raise ModelValidationError(
            "Interval values must be numbers or [lower, upper] pairs."
        )

    @staticmethod
    def _enclosure(interval: Any) -> dict[str, float]:
        """Return finite endpoints of an interval enclosure."""
        lower, upper = float(interval.a), float(interval.b)
        return {"lower": lower, "upper": upper}

    def _lambdify_interval(
        self,
        expression: str,
        variable: str,
    ) -> Any:
        """Build an interval-aware callable for ``expression``."""
        if not isinstance(expression, str) or not expression.strip():
            raise ModelValidationError(
                "Expression must be a non-empty string."
            )
        if not isinstance(variable, str) or not variable.isidentifier():
            raise ModelValidationError(
                f"Invalid variable name: {variable!r}."
            )
        try:
            symbolic = sp.sympify(expression)
        except Exception as exc:
            raise ModelValidationError(
                f"Cannot parse expression {expression!r}: {exc}"
            ) from exc
        symbol = sp.Symbol(variable)
        if symbol not in symbolic.free_symbols and not symbolic.is_number:
            other = sorted(
                str(s) for s in symbolic.free_symbols
            )
            raise ModelValidationError(
                f"Expression does not contain variable {variable!r}; "
                f"free symbols: {other}."
            )
        try:
            return sp.lambdify(
                symbol,
                symbolic,
                modules=[_INTERVAL_FUNCTIONS, "math"],
            )
        except Exception as exc:
            raise ModelValidationError(
                f"Cannot compile expression {expression!r} for "
                f"interval evaluation: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Interval arithmetic primitives
    # ------------------------------------------------------------------

    def add(
        self,
        first: float | Sequence[float],
        second: float | Sequence[float],
    ) -> dict[str, Any]:
        """Compute the interval sum of two intervals.

        Parameters
        ----------
        first:
            Number or ``[lower, upper]`` pair.
        second:
            Number or ``[lower, upper]`` pair.

        Returns
        -------
        dict[str, Any]
            Guaranteed enclosure of the true sum.
        """
        enclosure = self._enclosure(
            self._as_interval(first) + self._as_interval(second)
        )
        return {
            "operation": "add",
            "operands": [first, second],
            **enclosure,
            "width": enclosure["upper"] - enclosure["lower"],
        }

    def multiply(
        self,
        first: float | Sequence[float],
        second: float | Sequence[float],
    ) -> dict[str, Any]:
        """Compute the interval product of two intervals.

        Parameters
        ----------
        first:
            Number or ``[lower, upper]`` pair.
        second:
            Number or ``[lower, upper]`` pair.

        Returns
        -------
        dict[str, Any]
            Guaranteed enclosure of the true product.
        """
        enclosure = self._enclosure(
            self._as_interval(first) * self._as_interval(second)
        )
        return {
            "operation": "multiply",
            "operands": [first, second],
            **enclosure,
            "width": enclosure["upper"] - enclosure["lower"],
        }

    # ------------------------------------------------------------------
    # Certified evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        expression: str,
        variable: str,
        lower: float,
        upper: float,
    ) -> dict[str, Any]:
        """Evaluate an expression over an interval with certified bounds.

        Uses interval arithmetic: the returned enclosure contains the
        range of the expression over every point of the input interval.

        Parameters
        ----------
        expression:
            Expression of one variable, e.g. ``"sin(x) + x**2"``.
        variable:
            Variable name.
        lower:
            Lower end of the input interval.
        upper:
            Upper end of the input interval.

        Returns
        -------
        dict[str, Any]
            Enclosure ``{lower, upper}`` of the true range plus its
            width. Non-finite bounds indicate an unbounded range (for
            example across a singularity) and are reported as such.
        """
        func = self._lambdify_interval(expression, variable)
        domain = self._as_interval([lower, upper])
        try:
            raw = func(domain)
        except (ZeroDivisionError, ValueError) as exc:
            raise ModelValidationError(
                f"Expression {expression!r} is not defined over the "
                f"whole interval [{lower}, {upper}]: {exc}"
            ) from exc
        except TypeError as exc:
            raise ModelValidationError(
                f"Expression {expression!r} uses a function that is "
                f"not supported by certified interval evaluation "
                f"(supported: sin, cos, tan, exp, log, sqrt, abs): "
                f"{exc}"
            ) from exc
        if not isinstance(raw, type(iv.mpf([0, 0]))):
            raw = iv.mpf([float(raw), float(raw)])
        enclosure = self._enclosure(raw)
        bounded = all(
            mpmath.isfinite(value) for value in enclosure.values()
        )
        return {
            "expression": expression,
            "variable": variable,
            "input_interval": [lower, upper],
            **enclosure,
            "width": (
                enclosure["upper"] - enclosure["lower"]
                if bounded
                else None
            ),
            "bounded": bounded,
            "method": "mpmath.iv interval arithmetic",
        }

    # ------------------------------------------------------------------
    # Certified integration
    # ------------------------------------------------------------------

    def integrate(
        self,
        expression: str,
        variable: str,
        lower: float,
        upper: float,
        *,
        panels: int = 64,
    ) -> dict[str, Any]:
        """Bound a definite integral with certified interval bounds.

        The interval ``[lower, upper]`` is partitioned into ``panels``
        subintervals; each panel contributes
        ``width * f(panel_interval)`` where ``f(panel_interval)`` is an
        interval enclosure of the integrand over the whole panel. The
        accumulated bounds therefore rigorously contain the true
        integral (assuming the interval backend's guarantees).

        Parameters
        ----------
        expression:
            Integrand in one variable.
        variable:
            Variable name.
        lower:
            Lower integration limit.
        upper:
            Upper integration limit.
        panels:
            Number of subintervals (higher values tighten the bounds).

        Returns
        -------
        dict[str, Any]
            Rigorous ``lower_bound`` and ``upper_bound`` for the
            integral, a midpoint point estimate, the bound width, and
            diagnostics.
        """
        if panels < 1:
            raise ModelValidationError("panels must be at least 1.")
        func = self._lambdify_interval(expression, variable)
        total_lower = 0.0
        total_upper = 0.0
        unbounded = False
        panel_width = (upper - lower) / panels
        for index in range(panels):
            start = lower + index * panel_width
            stop = start + panel_width
            try:
                piece = func(self._as_interval([start, stop]))
            except (ZeroDivisionError, ValueError) as exc:
                raise ModelValidationError(
                    f"Integrand {expression!r} is not defined over "
                    f"[{start}, {stop}]: {exc}"
                ) from exc
            except TypeError as exc:
                raise ModelValidationError(
                    f"Integrand {expression!r} uses a function that is "
                    f"not supported by certified interval evaluation "
                    f"(supported: sin, cos, tan, exp, log, sqrt, abs): "
                    f"{exc}"
                ) from exc
            if not isinstance(piece, type(iv.mpf([0, 0]))):
                piece = iv.mpf([float(piece), float(piece)])
            contribution = piece * iv.mpf([panel_width, panel_width])
            piece_lower, piece_upper = float(contribution.a), float(
                contribution.b
            )
            if not (
                mpmath.isfinite(piece_lower)
                and mpmath.isfinite(piece_upper)
            ):
                unbounded = True
                break
            total_lower += piece_lower
            total_upper += piece_upper

        if unbounded:
            return {
                "expression": expression,
                "variable": variable,
                "interval": [lower, upper],
                "lower_bound": None,
                "upper_bound": None,
                "point_estimate": None,
                "bound_width": None,
                "bounded": False,
                "panels": panels,
                "method": "interval partition bounding",
                "limitations": [
                    "The integrand is unbounded (or undefined) over "
                    "the interval; no certified bound exists.",
                ],
            }

        midpoint = (total_lower + total_upper) / 2
        return {
            "expression": expression,
            "variable": variable,
            "interval": [lower, upper],
            "lower_bound": total_lower,
            "upper_bound": total_upper,
            "point_estimate": midpoint,
            "bound_width": total_upper - total_lower,
            "bounded": True,
            "panels": panels,
            "method": "interval partition bounding",
            "limitations": [
                "Bounds are rigorous enclosures, not asymptotic "
                "estimates; increase 'panels' to tighten them.",
            ],
        }

    # ------------------------------------------------------------------
    # Certified root search
    # ------------------------------------------------------------------

    def solve(
        self,
        expression: str,
        variable: str,
        lower: float,
        upper: float,
        *,
        tolerance: float = 1e-9,
        max_panels: int = 256,
    ) -> dict[str, Any]:
        """Find certified enclosures of roots within an interval.

        The search combines two mechanisms:

        1. Interval screening partitions the bracket into panels and
           excludes any panel whose interval evaluation cannot contain
           zero (rigorous exclusion).
        2. Panels whose endpoints exhibit a definite sign change are
           refined by bisection to the requested tolerance; the
           intermediate-value theorem guarantees a root inside each
           reported enclosure.

        Panels where zero cannot be excluded but no sign change is
        confirmed are reported as indeterminate regions rather than
        silently ignored.

        Parameters
        ----------
        expression:
            Function whose zeros are sought, e.g. ``"x**2 - 2"``.
        variable:
            Variable name.
        lower:
            Lower end of the search bracket.
        upper:
            Upper end of the search bracket.
        tolerance:
            Maximum width of each reported root enclosure.
        max_panels:
            Maximum number of screening panels.

        Returns
        -------
        dict[str, Any]
            Root enclosures, indeterminate regions, and diagnostics.
        """
        if lower >= upper:
            raise ModelValidationError(
                "lower must be strictly less than upper."
            )
        if tolerance <= 0:
            raise ModelValidationError("tolerance must be positive.")
        func = self._lambdify_interval(expression, variable)

        def thin(point: float) -> Any:
            return func(iv.mpf([point, point]))

        def definite_sign(value: Any) -> int:
            low, high = float(value.a), float(value.b)
            if high < 0:
                return -1
            if low > 0:
                return 1
            return 0

        panel_width = (upper - lower) / max_panels
        roots: list[dict[str, Any]] = []
        indeterminate: list[list[float]] = []
        previous_point = lower
        previous_sign = definite_sign(thin(previous_point))

        for index in range(max_panels):
            start = lower + index * panel_width
            stop = start + panel_width
            panel_value = func(self._as_interval([start, stop]))
            low, high = float(panel_value.a), float(panel_value.b)
            if high < 0 or low > 0:
                # Rigorous exclusion: zero cannot occur in this panel.
                previous_point = stop
                previous_sign = definite_sign(thin(stop))
                continue
            # Zero cannot be excluded for this panel.
            end_sign = definite_sign(thin(stop))
            if previous_sign != 0 and end_sign != 0 and (
                previous_sign != end_sign
            ):
                left, right = previous_point, stop
                left_sign = previous_sign
                while right - left > tolerance:
                    middle = (left + right) / 2
                    middle_sign = definite_sign(thin(middle))
                    if middle_sign == 0:
                        break
                    if middle_sign == left_sign:
                        left = middle
                    else:
                        right = middle
                midpoint = (left + right) / 2
                residual_interval = thin(midpoint)
                roots.append(
                    {
                        "enclosure": [
                            midpoint - tolerance / 2,
                            midpoint + tolerance / 2,
                        ],
                        "residual_bounds": [
                            float(residual_interval.a),
                            float(residual_interval.b),
                        ],
                        "bracket": [previous_point, stop],
                    }
                )
            else:
                indeterminate.append([start, stop])
            previous_point = stop
            previous_sign = end_sign

        limitations = [
            "Roots are certified only inside reported enclosures; "
            "indeterminate regions may still contain roots that this "
            "method could not confirm.",
            "Tangency roots (even multiplicity without sign change) "
            "are reported as indeterminate regions instead of roots.",
        ]
        return {
            "expression": expression,
            "variable": variable,
            "search_interval": [lower, upper],
            "tolerance": tolerance,
            "roots": roots,
            "indeterminate_regions": indeterminate,
            "panels": max_panels,
            "method": "interval screening with bisection refinement",
            "limitations": limitations,
        }

    def root(
        self,
        value: float,
        degree: int,
    ) -> dict[str, Any]:
        """Compute a certified enclosure of the ``degree``-th root.

        Parameters
        ----------
        value:
            Radicand.
        degree:
            Root degree (at least 2). Even degrees require a
            non-negative radicand.

        Returns
        -------
        dict[str, Any]
            Guaranteed enclosure of ``value ** (1 / degree)``.
        """
        if not isinstance(degree, int) or degree < 2:
            raise ModelValidationError(
                "degree must be an integer of at least 2."
            )
        if value < 0 and degree % 2 == 0:
            raise ModelValidationError(
                "Even-degree root of a negative number is not real."
            )
        radicand = abs(value)
        enclosure = self._enclosure(
            iv.mpf([radicand, radicand]) ** (iv.mpf(1) / degree)
        )
        if value < 0:
            enclosure = {
                "lower": -enclosure["upper"],
                "upper": -enclosure["lower"],
            }
        return {
            "value": value,
            "degree": degree,
            **enclosure,
            "width": enclosure["upper"] - enclosure["lower"],
            "method": "mpmath.iv interval power",
        }
