"""Interval-arithmetic tools for Numerawis.

This module provides certified-bound computations using interval
arithmetic: guaranteed evaluation enclosures, rigorous integral
bounds, certified root search, and interval algebra. mpmath's
interval context is used as the backend through
:class:`numerawis.engines.interval.IntervalEngine`.

Interval results are rigorous enclosures: the true value is contained
in the reported bounds. This is distinct from a point estimate or an
asymptotic error estimate.
"""

from __future__ import annotations

from typing import Any

from numerawis.engines.interval import IntervalEngine


class IntervalTool:
    """Reasoning-oriented interface for interval arithmetic."""

    name = "interval"

    def __init__(self) -> None:
        self._engine = IntervalEngine()

    # ------------------------------------------------------------------
    # Interval algebra
    # ------------------------------------------------------------------

    def interval_add(
        self,
        first: list[float],
        second: list[float],
    ) -> dict[str, Any]:
        """Compute the interval sum of two intervals.

        Parameters
        ----------
        first: number or ``[lower, upper]`` pair.
        second: number or ``[lower, upper]`` pair.

        Returns
        -------
        dict with ``lower``, ``upper``, and ``width`` of the enclosure.
        """
        outcome = self._engine.add(first, second)
        return self._result(
            result=outcome,
            method="mpmath.iv addition",
            precision="certified_interval",
        )

    def interval_multiply(
        self,
        first: list[float],
        second: list[float],
    ) -> dict[str, Any]:
        """Compute the interval product of two intervals.

        Parameters
        ----------
        first: number or ``[lower, upper]`` pair.
        second: number or ``[lower, upper]`` pair.

        Returns
        -------
        dict with ``lower``, ``upper``, and ``width`` of the enclosure.
        """
        outcome = self._engine.multiply(first, second)
        return self._result(
            result=outcome,
            method="mpmath.iv multiplication",
            precision="certified_interval",
        )

    # ------------------------------------------------------------------
    # Certified evaluation
    # ------------------------------------------------------------------

    def interval_evaluate(
        self,
        expression: str,
        variable: str,
        lower: float,
        upper: float,
    ) -> dict[str, Any]:
        """Evaluate an expression over an interval with certified bounds.

        The returned enclosure contains the range of the expression
        over every point of the input interval. Non-finite bounds
        indicate an unbounded range (for example across a singularity)
        and are reported via ``bounded=False``.

        Parameters
        ----------
        expression: expression of one variable, e.g. ``'sin(x) + x**2'``.
        variable: variable name.
        lower: lower end of the input interval.
        upper: upper end of the input interval.

        Returns
        -------
        dict with the enclosure ``{lower, upper}``, its width, and
        whether it is finite.
        """
        outcome = self._engine.evaluate(expression, variable, lower, upper)
        warnings = (
            ["The range is unbounded over the given interval."]
            if not outcome["bounded"]
            else []
        )
        return self._result(
            result=outcome,
            method="mpmath.iv interval arithmetic",
            precision="certified_interval",
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    # Certified integration
    # ------------------------------------------------------------------

    def interval_integrate(
        self,
        expression: str,
        variable: str,
        lower: float,
        upper: float,
        *,
        panels: int = 64,
    ) -> dict[str, Any]:
        """Bound a definite integral with certified interval bounds.

        Parameters
        ----------
        expression: integrand in one variable.
        variable: variable name.
        lower: lower integration limit.
        upper: upper integration limit.
        panels: number of subintervals used for bounding (higher
            values tighten the bounds).

        Returns
        -------
        dict with rigorous ``lower_bound``/``upper_bound`` for the
        integral, a midpoint point estimate, and the bound width.
        """
        outcome = self._engine.integrate(
            expression, variable, lower, upper, panels=panels,
        )
        warnings = (
            []
            if outcome["bounded"]
            else ["No certified bound exists; the integrand is "
                  "unbounded over the interval."]
        )
        return self._result(
            result=outcome,
            method="interval partition bounding",
            precision="certified_interval",
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    # Certified root search
    # ------------------------------------------------------------------

    def interval_solve(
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

        Combines rigorous interval screening (excluding panels that
        cannot contain zero) with bisection refinement inside confirmed
        sign changes. Regions where zero cannot be excluded but no sign
        change is confirmed are reported as indeterminate rather than
        silently ignored.

        Parameters
        ----------
        expression: function whose zeros are sought, e.g. ``'x**2 - 2'``.
        variable: variable name.
        lower: lower end of the search bracket.
        upper: upper end of the search bracket.
        tolerance: maximum width of each reported root enclosure.
        max_panels: maximum number of screening panels.

        Returns
        -------
        dict with ``roots`` (certified enclosures),
        ``indeterminate_regions``, and limitations.
        """
        outcome = self._engine.solve(
            expression,
            variable,
            lower,
            upper,
            tolerance=tolerance,
            max_panels=max_panels,
        )
        return self._result(
            result=outcome,
            method="interval screening with bisection refinement",
            precision="certified_interval",
            limitations=outcome["limitations"],
        )

    def interval_root(self, value: float, degree: int) -> dict[str, Any]:
        """Compute a certified enclosure of the ``degree``-th root.

        Parameters
        ----------
        value: radicand.
        degree: root degree (at least 2). Even degrees require a
            non-negative radicand.

        Returns
        -------
        dict with the guaranteed enclosure ``{lower, upper}``.
        """
        outcome = self._engine.root(value, degree)
        return self._result(
            result=outcome,
            method="mpmath.iv interval power",
            precision="certified_interval",
        )

    # ------------------------------------------------------------------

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


# ----------------------------------------------------------------------
# Public module-level interface
# ----------------------------------------------------------------------

_default_tool: IntervalTool | None = None


def get_interval_tool() -> IntervalTool:
    """Return the lazily initialized default interval tool."""
    global _default_tool
    if _default_tool is None:
        _default_tool = IntervalTool()
    return _default_tool


def interval_add(
    first: list[float],
    second: list[float],
) -> dict[str, Any]:
    """Compute the interval sum of two intervals."""
    return get_interval_tool().interval_add(first, second)


def interval_multiply(
    first: list[float],
    second: list[float],
) -> dict[str, Any]:
    """Compute the interval product of two intervals."""
    return get_interval_tool().interval_multiply(first, second)


def interval_evaluate(
    expression: str,
    variable: str,
    lower: float,
    upper: float,
) -> dict[str, Any]:
    """Evaluate an expression over an interval with certified bounds."""
    return get_interval_tool().interval_evaluate(
        expression, variable, lower, upper,
    )


def interval_integrate(
    expression: str,
    variable: str,
    lower: float,
    upper: float,
    *,
    panels: int = 64,
) -> dict[str, Any]:
    """Bound a definite integral with certified interval bounds."""
    return get_interval_tool().interval_integrate(
        expression, variable, lower, upper, panels=panels,
    )


def interval_solve(
    expression: str,
    variable: str,
    lower: float,
    upper: float,
    *,
    tolerance: float = 1e-9,
    max_panels: int = 256,
) -> dict[str, Any]:
    """Find certified enclosures of roots within an interval."""
    return get_interval_tool().interval_solve(
        expression,
        variable,
        lower,
        upper,
        tolerance=tolerance,
        max_panels=max_panels,
    )


def interval_root(value: float, degree: int) -> dict[str, Any]:
    """Compute a certified enclosure of the ``degree``-th root."""
    return get_interval_tool().interval_root(value, degree)


__all__ = [
    "IntervalTool",
    "get_interval_tool",
    "interval_add",
    "interval_evaluate",
    "interval_integrate",
    "interval_multiply",
    "interval_root",
    "interval_solve",
]
