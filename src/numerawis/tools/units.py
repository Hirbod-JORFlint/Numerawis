"""Units and dimensional-analysis tools for Numerawis.

This module provides a coherent interface for unit conversion,
dimensional analysis, quantity arithmetic, and physical-equation
consistency checking. SymPy's physics-units subsystem is used as the
backend through :class:`numerawis.engines.units.UnitsEngine`.
"""

from __future__ import annotations

from typing import Any

from numerawis.engines.units import UnitsEngine


class UnitsTool:
    """Reasoning-oriented interface for units and dimensional analysis."""

    name = "units"

    def __init__(self) -> None:
        self._engine = UnitsEngine()

    # ------------------------------------------------------------------
    # Unit conversion
    # ------------------------------------------------------------------

    def convert_units(
        self,
        value: float,
        from_unit: str,
        to_unit: str,
    ) -> dict[str, Any]:
        """Convert a numeric value between compatible units.

        Parameters
        ----------
        value: numeric magnitude expressed in ``from_unit``.
        from_unit: source unit expression, e.g. ``'km/h'``.
        to_unit: target unit expression, e.g. ``'m/s'``.

        Returns
        -------
        dict with ``converted_value``, ``factor``, ``exact_factor``,
        and ``dimension``.
        """
        outcome = self._engine.convert_units(value, from_unit, to_unit)
        return self._result(
            result=outcome,
            method="sympy.physics.units.convert_to",
            precision="floating_point",
            verification={"dimensional_check": True},
        )

    # ------------------------------------------------------------------
    # Dimensional analysis
    # ------------------------------------------------------------------

    def check_dimensions(self, expression: str) -> dict[str, Any]:
        """Compute base-dimension exponents of a unit expression.

        Parameters
        ----------
        expression: unit expression such as ``'kg*m/s**2'`` or
            ``'N*m'``. Unknown symbols are reported as independent
            dimensions.

        Returns
        -------
        dict with ``dimensions`` (name-to-exponent mapping),
        ``dimension_string``, and ``is_dimensionless``.
        """
        outcome = self._engine.check_dimensions(expression)
        return self._result(
            result=outcome,
            method="dimsys_SI.get_dimensional_dependencies",
            precision="exact",
        )

    def simplify_units(self, expression: str) -> dict[str, Any]:
        """Simplify a unit expression by cancelling compatible units.

        Parameters
        ----------
        expression: unit expression such as ``'N*m/J'``.

        Returns
        -------
        dict with ``simplified`` text and resulting ``dimensions``.
        """
        outcome = self._engine.simplify_units(expression)
        return self._result(
            result=outcome,
            method="sympy.physics.units.util.quantity_simplify",
            precision="exact",
        )

    # ------------------------------------------------------------------
    # Quantity arithmetic
    # ------------------------------------------------------------------

    def add_quantities(self, quantities: list[str]) -> dict[str, Any]:
        """Add quantities that share the same physical dimension.

        Parameters
        ----------
        quantities: quantity strings such as ``['3 m', '50 cm']``.

        Returns
        -------
        dict with ``sum`` expressed in the first term's units.
        """
        outcome = self._engine.add_quantities(quantities)
        return self._result(
            result=outcome,
            method="exact_rational_arithmetic_with_convert_to",
            precision="floating_point",
            verification={"dimensional_check": True},
        )

    def multiply_quantities(self, quantities: list[str]) -> dict[str, Any]:
        """Multiply quantities, combining their units.

        Parameters
        ----------
        quantities: quantity strings such as ``['5 N', '3 m']``.

        Returns
        -------
        dict with ``product``, simplified ``units``, and combined
        ``dimension``.
        """
        outcome = self._engine.multiply_quantities(quantities)
        return self._result(
            result=outcome,
            method="quantity_simplify",
            precision="floating_point",
        )

    # ------------------------------------------------------------------
    # Physical-equation verification
    # ------------------------------------------------------------------

    def verify_physical_equation(
        self,
        lhs: str,
        rhs: str,
        *,
        symbol_dimensions: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Check an equation for dimensional/symbolic consistency.

        Dimensional consistency is necessary but never sufficient for
        correctness; limitations are reported explicitly.

        Parameters
        ----------
        lhs: left-hand side, e.g. ``'F'`` or ``'m*a'``. Implicit
            multiplication is supported (``'9.81 m/s**2 * 2 kg'``).
        rhs: right-hand side, e.g. ``'m*a'``.
        symbol_dimensions: optional mapping from identifier names to
            dimension names (e.g. ``{'F': 'force', 'm': 'mass',
            'a': 'acceleration'}``). Declared names override same-named
            units during parsing, so physics symbols colliding with
            unit abbreviations (F, m, T, ...) should be declared.

        Returns
        -------
        dict with per-side dimensions, ``dimensionally_consistent``,
        ``symbolically_consistent`` (None when not evaluable), and
        ``limitations``.
        """
        outcome = self._engine.verify_physical_equation(
            lhs, rhs, symbol_dimensions=symbol_dimensions,
        )
        warnings = []
        if not outcome["dimensionally_consistent"]:
            warnings.append(
                "The two sides have different physical dimensions."
            )
        if outcome["symbolically_consistent"] is False:
            warnings.append(
                "Numeric evaluation shows the two sides are not equal."
            )
        return self._result(
            result=outcome,
            method="dimensional_and_symbolic_consistency_check",
            precision="exact",
            verification={
                "dimensional": outcome["dimensionally_consistent"],
                "symbolic_numeric": outcome["symbolically_consistent"],
            },
            warnings=warnings,
            limitations=outcome["limitations"],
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

_default_tool: UnitsTool | None = None


def get_units_tool() -> UnitsTool:
    """Return the lazily initialized default units tool."""
    global _default_tool
    if _default_tool is None:
        _default_tool = UnitsTool()
    return _default_tool


def convert_units(
    value: float,
    from_unit: str,
    to_unit: str,
) -> dict[str, Any]:
    """Convert a numeric value between compatible units."""
    return get_units_tool().convert_units(value, from_unit, to_unit)


def check_dimensions(expression: str) -> dict[str, Any]:
    """Compute base-dimension exponents of a unit expression."""
    return get_units_tool().check_dimensions(expression)


def simplify_units(expression: str) -> dict[str, Any]:
    """Simplify a unit expression by cancelling compatible units."""
    return get_units_tool().simplify_units(expression)


def add_quantities(quantities: list[str]) -> dict[str, Any]:
    """Add quantities sharing the same physical dimension."""
    return get_units_tool().add_quantities(quantities)


def multiply_quantities(quantities: list[str]) -> dict[str, Any]:
    """Multiply quantities, combining their units."""
    return get_units_tool().multiply_quantities(quantities)


def verify_physical_equation(
    lhs: str,
    rhs: str,
    *,
    symbol_dimensions: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Check an equation for dimensional/symbolic consistency."""
    return get_units_tool().verify_physical_equation(
        lhs, rhs, symbol_dimensions=symbol_dimensions,
    )


__all__ = [
    "UnitsTool",
    "add_quantities",
    "check_dimensions",
    "convert_units",
    "get_units_tool",
    "multiply_quantities",
    "simplify_units",
    "verify_physical_equation",
]
