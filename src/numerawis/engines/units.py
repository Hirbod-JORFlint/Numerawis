"""Units and dimensional-analysis backend adapter.

The units adapter provides unit conversion, dimensional analysis, and
quantity arithmetic on top of :mod:`sympy.physics.units`. Higher-level
Numerawis tools should depend on this adapter rather than importing
SymPy directly.

This module depends on the model layer but never on the higher-level
tools or verification layers.
"""

from __future__ import annotations

import re
from typing import Any

import sympy as sp
import sympy.physics.units as sp_units
from sympy.parsing.sympy_parser import (
    implicit_multiplication,
    parse_expr,
    standard_transformations,
)
from sympy.physics.units import Dimension, Quantity
from sympy.physics.units.systems.si import dimsys_SI
from sympy.physics.units.util import quantity_simplify

from numerawis.models.errors import ModelValidationError


IMPLICIT_MULTIPLICATION_TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication,
)


_NUMBER_UNIT_RE = re.compile(
    r"^\s*(?P<number>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(?P<unit>.*)$"
)

_BASE_DIMENSION_NAMES = {
    "length": "L",
    "mass": "M",
    "time": "T",
    "current": "I",
    "temperature": "Theta",
    "amount_of_substance": "N",
    "luminous_intensity": "J",
}


def _unit_namespace() -> dict[str, Quantity]:
    """Build a name-to-unit mapping from sympy's physics units."""
    return {
        name: value
        for name, value in vars(sp_units).items()
        if isinstance(value, Quantity)
    }


class UnitsEngine:
    """Backend adapter for units and dimensional analysis.

    The engine exposes unit conversion, dimensional checking, quantity
    arithmetic, and physical-equation consistency checks rather than
    exposing the SymPy units module directly to higher application
    layers.

    Attributes
    ----------
    name:
        Stable backend identifier.
    """

    name = "units"

    def __init__(self) -> None:
        self._namespace = _unit_namespace()

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------

    def parse_unit_expression(
        self,
        text: str,
        *,
        allow_free_symbols: bool = False,
    ) -> sp.Basic:
        """Parse a unit expression such as ``m/s**2`` or ``kg*m/s**2``.

        Parameters
        ----------
        text:
            Unit expression built from known unit names, numbers,
            multiplication, division, and powers.
        allow_free_symbols:
            When True, unknown symbols are kept as free symbols instead
            of being rejected (used for physical equations).

        Returns
        -------
        sympy.Basic
            Parsed unit expression containing Quantities and numbers.
        """
        if not isinstance(text, str) or not text.strip():
            raise ModelValidationError(
                "Unit expression must be a non-empty string."
            )
        try:
            expression = parse_expr(text.strip(), local_dict=self._namespace)
        except Exception as exc:
            raise ModelValidationError(
                f"Cannot parse unit expression {text!r}: {exc}"
            ) from exc

        if not allow_free_symbols:
            unknown = sorted(
                str(symbol)
                for symbol in expression.free_symbols
            )
            if unknown:
                raise ModelValidationError(
                    f"Unknown unit symbol(s) in {text!r}: {unknown}."
                )
        return expression

    def parse_quantity(self, text: str) -> tuple[sp.Basic, sp.Basic]:
        """Split a quantity string into numeric coefficient and units.

        Parameters
        ----------
        text:
            Quantity such as ``"9.81 m/s**2"``, ``"5 kg"``, or
            ``"3e8 m/s"``. A bare number is treated as dimensionless.

        Returns
        -------
        tuple[sympy.Basic, sympy.Basic]
            The numeric coefficient and the parsed unit expression.
        """
        if not isinstance(text, str) or not text.strip():
            raise ModelValidationError(
                "Quantity must be a non-empty string."
            )
        match = _NUMBER_UNIT_RE.match(text)
        if match is None:
            raise ModelValidationError(
                f"Quantity {text!r} must start with a numeric value."
            )
        number_text = match.group("number")
        unit_text = match.group("unit").strip()
        coefficient = sp.Rational(number_text)
        units = (
            self.parse_unit_expression(unit_text)
            if unit_text
            else sp.Integer(1)
        )
        return coefficient, units

    def dimensional_dependencies(
        self,
        expression: sp.Basic,
    ) -> dict[str, int]:
        """Return base-dimension exponents for a unit expression.

        Parameters
        ----------
        expression:
            Parsed unit expression (Quantities, numbers, and free
            symbols). Free symbols are treated as independent
            dimensions named after the symbol.

        Returns
        -------
        dict[str, int]
            Mapping from base-dimension name to integer exponent.
        """
        replacements: dict[Any, Any] = {}
        for quantity in expression.atoms(Quantity):
            replacements[quantity] = quantity.dimension
        for symbol in expression.free_symbols:
            replacements[symbol] = Dimension(str(symbol))
        dimension_expression = expression.xreplace(replacements)
        dependencies = dimsys_SI.get_dimensional_dependencies(
            dimension_expression
        )
        result: dict[str, int] = {}
        for dimension, exponent in dependencies.items():
            name = str(dimension.name)
            result[name] = result.get(name, 0) + int(exponent)
        return {
            name: exponent
            for name, exponent in sorted(result.items())
            if exponent != 0
        }

    def _dimension_of_text(self, text: str) -> dict[str, int]:
        return self.dimensional_dependencies(self.parse_unit_expression(text))

    @staticmethod
    def _format_dimensions(dependencies: dict[str, int]) -> str:
        if not dependencies:
            return "dimensionless"
        terms = []
        for name, exponent in dependencies.items():
            symbol = _BASE_DIMENSION_NAMES.get(name, name)
            if exponent == 1:
                terms.append(symbol)
            else:
                terms.append(f"{symbol}^{exponent}")
        return "*".join(terms)

    # ------------------------------------------------------------------
    # Public operations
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
        value:
            Numeric magnitude expressed in ``from_unit``.
        from_unit:
            Source unit expression, e.g. ``"km/h"``.
        to_unit:
            Target unit expression, e.g. ``"m/s"``.

        Returns
        -------
        dict[str, Any]
            Converted value, exact conversion factor, and both unit
            expressions.
        """
        source_units = self.parse_unit_expression(from_unit)
        target_units = self.parse_unit_expression(to_unit)

        source_dimension = self.dimensional_dependencies(source_units)
        target_dimension = self.dimensional_dependencies(target_units)
        if source_dimension != target_dimension:
            raise ModelValidationError(
                f"Incompatible dimensions: {from_unit!r} has "
                f"[{self._format_dimensions(source_dimension)}] but "
                f"{to_unit!r} has "
                f"[{self._format_dimensions(target_dimension)}]."
            )

        converted = sp_units.convert_to(
            sp.Float(value) * source_units,
            target_units,
        )
        factor = sp.simplify(source_units / target_units)
        converted_value = converted / target_units

        return {
            "value": float(value),
            "from_unit": from_unit,
            "to_unit": to_unit,
            "converted_value": float(converted_value),
            "exact_factor": sp.sstr(factor),
            "factor": float(factor),
            "dimension": self._format_dimensions(source_dimension),
        }

    def check_dimensions(self, expression: str) -> dict[str, Any]:
        """Compute the physical dimensions of a unit expression.

        Parameters
        ----------
        expression:
            Unit expression such as ``"kg*m/s**2"`` or ``"N*m"``.
            Unknown symbols are reported as independent dimensions.

        Returns
        -------
        dict[str, Any]
            Base-dimension exponents, a compact dimension string, and
            whether the expression is dimensionless.
        """
        parsed = self.parse_unit_expression(
            expression, allow_free_symbols=True
        )
        dependencies = self.dimensional_dependencies(parsed)
        return {
            "expression": expression,
            "dimensions": dependencies,
            "dimension_string": self._format_dimensions(dependencies),
            "is_dimensionless": not dependencies,
        }

    def simplify_units(self, expression: str) -> dict[str, Any]:
        """Simplify a unit expression by cancelling compatible units.

        Parameters
        ----------
        expression:
            Unit expression such as ``"N*m/J"`` or ``"km/h*h/km"``.

        Returns
        -------
        dict[str, Any]
            Simplified expression text and its dimensions.
        """
        parsed = self.parse_unit_expression(
            expression, allow_free_symbols=True
        )
        simplified = quantity_simplify(parsed)
        dependencies = self.dimensional_dependencies(parsed)
        return {
            "expression": expression,
            "simplified": sp.sstr(simplified),
            "dimensions": dependencies,
            "dimension_string": self._format_dimensions(dependencies),
            "is_dimensionless": not dependencies,
        }

    def add_quantities(
        self,
        quantities: list[str],
    ) -> dict[str, Any]:
        """Add quantities that share the same physical dimension.

        Parameters
        ----------
        quantities:
            Quantity strings such as ``["3 m", "50 cm", "1.2 km"]``.

        Returns
        -------
        dict[str, Any]
            Sum expressed in the first quantity's units plus the common
            dimension.
        """
        if not isinstance(quantities, list) or len(quantities) < 2:
            raise ModelValidationError(
                "add_quantities requires at least two quantities."
            )

        parsed_quantities: list[tuple[str, sp.Basic, sp.Basic]] = []
        for text in quantities:
            coefficient, units = self.parse_quantity(text)
            parsed_quantities.append((text, coefficient, units))

        reference_units = parsed_quantities[0][2]
        reference_dimension = self.dimensional_dependencies(reference_units)
        for text, _, units in parsed_quantities[1:]:
            other_dimension = self.dimensional_dependencies(units)
            if other_dimension != reference_dimension:
                raise ModelValidationError(
                    f"Cannot add {text!r} with dimension "
                    f"[{self._format_dimensions(other_dimension)}] to "
                    f"{parsed_quantities[0][0]!r} with dimension "
                    f"[{self._format_dimensions(reference_dimension)}]."
                )

        total = sum(
            coefficient * units
            for _, coefficient, units in parsed_quantities
        )
        total_in_reference = sp_units.convert_to(total, reference_units)
        numeric_total = total_in_reference / reference_units

        return {
            "sum": float(numeric_total),
            "units": sp.sstr(reference_units),
            "terms": [text for text, _, _ in parsed_quantities],
            "dimension": self._format_dimensions(reference_dimension),
        }

    def multiply_quantities(
        self,
        quantities: list[str],
    ) -> dict[str, Any]:
        """Multiply quantities, combining their units.

        Parameters
        ----------
        quantities:
            Quantity strings such as ``["5 N", "3 m"]``.

        Returns
        -------
        dict[str, Any]
            Product with simplified units and the resulting dimension.
        """
        if not isinstance(quantities, list) or len(quantities) < 2:
            raise ModelValidationError(
                "multiply_quantities requires at least two quantities."
            )

        product = sp.Integer(1)
        for text in quantities:
            coefficient, units = self.parse_quantity(text)
            product = product * coefficient * units
        simplified = quantity_simplify(product)

        numeric_part = simplified
        for quantity in simplified.atoms(Quantity):
            numeric_part = numeric_part / quantity
        value = sp.simplify(numeric_part)
        units_expression = sp.simplify(simplified / value)
        dependencies = self.dimensional_dependencies(simplified)

        return {
            "product": float(value),
            "units": sp.sstr(units_expression),
            "simplified": sp.sstr(simplified),
            "terms": list(quantities),
            "dimension": self._format_dimensions(dependencies),
        }

    def verify_physical_equation(
        self,
        lhs: str,
        rhs: str,
        *,
        symbol_dimensions: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Check an equation for dimensional and symbolic consistency.

        Dimensional consistency is necessary but never sufficient for
        physical correctness; this method reports evidence only.

        Parameters
        ----------
        lhs:
            Left-hand side, e.g. ``"F"`` or ``"m*a"``. May contain
            quantities, symbols, and arithmetic. Implicit multiplication
            is supported (e.g. ``"9.81 m/s**2 * 2 kg"``).
        rhs:
            Right-hand side, e.g. ``"m*a"``.
        symbol_dimensions:
            Optional mapping from identifier names to dimension names
            (e.g. ``{"F": "force", "m": "mass", "a": "acceleration"}``).
            Declared names override same-named units during parsing, so
            physics symbols that collide with unit abbreviations (F, m,
            T, ...) should be declared explicitly. Identifiers that are
            neither known units nor declared are treated as independent
            dimensions.

        Returns
        -------
        dict[str, Any]
            Per-side dimensions, dimensional-consistency verdict,
            symbolic-consistency verdict when evaluable, and explicit
            limitations.
        """
        declared = symbol_dimensions or {}
        known_dimension_names = {
            str(dimension.name)
            for dimension in list(dimsys_SI.base_dims)
            + list(dimsys_SI.derived_dims)
        }
        for name, dimension_name in declared.items():
            if dimension_name not in known_dimension_names:
                raise ModelValidationError(
                    f"Unknown dimension name {dimension_name!r} "
                    f"declared for symbol {name!r}. Known dimensions "
                    f"include e.g. 'mass', 'length', 'time', 'force', "
                    f"'energy', 'velocity', 'acceleration'."
                )

        local_dict: dict[str, Any] = dict(self._namespace)
        for name, dimension_name in declared.items():
            local_dict[name] = Dimension(dimension_name)

        def parse_side(text: str) -> sp.Basic:
            if not isinstance(text, str) or not text.strip():
                raise ModelValidationError(
                    "Equation sides must be non-empty strings."
                )
            try:
                return parse_expr(
                    text.strip(),
                    local_dict=local_dict,
                    transformations=IMPLICIT_MULTIPLICATION_TRANSFORMATIONS,
                )
            except Exception as exc:
                raise ModelValidationError(
                    f"Cannot parse equation side {text!r}: {exc}"
                ) from exc

        lhs_expr = parse_side(lhs)
        rhs_expr = parse_side(rhs)

        def side_dependencies(expression: sp.Basic) -> dict[str, int]:
            replacements: dict[Any, Any] = {}
            for quantity in expression.atoms(Quantity):
                replacements[quantity] = quantity.dimension
            dimension_expression = expression.xreplace(replacements)
            dependencies = dimsys_SI.get_dimensional_dependencies(
                dimension_expression
            )
            result: dict[str, int] = {}
            for dimension, exponent in dependencies.items():
                name = str(dimension.name)
                result[name] = result.get(name, 0) + int(exponent)
            return {
                name: exponent
                for name, exponent in sorted(result.items())
                if exponent != 0
            }

        lhs_dimension = side_dependencies(lhs_expr)
        rhs_dimension = side_dependencies(rhs_expr)
        dimensionally_consistent = lhs_dimension == rhs_dimension

        has_free_symbols = bool(
            lhs_expr.free_symbols or rhs_expr.free_symbols
        )
        has_declared_dimensions = bool(
            lhs_expr.atoms(Dimension) or rhs_expr.atoms(Dimension)
        )
        symbolic_consistent: bool | None = None
        if not has_free_symbols and not has_declared_dimensions:
            def numeric_value(expression: sp.Basic) -> sp.Basic:
                replacements = {
                    quantity: sp.Integer(1)
                    for quantity in expression.atoms(Quantity)
                }
                return sp.simplify(expression.xreplace(replacements))

            lhs_value = numeric_value(lhs_expr)
            rhs_value = numeric_value(rhs_expr)
            difference = sp.simplify(lhs_value - rhs_value)
            if difference == 0:
                symbolic_consistent = True
            else:
                try:
                    scale = max(
                        abs(float(lhs_value)),
                        abs(float(rhs_value)),
                        1.0,
                    )
                    symbolic_consistent = (
                        abs(float(difference)) <= 1e-9 * scale
                    )
                except (TypeError, ValueError):
                    symbolic_consistent = False

        limitations = [
            "Dimensional consistency is necessary but not sufficient "
            "for mathematical or physical correctness.",
            "A dimensionally consistent equation can still be "
            "numerically wrong (wrong constants, wrong factors).",
        ]
        if symbolic_consistent is None:
            limitations.append(
                "Symbolic equality was not evaluated because the "
                "equation contains free symbols or declared symbol "
                "dimensions; provide numeric quantities on both sides "
                "to enable the algebraic check."
            )

        return {
            "lhs": lhs,
            "rhs": rhs,
            "lhs_dimension": self._format_dimensions(lhs_dimension),
            "rhs_dimension": self._format_dimensions(rhs_dimension),
            "lhs_dimensions": lhs_dimension,
            "rhs_dimensions": rhs_dimension,
            "dimensionally_consistent": dimensionally_consistent,
            "symbolically_consistent": symbolic_consistent,
            "limitations": limitations,
        }
