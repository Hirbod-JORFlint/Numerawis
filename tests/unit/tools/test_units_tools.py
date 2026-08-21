"""Tests for units and dimensional analysis tools."""

from __future__ import annotations

import pytest


class TestConvertUnits:
    def test_km_to_m(self) -> None:
        from numerawis.tools.units import convert_units
        result = convert_units(1.0, "km", "m")
        assert result["status"] == "success"
        assert result["result"]["converted_value"] == pytest.approx(1000.0)

    def test_hours_to_seconds(self) -> None:
        from numerawis.tools.units import convert_units
        result = convert_units(1.0, "h", "s")
        assert result["status"] == "success"
        assert result["result"]["converted_value"] == pytest.approx(3600.0)

    def test_identity_conversion(self) -> None:
        from numerawis.tools.units import convert_units
        result = convert_units(42.0, "m", "m")
        assert result["status"] == "success"
        assert result["result"]["converted_value"] == pytest.approx(42.0)


class TestCheckDimensions:
    def test_force_dimensions(self) -> None:
        from numerawis.tools.units import check_dimensions
        result = check_dimensions("kg*m/s**2")
        assert result["status"] == "success"

    def test_energy_dimensions(self) -> None:
        from numerawis.tools.units import check_dimensions
        result = check_dimensions("J")
        assert result["status"] == "success"


class TestSimplifyUnits:
    def test_cancel_units(self) -> None:
        from numerawis.tools.units import simplify_units
        result = simplify_units("m/m")
        assert result["status"] == "success"


class TestAddQuantities:
    def test_add_lengths(self) -> None:
        from numerawis.tools.units import add_quantities
        result = add_quantities(["1 m", "50 cm"])
        assert result["status"] == "success"


class TestMultiplyQuantities:
    def test_force_times_distance(self) -> None:
        from numerawis.tools.units import multiply_quantities
        result = multiply_quantities(["5 N", "3 m"])
        assert result["status"] == "success"


class TestVerifyPhysicalEquation:
    def test_newtons_second_law(self) -> None:
        from numerawis.tools.units import verify_physical_equation
        result = verify_physical_equation(
            "F", "m*a",
            symbol_dimensions={"F": "force", "m": "mass", "a": "acceleration"},
        )
        assert result["status"] == "success"

    def test_inconsistent_equation(self) -> None:
        from numerawis.tools.units import verify_physical_equation
        result = verify_physical_equation(
            "m", "t",
            symbol_dimensions={"m": "mass", "t": "time"},
        )
        assert result["status"] == "success"