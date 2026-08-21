"""Tests for complex analysis tools."""

from __future__ import annotations

import pytest


class TestComplexSimplify:
    def test_multiply_complex(self) -> None:
        from numerawis.tools.complex_analysis import complex_simplify
        result = complex_simplify("(1 + I)*(1 - I)")
        assert result["status"] == "success"

    def test_add_complex(self) -> None:
        from numerawis.tools.complex_analysis import complex_simplify
        result = complex_simplify("(2 + 3*I) + (1 - I)")
        assert result["status"] == "success"


class TestComplexConjugate:
    def test_conjugate_of_3_plus_4i(self) -> None:
        from numerawis.tools.complex_analysis import complex_conjugate
        result = complex_conjugate("3 + 4*I")
        assert result["status"] == "success"
        r = result["result"]
        assert "conjugate" in r
        assert "modulus" in r

    def test_real_number_conjugate(self) -> None:
        from numerawis.tools.complex_analysis import complex_conjugate
        result = complex_conjugate("5")
        assert result["status"] == "success"


class TestComplexPolarForm:
    def test_polar_of_1_plus_i(self) -> None:
        from numerawis.tools.complex_analysis import complex_polar_form
        result = complex_polar_form("1 + I")
        assert result["status"] == "success"
        r = result["result"]
        assert "modulus" in r
        assert "argument" in r


class TestComplexRoots:
    def test_cubed_roots_of_unity(self) -> None:
        from numerawis.tools.complex_analysis import complex_roots
        result = complex_roots("z**3 - 1", "z")
        assert result["status"] == "success"
        r = result["result"]
        assert len(r["roots"]) == 3


class TestFindSingularities:
    def test_rational_singularity(self) -> None:
        from numerawis.tools.complex_analysis import find_singularities
        result = find_singularities("1/(z**2 - 1)", "z")
        assert result["status"] == "success"
        r = result["result"]
        assert "singularities" in r


class TestClassifySingularity:
    def test_classify_pole(self) -> None:
        from numerawis.tools.complex_analysis import classify_singularity
        result = classify_singularity("1/z", "z", "0")
        assert result["status"] == "success"
        r = result["result"]
        assert "classification" in r


class TestVerticalAsymptotes:
    def test_rational_asymptotes(self) -> None:
        from numerawis.tools.complex_analysis import vertical_asymptotes
        result = vertical_asymptotes("1/(x**2 - 1)", "x")
        assert result["status"] == "success"
        r = result["result"]
        assert "asymptotes" in r


class TestHorizontalAsymptotes:
    def test_rational_horizontal(self) -> None:
        from numerawis.tools.complex_analysis import horizontal_asymptotes
        result = horizontal_asymptotes("(2*x + 1)/(x - 1)", "x")
        assert result["status"] == "success"


class TestObliqueAsymptotes:
    def test_rational_oblique(self) -> None:
        from numerawis.tools.complex_analysis import oblique_asymptotes
        result = oblique_asymptotes("(x**2 + 1)/(x - 1)", "x")
        assert result["status"] == "success"


class TestContourIntegral:
    def test_contour_integral_simple(self) -> None:
        from numerawis.tools.complex_analysis import contour_integral
        result = contour_integral("1/(z**2 + 1)", "z")
        assert result["status"] == "success"


class TestAnalyticityCheck:
    def test_entire_function(self) -> None:
        from numerawis.tools.complex_analysis import analyticity_check
        result = analyticity_check("z**2", "z")
        assert result["status"] == "success"

    def test_function_with_pole(self) -> None:
        from numerawis.tools.complex_analysis import analyticity_check
        result = analyticity_check("1/z", "z")
        assert result["status"] == "success"