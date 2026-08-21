"""Tests for algebraic number theory tools.

Covers: rational_approximation, continued_fraction, minimal_polynomial,
exact_compare, algebraic_simplify, euler_totient, moebius_mu.
"""

from __future__ import annotations

import pytest


class TestRationalApproximation:
    """Tests for the rational_approximation tool."""

    def test_pi_approximation(self) -> None:
        from numerawis.tools.algebraic import rational_approximation

        result = rational_approximation("pi")
        assert result["status"] == "success"
        r = result["result"]
        assert int(r["denominator"]) > 0
        assert float(r["error"]) < 0.01

    def test_sqrt2_approximation(self) -> None:
        from numerawis.tools.algebraic import rational_approximation

        result = rational_approximation("sqrt(2)")
        assert result["status"] == "success"
        assert int(result["result"]["denominator"]) > 0

    def test_float_input(self) -> None:
        from numerawis.tools.algebraic import rational_approximation

        result = rational_approximation("3.14159")
        assert result["status"] == "success"
        assert int(result["result"]["denominator"]) > 0
        assert float(result["result"]["error"]) < 0.001

    def test_exact_rational(self) -> None:
        from numerawis.tools.algebraic import rational_approximation

        result = rational_approximation("1/3")
        assert result["status"] == "success"
        assert float(result["result"]["error"]) < 1e-10

    def test_max_denominator_limit(self) -> None:
        from numerawis.tools.algebraic import rational_approximation

        result = rational_approximation("pi", max_denominator=10)
        assert result["status"] == "success"
        # max_denominator controls tolerance in nsimplify
        # The approximation should still be reasonable
        assert float(result["result"]["error"]) < 0.1


class TestContinuedFraction:
    """Tests for the continued_fraction tool."""

    def test_sqrt2_period(self) -> None:
        from numerawis.tools.algebraic import continued_fraction

        result = continued_fraction("sqrt(2)")
        assert result["status"] == "success"
        r = result["result"]
        assert len(r["partial_quotients"]) > 0
        assert r["partial_quotients"][0] == 1

    def test_rational_has_finite_cf(self) -> None:
        from numerawis.tools.algebraic import continued_fraction

        result = continued_fraction("7/5")
        assert result["status"] == "success"
        r = result["result"]
        assert len(r["partial_quotients"]) > 0

    def test_pi_cf(self) -> None:
        from numerawis.tools.algebraic import continued_fraction

        result = continued_fraction("pi", max_terms=10)
        assert result["status"] == "success"
        r = result["result"]
        assert r["partial_quotients"][0] == 3


class TestMinimalPolynomial:
    """Tests for the minimal_polynomial tool."""

    def test_sqrt2_minpoly(self) -> None:
        from numerawis.tools.algebraic import minimal_polynomial

        result = minimal_polynomial("sqrt(2)")
        assert result["status"] == "success"
        assert result["result"]["degree"] == 2

    def test_rational_number(self) -> None:
        from numerawis.tools.algebraic import minimal_polynomial

        result = minimal_polynomial("3")
        assert result["status"] == "success"
        assert result["result"]["degree"] == 1

    def test_cubic_irrational(self) -> None:
        from numerawis.tools.algebraic import minimal_polynomial

        result = minimal_polynomial("2**(1/3)")
        assert result["status"] == "success"
        assert result["result"]["degree"] >= 2


class TestExactCompare:
    """Tests for the exact_compare tool."""

    def test_equal_expressions(self) -> None:
        from numerawis.tools.algebraic import exact_compare

        result = exact_compare("(x + 1)**2", "x**2 + 2*x + 1")
        assert result["status"] == "success"
        assert result["result"]["comparison"] == "equal"

    def test_unequal_expressions(self) -> None:
        from numerawis.tools.algebraic import exact_compare

        result = exact_compare("x**2", "x**3")
        assert result["status"] == "success"
        assert result["result"]["comparison"] in ("less", "greater", "incomparable")

    def test_symmetric_difference(self) -> None:
        from numerawis.tools.algebraic import exact_compare

        result = exact_compare("x + 1", "x + 2")
        assert result["status"] == "success"
        assert "difference" in result["result"]


class TestAlgebraicSimplify:
    """Tests for the algebraic_simplify tool."""

    def test_sqrt8_plus_sqrt2(self) -> None:
        from numerawis.tools.algebraic import algebraic_simplify

        result = algebraic_simplify("sqrt(8) + sqrt(2)")
        assert result["status"] == "success"

    def test_already_simplified(self) -> None:
        from numerawis.tools.algebraic import algebraic_simplify

        result = algebraic_simplify("sqrt(2) + 1")
        assert result["status"] == "success"


class TestEulerTotient:
    """Tests for the euler_totient tool."""

    def test_totient_1(self) -> None:
        from numerawis.tools.algebraic import euler_totient

        result = euler_totient(1)
        assert result["status"] == "success"
        assert result["result"] == 1

    def test_totient_prime(self) -> None:
        from numerawis.tools.algebraic import euler_totient

        result = euler_totient(7)
        assert result["status"] == "success"
        assert result["result"] == 6

    def test_totient_12(self) -> None:
        from numerawis.tools.algebraic import euler_totient

        result = euler_totient(12)
        assert result["status"] == "success"
        assert result["result"] == 4


class TestMoebiusMu:
    """Tests for the moebius_mu tool."""

    def test_mu_1(self) -> None:
        from numerawis.tools.algebraic import moebius_mu

        result = moebius_mu(1)
        assert result["status"] == "success"
        assert result["result"] == 1

    def test_mu_squarefree(self) -> None:
        from numerawis.tools.algebraic import moebius_mu

        result = moebius_mu(6)
        assert result["status"] == "success"
        assert result["result"] == 1  # 6 = 2*3, two distinct primes

    def test_mu_has_square_factor(self) -> None:
        from numerawis.tools.algebraic import moebius_mu

        result = moebius_mu(4)
        assert result["status"] == "success"
        assert result["result"] == 0

    def test_mu_single_prime(self) -> None:
        from numerawis.tools.algebraic import moebius_mu

        result = moebius_mu(5)
        assert result["status"] == "success"
        assert result["result"] == -1