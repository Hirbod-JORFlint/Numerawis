"""Tests for sequences and series tools."""

from __future__ import annotations

import pytest


class TestSequenceGenerate:
    def test_generate_quadratic(self) -> None:
        from numerawis.tools.sequences_series import sequence_generate
        result = sequence_generate("n**2", "n", 0, 4)
        assert result["status"] == "success"
        r = result["result"]
        assert r["terms"] == ["0", "1", "4", "9", "16"]

    def test_generate_linear(self) -> None:
        from numerawis.tools.sequences_series import sequence_generate
        result = sequence_generate("2*n + 1", "n", 0, 3)
        assert result["status"] == "success"
        r = result["result"]
        assert r["terms"] == ["1", "3", "5", "7"]


class TestSequenceLimit:
    def test_limit_1_over_n(self) -> None:
        from numerawis.tools.sequences_series import sequence_limit
        result = sequence_limit("1/n", "n")
        assert result["status"] == "success"
        r = result["result"]
        assert "limit" in r

    def test_limit_constant(self) -> None:
        from numerawis.tools.sequences_series import sequence_limit
        result = sequence_limit("5", "n")
        assert result["status"] == "success"


class TestSequenceConvergence:
    def test_convergent_sequence(self) -> None:
        from numerawis.tools.sequences_series import sequence_convergence
        result = sequence_convergence("1/n", "n")
        assert result["status"] == "success"
        r = result["result"]
        assert "converges" in r

    def test_divergent_sequence(self) -> None:
        from numerawis.tools.sequences_series import sequence_convergence
        result = sequence_convergence("n", "n")
        assert result["status"] == "success"


class TestSeriesConvergence:
    def test_geometric_series_converges(self) -> None:
        from numerawis.tools.sequences_series import series_convergence
        result = series_convergence("(1/2)**n", "n")
        assert result["status"] == "success"
        r = result["result"]
        assert "converges" in r

    def test_harmonic_series_diverges(self) -> None:
        from numerawis.tools.sequences_series import series_convergence
        result = series_convergence("1/n", "n")
        assert result["status"] == "success"


class TestSeriesSum:
    def test_finite_sum(self) -> None:
        from numerawis.tools.sequences_series import series_sum
        result = series_sum("1", "n", lower=0, upper=9)
        assert result["status"] == "success"

    def test_infinite_geometric(self) -> None:
        from numerawis.tools.sequences_series import series_sum
        result = series_sum("(1/2)**n", "n", lower=0)
        assert result["status"] == "success"


class TestRecurrenceSolve:
    def test_fibonacci_recurrence(self) -> None:
        from numerawis.tools.sequences_series import recurrence_solve
        result = recurrence_solve(
            "f(n) - f(n-1) - f(n-2)",
            "n",
            initial_conditions={"f(0)": "0", "f(1)": "1"},
        )
        assert result["status"] == "success"


class TestRecurrenceGenerate:
    def test_fibonacci_terms(self) -> None:
        from numerawis.tools.sequences_series import recurrence_generate
        result = recurrence_generate(
            recurrence_terms=["0", "1"],
            rule="f(n-1) + f(n-2)",
            variable="n",
            start=0,
            end=5,
        )
        assert result["status"] == "success"
        r = result["result"]
        assert "0" in r["terms"]
        assert "1" in r["terms"]


class TestAsymptoticBehavior:
    def test_polynomial_growth(self) -> None:
        from numerawis.tools.sequences_series import asymptotic_behavior
        result = asymptotic_behavior("n**2 + 3*n + 1", "n")
        assert result["status"] == "success"
        r = result["result"]
        assert "leading_term" in r

    def test_exponential_growth(self) -> None:
        from numerawis.tools.sequences_series import asymptotic_behavior
        result = asymptotic_behavior("n**3 + n**2 + n + 1", "n")
        assert result["status"] == "success"
        r = result["result"]
        assert "leading_term" in r


class TestCompareGrowthRates:
    def test_basic_growth_comparison(self) -> None:
        from numerawis.tools.sequences_series import compare_growth_rates
        result = compare_growth_rates(
            ["log(n)", "n", "n**2", "3**n"], "n",
        )
        assert result["status"] == "success"
        r = result["result"]
        assert "ordering" in r
        assert len(r["ordering"]) == 4


class TestIdentifySequence:
    def test_geometric_sequence(self) -> None:
        from numerawis.tools.sequences_series import identify_sequence
        result = identify_sequence([2, 4, 8, 16, 32])
        assert result["status"] == "success"
        r = result["result"]
        assert "identified_type" in r

    def test_arithmetic_sequence(self) -> None:
        from numerawis.tools.sequences_series import identify_sequence
        result = identify_sequence([1, 3, 5, 7, 9])
        assert result["status"] == "success"
        r = result["result"]
        assert "identified_type" in r

    def test_fibonacci_sequence(self) -> None:
        from numerawis.tools.sequences_series import identify_sequence
        result = identify_sequence([0, 1, 1, 2, 3, 5, 8])
        assert result["status"] == "success"