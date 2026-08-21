"""Tests for interval arithmetic tools.

Covers: interval_add, interval_multiply, interval_evaluate,
interval_integrate, interval_solve, interval_root.
"""

from __future__ import annotations

import pytest


class TestIntervalAdd:
    """Tests for the interval_add tool."""

    def test_add_two_intervals(self) -> None:
        from numerawis.tools.intervals import interval_add

        result = interval_add([1.0, 3.0], [2.0, 4.0])
        assert result["status"] == "success"
        r = result["result"]
        assert r["lower"] == pytest.approx(3.0)
        assert r["upper"] == pytest.approx(7.0)

    def test_add_point_and_interval(self) -> None:
        from numerawis.tools.intervals import interval_add

        result = interval_add([2.0, 2.0], [1.0, 3.0])
        assert result["status"] == "success"
        r = result["result"]
        assert r["lower"] == pytest.approx(3.0)
        assert r["upper"] == pytest.approx(5.0)

    def test_add_negative_intervals(self) -> None:
        from numerawis.tools.intervals import interval_add

        result = interval_add([-3.0, -1.0], [-2.0, 2.0])
        assert result["status"] == "success"
        r = result["result"]
        assert r["lower"] == pytest.approx(-5.0)
        assert r["upper"] == pytest.approx(1.0)


class TestIntervalMultiply:
    """Tests for the interval_multiply tool."""

    def test_multiply_positive_intervals(self) -> None:
        from numerawis.tools.intervals import interval_multiply

        result = interval_multiply([1.0, 2.0], [3.0, 4.0])
        assert result["status"] == "success"
        r = result["result"]
        assert r["lower"] == pytest.approx(3.0)
        assert r["upper"] == pytest.approx(8.0)

    def test_multiply_mixed_sign(self) -> None:
        from numerawis.tools.intervals import interval_multiply

        result = interval_multiply([-1.0, 1.0], [2.0, 3.0])
        assert result["status"] == "success"
        r = result["result"]
        assert r["lower"] == pytest.approx(-3.0)
        assert r["upper"] == pytest.approx(3.0)

    def test_multiply_negative_intervals(self) -> None:
        from numerawis.tools.intervals import interval_multiply

        result = interval_multiply([-3.0, -1.0], [-2.0, -1.0])
        assert result["status"] == "success"
        r = result["result"]
        assert r["lower"] == pytest.approx(1.0)
        assert r["upper"] == pytest.approx(6.0)


class TestIntervalEvaluate:
    """Tests for the interval_evaluate tool."""

    def test_evaluate_linear(self) -> None:
        from numerawis.tools.intervals import interval_evaluate

        result = interval_evaluate("x + 1", "x", 0.0, 2.0)
        assert result["status"] == "success"
        r = result["result"]
        assert r["lower"] == pytest.approx(1.0)
        assert r["upper"] == pytest.approx(3.0)

    def test_evaluate_quadratic(self) -> None:
        from numerawis.tools.intervals import interval_evaluate

        result = interval_evaluate("x**2", "x", -1.0, 2.0)
        assert result["status"] == "success"
        r = result["result"]
        assert r["lower"] == pytest.approx(0.0)
        assert r["upper"] == pytest.approx(4.0)


class TestIntervalIntegrate:
    """Tests for the interval_integrate tool."""

    def test_integrate_constant(self) -> None:
        from numerawis.tools.intervals import interval_integrate

        result = interval_integrate("1", "x", 0.0, 5.0)
        assert result["status"] == "success"
        r = result["result"]
        # Uses lower_bound / upper_bound keys
        assert r["lower_bound"] <= 5.0
        assert r["upper_bound"] >= 5.0

    def test_integrate_linear(self) -> None:
        from numerawis.tools.intervals import interval_integrate

        result = interval_integrate("x", "x", 0.0, 1.0)
        assert result["status"] == "success"
        r = result["result"]
        # Exact integral of x from 0 to 1 is 0.5
        assert r["lower_bound"] <= 0.5
        assert r["upper_bound"] >= 0.5


class TestIntervalSolve:
    """Tests for the interval_solve tool."""

    def test_find_root_of_x_minus_1(self) -> None:
        from numerawis.tools.intervals import interval_solve

        result = interval_solve("x - 1", "x", 0.0, 2.0)
        assert result["status"] == "success"
        r = result["result"]
        # Interval solver may report roots or indeterminate regions
        assert len(r["roots"]) > 0 or len(r.get("indeterminate_regions", [])) > 0

    def test_no_root_in_interval(self) -> None:
        from numerawis.tools.intervals import interval_solve

        result = interval_solve("x**2 + 1", "x", 0.0, 5.0)
        assert result["status"] == "success"
        r = result["result"]
        assert len(r["roots"]) == 0


class TestIntervalRoot:
    """Tests for the interval_root tool."""

    def test_sqrt_of_4(self) -> None:
        from numerawis.tools.intervals import interval_root

        result = interval_root(4.0, 2)
        assert result["status"] == "success"
        r = result["result"]
        assert r["lower"] <= 2.0
        assert r["upper"] >= 2.0

    def test_cubert_of_8(self) -> None:
        from numerawis.tools.intervals import interval_root

        result = interval_root(8.0, 3)
        assert result["status"] == "success"
        r = result["result"]
        assert r["lower"] <= 2.0
        assert r["upper"] >= 2.0
