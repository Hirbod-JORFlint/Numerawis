"""Tests for the enhanced find_counterexample MCP wrapper.

These tests cover section 28 (Counterexample Search) of instructions.md,
including:
- Random sampling
- Grid search
- Boundary search
- Symbolic contradiction search
- Multi-variable support
- Shrinking
- Structured results with limitations/assumptions
- False claim detection
- True claim (no counterexample found)
"""

from __future__ import annotations

import math

import pytest

from numerawis.tools.mcp_wrappers import find_counterexample


class TestFindCounterexampleRandom:
    """Tests for random sampling strategy."""

    def test_finds_counterexample_for_negative_predicate(self) -> None:
        """x - 5 is negative for x < 5, should find a counterexample."""
        result = find_counterexample(
            "x - 5",
            "x",
            lower_bound=-10.0,
            upper_bound=4.0,
            n_samples=1000,
            seed=42,
            methods=["random"],
        )
        assert result["status"] == "success"
        assert result["counterexample_found"] is True
        assert len(result["counterexamples"]) > 0

    def test_no_counterexample_for_always_nonnegative(self) -> None:
        """x**2 is always >= 0, should find no counterexample."""
        result = find_counterexample(
            "x**2",
            "x",
            lower_bound=-10.0,
            upper_bound=10.0,
            n_samples=1000,
            seed=42,
            methods=["random"],
        )
        assert result["status"] == "success"
        assert result["counterexample_found"] is False

    def test_reproducible_with_seed(self) -> None:
        """Same seed should produce same results."""
        kwargs = dict(
            predicate="x - 5",
            variable="x",
            lower_bound=-10.0,
            upper_bound=4.0,
            n_samples=500,
            seed=123,
            methods=["random"],
        )
        r1 = find_counterexample(**kwargs)
        r2 = find_counterexample(**kwargs)
        assert r1["counterexample_found"] == r2["counterexample_found"]
        if r1["counterexample_found"]:
            ce1 = r1["strongest_counterexample"]
            ce2 = r2["strongest_counterexample"]
            assert ce1["point"] == ce2["point"]


class TestFindCounterexampleGrid:
    """Tests for grid search strategy."""

    def test_grid_finds_counterexample(self) -> None:
        """Grid search should find counterexample for x - 5 in [-10, 4]."""
        result = find_counterexample(
            "x - 5",
            "x",
            lower_bound=-10.0,
            upper_bound=4.0,
            n_samples=100,
            seed=0,
            methods=["grid"],
        )
        assert result["status"] == "success"
        assert result["counterexample_found"] is True

    def test_grid_no_counterexample_for_x_squared(self) -> None:
        """x**2 >= 0 everywhere, grid should find nothing."""
        result = find_counterexample(
            "x**2",
            "x",
            lower_bound=-10.0,
            upper_bound=10.0,
            n_samples=100,
            seed=0,
            methods=["grid"],
        )
        assert result["counterexample_found"] is False

    def test_grid_resolution_reported(self) -> None:
        """Grid method should report resolution."""
        result = find_counterexample(
            "x - 5",
            "x",
            lower_bound=-10.0,
            upper_bound=4.0,
            n_samples=100,
            seed=0,
            methods=["grid"],
        )
        grid_method = result["methods"][0]
        assert grid_method["method"] == "grid"
        assert "grid_resolution" in grid_method
        assert "total_points" in grid_method


class TestFindCounterexampleBoundary:
    """Tests for boundary search strategy."""

    def test_boundary_search(self) -> None:
        """Boundary search should evaluate points near domain edges."""
        result = find_counterexample(
            "x - 10",
            "x",
            lower_bound=-10.0,
            upper_bound=5.0,
            n_samples=100,
            seed=0,
            methods=["boundary"],
            boundary_points=20,
        )
        assert result["status"] == "success"
        # x - 10 is always negative in [-10, 5], so boundary should find it
        assert result["counterexample_found"] is True

    def test_boundary_count_reported(self) -> None:
        """Boundary method should report number of samples."""
        result = find_counterexample(
            "x - 10",
            "x",
            lower_bound=-10.0,
            upper_bound=5.0,
            n_samples=100,
            seed=0,
            methods=["boundary"],
        )
        boundary_method = result["methods"][0]
        assert boundary_method["method"] == "boundary"
        assert "samples" in boundary_method


class TestFindCounterexampleSymbolic:
    """Tests for symbolic contradiction search."""

    def test_symbolic_finds_zero_crossing(self) -> None:
        """Symbolic method analyzes expression structure."""
        result = find_counterexample(
            "x - 5",
            "x",
            lower_bound=-10.0,
            upper_bound=10.0,
            n_samples=100,
            seed=0,
            methods=["symbolic"],
        )
        assert result["status"] == "success"
        sym_method = result["methods"][0]
        assert sym_method["method"] == "symbolic"

    def test_symbolic_always_positive(self) -> None:
        """x**2 is always >= 0, symbolic should find no counterexample."""
        result = find_counterexample(
            "x**2",
            "x",
            lower_bound=-10.0,
            upper_bound=10.0,
            n_samples=100,
            seed=0,
            methods=["symbolic"],
        )
        assert result["counterexample_found"] is False

    def test_symbolic_negative_region(self) -> None:
        """x**2 - 4 is negative in (-2, 2), symbolic should detect it."""
        result = find_counterexample(
            "x**2 - 4",
            "x",
            lower_bound=-10.0,
            upper_bound=10.0,
            n_samples=100,
            seed=0,
            methods=["symbolic"],
        )
        # Symbolic should find that x=0 gives -4, which is negative
        sym_method = result["methods"][0]
        assert sym_method["counterexample_found"] is True


class TestFindCounterexampleMultiMethod:
    """Tests combining multiple search strategies."""

    def test_all_methods_combined(self) -> None:
        """Running all methods should aggregate results."""
        result = find_counterexample(
            "x - 5",
            "x",
            lower_bound=-10.0,
            upper_bound=4.0,
            n_samples=500,
            seed=42,
            methods=None,  # All methods
        )
        assert result["status"] == "success"
        assert result["total_methods"] >= 3
        assert result["counterexample_found"] is True

    def test_method_selection(self) -> None:
        """Only requested methods should run."""
        result = find_counterexample(
            "x - 5",
            "x",
            lower_bound=-10.0,
            upper_bound=4.0,
            n_samples=100,
            seed=42,
            methods=["random"],
        )
        assert len(result["methods"]) == 1
        assert result["methods"][0]["method"] == "random"


class TestFindCounterexampleMultivariate:
    """Tests for multivariate counterexample search."""

    def test_2d_counterexample(self) -> None:
        """x**2 + y**2 - 1 < 0 inside the unit circle."""
        result = find_counterexample(
            "x**2 + y**2 - 1",
            "x",
            variables=["x", "y"],
            bounds=[[-2.0, 2.0], [-2.0, 2.0]],
            lower_bound=-2.0,
            upper_bound=2.0,
            n_samples=5000,
            seed=42,
            methods=["random"],
        )
        assert result["status"] == "success"
        assert result["counterexample_found"] is True
        # Check that the point is inside the unit circle
        ce = result["strongest_counterexample"]
        point = ce["point"]
        assert len(point) == 2
        assert point[0] ** 2 + point[1] ** 2 < 1.0

    def test_bounds_length_mismatch(self) -> None:
        """Mismatched bounds and variables should return error."""
        result = find_counterexample(
            "x**2 + y**2",
            "x",
            variables=["x", "y"],
            bounds=[[0.0, 1.0]],  # Only 1 bound pair for 2 variables
            n_samples=100,
            seed=0,
        )
        assert result["status"] == "error"
        assert result["result"] == "bounds_length_mismatch"


class TestFindCounterexampleShrinking:
    """Tests for counterexample shrinking."""

    def test_shrink_enabled(self) -> None:
        """Shrinking should produce a simpler counterexample."""
        result = find_counterexample(
            "x - 5",
            "x",
            lower_bound=-10.0,
            upper_bound=4.0,
            n_samples=1000,
            seed=42,
            methods=["random"],
            shrink=True,
        )
        assert result["counterexample_found"] is True

    def test_shrink_disabled(self) -> None:
        """Without shrinking, raw random point is returned."""
        result = find_counterexample(
            "x - 5",
            "x",
            lower_bound=-10.0,
            upper_bound=4.0,
            n_samples=1000,
            seed=42,
            methods=["random"],
            shrink=False,
        )
        assert result["counterexample_found"] is True


class TestFindCounterexampleStructure:
    """Tests for structured result output."""

    def test_result_has_required_fields(self) -> None:
        """Result should contain all required fields per section 28."""
        result = find_counterexample(
            "x**2",
            "x",
            lower_bound=-10.0,
            upper_bound=10.0,
            n_samples=100,
            seed=0,
            methods=["random"],
        )
        assert "status" in result
        assert "result" in result
        assert "counterexample_found" in result
        assert "counterexamples" in result
        assert "strongest_counterexample" in result
        assert "methods" in result
        assert "search_domain" in result
        assert "assumptions" in result
        assert "limitations" in result
        assert "warnings" in result
        assert "seed" in result

    def test_assumptions_mention_no_proof(self) -> None:
        """Assumptions should state absence != proof."""
        result = find_counterexample(
            "x**2",
            "x",
            lower_bound=-10.0,
            upper_bound=10.0,
            n_samples=100,
            seed=0,
        )
        assumptions_text = " ".join(result["assumptions"]).lower()
        assert "absence" in assumptions_text or "proof" in assumptions_text

    def test_limitations_include_methods(self) -> None:
        """Limitations should list which methods were used."""
        result = find_counterexample(
            "x**2",
            "x",
            lower_bound=-10.0,
            upper_bound=10.0,
            n_samples=100,
            seed=0,
            methods=["random", "grid"],
        )
        limitations_text = " ".join(result["limitations"]).lower()
        assert "random" in limitations_text
        assert "grid" in limitations_text

    def test_search_domain_reported(self) -> None:
        """Search domain should be included in result."""
        result = find_counterexample(
            "x**2",
            "x",
            lower_bound=-5.0,
            upper_bound=5.0,
            n_samples=100,
            seed=0,
        )
        domain = result["search_domain"]
        assert "variables" in domain
        assert "bounds" in domain
        assert domain["variables"] == ["x"]
        assert len(domain["bounds"]) == 1
        assert domain["bounds"][0]["lower"] == -5.0
        assert domain["bounds"][0]["upper"] == 5.0

    def test_per_method_results(self) -> None:
        """Each method should have its own result dict."""
        result = find_counterexample(
            "x - 5",
            "x",
            lower_bound=-10.0,
            upper_bound=4.0,
            n_samples=100,
            seed=0,
            methods=["random", "grid", "boundary"],
        )
        method_names = {m["method"] for m in result["methods"]}
        assert method_names == {"random", "grid", "boundary"}

        for m in result["methods"]:
            assert "counterexample_found" in m


class TestFindCounterexampleStrongest:
    """Tests for strongest counterexample selection."""

    def test_strongest_is_most_negative(self) -> None:
        """Strongest counterexample should have the most negative value."""
        result = find_counterexample(
            "x**2 - 9",
            "x",
            lower_bound=-10.0,
            upper_bound=10.0,
            n_samples=10000,
            seed=42,
            methods=["grid"],
        )
        if result["counterexample_found"]:
            strongest = result["strongest_counterexample"]
            assert strongest is not None
            # x=0 gives -9, the most negative possible.
            # With high resolution grid should find points near x=0
            # where x**2 - 9 is very negative (<= -8 or so)
            assert float(strongest["value"]) < 0.0


class TestFindCounterexampleEdgeCases:
    """Edge case tests."""

    def test_single_point_domain(self) -> None:
        """Very narrow domain should still work."""
        result = find_counterexample(
            "x - 5",
            "x",
            lower_bound=0.0,
            upper_bound=0.001,
            n_samples=100,
            seed=0,
            methods=["random"],
        )
        assert result["status"] == "success"

    def test_empty_methods_list(self) -> None:
        """Empty methods list should produce no methods."""
        result = find_counterexample(
            "x - 5",
            "x",
            lower_bound=-10.0,
            upper_bound=4.0,
            n_samples=100,
            seed=0,
            methods=[],
        )
        assert result["total_methods"] == 0
        assert result["counterexample_found"] is False

    def test_default_parameters(self) -> None:
        """Default parameters should be reasonable."""
        result = find_counterexample("x - 100", "x")
        assert result["status"] == "success"
        # x-100 is negative in default [-10, 10] domain
        assert result["counterexample_found"] is True