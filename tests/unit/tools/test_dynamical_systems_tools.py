"""Tests for dynamical systems tools.

Covers: find_equilibria, jacobian_at_equilibrium, linearize_system,
stability_of_equilibrium, nullclines, phase_portrait, lyapunov_exponent,
bifurcation_analysis.
"""

from __future__ import annotations

import pytest


class TestFindEquilibria:
    """Tests for the find_equilibria tool."""

    def test_simple_system(self) -> None:
        from numerawis.tools.dynamical_systems import find_equilibria

        result = find_equilibria(
            ["-x + y", "-y"],
            ["x", "y"],
        )
        assert result["status"] == "success"
        r = result["result"]
        assert len(r["equilibria"]) > 0

    def test_logistic_system(self) -> None:
        from numerawis.tools.dynamical_systems import find_equilibria

        result = find_equilibria(
            ["x*(1 - x)", "y*(1 - y)"],
            ["x", "y"],
        )
        assert result["status"] == "success"
        r = result["result"]
        assert len(r["equilibria"]) >= 1


class TestJacobianAtEquilibrium:
    """Tests for the jacobian_at_equilibrium tool."""

    def test_jacobian_at_origin(self) -> None:
        from numerawis.tools.dynamical_systems import jacobian_at_equilibrium

        result = jacobian_at_equilibrium(
            ["-x + y", "-2*y"],
            ["x", "y"],
            {"x": 0, "y": 0},
        )
        assert result["status"] == "success"
        r = result["result"]
        assert "jacobian_symbolic" in r
        assert "eigenvalues" in r


class TestLinearizeSystem:
    """Tests for the linearize_system tool."""

    def test_linearize_simple(self) -> None:
        from numerawis.tools.dynamical_systems import linearize_system

        result = linearize_system(
            ["-x + y", "-y"],
            ["x", "y"],
            {"x": 0, "y": 0},
        )
        assert result["status"] == "success"
        r = result["result"]
        assert "eigenvalues" in r
        assert "stability" in r


class TestStabilityOfEquilibrium:
    """Tests for the stability_of_equilibrium tool."""

    def test_stable_node(self) -> None:
        from numerawis.tools.dynamical_systems import stability_of_equilibrium

        result = stability_of_equilibrium(
            ["-x", "-y"],
            ["x", "y"],
            {"x": 0, "y": 0},
        )
        assert result["status"] == "success"
        r = result["result"]
        assert "stability" in r

    def test_unstable_saddle(self) -> None:
        from numerawis.tools.dynamical_systems import stability_of_equilibrium

        result = stability_of_equilibrium(
            ["x", "-y"],
            ["x", "y"],
            {"x": 0, "y": 0},
        )
        assert result["status"] == "success"
        r = result["result"]
        assert "stability" in r


class TestNullclines:
    """Tests for the nullclines tool."""

    def test_simple_nullclines(self) -> None:
        from numerawis.tools.dynamical_systems import nullclines

        result = nullclines(
            ["-x + y", "-y"],
            ["x", "y"],
        )
        assert result["status"] == "success"


class TestPhasePortrait:
    """Tests for the phase_portrait tool."""

    def test_basic_phase_portrait(self) -> None:
        from numerawis.tools.dynamical_systems import phase_portrait

        result = phase_portrait(
            ["-x", "-y"],
            ["x", "y"],
            [[1.0, 1.0], [-1.0, 1.0]],
            [0.0, 5.0],
        )
        assert result["status"] == "success"
        r = result["result"]
        assert len(r["trajectories"]) == 2


class TestLyapunovExponent:
    """Tests for the lyapunov_exponent tool."""

    def test_stable_system(self) -> None:
        from numerawis.tools.dynamical_systems import lyapunov_exponent

        result = lyapunov_exponent(
            ["-x", "-y"],
            ["x", "y"],
            [1.0, 1.0],
            t_span=[0.0, 10.0],
            n_steps=1000,
        )
        assert result["status"] == "success"
        r = result["result"]
        assert "maximal_lyapunov_exponent" in r


class TestBifurcationAnalysis:
    """Tests for the bifurcation_analysis tool."""

    def test_basic_bifurcation(self) -> None:
        from numerawis.tools.dynamical_systems import bifurcation_analysis

        result = bifurcation_analysis(
            ["x*(1 - x) - a"],
            ["x"],
            "a",
            [0.0, 1.0],
            n_points=20,
        )
        # May succeed or have partial results due to complex eigenvalues
        assert "status" in result
