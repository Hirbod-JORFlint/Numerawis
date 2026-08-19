"""Tests for PDE solvers.

Verifies the finite-difference PDE tools: heat equation, wave equation,
Laplace equation, and Poisson equation.
"""

from __future__ import annotations

import math

import numpy as np
import pytest


# ----------------------------------------------------------------------
# Heat equation tests
# ----------------------------------------------------------------------


class TestSolveHeatEquation:
    """Tests for the 1D heat equation solver."""

    def test_basic_explicit(self) -> None:
        from numerawis.tools.pde import solve_heat_equation

        result = solve_heat_equation(
            length=1.0,
            alpha=0.01,
            nx=21,
            t_end=0.01,
            initial_condition="sin(pi*x/L)",
            method="explicit",
        )
        assert result["status"] == "success"
        assert "convergence_check" in result["error_estimate"]
        assert len(result["result"]["solution_snapshots"]) >= 2
        assert len(result["result"]["spatial_grid"]) == 21

    def test_crank_nicolson(self) -> None:
        from numerawis.tools.pde import solve_heat_equation

        result = solve_heat_equation(
            length=1.0,
            alpha=0.01,
            nx=21,
            t_end=0.01,
            initial_condition="sin(pi*x/L)",
            method="crank_nicolson",
        )
        assert result["status"] == "success"
        assert result["verification"]["method"] == "crank_nicolson"

    def test_heat_decays(self) -> None:
        """Temperature with zero BCs should decay over time."""
        from numerawis.tools.pde import solve_heat_equation

        result = solve_heat_equation(
            length=1.0,
            alpha=0.01,
            nx=21,
            t_end=0.5,
            initial_condition="sin(pi*x/L)",
            method="explicit",
        )
        snaps = result["result"]["solution_snapshots"]
        # Interior max should decrease
        initial_max = max(abs(v) for v in snaps[0][1:-1])
        final_max = max(abs(v) for v in snaps[-1][1:-1])
        assert initial_max > 0, f"Initial condition should be non-zero, got {snaps[0]}"
        assert final_max < initial_max

    def test_nonzero_dirichlet_bc(self) -> None:
        from numerawis.tools.pde import solve_heat_equation

        result = solve_heat_equation(
            length=1.0,
            alpha=0.01,
            nx=21,
            t_end=0.1,
            initial_condition="0",
            left_boundary={"type": "dirichlet", "value": 1.0},
            right_boundary={"type": "dirichlet", "value": 0.0},
            method="crank_nicolson",
        )
        assert result["status"] == "success"
        # Left boundary should be 1.0
        snaps = result["result"]["solution_snapshots"]
        assert abs(snaps[-1][0] - 1.0) < 1e-10

    def test_neumann_boundary(self) -> None:
        from numerawis.tools.pde import solve_heat_equation

        result = solve_heat_equation(
            length=1.0,
            alpha=0.01,
            nx=21,
            t_end=0.01,
            initial_condition="sin(pi*x/L)",
            left_boundary={"type": "neumann", "gradient": 0.0},
            right_boundary={"type": "dirichlet", "value": 0.0},
            method="crank_nicolson",
        )
        assert result["status"] == "success"

    def test_fourier_number_in_result(self) -> None:
        from numerawis.tools.pde import solve_heat_equation

        result = solve_heat_equation(
            length=1.0,
            alpha=0.01,
            nx=21,
            t_end=0.01,
        )
        assert "fourier_number" in result["verification"]
        assert result["verification"]["fourier_number"] > 0

    def test_cfl_violation_warns(self) -> None:
        from numerawis.tools.pde import solve_heat_equation

        result = solve_heat_equation(
            length=1.0,
            alpha=0.01,
            nx=21,
            t_end=0.01,
            dt=1.0,  # Very large dt → CFL violation
            method="explicit",
        )
        assert any("unstable" in w.lower() or "cfl" in w.lower() or "stability" in w.lower()
                    for w in result["warnings"])

    def test_invalid_nx_raises(self) -> None:
        from numerawis.tools.pde import solve_heat_equation
        from numerawis.models.errors import ModelValidationError

        with pytest.raises(ModelValidationError):
            solve_heat_equation(length=1.0, alpha=0.01, nx=2, t_end=0.01)

    def test_invalid_alpha_raises(self) -> None:
        from numerawis.tools.pde import solve_heat_equation
        from numerawis.models.errors import ModelValidationError

        with pytest.raises(ModelValidationError):
            solve_heat_equation(length=1.0, alpha=-1.0, nx=21, t_end=0.01)

    def test_invalid_method_raises(self) -> None:
        from numerawis.tools.pde import solve_heat_equation
        from numerawis.models.errors import ModelValidationError

        with pytest.raises(ModelValidationError):
            solve_heat_equation(
                length=1.0, alpha=0.01, nx=21, t_end=0.01,
                method="invalid_method",
            )


# ----------------------------------------------------------------------
# Wave equation tests
# ----------------------------------------------------------------------


class TestSolveWaveEquation:
    """Tests for the 1D wave equation solver."""

    def test_basic_wave(self) -> None:
        from numerawis.tools.pde import solve_wave_equation

        result = solve_wave_equation(
            length=1.0,
            wave_speed=1.0,
            nx=51,
            t_end=0.1,
            initial_displacement="sin(pi*x/L)",
            initial_velocity="0",
        )
        assert result["status"] == "success"
        assert len(result["result"]["solution_snapshots"]) >= 2

    def test_cfl_number(self) -> None:
        from numerawis.tools.pde import solve_wave_equation

        result = solve_wave_equation(
            length=1.0,
            wave_speed=1.0,
            nx=51,
            t_end=0.01,
        )
        assert "cfl_number" in result["error_estimate"]
        cfl = result["error_estimate"]["cfl_number"]
        assert 0 < cfl <= 1.0

    def test_wave_stability_violation(self) -> None:
        from numerawis.tools.pde import solve_wave_equation

        result = solve_wave_equation(
            length=1.0,
            wave_speed=1.0,
            nx=51,
            t_end=0.01,
            dt=1.0,  # Very large dt
        )
        assert any("cfl" in w.lower() or "unstable" in w.lower()
                    for w in result["warnings"])

    def test_zero_initial_velocity(self) -> None:
        from numerawis.tools.pde import solve_wave_equation

        result = solve_wave_equation(
            length=1.0,
            wave_speed=1.0,
            nx=51,
            t_end=0.01,
            initial_velocity="0",
        )
        assert result["status"] == "success"

    def test_invalid_wave_speed_raises(self) -> None:
        from numerawis.tools.pde import solve_wave_equation
        from numerawis.models.errors import ModelValidationError

        with pytest.raises(ModelValidationError):
            solve_wave_equation(length=1.0, wave_speed=-1.0, nx=51, t_end=0.01)


# ----------------------------------------------------------------------
# Laplace equation tests
# ----------------------------------------------------------------------


class TestSolveLaplaceEquation:
    """Tests for the 2D Laplace equation solver."""

    def test_basic_jacobi(self) -> None:
        from numerawis.tools.pde import solve_laplace_equation

        result = solve_laplace_equation(
            nx=11,
            ny=11,
            length_x=1.0,
            length_y=1.0,
            max_iterations=1000,
            tolerance=1e-4,
            method="jacobi",
            boundary_top={"type": "dirichlet", "value": 1.0},
        )
        assert result["status"] == "success"
        assert result["result"]["iterations"] <= 1000

    def test_gauss_seidel(self) -> None:
        from numerawis.tools.pde import solve_laplace_equation

        result = solve_laplace_equation(
            nx=11,
            ny=11,
            method="gauss_seidel",
            max_iterations=1000,
            tolerance=1e-4,
            boundary_top={"type": "dirichlet", "value": 1.0},
        )
        assert result["status"] == "success"

    def test_sor(self) -> None:
        from numerawis.tools.pde import solve_laplace_equation

        result = solve_laplace_equation(
            nx=11,
            ny=11,
            method="sor",
            max_iterations=1000,
            tolerance=1e-4,
            boundary_top={"type": "dirichlet", "value": 1.0},
        )
        assert result["status"] == "success"

    def test_residual_decreases(self) -> None:
        from numerawis.tools.pde import solve_laplace_equation

        result = solve_laplace_equation(
            nx=11,
            ny=11,
            max_iterations=500,
            tolerance=1e-8,
            boundary_top={"type": "dirichlet", "value": 1.0},
        )
        assert result["verification"]["residual_decreasing"]

    def test_solution_shape(self) -> None:
        from numerawis.tools.pde import solve_laplace_equation

        result = solve_laplace_equation(
            nx=15,
            ny=10,
            max_iterations=100,
            boundary_top={"type": "dirichlet", "value": 1.0},
        )
        grid = result["result"]["solution_grid"]
        assert len(grid) == 15
        assert len(grid[0]) == 10

    def test_zero_boundary_converges_to_zero(self) -> None:
        from numerawis.tools.pde import solve_laplace_equation

        result = solve_laplace_equation(
            nx=11,
            ny=11,
            max_iterations=1000,
            tolerance=1e-6,
        )
        grid = np.array(result["result"]["solution_grid"])
        assert np.max(np.abs(grid)) < 0.01  # Should be near zero

    def test_invalid_grid_raises(self) -> None:
        from numerawis.tools.pde import solve_laplace_equation
        from numerawis.models.errors import ModelValidationError

        with pytest.raises(ModelValidationError):
            solve_laplace_equation(nx=2, ny=11)

    def test_invalid_method_raises(self) -> None:
        from numerawis.tools.pde import solve_laplace_equation
        from numerawis.models.errors import ModelValidationError

        with pytest.raises(ModelValidationError):
            solve_laplace_equation(nx=11, ny=11, method="fourier")


# ----------------------------------------------------------------------
# Poisson equation tests
# ----------------------------------------------------------------------


class TestSolvePoissonEquation:
    """Tests for the 2D Poisson equation solver."""

    def test_basic_poisson(self) -> None:
        from numerawis.tools.pde import solve_poisson_equation

        result = solve_poisson_equation(
            nx=11,
            ny=11,
            source_function="1",
            max_iterations=1000,
            tolerance=1e-4,
        )
        assert result["status"] == "success"

    def test_zero_source_matches_laplace(self) -> None:
        """Poisson with f=0 should match Laplace."""
        from numerawis.tools.pde import solve_laplace_equation, solve_poisson_equation

        laplace = solve_laplace_equation(
            nx=11, ny=11, max_iterations=1000, tolerance=1e-4,
            boundary_top={"type": "dirichlet", "value": 1.0},
        )
        poisson = solve_poisson_equation(
            nx=11, ny=11, source_function="0",
            max_iterations=1000, tolerance=1e-4,
            boundary_top={"type": "dirichlet", "value": 1.0},
        )
        lap_grid = np.array(laplace["result"]["solution_grid"])
        pois_grid = np.array(poisson["result"]["solution_grid"])
        assert np.max(np.abs(lap_grid - pois_grid)) < 0.05

    def test_solution_shape(self) -> None:
        from numerawis.tools.pde import solve_poisson_equation

        result = solve_poisson_equation(
            nx=15, ny=10,
            source_function="sin(pi*x)*sin(pi*y)",
            max_iterations=100,
        )
        grid = result["result"]["solution_grid"]
        assert len(grid) == 15
        assert len(grid[0]) == 10

    def test_source_grid_recorded(self) -> None:
        from numerawis.tools.pde import solve_poisson_equation

        result = solve_poisson_equation(
            nx=11, ny=11,
            source_function="x + y",
            max_iterations=100,
        )
        assert "source_grid" in result["result"]

    def test_invalid_grid_raises(self) -> None:
        from numerawis.tools.pde import solve_poisson_equation
        from numerawis.models.errors import ModelValidationError

        with pytest.raises(ModelValidationError):
            solve_poisson_equation(nx=2, ny=11)


# ----------------------------------------------------------------------
# Module-level function tests
# ----------------------------------------------------------------------


class TestPDEModuleFunctions:
    """Test that module-level convenience functions work."""

    def test_solve_heat_equation_func(self) -> None:
        from numerawis.tools.pde import solve_heat_equation

        result = solve_heat_equation(
            length=1.0, alpha=0.01, nx=11, t_end=0.01,
        )
        assert result["status"] == "success"

    def test_solve_wave_equation_func(self) -> None:
        from numerawis.tools.pde import solve_wave_equation

        result = solve_wave_equation(
            length=1.0, wave_speed=1.0, nx=11, t_end=0.01,
        )
        assert result["status"] == "success"

    def test_solve_laplace_equation_func(self) -> None:
        from numerawis.tools.pde import solve_laplace_equation

        result = solve_laplace_equation(nx=11, ny=11, max_iterations=100)
        assert result["status"] == "success"

    def test_solve_poisson_equation_func(self) -> None:
        from numerawis.tools.pde import solve_poisson_equation

        result = solve_poisson_equation(
            nx=11, ny=11, source_function="1", max_iterations=100,
        )
        assert result["status"] == "success"

    def test_get_pde_tool(self) -> None:
        from numerawis.tools.pde import get_pde_tool, PDETool

        tool = get_pde_tool()
        assert isinstance(tool, PDETool)
        assert tool.name == "pde"
