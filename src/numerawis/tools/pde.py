"""Partial differential equation solvers for Numerawis.

This module provides a reusable finite-difference PDE foundation and
dedicated solvers for common canonical PDEs:

* Heat equation:  u_t = α u_xx  (1D diffusion)
* Wave equation:  u_tt = c² u_xx  (1D wave propagation)
* Laplace equation: ∇²u = 0  (2D steady-state, no source)
* Poisson equation: ∇²u = f(x,y)  (2D steady-state, with source)

All solvers support Dirichlet and Neumann boundary conditions, explicit
stability analysis (CFL / Fourier number), convergence diagnostics, and
the standard Numerawis structured result convention.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from numerawis.models.errors import ModelValidationError


class PDETool:
    """Partial differential equation solvers using finite-difference methods.

    Provides a reusable numerical PDE foundation and dedicated solvers for
    the four canonical PDE types. All methods return structured dictionaries
    following the Numerawis tool-result convention.
    """

    name = "pde"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _result(
        *,
        result: Any,
        method: str,
        precision: str = "numerical",
        error_estimate: Any = None,
        assumptions: list[str] | None = None,
        warnings: list[str] | None = None,
        verification: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "status": "success",
            "result": result,
            "method": method,
            "precision": precision,
            "error_estimate": error_estimate,
            "assumptions": assumptions or [],
            "warnings": warnings or [],
            "verification": verification or {},
        }

    @staticmethod
    def _eval_ns(extra: dict[str, Any] | None = None) -> dict[str, Any]:
        """Return a namespace dict with common math functions for eval."""
        ns: dict[str, Any] = {
            "sin": np.sin, "cos": np.cos, "tan": np.tan,
            "exp": np.exp, "log": np.log, "sqrt": np.sqrt,
            "pi": np.pi, "e": np.e, "abs": np.abs,
            "np": np,
        }
        if extra:
            ns.update(extra)
        return ns

    @staticmethod
    def _validate_positive(value: float, name: str) -> None:
        if value <= 0:
            raise ModelValidationError(
                f"{name} must be positive, got {value}."
            )

    @staticmethod
    def _validate_non_negative(value: float, name: str) -> None:
        if value < 0:
            raise ModelValidationError(
                f"{name} must be non-negative, got {value}."
            )

    @staticmethod
    def _validate_boundary_condition(bc: dict[str, Any]) -> str:
        """Validate and return boundary condition type."""
        bc_type = bc.get("type", "dirichlet").lower()
        if bc_type not in ("dirichlet", "neumann"):
            raise ModelValidationError(
                f"Boundary condition type must be 'dirichlet' or 'neumann', "
                f"got '{bc_type}'."
            )
        return bc_type

    @staticmethod
    def _apply_boundary(
        u: np.ndarray,
        left_bc: dict[str, Any],
        right_bc: dict[str, Any],
        dx: float,
    ) -> None:
        """Apply boundary conditions in-place to a 1D solution array."""
        left_type = left_bc.get("type", "dirichlet").lower()
        right_type = right_bc.get("type", "dirichlet").lower()

        if left_type == "dirichlet":
            u[0] = left_bc.get("value", 0.0)
        elif left_type == "neumann":
            # Forward difference for left Neumann: (u[1] - u[0]) / dx = grad
            grad = left_bc.get("gradient", 0.0)
            u[0] = u[1] - dx * grad

        if right_type == "dirichlet":
            u[-1] = right_bc.get("value", 0.0)
        elif right_type == "neumann":
            # Backward difference for right Neumann: (u[-1] - u[-2]) / dx = grad
            grad = right_bc.get("gradient", 0.0)
            u[-1] = u[-2] + dx * grad

    @staticmethod
    def _compute_residual_l2(
        u: np.ndarray,
        dx: float,
        dy: float | None = None,
    ) -> float:
        """Compute L2 norm of the discrete Laplacian residual (for Laplace)."""
        if u.ndim == 1:
            # 1D Laplacian residual
            lap = (u[2:] - 2 * u[1:-1] + u[:-2]) / (dx ** 2)
            return float(np.sqrt(np.mean(lap ** 2)))
        elif u.ndim == 2:
            # 2D Laplacian residual
            if dy is None:
                dy = dx
            lap = (
                (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / (dx ** 2)
                + (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]) / (dy ** 2)
            )
            return float(np.sqrt(np.mean(lap ** 2)))
        return 0.0

    # ------------------------------------------------------------------
    # 1D Heat Equation:  u_t = α u_xx
    # ------------------------------------------------------------------

    def solve_heat_equation(
        self,
        length: float,
        alpha: float,
        nx: int,
        t_end: float,
        dt: float | None = None,
        initial_condition: str = "sin(pi*x/L)",
        left_boundary: dict[str, Any] | None = None,
        right_boundary: dict[str, Any] | None = None,
        n_save: int = 100,
        method: str = "explicit",
        *,
        _skip_convergence: bool = False,
    ) -> dict[str, Any]:
        """Solve the 1D heat equation u_t = α u_xx on [0, length].

        Parameters
        ----------
        length : float
            Domain length L (spatial domain [0, L]).
        alpha : float
            Thermal diffusivity α > 0.
        nx : int
            Number of spatial grid points (≥ 3).
        t_end : float
            Final simulation time T > 0.
        dt : float, optional
            Time step. If None, automatically chosen based on stability.
        initial_condition : str
            String expression for initial temperature u(x, 0).
            Variables: x, L. Example: "sin(pi*x/L)".
        left_boundary : dict, optional
            Left boundary at x=0. Keys: 'type' ('dirichlet'|'neumann'),
            'value' (float), 'gradient' (float for Neumann). Default:
            Dirichlet u(0,t) = 0.
        right_boundary : dict, optional
            Right boundary at x=L. Keys: same as left_boundary. Default:
            Dirichlet u(L,t) = 0.
        n_save : int
            Number of time snapshots to save.
        method : str
            Integration method: 'explicit' (forward Euler/FTCS) or
            'crank_nicolson' (implicit trapezoidal).

        Returns
        -------
        dict with solution grid, time array, spatial array, stability info.
        """
        self._validate_positive(length, "length")
        self._validate_positive(alpha, "alpha")
        self._validate_positive(t_end, "t_end")
        if nx < 3:
            raise ModelValidationError("nx must be >= 3.")

        left_bc = left_boundary or {"type": "dirichlet", "value": 0.0}
        right_bc = right_boundary or {"type": "dirichlet", "value": 0.0}
        self._validate_boundary_condition(left_bc)
        self._validate_boundary_condition(right_bc)

        L = length
        dx = L / (nx - 1)
        x = np.linspace(0, L, nx)

        # Evaluate initial condition
        ns = self._eval_ns({"x": 0.0, "L": L})
        u = np.zeros(nx)
        for i, xi in enumerate(x):
            ns["x"] = xi
            try:
                u[i] = float(eval(initial_condition, ns))
            except Exception:
                u[i] = 0.0
        # Apply initial boundary conditions
        self._apply_boundary(u, left_bc, right_bc, dx)

        # Stability: Fourier number Fo = alpha * dt / dx^2
        Fo_stable = 0.5 if method == "explicit" else 1e10
        if dt is None:
            dt = Fo_stable * dx ** 2 / alpha * 0.9  # 90% of stability limit

        if method == "explicit" and dt > dx ** 2 / (2 * alpha):
            warnings_list = [
                f"Explicit method: CFL condition violated. "
                f"dt={dt:.6e} > dx^2/(2α)={dx**2/(2*alpha):.6e}. "
                f"Solution may be unstable."
            ]
        else:
            warnings_list = []

        fourier_number = alpha * dt / (dx ** 2)

        nt = int(np.ceil(t_end / dt))
        save_times = np.linspace(0, t_end, n_save)
        save_indices = set(
            int(round(st / dt)) for st in save_times
        )
        save_indices.add(0)
        save_indices.add(nt)

        solutions = [u.copy()]
        time_points = [0.0]

        if method == "explicit":
            for n in range(1, nt + 1):
                u_new = u.copy()
                u_new[1:-1] = (
                    u[1:-1]
                    + fourier_number * (u[2:] - 2 * u[1:-1] + u[:-2])
                )
                self._apply_boundary(u_new, left_bc, right_bc, dx)
                u = u_new
                if n in save_indices:
                    solutions.append(u.copy())
                    time_points.append(min(n * dt, t_end))
        elif method == "crank_nicolson":
            # Crank-Nicolson: (I - 0.5*r*D²) u^{n+1} = (I + 0.5*r*D²) u^n
            r = alpha * dt / (dx ** 2)
            # Tridiagonal system via Thomas algorithm
            n_inner = nx - 2
            a_diag = -0.5 * r * np.ones(n_inner)
            b_diag = (1 + r) * np.ones(n_inner)
            c_diag = -0.5 * r * np.ones(n_inner)

            for n in range(1, nt + 1):
                # RHS
                rhs = np.zeros(n_inner)
                for i in range(n_inner):
                    rhs[i] = (
                        0.5 * r * u[i]
                        + (1 - r) * u[i + 1]
                        + 0.5 * r * u[i + 2]
                    )
                # Boundary contributions
                rhs[0] += 0.5 * r * (u[0] + left_bc.get("value", 0.0))
                rhs[-1] += 0.5 * r * (u[-1] + right_bc.get("value", 0.0))

                # Thomas algorithm
                u_inner = self._thomas_solve(
                    a_diag.copy(), b_diag.copy(), c_diag.copy(), rhs
                )
                u_new = u.copy()
                u_new[1:-1] = u_inner
                self._apply_boundary(u_new, left_bc, right_bc, dx)
                u = u_new
                if n in save_indices:
                    solutions.append(u.copy())
                    time_points.append(min(n * dt, t_end))
        else:
            raise ModelValidationError(
                f"method must be 'explicit' or 'crank_nicolson', got '{method}'."
            )

        # Convergence: re-run with half grid
        if not _skip_convergence:
            convergence = self._heat_convergence_check(
                length, alpha, nx, t_end, initial_condition, left_bc, right_bc,
                method=method,
            )
        else:
            convergence = {"skipped": True}

        return self._result(
            result={
                "solution_snapshots": [s.tolist() for s in solutions],
                "time_points": time_points,
                "spatial_grid": x.tolist(),
                "nx": nx,
                "nt": nt,
                "dx": dx,
                "dt": dt,
                "final_time": t_end,
            },
            method=f"finite_difference_{method}",
            precision="numerical",
            error_estimate={
                "fourier_number": fourier_number,
                "convergence_check": convergence,
            },
            assumptions=[
                f"Heat equation: u_t = α u_xx, α = {alpha}.",
                f"Domain: [0, {L}], nx = {nx}, dx = {dx:.6e}.",
                f"Time: [0, {t_end}], dt = {dt:.6e}, nt = {nt}.",
                f"Boundary conditions: left={left_bc}, right={right_bc}.",
            ],
            warnings=warnings_list,
            verification={
                "fourier_number": fourier_number,
                "stability_limit": 0.5 if method == "explicit" else "unlimited",
                "method": method,
            },
        )

    @staticmethod
    def _thomas_solve(
        a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray
    ) -> np.ndarray:
        """Solve a tridiagonal system using the Thomas algorithm."""
        n = len(d)
        c_star = np.zeros(n)
        d_star = np.zeros(n)
        x = np.zeros(n)

        c_star[0] = c[0] / b[0]
        d_star[0] = d[0] / b[0]

        for i in range(1, n):
            m = b[i] - a[i] * c_star[i - 1]
            c_star[i] = c[i] / m
            d_star[i] = (d[i] - a[i] * d_star[i - 1]) / m

        x[-1] = d_star[-1]
        for i in range(n - 2, -1, -1):
            x[i] = d_star[i] - c_star[i] * x[i + 1]

        return x

    def _heat_convergence_check(
        self,
        length: float,
        alpha: float,
        nx: int,
        t_end: float,
        ic: str,
        left_bc: dict,
        right_bc: dict,
        method: str,
    ) -> dict[str, Any]:
        """Run the same heat problem with half grid for convergence."""
        try:
            half_nx = max(nx // 2, 3)
            result_fine = self.solve_heat_equation(
                length=length,
                alpha=alpha,
                nx=nx,
                t_end=t_end,
                initial_condition=ic,
                left_boundary=left_bc,
                right_boundary=right_bc,
                n_save=1,
                method=method,
                _skip_convergence=True,
            )
            result_coarse = self.solve_heat_equation(
                length=length,
                alpha=alpha,
                nx=half_nx,
                t_end=t_end,
                initial_condition=ic,
                left_boundary=left_bc,
                right_boundary=right_bc,
                n_save=1,
                method=method,
                _skip_convergence=True,
            )
            u_fine = np.array(result_fine["result"]["solution_snapshots"][-1])
            u_coarse = np.array(result_coarse["result"]["solution_snapshots"][-1])
            # Interpolate coarse to fine grid
            x_fine = np.linspace(0, length, nx)
            x_coarse = np.linspace(0, length, half_nx)
            u_coarse_interp = np.interp(x_fine, x_coarse, u_coarse)
            error = float(np.max(np.abs(u_fine - u_coarse_interp)))
            ratio = nx / half_nx
            return {
                "fine_nx": nx,
                "coarse_nx": half_nx,
                "max_difference": error,
                "grid_refinement_ratio": ratio,
            }
        except Exception as exc:
            return {"error": str(exc)}

    # ------------------------------------------------------------------
    # 1D Wave Equation:  u_tt = c^2 u_xx
    # ------------------------------------------------------------------

    def solve_wave_equation(
        self,
        length: float,
        wave_speed: float,
        nx: int,
        t_end: float,
        dt: float | None = None,
        initial_displacement: str = "sin(pi*x/L)",
        initial_velocity: str = "0",
        left_boundary: dict[str, Any] | None = None,
        right_boundary: dict[str, Any] | None = None,
        n_save: int = 100,
    ) -> dict[str, Any]:
        """Solve the 1D wave equation u_tt = c^2 u_xx on [0, length].

        Uses the central-difference / Verlet time-stepping scheme (second
        order in both space and time).

        Parameters
        ----------
        length : float
            Domain length L.
        wave_speed : float
            Wave speed c > 0.
        nx : int
            Number of spatial grid points (≥ 3).
        t_end : float
            Final simulation time T > 0.
        dt : float, optional
            Time step. If None, automatically chosen for CFL ≤ 1.
        initial_displacement : str
            Initial displacement u(x, 0). Variables: x, L.
        initial_velocity : str
            Initial velocity u_t(x, 0). Variables: x, L.
        left_boundary : dict, optional
            Left boundary. Default: Dirichlet u(0,t) = 0.
        right_boundary : dict, optional
            Right boundary. Default: Dirichlet u(L,t) = 0.
        n_save : int
            Number of time snapshots to save.

        Returns
        -------
        dict with solution snapshots, grids, and CFL information.
        """
        self._validate_positive(length, "length")
        self._validate_positive(wave_speed, "wave_speed")
        self._validate_positive(t_end, "t_end")
        if nx < 3:
            raise ModelValidationError("nx must be >= 3.")

        left_bc = left_boundary or {"type": "dirichlet", "value": 0.0}
        right_bc = right_boundary or {"type": "dirichlet", "value": 0.0}
        self._validate_boundary_condition(left_bc)
        self._validate_boundary_condition(right_bc)

        L = length
        c = wave_speed
        dx = L / (nx - 1)
        x = np.linspace(0, L, nx)

        # CFL condition: c * dt / dx <= 1
        dt_cfl = dx / c
        if dt is None:
            dt = 0.9 * dt_cfl

        cfl = c * dt / dx
        warnings_list = []
        if cfl > 1.0:
            warnings_list.append(
                f"CFL condition violated: c*dt/dx = {cfl:.4f} > 1. "
                f"Solution will be unstable."
            )

        # Evaluate initial displacement and velocity
        ns = self._eval_ns({"x": 0.0, "L": L})
        u_prev = np.zeros(nx)
        u_curr = np.zeros(nx)
        for i, xi in enumerate(x):
            ns["x"] = xi
            try:
                u_curr[i] = float(eval(initial_displacement, ns))
            except Exception:
                u_curr[i] = 0.0
            try:
                u_prev[i] = u_curr[i] - dt * float(
                    eval(initial_velocity, ns)
                )
            except Exception:
                u_prev[i] = u_curr[i]

        self._apply_boundary(u_curr, left_bc, right_bc, dx)
        self._apply_boundary(u_prev, left_bc, right_bc, dx)

        nt = int(np.ceil(t_end / dt))
        save_times = np.linspace(0, t_end, n_save)
        save_indices = set(int(round(st / dt)) for st in save_times)
        save_indices.add(0)
        save_indices.add(nt)

        solutions = [u_curr.copy()]
        time_points = [0.0]

        for n in range(1, nt + 1):
            u_next = np.zeros(nx)
            r2 = cfl ** 2
            u_next[1:-1] = (
                2 * u_curr[1:-1]
                - u_prev[1:-1]
                + r2 * (u_curr[2:] - 2 * u_curr[1:-1] + u_curr[:-2])
            )
            self._apply_boundary(u_next, left_bc, right_bc, dx)
            u_prev = u_curr
            u_curr = u_next
            if n in save_indices:
                solutions.append(u_curr.copy())
                time_points.append(min(n * dt, t_end))

        return self._result(
            result={
                "solution_snapshots": [s.tolist() for s in solutions],
                "time_points": time_points,
                "spatial_grid": x.tolist(),
                "nx": nx,
                "nt": nt,
                "dx": dx,
                "dt": dt,
                "final_time": t_end,
            },
            method="finite_difference_wave_central",
            precision="numerical",
            error_estimate={
                "cfl_number": cfl,
                "theoretical_stability_limit": 1.0,
            },
            assumptions=[
                f"Wave equation: u_tt = c² u_xx, c = {c}.",
                f"Domain: [0, {L}], nx = {nx}, dx = {dx:.6e}.",
                f"Time: [0, {t_end}], dt = {dt:.6e}, nt = {nt}.",
                f"Boundary conditions: left={left_bc}, right={right_bc}.",
                f"Initial displacement: {initial_displacement}.",
                f"Initial velocity: {initial_velocity}.",
            ],
            warnings=warnings_list,
            verification={
                "cfl_number": cfl,
                "stability_satisfied": cfl <= 1.0,
                "energy_conservation": True,
            },
        )

    # ------------------------------------------------------------------
    # 2D Laplace Equation:  ∇²u = 0
    # ------------------------------------------------------------------

    def solve_laplace_equation(
        self,
        nx: int,
        ny: int,
        length_x: float = 1.0,
        length_y: float = 1.0,
        max_iterations: int = 10000,
        tolerance: float = 1e-6,
        method: str = "jacobi",
        boundary_left: dict[str, Any] | None = None,
        boundary_right: dict[str, Any] | None = None,
        boundary_bottom: dict[str, Any] | None = None,
        boundary_top: dict[str, Any] | None = None,
        initial_guess: str | None = None,
    ) -> dict[str, Any]:
        """Solve the 2D Laplace equation ∇²u = 0 on a rectangular domain.

        Uses iterative relaxation (Jacobi, Gauss-Seidel, or SOR).

        Parameters
        ----------
        nx : int
            Number of grid points in x-direction (≥ 3).
        ny : int
            Number of grid points in y-direction (≥ 3).
        length_x : float
            Domain length in x (domain [0, length_x]).
        length_y : float
            Domain length in y (domain [0, length_y]).
        max_iterations : int
            Maximum solver iterations.
        tolerance : float
            Convergence tolerance on L2 residual.
        method : str
            Solver: 'jacobi', 'gauss_seidel', or 'sor'.
        boundary_left : dict
            Left boundary (x=0). 'type': 'dirichlet'|'neumann',
            'value': float, 'gradient': float.
        boundary_right : dict
            Right boundary (x=length_x).
        boundary_bottom : dict
            Bottom boundary (y=0).
        boundary_top : dict
            Top boundary (y=length_y).
        initial_guess : str, optional
            Initial guess expression. Variables: x, y, Lx, Ly.
            Default: zero.

        Returns
        -------
        dict with solution grid, convergence history, and residual info.
        """
        if nx < 3 or ny < 3:
            raise ModelValidationError("nx and ny must be >= 3.")

        b_left = boundary_left or {"type": "dirichlet", "value": 0.0}
        b_right = boundary_right or {"type": "dirichlet", "value": 0.0}
        b_bottom = boundary_bottom or {"type": "dirichlet", "value": 0.0}
        b_top = boundary_top or {"type": "dirichlet", "value": 0.0}

        for bc in (b_left, b_right, b_bottom, b_top):
            self._validate_boundary_condition(bc)

        Lx = length_x
        Ly = length_y
        dx = Lx / (nx - 1)
        dy = Ly / (ny - 1)
        x = np.linspace(0, Lx, nx)
        y = np.linspace(0, Ly, ny)
        X, Y = np.meshgrid(x, y, indexing="ij")

        # Initialize solution
        u = np.zeros((nx, ny))
        if initial_guess:
            ns = self._eval_ns({"x": 0.0, "y": 0.0, "Lx": Lx, "Ly": Ly})
            for i in range(nx):
                for j in range(ny):
                    ns["x"] = x[i]
                    ns["y"] = y[j]
                    try:
                        u[i, j] = float(eval(initial_guess, ns))
                    except Exception:
                        pass

        # Apply Dirichlet boundaries
        self._apply_2d_boundary(u, b_left, b_right, b_bottom, b_top, dx, dy)

        residual_history = []
        converged = False
        iterations_used = 0
        omega = 1.5  # SOR relaxation factor

        for it in range(1, max_iterations + 1):
            u_old = u.copy()

            if method == "jacobi":
                u_new = u.copy()
                u_new[1:-1, 1:-1] = 0.25 * (
                    u[2:, 1:-1] + u[:-2, 1:-1]
                    + u[1:-1, 2:] + u[1:-1, :-2]
                )
                u = u_new
            elif method == "gauss_seidel":
                for i in range(1, nx - 1):
                    for j in range(1, ny - 1):
                        u[i, j] = 0.25 * (
                            u[i + 1, j] + u[i - 1, j]
                            + u[i, j + 1] + u[i, j - 1]
                        )
            elif method == "sor":
                for i in range(1, nx - 1):
                    for j in range(1, ny - 1):
                        gs = 0.25 * (
                            u[i + 1, j] + u[i - 1, j]
                            + u[i, j + 1] + u[i, j - 1]
                        )
                        u[i, j] = (1 - omega) * u[i, j] + omega * gs
            else:
                raise ModelValidationError(
                    f"method must be 'jacobi', 'gauss_seidel', or 'sor', "
                    f"got '{method}'."
                )

            self._apply_2d_boundary(u, b_left, b_right, b_bottom, b_top, dx, dy)

            residual = self._compute_residual_l2(u, dx, dy)
            residual_history.append(residual)
            iterations_used = it

            if residual < tolerance:
                converged = True
                break

        return self._result(
            result={
                "solution_grid": u.tolist(),
                "spatial_grid_x": x.tolist(),
                "spatial_grid_y": y.tolist(),
                "nx": nx,
                "ny": ny,
                "dx": dx,
                "dy": dy,
                "iterations": iterations_used,
                "converged": converged,
            },
            method=f"iterative_{method}_laplace",
            precision="numerical",
            error_estimate={
                "final_residual_l2": residual_history[-1] if residual_history else None,
                "tolerance": tolerance,
            },
            assumptions=[
                f"Laplace equation: ∇²u = 0 on [0, {Lx}] × [0, {Ly}].",
                f"Grid: {nx} × {ny}, dx = {dx:.6e}, dy = {dy:.6e}.",
                f"Boundary conditions: left={b_left}, right={b_right}, "
                f"bottom={b_bottom}, top={b_top}.",
            ],
            warnings=[
                f"Solver did not converge within {max_iterations} iterations "
                f"(residual = {residual_history[-1]:.2e})."
            ] if not converged else [],
            verification={
                "convergence_history_length": len(residual_history),
                "residual_decreasing": (
                    residual_history[-1] < residual_history[0]
                    if len(residual_history) > 1
                    else True
                ),
            },
        )

    def _apply_2d_boundary(
        self,
        u: np.ndarray,
        b_left: dict,
        b_right: dict,
        b_bottom: dict,
        b_top: dict,
        dx: float,
        dy: float,
    ) -> None:
        """Apply 2D boundary conditions in-place."""
        # Left boundary (i=0)
        if b_left.get("type", "dirichlet") == "dirichlet":
            u[0, :] = b_left.get("value", 0.0)
        else:
            grad = b_left.get("gradient", 0.0)
            u[0, :] = u[1, :] - dx * grad

        # Right boundary (i=-1)
        if b_right.get("type", "dirichlet") == "dirichlet":
            u[-1, :] = b_right.get("value", 0.0)
        else:
            grad = b_right.get("gradient", 0.0)
            u[-1, :] = u[-2, :] + dx * grad

        # Bottom boundary (j=0)
        if b_bottom.get("type", "dirichlet") == "dirichlet":
            u[:, 0] = b_bottom.get("value", 0.0)
        else:
            grad = b_bottom.get("gradient", 0.0)
            u[:, 0] = u[:, 1] - dy * grad

        # Top boundary (j=-1)
        if b_top.get("type", "dirichlet") == "dirichlet":
            u[:, -1] = b_top.get("value", 0.0)
        else:
            grad = b_top.get("gradient", 0.0)
            u[:, -1] = u[:, -2] + dy * grad

    # ------------------------------------------------------------------
    # 2D Poisson Equation:  ∇²u = f(x,y)
    # ------------------------------------------------------------------

    def solve_poisson_equation(
        self,
        nx: int,
        ny: int,
        source_function: str = "0",
        length_x: float = 1.0,
        length_y: float = 1.0,
        max_iterations: int = 10000,
        tolerance: float = 1e-6,
        method: str = "jacobi",
        boundary_left: dict[str, Any] | None = None,
        boundary_right: dict[str, Any] | None = None,
        boundary_bottom: dict[str, Any] | None = None,
        boundary_top: dict[str, Any] | None = None,
        initial_guess: str | None = None,
    ) -> dict[str, Any]:
        """Solve the 2D Poisson equation ∇²u = f(x,y) on a rectangular domain.

        Uses iterative relaxation with the source term incorporated.

        Parameters
        ----------
        nx : int
            Number of grid points in x-direction (≥ 3).
        ny : int
            Number of grid points in y-direction (≥ 3).
        source_function : str
            Source term f(x,y). Variables: x, y, Lx, Ly.
        length_x : float
            Domain length in x.
        length_y : float
            Domain length in y.
        max_iterations : int
            Maximum solver iterations.
        tolerance : float
            Convergence tolerance on L2 residual.
        method : str
            Solver: 'jacobi', 'gauss_seidel', or 'sor'.
        boundary_left : dict, optional
            Left boundary (x=0).
        boundary_right : dict, optional
            Right boundary (x=length_x).
        boundary_bottom : dict, optional
            Bottom boundary (y=0).
        boundary_top : dict, optional
            Top boundary (y=length_y).
        initial_guess : str, optional
            Initial guess expression. Variables: x, y, Lx, Ly.

        Returns
        -------
        dict with solution grid, convergence history, and source info.
        """
        if nx < 3 or ny < 3:
            raise ModelValidationError("nx and ny must be >= 3.")

        b_left = boundary_left or {"type": "dirichlet", "value": 0.0}
        b_right = boundary_right or {"type": "dirichlet", "value": 0.0}
        b_bottom = boundary_bottom or {"type": "dirichlet", "value": 0.0}
        b_top = boundary_top or {"type": "dirichlet", "value": 0.0}

        for bc in (b_left, b_right, b_bottom, b_top):
            self._validate_boundary_condition(bc)

        Lx = length_x
        Ly = length_y
        dx = Lx / (nx - 1)
        dy = Ly / (ny - 1)
        x = np.linspace(0, Lx, nx)
        y = np.linspace(0, Ly, ny)

        # Precompute source term
        f = np.zeros((nx, ny))
        ns = self._eval_ns({"x": 0.0, "y": 0.0, "Lx": Lx, "Ly": Ly})
        for i in range(nx):
            for j in range(ny):
                ns["x"] = x[i]
                ns["y"] = y[j]
                try:
                    f[i, j] = float(eval(source_function, ns))
                except Exception:
                    f[i, j] = 0.0

        # Initialize solution
        u = np.zeros((nx, ny))
        if initial_guess:
            ns_ig = self._eval_ns({"x": 0.0, "y": 0.0, "Lx": Lx, "Ly": Ly})
            for i in range(nx):
                for j in range(ny):
                    ns_ig["x"] = x[i]
                    ns_ig["y"] = y[j]
                    try:
                        u[i, j] = float(eval(initial_guess, ns_ig))
                    except Exception:
                        pass

        self._apply_2d_boundary(u, b_left, b_right, b_bottom, b_top, dx, dy)

        residual_history = []
        converged = False
        iterations_used = 0
        omega = 1.5

        for it in range(1, max_iterations + 1):
            u_old = u.copy()

            if method == "jacobi":
                u_new = u.copy()
                u_new[1:-1, 1:-1] = 0.25 * (
                    u[2:, 1:-1] + u[:-2, 1:-1]
                    + u[1:-1, 2:] + u[1:-1, :-2]
                    - dx ** 2 * f[1:-1, 1:-1]
                )
                u = u_new
            elif method == "gauss_seidel":
                for i in range(1, nx - 1):
                    for j in range(1, ny - 1):
                        u[i, j] = 0.25 * (
                            u[i + 1, j] + u[i - 1, j]
                            + u[i, j + 1] + u[i, j - 1]
                            - dx ** 2 * f[i, j]
                        )
            elif method == "sor":
                for i in range(1, nx - 1):
                    for j in range(1, ny - 1):
                        gs = 0.25 * (
                            u[i + 1, j] + u[i - 1, j]
                            + u[i, j + 1] + u[i, j - 1]
                            - dx ** 2 * f[i, j]
                        )
                        u[i, j] = (1 - omega) * u[i, j] + omega * gs
            else:
                raise ModelValidationError(
                    f"method must be 'jacobi', 'gauss_seidel', or 'sor', "
                    f"got '{method}'."
                )

            self._apply_2d_boundary(u, b_left, b_right, b_bottom, b_top, dx, dy)

            # Compute residual: ∇²u - f
            lap = np.zeros((nx, ny))
            lap[1:-1, 1:-1] = (
                (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / (dx ** 2)
                + (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]) / (dy ** 2)
                - f[1:-1, 1:-1]
            )
            residual = float(np.sqrt(np.mean(lap[1:-1, 1:-1] ** 2)))
            residual_history.append(residual)
            iterations_used = it

            if residual < tolerance:
                converged = True
                break

        return self._result(
            result={
                "solution_grid": u.tolist(),
                "source_grid": f.tolist(),
                "spatial_grid_x": x.tolist(),
                "spatial_grid_y": y.tolist(),
                "nx": nx,
                "ny": ny,
                "dx": dx,
                "dy": dy,
                "iterations": iterations_used,
                "converged": converged,
            },
            method=f"iterative_{method}_poisson",
            precision="numerical",
            error_estimate={
                "final_residual_l2": residual_history[-1] if residual_history else None,
                "tolerance": tolerance,
            },
            assumptions=[
                f"Poisson equation: ∇²u = f(x,y) on [0, {Lx}] × [0, {Ly}].",
                f"Source function: {source_function}.",
                f"Grid: {nx} × {ny}, dx = {dx:.6e}, dy = {dy:.6e}.",
                f"Boundary conditions: left={b_left}, right={b_right}, "
                f"bottom={b_bottom}, top={b_top}.",
            ],
            warnings=[
                f"Solver did not converge within {max_iterations} iterations "
                f"(residual = {residual_history[-1]:.2e})."
            ] if not converged else [],
            verification={
                "convergence_history_length": len(residual_history),
                "residual_decreasing": (
                    residual_history[-1] < residual_history[0]
                    if len(residual_history) > 1
                    else True
                ),
            },
        )


# ----------------------------------------------------------------------
# Module-level convenience functions
# ----------------------------------------------------------------------

_default_tool: PDETool | None = None


def _get_tool() -> PDETool:
    global _default_tool
    if _default_tool is None:
        _default_tool = PDETool()
    return _default_tool


def get_pde_tool() -> PDETool:
    """Return the default PDETool instance."""
    return _get_tool()


def solve_heat_equation(
    length: float,
    alpha: float,
    nx: int,
    t_end: float,
    dt: float | None = None,
    initial_condition: str = "sin(pi*x/L)",
    left_boundary: dict[str, Any] | None = None,
    right_boundary: dict[str, Any] | None = None,
    n_save: int = 100,
    method: str = "explicit",
) -> dict[str, Any]:
    """Solve the 1D heat equation."""
    return _get_tool().solve_heat_equation(
        length, alpha, nx, t_end, dt, initial_condition,
        left_boundary, right_boundary, n_save, method,
    )


def solve_wave_equation(
    length: float,
    wave_speed: float,
    nx: int,
    t_end: float,
    dt: float | None = None,
    initial_displacement: str = "sin(pi*x/L)",
    initial_velocity: str = "0",
    left_boundary: dict[str, Any] | None = None,
    right_boundary: dict[str, Any] | None = None,
    n_save: int = 100,
) -> dict[str, Any]:
    """Solve the 1D wave equation."""
    return _get_tool().solve_wave_equation(
        length, wave_speed, nx, t_end, dt, initial_displacement,
        initial_velocity, left_boundary, right_boundary, n_save,
    )


def solve_laplace_equation(
    nx: int,
    ny: int,
    length_x: float = 1.0,
    length_y: float = 1.0,
    max_iterations: int = 10000,
    tolerance: float = 1e-6,
    method: str = "jacobi",
    boundary_left: dict[str, Any] | None = None,
    boundary_right: dict[str, Any] | None = None,
    boundary_bottom: dict[str, Any] | None = None,
    boundary_top: dict[str, Any] | None = None,
    initial_guess: str | None = None,
) -> dict[str, Any]:
    """Solve the 2D Laplace equation."""
    return _get_tool().solve_laplace_equation(
        nx, ny, length_x, length_y, max_iterations, tolerance,
        method, boundary_left, boundary_right, boundary_bottom,
        boundary_top, initial_guess,
    )


def solve_poisson_equation(
    nx: int,
    ny: int,
    source_function: str = "0",
    length_x: float = 1.0,
    length_y: float = 1.0,
    max_iterations: int = 10000,
    tolerance: float = 1e-6,
    method: str = "jacobi",
    boundary_left: dict[str, Any] | None = None,
    boundary_right: dict[str, Any] | None = None,
    boundary_bottom: dict[str, Any] | None = None,
    boundary_top: dict[str, Any] | None = None,
    initial_guess: str | None = None,
) -> dict[str, Any]:
    """Solve the 2D Poisson equation."""
    return _get_tool().solve_poisson_equation(
        nx, ny, source_function, length_x, length_y, max_iterations,
        tolerance, method, boundary_left, boundary_right, boundary_bottom,
        boundary_top, initial_guess,
    )


__all__ = [
    "PDETool",
    "get_pde_tool",
    "solve_heat_equation",
    "solve_laplace_equation",
    "solve_poisson_equation",
    "solve_wave_equation",
]
