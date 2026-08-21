"""Dynamical systems analysis tools for Numerawis.

This module provides structured, evidence-oriented tools for analyzing
autonomous ODE systems: equilibria, Jacobian linearization, stability,
nullclines, phase portraits, Lyapunov exponents, and bifurcation analysis.

Each tool composes lower-level SymPy/NumPy primitives into a coherent
dynamical-systems profile. Results are structured dictionaries following
the Numerawis tool-result convention.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import sympy as sp

from numerawis.engines import SympyEngine
from numerawis.models.errors import ModelValidationError
from numerawis.parsing.expressions import parse_expression

_SYMBOLIC_TIMEOUT: float = 5.0


class DynamicalSystemsTool:
    """Structured dynamical-systems analysis for autonomous ODE systems."""

    name = "dynamical_systems"

    def __init__(self) -> None:
        """Initialize with a lazy SymPy engine."""
        self._engine: SympyEngine | None = None

    @property
    def engine(self) -> SympyEngine:
        if self._engine is None:
            self._engine = SympyEngine()
        return self._engine

    @staticmethod
    def _coerce_symbol(name: str) -> sp.Symbol:
        return sp.Symbol(name)

    @staticmethod
    def _parse(expression: str) -> sp.Basic:
        parsed = parse_expression(expression)
        return parsed.symbolic if hasattr(parsed, "symbolic") else sp.sympify(expression)

    def _validate_system(
        self,
        equations: list[str],
        variables: list[str],
    ) -> tuple[list[sp.Basic], list[sp.Symbol]]:
        if not equations:
            raise ModelValidationError("equations must be non-empty.")
        if not variables:
            raise ModelValidationError("variables must be non-empty.")
        if len(equations) != len(variables):
            raise ModelValidationError(
                "equations and variables must have the same length."
            )
        symbols = [self._coerce_symbol(v) for v in variables]
        rhs = [self._parse(eq) for eq in equations]
        return rhs, symbols

    @staticmethod
    def _result(
        *,
        result: Any,
        method: str,
        precision: str = "mixed",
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
    def _serialize_expr(expr: sp.Basic) -> str:
        return str(expr)

    @staticmethod
    def _serialize_matrix(mat: sp.Matrix) -> list[list[str]]:
        return [[str(mat[i, j]) for j in range(mat.cols)] for i in range(mat.rows)]

    # ------------------------------------------------------------------
    # find_equilibria
    # ------------------------------------------------------------------

    def find_equilibria(
        self,
        equations: list[str],
        variables: list[str],
    ) -> dict[str, Any]:
        """Find equilibrium points of an autonomous ODE system.

        Equilibria are solutions to f_i(x_1,...,x_n) = 0 for all i.
        """
        rhs, symbols = self._validate_system(equations, variables)
        try:
            sol = sp.solve(rhs, symbols, dict=True)
        except Exception as exc:
            return self._result(
                result={"equilibria": [], "error": str(exc)},
                method="sympy.solve",
                warnings=[f"Symbolic solve failed: {exc}"],
            )

        equilibria = []
        for s in sol:
            point = {v: str(s.get(sym, sym)) for v, sym in zip(variables, symbols, strict=True)}
            equilibria.append(point)

        return self._result(
            result={
                "equilibria": equilibria,
                "n_equilibria": len(equilibria),
                "variables": variables,
            },
            method="sympy.solve (equilibria)",
            assumptions=[
                "Equilibria are exact symbolic solutions of f(x) = 0.",
                "May miss equilibria that sympy cannot solve symbolically.",
            ],
            verification={"symbolic": True},
        )

    # ------------------------------------------------------------------
    # jacobian_at_equilibrium
    # ------------------------------------------------------------------

    def jacobian_at_equilibrium(
        self,
        equations: list[str],
        variables: list[str],
        equilibrium: dict[str, float | str],
    ) -> dict[str, Any]:
        """Compute the Jacobian matrix at a specific equilibrium point.

        Parameters
        ----------
        equations:
            Right-hand side expressions f_i.
        variables:
            State variable names.
        equilibrium:
            Point to evaluate at, e.g. {'x': 0, 'y': 0}.
        """
        rhs, symbols = self._validate_system(equations, variables)
        mat = sp.Matrix(rhs).jacobian(symbols)

        subs = {}
        for sym in symbols:
            name = str(sym)
            if name in equilibrium:
                val = equilibrium[name]
                subs[sym] = sp.Rational(val) if isinstance(val, (int, float)) else sp.sympify(str(val))

        mat_at = mat.subs(subs)
        eigenvals = list(mat_at.eigenvals().keys())

        return self._result(
            result={
                "jacobian_symbolic": self._serialize_matrix(mat),
                "jacobian_at_equilibrium": self._serialize_matrix(mat_at),
                "eigenvalues": [self._serialize_expr(e) for e in eigenvals],
                "equilibrium": equilibrium,
            },
            method="sympy.Matrix.jacobian",
            assumptions=[
                "Jacobian is computed symbolically and evaluated at the given point.",
                "Eigenvalues of the Jacobian determine local linearized stability.",
            ],
            verification={"symbolic": True},
        )

    # ------------------------------------------------------------------
    # linearize_system
    # ------------------------------------------------------------------

    def linearize_system(
        self,
        equations: list[str],
        variables: list[str],
        equilibrium: dict[str, float | str],
    ) -> dict[str, Any]:
        """Linearize an ODE system around an equilibrium point.

        Returns the Jacobian at the equilibrium and the linearized system
        dx/dt ≈ J * (x - x*).
        """
        rhs, symbols = self._validate_system(equations, variables)
        mat = sp.Matrix(rhs).jacobian(symbols)

        subs = {}
        for sym in symbols:
            name = str(sym)
            if name in equilibrium:
                val = equilibrium[name]
                subs[sym] = sp.Rational(val) if isinstance(val, (int, float)) else sp.sympify(str(val))

        J = mat.subs(subs)
        eigenvals = list(J.eigenvals().keys())

        # Classify stability from eigenvalue real parts
        real_parts = [complex(e).real for e in eigenvals]
        if all(rp < 0 for rp in real_parts):
            stability = "asymptotically_stable"
        elif any(rp > 0 for rp in real_parts):
            stability = "unstable"
        else:
            stability = "inconclusive (center or non-hyperbolic)"

        linearized_eqs = []
        for i, var in enumerate(variables):
            terms = []
            for j, v in enumerate(variables):
                coeff = J[i, j]
                if coeff != 0:
                    terms.append(f"({coeff})*({v} - {equilibrium.get(v, v)})")
            linearized_eqs.append(
                f"d{var}/dt ≈ {' + '.join(terms) if terms else '0'}"
            )

        return self._result(
            result={
                "jacobian": self._serialize_matrix(J),
                "eigenvalues": [self._serialize_expr(e) for e in eigenvals],
                "stability": stability,
                "linearized_equations": linearized_eqs,
                "equilibrium": equilibrium,
            },
            method="sympy linearization",
            assumptions=[
                "Linearization is valid only in a neighborhood of the equilibrium.",
                "Local stability does NOT imply global stability.",
                "Non-hyperbolic equilibria (zero real part eigenvalues) require higher-order analysis.",
            ],
            verification={"symbolic": True},
        )

    # ------------------------------------------------------------------
    # stability_of_equilibrium
    # ------------------------------------------------------------------

    def stability_of_equilibrium(
        self,
        equations: list[str],
        variables: list[str],
        equilibrium: dict[str, float | str],
    ) -> dict[str, Any]:
        """Determine local stability of an equilibrium point.

        Classifies the equilibrium based on eigenvalues of the Jacobian.
        """
        rhs, symbols = self._validate_system(equations, variables)
        mat = sp.Matrix(rhs).jacobian(symbols)

        subs = {}
        for sym in symbols:
            name = str(sym)
            if name in equilibrium:
                val = equilibrium[name]
                subs[sym] = sp.Rational(val) if isinstance(val, (int, float)) else sp.sympify(str(val))

        J = mat.subs(subs)
        eigenvals = list(J.eigenvals().keys())
        alg_mult = J.eigenvals()

        real_parts = []
        imag_parts = []
        for ev in eigenvals:
            c = complex(ev)
            real_parts.append(c.real)
            imag_parts.append(c.imag)

        all_neg = all(rp < 0 for rp in real_parts)
        any_pos = any(rp > 0 for rp in real_parts)
        has_zero = any(abs(rp) < 1e-12 for rp in real_parts)

        if all_neg and not has_zero:
            stability = "asymptotically_stable"
            classification = "stable node or spiral"
        elif any_pos:
            stability = "unstable"
            classification = "unstable node, saddle, or spiral"
        elif has_zero and not any_pos:
            stability = "marginally_stable (center or non-hyperbolic)"
            classification = "requires nonlinear analysis"
        else:
            stability = "inconclusive"
            classification = "non-hyperbolic"

        has_imaginary = any(abs(ip) > 1e-12 for ip in imag_parts)
        if has_imaginary:
            classification += " (oscillatory)"

        return self._result(
            result={
                "stability": stability,
                "classification": classification,
                "eigenvalues": [
                    {
                        "value": self._serialize_expr(ev),
                        "real_part": float(rp),
                        "imag_part": float(ip),
                        "algebraic_multiplicity": int(alg_mult.get(ev, 1)),
                    }
                    for ev, rp, ip in zip(eigenvals, real_parts, imag_parts, strict=True)
                ],
                "equilibrium": equilibrium,
                "has_imaginary_eigenvalues": has_imaginary,
            },
            method="Jacobian eigenvalue classification",
            assumptions=[
                "Stability is determined by the real parts of the Jacobian eigenvalues.",
                "All negative real parts → asymptotically stable (local).",
                "Any positive real part → unstable.",
                "Zero real parts → inconclusive (center or need higher-order terms).",
                "This is LOCAL stability only; it does not imply global stability.",
            ],
            verification={"symbolic": True},
        )

    # ------------------------------------------------------------------
    # nullclines
    # ------------------------------------------------------------------

    def nullclines(
        self,
        equations: list[str],
        variables: list[str],
    ) -> dict[str, Any]:
        """Compute nullclines of an autonomous ODE system.

        Nullclines are the sets where dx_i/dt = 0 for each variable.
        """
        rhs, symbols = self._validate_system(equations, variables)

        nullcline_sets = []
        for i, (eq, var) in enumerate(zip(rhs, symbols, strict=True)):
            solutions = sp.solve(eq, symbols)
            if isinstance(solutions, list):
                if solutions and isinstance(solutions[0], dict):
                    nullcline_sets.append({
                        "variable": variables[i],
                        "condition": f"d{variables[i]}/dt = 0",
                        "solutions": [
                            {str(k): self._serialize_expr(v) for k, v in sol.items()}
                            for sol in solutions
                        ],
                    })
                else:
                    nullcline_sets.append({
                        "variable": variables[i],
                        "condition": f"d{variables[i]}/dt = 0",
                        "equation": self._serialize_expr(eq),
                        "solutions": [self._serialize_expr(s) for s in solutions],
                    })
            else:
                nullcline_sets.append({
                    "variable": variables[i],
                    "condition": f"d{variables[i]}/dt = 0",
                    "equation": self._serialize_expr(eq),
                })

        return self._result(
            result={
                "nullclines": nullcline_sets,
                "n_nullclines": len(nullcline_sets),
                "variables": variables,
            },
            method="sympy.solve (nullclines)",
            assumptions=[
                "Nullclines are where the time derivative of a variable is zero.",
                "Equilibria are intersections of all nullclines.",
            ],
            verification={"symbolic": True},
        )

    # ------------------------------------------------------------------
    # phase_portrait (trajectory computation)
    # ------------------------------------------------------------------

    def phase_portrait(
        self,
        equations: list[str],
        variables: list[str],
        initial_states: list[list[float]],
        t_span: list[float],
        *,
        method: str = "RK45",
        t_eval: list[float] | None = None,
    ) -> dict[str, Any]:
        """Compute trajectories for multiple initial conditions.

        Returns numerical solutions that can be used to visualize the
        phase portrait of the system.
        """
        from scipy.integrate import solve_ivp

        rhs, symbols = self._validate_system(equations, variables)

        # Build numerical RHS function
        lambdified = [sp.lambdify(symbols, eq, modules=["numpy"]) for eq in rhs]

        def ode_rhs(t: float, y: np.ndarray) -> np.ndarray:
            subs = {str(s): float(y[i]) for i, s in enumerate(symbols)}
            result = []
            for f in lambdified:
                try:
                    val = float(f(**{s: float(y[i]) for i, s in enumerate(symbols)}))
                except Exception:
                    val = 0.0
                result.append(val)
            return np.array(result)

        trajectories = []
        for ic in initial_states:
            y0 = np.array(ic, dtype=float)
            t_eval_arr = np.array(t_eval) if t_eval is not None else None
            try:
                sol = solve_ivp(
                    ode_rhs,
                    (float(t_span[0]), float(t_span[1])),
                    y0,
                    method=method,
                    t_eval=t_eval_arr,
                    dense_output=True,
                    rtol=1e-8,
                    atol=1e-10,
                )
                if sol.success:
                    trajectories.append({
                        "initial_state": ic,
                        "t": sol.t.tolist(),
                        "states": sol.y.tolist(),
                        "n_points": len(sol.t),
                    })
                else:
                    trajectories.append({
                        "initial_state": ic,
                        "error": sol.message,
                    })
            except Exception as exc:
                trajectories.append({
                    "initial_state": ic,
                    "error": str(exc),
                })

        return self._result(
            result={
                "trajectories": trajectories,
                "n_trajectories": len(trajectories),
                "t_span": t_span,
                "variables": variables,
            },
            method=f"scipy.integrate.solve_ivp ({method})",
            assumptions=[
                "Trajectories are numerical solutions with adaptive error control.",
                "Phase portrait behavior depends on initial conditions chosen.",
            ],
            verification={"numerical": True},
        )

    # ------------------------------------------------------------------
    # lyapunov_exponent
    # ------------------------------------------------------------------

    def lyapunov_exponent(
        self,
        equations: list[str],
        variables: list[str],
        initial_state: list[float],
        *,
        t_span: list[float] | None = None,
        dt: float = 0.01,
        n_steps: int = 10000,
    ) -> dict[str, Any]:
        """Estimate the maximal Lyapunov exponent.

        Uses the standard algorithm: evolve the system and a nearby
        perturbed trajectory, periodically re-normalize the perturbation,
        and track the average exponential divergence rate.
        """
        from scipy.integrate import solve_ivp

        rhs, symbols = self._validate_system(equations, variables)
        n = len(symbols)

        lambdified = [sp.lambdify(symbols, eq, modules=["numpy"]) for eq in rhs]

        def ode_rhs(t: float, y: np.ndarray) -> np.ndarray:
            result = []
            for f in lambdified:
                try:
                    val = float(f(**{str(s): float(y[i]) for i, s in enumerate(symbols)}))
                except Exception:
                    val = 0.0
                result.append(val)
            return np.array(result)

        if t_span is None:
            t_span = [0.0, n_steps * dt]

        # Evolve main trajectory
        t_eval = np.linspace(t_span[0], t_span[1], n_steps)
        y0 = np.array(initial_state, dtype=float)

        sol = solve_ivp(
            ode_rhs,
            (t_span[0], t_span[1]),
            y0,
            t_eval=t_eval,
            method="RK45",
            rtol=1e-9,
            atol=1e-12,
        )

        if not sol.success:
            return self._result(
                result={"maximal_lyapunov_exponent": None, "error": sol.message},
                method="Lyapunov exponent estimation",
                warnings=["Trajectory integration failed."],
            )

        # Estimate maximal Lyapunov exponent
        delta = 1e-8
        lyap_sum = 0.0
        n_renorm = 0

        for step in range(min(n_steps - 1, len(sol.t) - 1)):
            y_main = sol.y[:, step]
            y_pert = y_main.copy()
            # Random perturbation direction
            pert_dir = np.random.randn(n)
            pert_dir /= np.linalg.norm(pert_dir)
            y_pert += delta * pert_dir

            # Evolve both for one step
            t0, t1 = sol.t[step], sol.t[step + 1]
            if t1 <= t0:
                continue

            try:
                sol_main = solve_ivp(ode_rhs, (t0, t1), y_main, method="RK45", rtol=1e-9, atol=1e-12)
                sol_pert = solve_ivp(ode_rhs, (t0, t1), y_pert, method="RK45", rtol=1e-9, atol=1e-12)
                if sol_main.success and sol_pert.success:
                    d = np.linalg.norm(sol_pert.y[:, -1] - sol_main.y[:, -1])
                    if d > 0:
                        lyap_sum += np.log(d / delta)
                        n_renorm += 1
            except Exception:
                continue

        if n_renorm > 0:
            total_time = sol.t[min(n_renorm, len(sol.t) - 1)] - sol.t[0]
            maximal_lyap = lyap_sum / total_time if total_time > 0 else 0.0
        else:
            maximal_lyap = 0.0

        if maximal_lyap < -0.01:
            interpretation = "trajectory converges (stable)"
        elif maximal_lyap > 0.01:
            interpretation = "trajectory diverges (chaotic or unstable)"
        else:
            interpretation = "neutral (center or marginal)"

        return self._result(
            result={
                "maximal_lyapunov_exponent": float(maximal_lyap),
                "interpretation": interpretation,
                "n_renormalizations": n_renorm,
                "total_time": float(sol.t[-1] - sol.t[0]) if len(sol.t) > 1 else 0.0,
                "initial_state": initial_state,
            },
            method="discrete re-normalization algorithm",
            assumptions=[
                "Lyapunov exponent is estimated numerically via perturbation growth.",
                "Positive → chaotic/unstable; negative → stable; zero → marginal.",
                "Estimate accuracy depends on dt, n_steps, and integration precision.",
            ],
            verification={"numerical": True},
        )

    # ------------------------------------------------------------------
    # bifurcation_analysis
    # ------------------------------------------------------------------

    def bifurcation_analysis(
        self,
        equations: list[str],
        variables: list[str],
        parameter: str,
        parameter_range: list[float],
        *,
        n_points: int = 200,
        initial_state: list[float] | None = None,
    ) -> dict[str, Any]:
        """Perform a simple bifurcation analysis by varying a parameter.

        Sweeps the parameter over the given range, finds equilibria at each
        value, and classifies their stability. Reports where stability
        changes occur (bifurcation points).
        """
        from scipy.integrate import solve_ivp

        rhs_exprs, symbols = self._validate_system(equations, variables)
        param_sym = sp.Symbol(parameter)

        if parameter not in variables:
            symbols_with_param = symbols + [param_sym]
        else:
            symbols_with_param = symbols

        p_min, p_max = float(parameter_range[0]), float(parameter_range[1])
        p_vals = np.linspace(p_min, p_max, n_points)

        equilibria_trace = []
        stability_trace = []
        bifurcation_points = []

        prev_stable = None

        for p_val in p_vals:
            subs = {param_sym: sp.Float(p_val)}
            numeric_rhs = [eq.subs(subs) for eq in rhs_exprs]

            try:
                sol = sp.solve(numeric_rhs, [s for s in symbols if str(s) != parameter], dict=True)
            except Exception:
                sol = []

            for s in sol:
                eq_point = {}
                for k, v in s.items():
                    if str(k) != parameter:
                        try:
                            eq_point[str(k)] = float(complex(v).real)
                        except (TypeError, ValueError):
                            eq_point[str(k)] = str(v)
                eq_point[parameter] = float(p_val)

                # Compute Jacobian eigenvalues at this equilibrium
                try:
                    mat = sp.Matrix(numeric_rhs).jacobian([s for s in symbols if str(s) != parameter])
                    J_at = mat.subs(s)
                    eigvals = list(J_at.eigenvals().keys())
                    real_parts = [float(complex(e).real) for e in eigvals]
                    is_stable = all(rp < 0 for rp in real_parts)

                    equilibria_trace.append({
                        "parameter": parameter,
                        "parameter_value": float(p_val),
                        "equilibrium": eq_point,
                        "eigenvalues_real": real_parts,
                        "stable": is_stable,
                    })

                    if prev_stable is not None and is_stable != prev_stable:
                        bifurcation_points.append({
                            "parameter_value": float(p_val),
                            "from_stable": prev_stable,
                            "to_stable": is_stable,
                        })
                    prev_stable = is_stable
                except Exception:
                    pass

        return self._result(
            result={
                "parameter": parameter,
                "parameter_range": [p_min, p_max],
                "n_points_sampled": n_points,
                "equilibria_trace": equilibria_trace[:500],  # cap output
                "bifurcation_points": bifurcation_points,
                "n_bifurcations": len(bifurcation_points),
            },
            method="parameter sweep + eigenvalue classification",
            assumptions=[
                "Bifurcation points are detected by stability changes in equilibria.",
                "This is a numerical approximation; true bifurcation analysis requires",
                "continuation methods for exact bifurcation detection.",
                "Only equilibria found by sympy.solve at each parameter value are tracked.",
            ],
            warnings=[
                "This is a simplified bifurcation scan, not a full continuation method.",
                "May miss bifurcations that occur between sampled parameter values.",
            ],
            verification={"symbolic": True, "numerical": True},
        )

    # ------------------------------------------------------------------
    # compare_ode_methods (wrapper)
    # ------------------------------------------------------------------

    def compare_methods(
        self,
        equations: list[str],
        variables: list[str],
        t_span: list[float],
        initial_state: list[float],
        *,
        methods: list[str] | None = None,
        t_eval: list[float] | None = None,
    ) -> dict[str, Any]:
        """Compare multiple ODE integration methods on the same system."""
        from scipy.integrate import solve_ivp

        if methods is None:
            methods = ["RK45", "DOP853", "RK23"]

        rhs, symbols = self._validate_system(equations, variables)
        lambdified = [sp.lambdify(symbols, eq, modules=["numpy"]) for eq in rhs]

        def ode_rhs(t: float, y: np.ndarray) -> np.ndarray:
            result = []
            for f in lambdified:
                try:
                    val = float(f(**{str(s): float(y[i]) for i, s in enumerate(symbols)}))
                except Exception:
                    val = 0.0
                result.append(val)
            return np.array(result)

        y0 = np.array(initial_state, dtype=float)
        t_eval_arr = np.array(t_eval) if t_eval is not None else None

        results = {}
        for method in methods:
            try:
                sol = solve_ivp(
                    ode_rhs,
                    (float(t_span[0]), float(t_span[1])),
                    y0,
                    method=method,
                    t_eval=t_eval_arr,
                    rtol=1e-8,
                    atol=1e-10,
                )
                if sol.success:
                    results[method] = {
                        "t": sol.t.tolist(),
                        "states": sol.y.tolist(),
                        "n_points": len(sol.t),
                        "status": "success",
                    }
                else:
                    results[method] = {"status": "failed", "error": sol.message}
            except Exception as exc:
                results[method] = {"status": "failed", "error": str(exc)}

        # Compare trajectories at common time points
        discrepancy = None
        successful = [m for m in methods if results.get(m, {}).get("status") == "success"]
        if len(successful) >= 2:
            ref = results[successful[0]]
            max_diff = 0.0
            for other in successful[1:]:
                ref_states = np.array(ref["states"])
                other_states = np.array(results[other]["states"])
                min_len = min(ref_states.shape[1], other_states.shape[1])
                if min_len > 0:
                    diff = np.max(np.abs(ref_states[:, :min_len] - other_states[:, :min_len]))
                    max_diff = max(max_diff, float(diff))
            discrepancy = {
                "max_absolute_difference": max_diff,
                "methods_compared": successful,
            }

        return self._result(
            result={
                "solutions": results,
                "comparison": discrepancy,
                "methods": methods,
                "t_span": t_span,
            },
            method="multi-method ODE integration",
            assumptions=[
                "Multiple integrators applied to the same system for cross-validation.",
                "Small discrepancies between methods suggest numerical reliability.",
                "Large discrepancies suggest stiffness or numerical difficulty.",
            ],
        )


# ----------------------------------------------------------------------
# Module-level convenience functions
# ----------------------------------------------------------------------

_default_tool: DynamicalSystemsTool | None = None


def _get_tool() -> DynamicalSystemsTool:
    global _default_tool
    if _default_tool is None:
        _default_tool = DynamicalSystemsTool()
    return _default_tool


def get_dynamical_systems_tool() -> DynamicalSystemsTool:
    """Return the default DynamicalSystemsTool instance."""
    return _get_tool()


def find_equilibria(
    equations: list[str],
    variables: list[str],
) -> dict[str, Any]:
    """Find equilibrium points of an autonomous ODE system."""
    return _get_tool().find_equilibria(equations, variables)


def jacobian_at_equilibrium(
    equations: list[str],
    variables: list[str],
    equilibrium: dict[str, float | str],
) -> dict[str, Any]:
    """Compute the Jacobian matrix at a specific equilibrium point."""
    return _get_tool().jacobian_at_equilibrium(equations, variables, equilibrium)


def linearize_system(
    equations: list[str],
    variables: list[str],
    equilibrium: dict[str, float | str],
) -> dict[str, Any]:
    """Linearize an ODE system around an equilibrium point."""
    return _get_tool().linearize_system(equations, variables, equilibrium)


def stability_of_equilibrium(
    equations: list[str],
    variables: list[str],
    equilibrium: dict[str, float | str],
) -> dict[str, Any]:
    """Determine local stability of an equilibrium point."""
    return _get_tool().stability_of_equilibrium(equations, variables, equilibrium)


def nullclines(
    equations: list[str],
    variables: list[str],
) -> dict[str, Any]:
    """Compute nullclines of an autonomous ODE system."""
    return _get_tool().nullclines(equations, variables)


def phase_portrait(
    equations: list[str],
    variables: list[str],
    initial_states: list[list[float]],
    t_span: list[float],
    *,
    method: str = "RK45",
    t_eval: list[float] | None = None,
) -> dict[str, Any]:
    """Compute trajectories for multiple initial conditions."""
    return _get_tool().phase_portrait(
        equations, variables, initial_states, t_span,
        method=method, t_eval=t_eval,
    )


def lyapunov_exponent(
    equations: list[str],
    variables: list[str],
    initial_state: list[float],
    *,
    t_span: list[float] | None = None,
    dt: float = 0.01,
    n_steps: int = 10000,
) -> dict[str, Any]:
    """Estimate the maximal Lyapunov exponent."""
    return _get_tool().lyapunov_exponent(
        equations, variables, initial_state,
        t_span=t_span, dt=dt, n_steps=n_steps,
    )


def bifurcation_analysis(
    equations: list[str],
    variables: list[str],
    parameter: str,
    parameter_range: list[float],
    *,
    n_points: int = 200,
    initial_state: list[float] | None = None,
) -> dict[str, Any]:
    """Perform a simple bifurcation analysis by varying a parameter."""
    return _get_tool().bifurcation_analysis(
        equations, variables, parameter, parameter_range,
        n_points=n_points, initial_state=initial_state,
    )


def compare_ode_methods(
    equations: list[str],
    variables: list[str],
    t_span: list[float],
    initial_state: list[float],
    *,
    methods: list[str] | None = None,
    t_eval: list[float] | None = None,
) -> dict[str, Any]:
    """Compare multiple ODE integration methods on the same system."""
    return _get_tool().compare_methods(
        equations, variables, t_span, initial_state,
        methods=methods, t_eval=t_eval,
    )


__all__ = [
    "DynamicalSystemsTool",
    "bifurcation_analysis",
    "compare_ode_methods",
    "find_equilibria",
    "jacobian_at_equilibrium",
    "linearize_system",
    "lyapunov_exponent",
    "nullclines",
    "phase_portrait",
    "stability_of_equilibrium",
]
