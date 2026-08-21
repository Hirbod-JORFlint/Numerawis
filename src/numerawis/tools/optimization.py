"""High-level numerical optimization operations for Numerawis."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from numerawis.engines.scipy import ScipyEngine
from numerawis.models.errors import ModelValidationError

Objective = Callable[[np.ndarray], float]
Residual = Callable[[np.ndarray], np.ndarray]


class OptimizationTool:
    """Reasoning-oriented interface for numerical optimization.

    The tool deliberately exposes optimization concepts such as local
    minimization, bounded global search, least-squares fitting, root finding,
    and linear programming instead of exposing the SciPy API directly.
    """

    name = "optimization"

    def __init__(
        self,
        *,
        engine: ScipyEngine | None = None,
    ) -> None:
        """Initialize the optimization tool."""
        self.engine = engine or ScipyEngine()

    def minimize(
        self,
        objective: Objective,
        initial_guess: Sequence[float],
        *,
        method: str | None = None,
        bounds: Sequence[tuple[float | None, float | None]] | None = None,
        constraints: Sequence[dict[str, Any]] = (),
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Find a local minimum of a multivariate objective.

        Parameters
        ----------
        objective:
            Objective function.
        initial_guess:
            Initial parameter vector.
        method:
            Optional SciPy optimization method.
        bounds:
            Optional parameter bounds.
        constraints:
            Optional constraints.
        options:
            Optional optimizer options.

        Returns
        -------
        dict[str, Any]
            Structured optimization result.
        """
        initial = self._validate_initial_guess(
            initial_guess
        )

        normalized_bounds = self._validate_bounds(
            bounds,
            len(initial),
        )

        try:
            result = self.engine.minimize(
                objective,
                initial,
                method=method,
                bounds=normalized_bounds,
                constraints=constraints,
                options=options,
            )
        except (ValueError, TypeError, RuntimeError) as exc:
            raise ModelValidationError(
                f"Optimization failed: {exc}"
            ) from exc

        return self._result(
            result=result,
            method=(
                method
                if method is not None
                else "scipy.optimize.minimize"
            ),
            assumptions=[
                "The returned point is a numerical optimizer result.",
                "Global optimality is not guaranteed by local minimization.",
            ],
            verification={
                "numerical": True,
                "converged": result["success"],
            },
        )

    def optimize(
        self,
        objective: Objective,
        initial_guess: Sequence[float],
        *,
        method: str | None = None,
        bounds: Sequence[tuple[float | None, float | None]] | None = None,
        constraints: Sequence[dict[str, Any]] = (),
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Optimize an objective function.

        This is the canonical optimization entry point. It dispatches to the
        local minimizer, which is the standard numerical optimization
        workflow.

        Parameters
        ----------
        objective:
            Objective function to minimize.
        initial_guess:
            Initial parameter vector.
        method:
            Optional SciPy optimization method.
        bounds:
            Optional parameter bounds.
        constraints:
            Optional constraints.
        options:
            Optional optimizer options.

        Returns
        -------
        dict[str, Any]
            Structured optimization result.
        """
        return self.minimize(
            objective,
            initial_guess,
            method=method,
            bounds=bounds,
            constraints=constraints,
            options=options,
        )

    def minimize_scalar(
        self,
        objective: Callable[[float], float],
        *,
        bounds: tuple[float, float] | None = None,
        bracket: tuple[float, float] | tuple[float, float, float] | None = None,
        method: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Minimize a one-dimensional scalar objective."""
        if method == "bounded" and bounds is None:
            raise ModelValidationError(
                "bounds are required for bounded scalar optimization."
            )

        if bounds is not None:
            lower, upper = bounds

            if not np.isfinite(lower) or not np.isfinite(upper):
                raise ModelValidationError(
                    "Scalar optimization bounds must be finite."
                )

            if lower >= upper:
                raise ModelValidationError(
                    "Scalar optimization requires lower < upper."
                )

        try:
            result = self.engine.minimize_scalar(
                objective,
                bounds=bounds,
                bracket=bracket,
                method=method,
                options=options,
            )
        except (ValueError, TypeError, RuntimeError) as exc:
            raise ModelValidationError(
                f"Scalar optimization failed: {exc}"
            ) from exc

        return self._result(
            result=result,
            method=(
                method
                if method is not None
                else "scipy.optimize.minimize_scalar"
            ),
            assumptions=[
                "The objective is treated as a scalar-valued function.",
                "Global optimality depends on the selected method and objective."
            ],
            verification={
                "numerical": True,
                "converged": result["success"],
            },
        )

    def global_minimize(
        self,
        objective: Objective,
        bounds: Sequence[tuple[float, float]],
        *,
        seed: int | None = None,
        max_iterations: int = 1000,
        population_size: int = 15,
        tolerance: float = 0.01,
        polish: bool = True,
    ) -> dict[str, Any]:
        """Perform bounded global optimization.

        Differential evolution is used because it does not require gradient
        information and can search non-convex objective landscapes.
        """
        normalized_bounds = self._validate_finite_bounds(
            bounds
        )

        if max_iterations < 1:
            raise ModelValidationError(
                "max_iterations must be at least 1."
            )

        if population_size < 1:
            raise ModelValidationError(
                "population_size must be at least 1."
            )

        if tolerance < 0:
            raise ModelValidationError(
                "tolerance must be non-negative."
            )

        try:
            result = self.engine.differential_evolution(
                objective,
                normalized_bounds,
                seed=seed,
                max_iterations=max_iterations,
                population_size=population_size,
                tolerance=tolerance,
                polish=polish,
            )
        except (ValueError, TypeError, RuntimeError) as exc:
            raise ModelValidationError(
                f"Global optimization failed: {exc}"
            ) from exc

        return self._result(
            result=result,
            method="scipy.optimize.differential_evolution",
            assumptions=[
                "The objective is bounded over the supplied search region.",
                "The result is numerical and does not constitute a formal "
                "proof of global optimality.",
            ],
            verification={
                "numerical": True,
                "converged": result["success"],
                "global_search": True,
            },
        )

    def least_squares(
        self,
        residual: Residual,
        initial_guess: Sequence[float],
        *,
        bounds: tuple[Sequence[float], Sequence[float]] | None = None,
        method: str = "trf",
        loss: str = "linear",
        max_function_evaluations: int | None = None,
    ) -> dict[str, Any]:
        """Fit parameters by nonlinear least squares."""
        initial = self._validate_initial_guess(
            initial_guess
        )

        normalized_bounds = None

        if bounds is not None:
            if len(bounds) != 2:
                raise ModelValidationError(
                    "bounds must contain lower and upper vectors."
                )

            lower = np.asarray(
                bounds[0],
                dtype=float,
            )
            upper = np.asarray(
                bounds[1],
                dtype=float,
            )

            if lower.shape != initial.shape:
                raise ModelValidationError(
                    "Lower bounds must match initial_guess dimensions."
                )

            if upper.shape != initial.shape:
                raise ModelValidationError(
                    "Upper bounds must match initial_guess dimensions."
                )

            if np.any(lower > upper):
                raise ModelValidationError(
                    "Every lower bound must be <= its upper bound."
                )

            normalized_bounds = (
                lower.tolist(),
                upper.tolist(),
            )

        try:
            result = self.engine.least_squares(
                residual,
                initial,
                bounds=normalized_bounds,
                method=method,
                loss=loss,
                max_nfev=max_function_evaluations,
            )
        except (ValueError, TypeError, RuntimeError) as exc:
            raise ModelValidationError(
                f"Least-squares optimization failed: {exc}"
            ) from exc

        return self._result(
            result=result,
            method="scipy.optimize.least_squares",
            assumptions=[
                "Residuals are numerical functions of the parameter vector.",
                "The reported solution is local unless additional global "
                "structure is known.",
            ],
            verification={
                "numerical": True,
                "converged": result["success"],
            },
        )

    def linear_program(
        self,
        objective: Sequence[float],
        *,
        inequality_matrix: Sequence[Sequence[float]] | None = None,
        inequality_bounds: Sequence[float] | None = None,
        equality_matrix: Sequence[Sequence[float]] | None = None,
        equality_bounds: Sequence[float] | None = None,
        bounds: Sequence[tuple[float | None, float | None]] | None = None,
    ) -> dict[str, Any]:
        """Solve a linear programming problem.

        The objective is

        $$\\min_x c^T x$$

        subject to optional linear equality and inequality constraints.
        """
        objective_array = self._validate_initial_guess(
            objective
        )

        if (
            inequality_matrix is None
        ) != (
            inequality_bounds is None
        ):
            raise ModelValidationError(
                "inequality_matrix and inequality_bounds must be supplied "
                "together."
            )

        if (
            equality_matrix is None
        ) != (
            equality_bounds is None
        ):
            raise ModelValidationError(
                "equality_matrix and equality_bounds must be supplied "
                "together."
            )

        normalized_bounds = self._validate_bounds(
            bounds,
            len(objective_array),
        )

        try:
            result = self.engine.linear_program(
                objective_array,
                inequality_matrix=inequality_matrix,
                inequality_bounds=inequality_bounds,
                equality_matrix=equality_matrix,
                equality_bounds=equality_bounds,
                bounds=normalized_bounds,
            )
        except (ValueError, TypeError, RuntimeError) as exc:
            raise ModelValidationError(
                f"Linear programming failed: {exc}"
            ) from exc

        return self._result(
            result=result,
            method="scipy.optimize.linprog",
            assumptions=[
                "The supplied objective and constraints are linear.",
                "The returned solution is numerical.",
            ],
            verification={
                "numerical": True,
                "feasible": result["success"],
            },
        )

    def root(
        self,
        function: Callable[[float], float],
        *,
        bracket: tuple[float, float] | None = None,
        initial_guess: float | None = None,
        second_initial_guess: float | None = None,
        method: str | None = None,
        tolerance: float = 1e-12,
        max_iterations: int = 100,
    ) -> dict[str, Any]:
        """Find a scalar root numerically."""
        if bracket is None and initial_guess is None:
            raise ModelValidationError(
                "Either bracket or initial_guess must be supplied."
            )

        if tolerance <= 0:
            raise ModelValidationError(
                "tolerance must be positive."
            )

        if max_iterations < 1:
            raise ModelValidationError(
                "max_iterations must be at least 1."
            )

        try:
            result = self.engine.root_scalar(
                function,
                bracket=bracket,
                x0=initial_guess,
                x1=second_initial_guess,
                method=method,
                xtol=tolerance,
                max_iterations=max_iterations,
            )
        except (ValueError, TypeError, RuntimeError) as exc:
            raise ModelValidationError(
                f"Root finding failed: {exc}"
            ) from exc

        return self._result(
            result=result,
            method=(
                method
                if method is not None
                else "scipy.optimize.root_scalar"
            ),
            assumptions=[
                "The root is numerical.",
                "Convergence depends on the initial bracket or guesses.",
            ],
            verification={
                "numerical": True,
                "converged": result["converged"],
            },
        )

    def grid_search(
        self,
        objective: Objective,
        bounds: Sequence[tuple[float, float]],
        *,
        points_per_dimension: int = 25,
    ) -> dict[str, Any]:
        """Perform a deterministic coarse grid search.

        This method is intentionally simple and transparent. It is useful
        for diagnostics and for independently checking an optimizer's
        reported solution on low-dimensional problems.
        """
        normalized_bounds = self._validate_finite_bounds(
            bounds
        )

        if points_per_dimension < 2:
            raise ModelValidationError(
                "points_per_dimension must be at least 2."
            )

        if len(normalized_bounds) > 5:
            raise ModelValidationError(
                "grid_search is limited to five dimensions."
            )

        axes = [
            np.linspace(
                lower,
                upper,
                points_per_dimension,
            )
            for lower, upper in normalized_bounds
        ]

        best_x: np.ndarray | None = None
        best_value = float("inf")
        evaluations = 0

        for point in self._cartesian_product(axes):
            value = float(
                objective(point)
            )

            if not np.isfinite(value):
                continue

            evaluations += 1

            if value < best_value:
                best_value = value
                best_x = point.copy()

        if best_x is None:
            raise ModelValidationError(
                "Objective returned no finite values on the search grid."
            )

        return self._result(
            result={
                "x": best_x.tolist(),
                "objective_value": best_value,
                "evaluations": evaluations,
                "points_per_dimension": points_per_dimension,
            },
            method="deterministic.grid_search",
            assumptions=[
                "The search is restricted to the supplied finite grid.",
                "Grid search does not certify continuous global optimality.",
            ],
            verification={
                "numerical": True,
                "deterministic": True,
            },
        )

    # ------------------------------------------------------------------
    # Discrete and Mixed-Integer Optimization (Section 26)
    # ------------------------------------------------------------------

    def integer_programming(
        self,
        objective: Sequence[float],
        *,
        inequality_matrix: Sequence[Sequence[float]] | None = None,
        inequality_bounds: Sequence[float] | None = None,
        equality_matrix: Sequence[Sequence[float]] | None = None,
        equality_bounds: Sequence[float] | None = None,
        bounds: Sequence[tuple[float | None, float | None]] | None = None,
    ) -> dict[str, Any]:
        """Solve an all-integer linear program.

        Minimizes ``c^T x`` subject to linear constraints, with all
        decision variables required to be integers.
        """
        from scipy.optimize import milp, LinearConstraint

        c = self._validate_initial_guess(objective)
        n = len(c)

        if (
            inequality_matrix is None
        ) != (
            inequality_bounds is None
        ):
            raise ModelValidationError(
                "inequality_matrix and inequality_bounds must be supplied "
                "together."
            )

        if (
            equality_matrix is None
        ) != (
            equality_bounds is None
        ):
            raise ModelValidationError(
                "equality_matrix and equality_bounds must be supplied "
                "together."
            )

        constraints_list: list[LinearConstraint] = []

        if inequality_matrix is not None and inequality_bounds is not None:
            a_ub = np.array(
                [[float(v) for v in row] for row in inequality_matrix],
                dtype=float,
            )
            b_ub = np.asarray(inequality_bounds, dtype=float)
            constraints_list.append(
                LinearConstraint(a_ub, -np.inf, b_ub)
            )

        if equality_matrix is not None and equality_bounds is not None:
            a_eq = np.array(
                [[float(v) for v in row] for row in equality_matrix],
                dtype=float,
            )
            b_eq = np.asarray(equality_bounds, dtype=float)
            constraints_list.append(
                LinearConstraint(a_eq, b_eq, b_eq)
            )

        if bounds is not None:
            if len(bounds) != n:
                raise ModelValidationError(
                    "The number of bounds must match the objective dimension."
                )
            lower = np.array(
                [float(lo) if lo is not None else -np.inf for lo, _ in bounds],
                dtype=float,
            )
            upper = np.array(
                [float(hi) if hi is not None else np.inf for _, hi in bounds],
                dtype=float,
            )
            constraints_list.append(
                LinearConstraint(np.eye(n), lower, upper)
            )

        integrality = np.ones(n, dtype=int)

        try:
            result = milp(
                c=c,
                constraints=constraints_list,
                integrality=integrality,
            )
        except (ValueError, TypeError, RuntimeError) as exc:
            raise ModelValidationError(
                f"Integer programming failed: {exc}"
            ) from exc

        success = bool(result.success)
        x_opt = result.x.tolist() if result.x is not None else None

        return self._result(
            result={
                "x": x_opt,
                "objective_value": float(result.fun) if result.fun is not None else None,
                "success": success,
                "message": str(result.message),
                "status": int(result.status),
            },
            method="scipy.optimize.milp",
            assumptions=[
                "All decision variables are required to be integers.",
                "The objective and constraints are linear.",
                "The solver uses a branch-and-bound approach.",
            ],
            verification={
                "numerical": True,
                "feasible": success,
            },
        )

    def mixed_integer_programming(
        self,
        objective: Sequence[float],
        *,
        integer_variables: Sequence[int] | None = None,
        inequality_matrix: Sequence[Sequence[float]] | None = None,
        inequality_bounds: Sequence[float] | None = None,
        equality_matrix: Sequence[Sequence[float]] | None = None,
        equality_bounds: Sequence[float] | None = None,
        bounds: Sequence[tuple[float | None, float | None]] | None = None,
    ) -> dict[str, Any]:
        """Solve a mixed-integer linear program.

        Minimizes ``c^T x`` with selected variables constrained to be
        integers. By default all variables are integer; supply
        ``integer_variables`` indices to restrict integrality.
        """
        from scipy.optimize import milp, LinearConstraint

        c = self._validate_initial_guess(objective)
        n = len(c)

        if integer_variables is None:
            integrality = np.ones(n, dtype=int)
        else:
            integrality = np.zeros(n, dtype=int)
            for idx in integer_variables:
                if not (0 <= idx < n):
                    raise ModelValidationError(
                        f"Integer variable index {idx} is out of range "
                        f"[0, {n - 1}]."
                    )
                integrality[idx] = 1

        if (
            inequality_matrix is None
        ) != (
            inequality_bounds is None
        ):
            raise ModelValidationError(
                "inequality_matrix and inequality_bounds must be supplied "
                "together."
            )

        if (
            equality_matrix is None
        ) != (
            equality_bounds is None
        ):
            raise ModelValidationError(
                "equality_matrix and equality_bounds must be supplied "
                "together."
            )

        constraints_list: list[LinearConstraint] = []

        if inequality_matrix is not None and inequality_bounds is not None:
            a_ub = np.array(
                [[float(v) for v in row] for row in inequality_matrix],
                dtype=float,
            )
            b_ub = np.asarray(inequality_bounds, dtype=float)
            constraints_list.append(
                LinearConstraint(a_ub, -np.inf, b_ub)
            )

        if equality_matrix is not None and equality_bounds is not None:
            a_eq = np.array(
                [[float(v) for v in row] for row in equality_matrix],
                dtype=float,
            )
            b_eq = np.asarray(equality_bounds, dtype=float)
            constraints_list.append(
                LinearConstraint(a_eq, b_eq, b_eq)
            )

        if bounds is not None:
            if len(bounds) != n:
                raise ModelValidationError(
                    "The number of bounds must match the objective dimension."
                )
            lower = np.array(
                [float(lo) if lo is not None else -np.inf for lo, _ in bounds],
                dtype=float,
            )
            upper = np.array(
                [float(hi) if hi is not None else np.inf for _, hi in bounds],
                dtype=float,
            )
            constraints_list.append(
                LinearConstraint(np.eye(n), lower, upper)
            )

        try:
            result = milp(
                c=c,
                constraints=constraints_list,
                integrality=integrality,
            )
        except (ValueError, TypeError, RuntimeError) as exc:
            raise ModelValidationError(
                f"Mixed-integer programming failed: {exc}"
            ) from exc

        success = bool(result.success)
        x_opt = result.x.tolist() if result.x is not None else None

        return self._result(
            result={
                "x": x_opt,
                "objective_value": float(result.fun) if result.fun is not None else None,
                "success": success,
                "message": str(result.message),
                "status": int(result.status),
                "integer_variables": list(integer_variables) if integer_variables is not None else list(range(n)),
            },
            method="scipy.optimize.milp",
            assumptions=[
                "Selected variables are constrained to be integers.",
                "The objective and constraints are linear.",
                "The solver uses a branch-and-bound approach.",
            ],
            verification={
                "numerical": True,
                "feasible": success,
            },
        )

    @staticmethod
    def _validate_initial_guess(
        values: Sequence[float],
    ) -> np.ndarray:
        """Validate an optimization parameter vector."""
        array = np.asarray(
            values,
            dtype=float,
        )

        if array.ndim != 1:
            raise ModelValidationError(
                "The parameter vector must be one-dimensional."
            )

        if array.size == 0:
            raise ModelValidationError(
                "The parameter vector cannot be empty."
            )

        if not np.all(np.isfinite(array)):
            raise ModelValidationError(
                "The parameter vector must contain finite values."
            )

        return array

    @staticmethod
    def _validate_bounds(
        bounds: Sequence[tuple[float | None, float | None]] | None,
        dimension: int,
    ) -> list[tuple[float | None, float | None]] | None:
        """Validate optional optimizer bounds."""
        if bounds is None:
            return None

        if len(bounds) != dimension:
            raise ModelValidationError(
                "The number of bounds must match the parameter dimension."
            )

        normalized: list[
            tuple[float | None, float | None]
        ] = []

        for lower, upper in bounds:
            if lower is not None and not np.isfinite(lower):
                raise ModelValidationError(
                    "Finite lower bounds are required when specified."
                )

            if upper is not None and not np.isfinite(upper):
                raise ModelValidationError(
                    "Finite upper bounds are required when specified."
                )

            if (
                lower is not None
                and upper is not None
                and lower > upper
            ):
                raise ModelValidationError(
                    "Every lower bound must be <= its upper bound."
                )

            normalized.append(
                (lower, upper)
            )

        return normalized

    @staticmethod
    def _validate_finite_bounds(
        bounds: Sequence[tuple[float, float]],
    ) -> list[tuple[float, float]]:
        """Validate finite global-search bounds."""
        if not bounds:
            raise ModelValidationError(
                "At least one search bound is required."
            )

        normalized: list[tuple[float, float]] = []

        for lower, upper in bounds:
            if not np.isfinite(lower) or not np.isfinite(upper):
                raise ModelValidationError(
                    "Global-search bounds must be finite."
                )

            if lower >= upper:
                raise ModelValidationError(
                    "Every global-search bound must satisfy lower < upper."
                )

            normalized.append(
                (float(lower), float(upper))
            )

        return normalized

    @staticmethod
    def _cartesian_product(
        axes: Sequence[np.ndarray],
    ) -> Sequence[np.ndarray]:
        """Generate points from a collection of one-dimensional axes."""
        if not axes:
            return []

        points: list[np.ndarray] = [
            np.asarray([value], dtype=float)
            for value in axes[0]
        ]

        for axis in axes[1:]:
            expanded: list[np.ndarray] = []

            for prefix in points:
                for value in axis:
                    expanded.append(
                        np.concatenate(
                            (
                                prefix,
                                np.asarray(
                                    [value],
                                    dtype=float,
                                ),
                            )
                        )
                    )

            points = expanded

        return points

    def constraint_optimization(
        self,
        objective: str,
        variables: Sequence[str],
        *,
        equalities: Sequence[str] | None = None,
        inequalities: Sequence[str] | None = None,
        bounds: Sequence[tuple[float | None, float | None]] | None = None,
        initial_guess: Sequence[float] | None = None,
        method: str | None = None,
    ) -> dict[str, Any]:
        """Minimize an expression subject to expression-based constraints.

        The objective and all constraints are given as mathematical
        expression strings in the declared variables. Equalities are
        interpreted as ``expr == 0`` (or ``lhs == rhs``), inequalities as
        ``expr >= 0`` (or ``lhs >= rhs``). Gradients are derived
        symbolically, and constraint residuals at the returned point are
        reported as verification evidence.
        """
        import sympy as sp
        from sympy.utilities.lambdify import lambdify

        from numerawis.parsing.expressions import parse_expression

        if not variables:
            raise ModelValidationError(
                "At least one variable must be declared."
            )

        names: list[str] = []
        for name in variables:
            if not isinstance(name, str) or not name.strip():
                raise ModelValidationError(
                    "Variable names must be non-empty strings."
                )
            stripped = name.strip()
            if stripped in names:
                raise ModelValidationError(
                    f"Duplicate variable name: {stripped}."
                )
            names.append(stripped)

        symbols = [sp.Symbol(n, real=True) for n in names]
        symbol_map = dict(zip(names, symbols))

        def _parse_relation(text: str, kind: str) -> tuple[sp.Expr, str]:
            """Parse a constraint string into an expr that must be >= 0."""
            if not isinstance(text, str) or not text.strip():
                raise ModelValidationError(
                    f"{kind} constraint expressions must be non-empty "
                    "strings."
                )
            normalized = text.strip().replace("==", "=").replace("=>", ">=")
            for token in ("<=", "=<"):
                if token in normalized:
                    lhs_text, rhs_text = normalized.split(token, 1)
                    normalized = f"({rhs_text}) - ({lhs_text})"
                    break
            else:
                if ">=" in normalized:
                    lhs_text, rhs_text = normalized.split(">=", 1)
                    normalized = f"({lhs_text}) - ({rhs_text})"
                elif "=" in normalized:
                    parts = normalized.split("=")
                    if len(parts) != 2:
                        raise ModelValidationError(
                            f"Invalid {kind} constraint: {text!r}."
                        )
                    normalized = (
                        f"({parts[0]}) - ({parts[1]})"
                    )
            parsed = parse_expression(normalized, local_symbols=symbol_map)
            free = {
                str(s) for s in parsed.symbolic.free_symbols
            }
            undeclared = free - set(names)
            if undeclared:
                raise ModelValidationError(
                    f"{kind} constraint uses undeclared symbols: "
                    f"{sorted(undeclared)}."
                )
            return parsed.symbolic, text.strip()

        objective_parsed = parse_expression(objective, local_symbols=symbol_map)
        objective_free = {
            str(s) for s in objective_parsed.symbolic.free_symbols
        }
        undeclared = objective_free - set(names)
        if undeclared:
            raise ModelValidationError(
                f"Objective uses undeclared symbols: {sorted(undeclared)}."
            )

        equality_exprs = [
            _parse_relation(text, "equality")
            for text in (equalities or ())
        ]
        inequality_exprs = [
            _parse_relation(text, "inequality")
            for text in (inequalities or ())
        ]

        def _callable(expr: sp.Expr) -> Callable[[np.ndarray], float]:
            fn = lambdify(symbols, expr, modules="numpy")

            def wrapped(values: np.ndarray) -> float:
                result = fn(*np.asarray(values, dtype=float))
                array = np.asarray(result, dtype=float)
                if not np.all(np.isfinite(array)):
                    raise ValueError(
                        "Constraint or objective is not finite at the "
                        "trial point; the feasible region may require "
                        "real-valued expressions."
                    )
                return float(array)

            return wrapped

        def _gradient(expr: sp.Expr) -> Callable[[np.ndarray], np.ndarray]:
            grad_fn = lambdify(
                symbols,
                [sp.diff(expr, s) for s in symbols],
                modules="numpy",
            )

            def wrapped(values: np.ndarray) -> np.ndarray:
                result = grad_fn(*np.asarray(values, dtype=float))
                return np.asarray(result, dtype=float).reshape(len(names))

            return wrapped

        scipy_constraints: list[dict[str, Any]] = []
        for expr, original in equality_exprs:
            scipy_constraints.append({
                "type": "eq",
                "fun": _callable(expr),
                "jac": _gradient(expr),
            })
        for expr, original in inequality_exprs:
            scipy_constraints.append({
                "type": "ineq",
                "fun": _callable(expr),
                "jac": _gradient(expr),
            })

        normalized_bounds = self._validate_bounds(bounds, len(names))

        if initial_guess is not None:
            start = self._validate_initial_guess(initial_guess)
            if len(start) != len(names):
                raise ModelValidationError(
                    "The initial guess length must match the number of "
                    "variables."
                )
        else:
            start = np.array([
                float(np.clip(0.0, lo, hi))
                if lo is not None and hi is not None
                else 0.0
                for lo, hi in normalized_bounds
            ], dtype=float) if normalized_bounds is not None else np.zeros(
                len(names),
                dtype=float,
            )

        selected_method = method or (
            "SLSQP"
            if scipy_constraints
            else ("L-BFGS-B" if normalized_bounds else "BFGS")
        )

        try:
            engine_result = self.engine.minimize(
                _callable(objective_parsed.symbolic),
                start,
                method=selected_method,
                bounds=normalized_bounds or None,
                constraints=scipy_constraints,
            )
        except (ValueError, TypeError, RuntimeError) as exc:
            raise ModelValidationError(
                f"Constrained optimization failed: {exc}"
            ) from exc

        x_opt = engine_result.get("x")
        residuals: dict[str, float] = {}
        active: list[str] = []
        if x_opt is not None:
            point = np.asarray(x_opt, dtype=float)
            for expr, original in equality_exprs + inequality_exprs:
                value = _callable(expr)(point)
                residuals[original] = value
                if abs(value) <= 1e-6:
                    active.append(original)

        success = bool(engine_result.get("success", False))

        return self._result(
            result={
                "x": x_opt,
                "objective_value": engine_result.get("objective_value"),
                "success": success,
                "message": engine_result.get("message", ""),
                "status": engine_result.get("status"),
                "iterations": engine_result.get("n_iterations"),
                "function_evaluations": engine_result.get(
                    "n_function_evaluations"
                ),
                "constraint_residuals": residuals,
                "active_constraints": active,
                "variables": names,
            },
            method=f"scipy.optimize.minimize[{selected_method}]",
            assumptions=[
                "Inequality constraints are treated as non-strict (>= 0); "
                "strict inequalities cannot be enforced numerically.",
                "A local constrained minimum is reported; global optimality "
                "is not guaranteed.",
            ],
            warnings=(
                ["No constraints were supplied; the result is an "
                 "unconstrained local minimum."]
                if not scipy_constraints
                else None
            ),
            verification={
                "numerical": True,
                "converged": success,
                "constraint_residuals": residuals,
                "max_abs_constraint_residual": (
                    max((abs(v) for v in residuals.values()), default=0.0)
                ),
            },
        )

    def optimization_diagnostics(
        self,
        result: dict[str, Any],
    ) -> dict[str, Any]:
        """Extract and format diagnostics from an optimization result.

        Given a result dict from any optimization tool, this extracts
        convergence state, iterations, function evaluations, gradient norm,
        objective value, and termination reason.
        """
        res = result.get("result", result)

        converged = res.get("success", res.get("converged", False))
        objective_value = res.get("fun", res.get("objective_value", None))
        nfev = res.get("nfev", res.get("evaluations", None))
        niter = res.get("nit", res.get("iterations", None))
        status = res.get("status", None)
        message = res.get("message", "")
        x = res.get("x", None)

        grad = None
        if isinstance(res.get("jac"), np.ndarray):
            grad = float(np.linalg.norm(res["jac"]))
        elif "gradient" in res:
            grad = float(res["gradient"])

        warnings_list: list[str] = []
        if not converged:
            warnings_list.append(
                "The optimizer did not converge. Results may be unreliable."
            )
        if objective_value is not None and not np.isfinite(objective_value):
            warnings_list.append(
                "The objective value is non-finite."
            )

        return self._result(
            result={
                "converged": bool(converged),
                "objective_value": float(objective_value) if objective_value is not None else None,
                "function_evaluations": int(nfev) if nfev is not None else None,
                "iterations": int(niter) if niter is not None else None,
                "gradient_norm": grad,
                "status": status,
                "message": str(message),
                "x": list(x) if x is not None else None,
            },
            method="optimization_diagnostics",
            assumptions=[
                "Diagnostics are extracted from the result dict as-is.",
                "Non-convergence does not necessarily mean the result is wrong.",
            ],
            warnings=warnings_list,
            verification={"numerical": True},
        )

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
        """Construct the standard Numerawis result envelope."""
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


# ----------------------------------------------------------------------
# Public module-level interface
# ----------------------------------------------------------------------


_default_tool: OptimizationTool | None = None


def get_optimization_tool() -> OptimizationTool:
    """Return the lazily initialized default optimization tool."""
    global _default_tool

    if _default_tool is None:
        _default_tool = OptimizationTool()

    return _default_tool


def optimize(
    objective: Objective,
    initial_guess: Sequence[float],
    *,
    method: str | None = None,
    bounds: Sequence[tuple[float | None, float | None]] | None = None,
    constraints: Sequence[dict[str, Any]] = (),
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Optimize an objective function."""
    return get_optimization_tool().optimize(
        objective,
        initial_guess,
        method=method,
        bounds=bounds,
        constraints=constraints,
        options=options,
    )


def optimization_diagnostics(result: dict[str, Any]) -> dict[str, Any]:
    """Extract and format diagnostics from an optimization result."""
    return get_optimization_tool().optimization_diagnostics(result)


def integer_programming(
    objective: Sequence[float],
    **kwargs: Any,
) -> dict[str, Any]:
    """Solve an all-integer linear program."""
    return get_optimization_tool().integer_programming(objective, **kwargs)


def mixed_integer_programming(
    objective: Sequence[float],
    **kwargs: Any,
) -> dict[str, Any]:
    """Solve a mixed-integer linear program."""
    return get_optimization_tool().mixed_integer_programming(objective, **kwargs)


def constraint_optimization(
    objective: str,
    variables: list[str],
    **kwargs: Any,
) -> dict[str, Any]:
    """Minimize an expression subject to expression-based constraints."""
    return get_optimization_tool().constraint_optimization(
        objective,
        variables,
        **kwargs,
    )


__all__ = [
    "OptimizationTool",
    "constraint_optimization",
    "get_optimization_tool",
    "integer_programming",
    "mixed_integer_programming",
    "optimization_diagnostics",
    "optimize",
]
