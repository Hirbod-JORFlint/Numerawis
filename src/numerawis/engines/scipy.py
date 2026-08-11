"""SciPy backend adapter for numerical scientific computation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy import integrate
from scipy import optimize
from scipy import stats

ArrayLike = Sequence[float] | np.ndarray
Objective = Callable[[np.ndarray], float]


class ScipyEngine:
    """Backend adapter for SciPy numerical computation.

    The engine exposes numerical algorithms through stable methods rather
    than exposing the SciPy namespace directly to higher application layers.
    """

    name = "scipy"

    # ------------------------------------------------------------------
    # Optimization
    # ------------------------------------------------------------------

    def minimize(
        self,
        objective: Objective,
        x0: ArrayLike,
        *,
        method: str | None = None,
        bounds: Sequence[tuple[float | None, float | None]] | None = None,
        constraints: Sequence[dict[str, Any]] = (),
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Minimize a scalar objective.

        Parameters
        ----------
        objective:
            Callable accepting a one-dimensional NumPy array and returning
            a scalar objective value.
        x0:
            Initial parameter vector.
        method:
            SciPy optimization method. If omitted, SciPy selects a suitable
            default.
        bounds:
            Optional lower and upper bounds for each variable.
        constraints:
            Optional SciPy constraint dictionaries.
        options:
            Optional optimizer-specific options.

        Returns
        -------
        dict[str, Any]
            Normalized optimization result.
        """
        initial = self._vector(x0)

        result = optimize.minimize(
            objective,
            initial,
            method=method,
            bounds=bounds,
            constraints=list(constraints),
            options=options,
        )

        return self._optimization_result(result)

    def minimize_scalar(
        self,
        objective: Callable[[float], float],
        *,
        bounds: tuple[float, float] | None = None,
        bracket: tuple[float, float] | tuple[float, float, float] | None = None,
        method: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Minimize a scalar one-dimensional objective.

        Parameters
        ----------
        objective:
            Callable accepting one scalar argument.
        bounds:
            Bounds for bounded minimization.
        bracket:
            Initial bracketing interval for suitable methods.
        method:
            SciPy scalar minimization method.
        options:
            Optional method-specific options.

        Returns
        -------
        dict[str, Any]
            Normalized optimization result.
        """
        if method == "bounded" and bounds is None:
            raise ValueError(
                "bounds are required for method='bounded'."
            )

        result = optimize.minimize_scalar(
            objective,
            bounds=bounds,
            bracket=bracket,
            method=method,
            options=options,
        )

        return {
            "success": bool(result.success),
            "message": str(result.message),
            "x": float(result.x),
            "fun": float(result.fun),
            "n_iterations": int(
                getattr(result, "nit", 0)
            ),
            "n_function_evaluations": int(
                getattr(result, "nfev", 0)
            ),
        }

    def differential_evolution(
        self,
        objective: Objective,
        bounds: Sequence[tuple[float, float]],
        *,
        seed: int | None = None,
        max_iterations: int = 1000,
        population_size: int = 15,
        tolerance: float = 0.01,
        polish: bool = True,
        workers: int = 1,
        updating: str = "immediate",
    ) -> dict[str, Any]:
        """Perform global optimization using differential evolution.

        Parameters
        ----------
        objective:
            Callable accepting a one-dimensional NumPy array.
        bounds:
            Finite lower and upper bounds for every variable.
        seed:
            Optional deterministic random seed.
        max_iterations:
            Maximum number of generations.
        population_size:
            Population multiplier.
        tolerance:
            Relative convergence tolerance.
        polish:
            Whether to perform local polishing after evolution.
        workers:
            Number of worker processes.
        updating:
            Population update strategy.

        Returns
        -------
        dict[str, Any]
            Normalized optimization result.
        """
        if max_iterations < 1:
            raise ValueError(
                "max_iterations must be at least 1."
            )

        if population_size < 1:
            raise ValueError(
                "population_size must be at least 1."
            )

        result = optimize.differential_evolution(
            objective,
            list(bounds),
            seed=seed,
            maxiter=max_iterations,
            popsize=population_size,
            tol=tolerance,
            polish=polish,
            workers=workers,
            updating=updating,
        )

        return self._optimization_result(result)

    def least_squares(
        self,
        residual: Callable[[np.ndarray], np.ndarray],
        x0: ArrayLike,
        *,
        bounds: tuple[ArrayLike, ArrayLike] | None = None,
        method: str = "trf",
        loss: str = "linear",
        max_nfev: int | None = None,
    ) -> dict[str, Any]:
        """Solve a nonlinear least-squares problem.

        Parameters
        ----------
        residual:
            Callable returning a residual vector.
        x0:
            Initial parameter vector.
        bounds:
            Optional lower and upper bounds.
        method:
            Least-squares algorithm.
        loss:
            Robust loss function.
        max_nfev:
            Maximum number of function evaluations.

        Returns
        -------
        dict[str, Any]
            Normalized least-squares result.
        """
        initial = self._vector(x0)

        normalized_bounds = (
            (-np.inf, np.inf)
            if bounds is None
            else (
                self._vector(bounds[0]),
                self._vector(bounds[1]),
            )
        )

        result = optimize.least_squares(
            residual,
            initial,
            bounds=normalized_bounds,
            method=method,
            loss=loss,
            max_nfev=max_nfev,
        )

        return {
            "success": bool(result.success),
            "message": str(result.message),
            "x": result.x.tolist(),
            "cost": float(result.cost),
            "optimality": float(result.optimality),
            "n_function_evaluations": int(result.nfev),
            "n_jacobian_evaluations": (
                int(result.njev)
                if result.njev is not None
                else None
            ),
            "residual": result.fun.tolist(),
            "status": int(result.status),
        }

    def linear_program(
        self,
        c: ArrayLike,
        *,
        inequality_matrix: ArrayLike | None = None,
        inequality_bounds: ArrayLike | None = None,
        equality_matrix: ArrayLike | None = None,
        equality_bounds: ArrayLike | None = None,
        bounds: Sequence[tuple[float | None, float | None]] | None = None,
        method: str = "highs",
    ) -> dict[str, Any]:
        """Solve a linear programming problem.

        The optimization problem is

        $$\min_x c^T x$$

        subject to optional linear equality and inequality constraints.
        """
        objective = self._vector(c)

        a_ub = (
            None
            if inequality_matrix is None
            else self._matrix(inequality_matrix)
        )
        b_ub = (
            None
            if inequality_bounds is None
            else self._vector(inequality_bounds)
        )
        a_eq = (
            None
            if equality_matrix is None
            else self._matrix(equality_matrix)
        )
        b_eq = (
            None
            if equality_bounds is None
            else self._vector(equality_bounds)
        )

        result = optimize.linprog(
            objective,
            A_ub=a_ub,
            b_ub=b_ub,
            A_eq=a_eq,
            b_eq=b_eq,
            bounds=bounds,
            method=method,
        )

        return {
            "success": bool(result.success),
            "status": int(result.status),
            "message": str(result.message),
            "objective_value": (
                float(result.fun)
                if result.fun is not None
                else None
            ),
            "x": (
                result.x.tolist()
                if result.x is not None
                else None
            ),
            "nit": (
                int(result.nit)
                if result.nit is not None
                else None
            ),
        }

    # ------------------------------------------------------------------
    # Root finding
    # ------------------------------------------------------------------

    def root_scalar(
        self,
        function: Callable[[float], float],
        *,
        bracket: tuple[float, float] | None = None,
        x0: float | None = None,
        x1: float | None = None,
        method: str | None = None,
        xtol: float = 1e-12,
        rtol: float | None = None,
        max_iterations: int = 100,
    ) -> dict[str, Any]:
        """Find a scalar root."""
        if bracket is None and x0 is None:
            raise ValueError(
                "Either bracket or x0 must be supplied."
            )

        kwargs: dict[str, Any] = {
            "method": method,
            "xtol": xtol,
            "maxiter": max_iterations,
        }

        if rtol is not None:
            kwargs["rtol"] = rtol

        if bracket is not None:
            kwargs["bracket"] = bracket

        if x0 is not None:
            kwargs["x0"] = x0

        if x1 is not None:
            kwargs["x1"] = x1

        result = optimize.root_scalar(
            function,
            **kwargs,
        )

        return {
            "converged": bool(result.converged),
            "root": float(result.root),
            "iterations": (
                int(result.iterations)
                if result.iterations is not None
                else None
            ),
            "function_calls": (
                int(result.function_calls)
                if result.function_calls is not None
                else None
            ),
            "flag": str(result.flag),
        }

    # ------------------------------------------------------------------
    # Numerical integration
    # ------------------------------------------------------------------

    def quad(
        self,
        function: Callable[[float], float],
        lower: float,
        upper: float,
        *,
        tolerance: float = 1.49e-8,
        max_subintervals: int = 50,
    ) -> dict[str, Any]:
        """Compute a one-dimensional definite integral."""
        result, error = integrate.quad(
            function,
            lower,
            upper,
            epsabs=tolerance,
            epsrel=tolerance,
            limit=max_subintervals,
        )

        return {
            "value": float(result),
            "error_estimate": float(error),
        }

    def cumulative_trapezoid(
        self,
        y: ArrayLike,
        x: ArrayLike | None = None,
        *,
        initial: float | None = None,
    ) -> list[float]:
        """Compute a cumulative trapezoidal integral."""
        y_array = self._vector(y)

        x_array = (
            None
            if x is None
            else self._vector(x)
        )

        result = integrate.cumulative_trapezoid(
            y_array,
            x=x_array,
            initial=initial,
        )

        return result.tolist()

    # ------------------------------------------------------------------
    # Probability distributions
    # ------------------------------------------------------------------

    def distribution_pdf(
        self,
        distribution: str,
        values: ArrayLike,
        parameters: dict[str, float] | None = None,
    ) -> list[float]:
        """Evaluate a SciPy continuous distribution PDF."""
        dist = self._distribution(
            distribution,
            parameters or {},
        )

        result = dist.pdf(
            self._vector(values)
        )

        return np.asarray(result, dtype=float).tolist()

    def distribution_cdf(
        self,
        distribution: str,
        values: ArrayLike,
        parameters: dict[str, float] | None = None,
    ) -> list[float]:
        """Evaluate a SciPy continuous distribution CDF."""
        dist = self._distribution(
            distribution,
            parameters or {},
        )

        result = dist.cdf(
            self._vector(values)
        )

        return np.asarray(result, dtype=float).tolist()

    def distribution_ppf(
        self,
        distribution: str,
        probabilities: ArrayLike,
        parameters: dict[str, float] | None = None,
    ) -> list[float]:
        """Evaluate a SciPy continuous distribution PPF."""
        dist = self._distribution(
            distribution,
            parameters or {},
        )

        result = dist.ppf(
            self._vector(probabilities)
        )

        return np.asarray(result, dtype=float).tolist()

    def distribution_stats(
        self,
        distribution: str,
        parameters: dict[str, float] | None = None,
    ) -> dict[str, float | None]:
        """Return distribution moments."""
        dist = self._distribution(
            distribution,
            parameters or {},
        )

        mean, variance, skewness, kurtosis = dist.stats(
            moments="mvsk"
        )

        return {
            "mean": self._scalar_or_none(mean),
            "variance": self._scalar_or_none(variance),
            "skewness": self._scalar_or_none(skewness),
            "kurtosis": self._scalar_or_none(kurtosis),
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _vector(values: ArrayLike) -> np.ndarray:
        """Normalize one-dimensional numerical input."""
        array = np.asarray(
            values,
            dtype=float,
        )

        if array.ndim != 1:
            raise ValueError(
                "Expected a one-dimensional numerical sequence."
            )

        if array.size == 0:
            raise ValueError(
                "Numerical sequences cannot be empty."
            )

        if not np.all(np.isfinite(array)):
            raise ValueError(
                "Numerical values must be finite."
            )

        return array

    @staticmethod
    def _matrix(values: ArrayLike) -> np.ndarray:
        """Normalize two-dimensional numerical input."""
        array = np.asarray(
            values,
            dtype=float,
        )

        if array.ndim != 2:
            raise ValueError(
                "Expected a two-dimensional numerical matrix."
            )

        if array.size == 0:
            raise ValueError(
                "Numerical matrices cannot be empty."
            )

        if not np.all(np.isfinite(array)):
            raise ValueError(
                "Numerical matrix values must be finite."
            )

        return array

    @staticmethod
    def _optimization_result(result: Any) -> dict[str, Any]:
        """Normalize a SciPy optimization result."""
        x = getattr(result, "x", None)
        fun = getattr(result, "fun", None)

        return {
            "success": bool(result.success),
            "message": str(result.message),
            "x": (
                np.asarray(x, dtype=float).tolist()
                if x is not None
                else None
            ),
            "objective_value": (
                float(fun)
                if fun is not None
                else None
            ),
            "n_iterations": (
                int(result.nit)
                if getattr(result, "nit", None) is not None
                else None
            ),
            "n_function_evaluations": (
                int(result.nfev)
                if getattr(result, "nfev", None) is not None
                else None
            ),
            "status": (
                int(result.status)
                if getattr(result, "status", None) is not None
                else None
            ),
        }

    @staticmethod
    def _distribution(
        name: str,
        parameters: dict[str, float],
    ) -> Any:
        """Resolve a supported SciPy continuous distribution."""
        normalized_name = name.strip().lower()

        allowed = {
            "normal": stats.norm,
            "norm": stats.norm,
            "uniform": stats.uniform,
            "exponential": stats.expon,
            "expon": stats.expon,
            "gamma": stats.gamma,
            "beta": stats.beta,
            "lognormal": stats.lognorm,
            "lognorm": stats.lognorm,
            "weibull": stats.weibull_min,
            "weibull_min": stats.weibull_min,
            "student_t": stats.t,
            "t": stats.t,
            "chi_square": stats.chi2,
            "chi2": stats.chi2,
            "poisson": stats.poisson,
        }

        if normalized_name not in allowed:
            raise ValueError(
                f"Unsupported distribution {name!r}."
            )

        distribution = allowed[normalized_name]

        if normalized_name in {
            "normal",
            "norm",
        }:
            loc = parameters.get("loc", 0.0)
            scale = parameters.get("scale", 1.0)

            if scale <= 0:
                raise ValueError(
                    "Normal scale must be positive."
                )

            return distribution(
                loc=loc,
                scale=scale,
            )

        if normalized_name in {
            "uniform",
        }:
            loc = parameters.get("loc", 0.0)
            scale = parameters.get("scale", 1.0)

            if scale <= 0:
                raise ValueError(
                    "Uniform scale must be positive."
                )

            return distribution(
                loc=loc,
                scale=scale,
            )

        if normalized_name in {
            "exponential",
            "expon",
        }:
            scale = parameters.get("scale", 1.0)

            if scale <= 0:
                raise ValueError(
                    "Exponential scale must be positive."
                )

            return distribution(
                scale=scale
            )

        return distribution(**parameters)

    @staticmethod
    def _scalar_or_none(value: Any) -> float | None:
        """Convert a numerical scalar to Python float."""
        if value is None:
            return None

        numeric = float(value)

        if not np.isfinite(numeric):
            return None

        return numeric
