"""SciPy backend adapter for numerical scientific computation."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy import integrate, interpolate, linalg, optimize
from scipy.integrate import OdeResult
from scipy.optimize import OptimizeResult

from numerawis.models.errors import ModelValidationError


class ScipyEngine:
    """Backend adapter for SciPy numerical algorithms.

    This adapter exposes stable mathematical operations used by higher-level
    Numerawis tools without exposing SciPy directly through the MCP layer.
    """

    name = "scipy"

    def integrate_quad(
        self,
        function: Callable[[float], float],
        lower: float,
        upper: float,
        *,
        tolerance: float = 1e-10,
    ) -> tuple[float, float]:
        """Compute a one-dimensional definite integral.

        Parameters
        ----------
        function:
            Callable defining the integrand.
        lower:
            Lower integration limit.
        upper:
            Upper integration limit.
        tolerance:
            Absolute and relative integration tolerance.

        Returns
        -------
        tuple[float, float]
            Integral estimate and SciPy's estimated absolute error.

        Raises
        ------
        ModelValidationError
            If the tolerance is invalid or integration fails.
        """
        self._validate_tolerance(tolerance)

        try:
            value, error = integrate.quad(
                function,
                lower,
                upper,
                epsabs=tolerance,
                epsrel=tolerance,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ModelValidationError(
                "Numerical integration failed."
            ) from exc

        return float(value), float(error)

    def solve_ode(
        self,
        function: Callable[[float, np.ndarray], np.ndarray],
        time_span: tuple[float, float],
        initial_state: Sequence[float] | np.ndarray,
        *,
        evaluation_points: Sequence[float] | np.ndarray | None = None,
        method: str = "RK45",
        relative_tolerance: float = 1e-6,
        absolute_tolerance: float = 1e-9,
        max_step: float = np.inf,
        **options: Any,
    ) -> OdeResult:
        """Solve an initial-value ordinary differential equation.

        Parameters
        ----------
        function:
            Callable implementing ``dy/dt = f(t, y)``.
        time_span:
            Two-element tuple containing initial and final times.
        initial_state:
            Initial state vector.
        evaluation_points:
            Optional sorted time points at which the solution is evaluated.
        method:
            SciPy integration method, such as ``RK45`` or ``DOP853``.
        relative_tolerance:
            Relative integration tolerance.
        absolute_tolerance:
            Absolute integration tolerance.
        max_step:
            Maximum integration step.
        **options:
            Additional SciPy ``solve_ivp`` options.

        Returns
        -------
        scipy.integrate.OdeResult
            Numerical ODE solution.

        Raises
        ------
        ModelValidationError
            If the inputs are invalid or the solver fails.
        """
        self._validate_tolerance(relative_tolerance)
        self._validate_tolerance(absolute_tolerance)

        if len(time_span) != 2:
            raise ModelValidationError(
                "time_span must contain exactly two values."
            )

        t_start, t_end = map(float, time_span)

        if t_start == t_end:
            raise ModelValidationError(
                "ODE time span must have distinct endpoints."
            )

        state = np.asarray(initial_state, dtype=float)

        if state.ndim != 1:
            raise ModelValidationError(
                "initial_state must be a one-dimensional vector."
            )

        t_eval = None

        if evaluation_points is not None:
            t_eval = np.asarray(evaluation_points, dtype=float)

            if t_eval.ndim != 1:
                raise ModelValidationError(
                    "evaluation_points must be one-dimensional."
                )

            if np.any(np.diff(t_eval) == 0):
                raise ModelValidationError(
                    "evaluation_points must not contain duplicates."
                )

            increasing = t_end > t_start

            if increasing:
                valid_order = np.all(np.diff(t_eval) > 0)
            else:
                valid_order = np.all(np.diff(t_eval) < 0)

            if not valid_order:
                raise ModelValidationError(
                    "evaluation_points must be strictly monotonic."
                )

            if np.any(t_eval < min(t_start, t_end)) or np.any(
                t_eval > max(t_start, t_end)
            ):
                raise ModelValidationError(
                    "evaluation_points must lie within time_span."
                )

        try:
            result = integrate.solve_ivp(
                function,
                (t_start, t_end),
                state,
                method=method,
                t_eval=t_eval,
                rtol=relative_tolerance,
                atol=absolute_tolerance,
                max_step=max_step,
                **options,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ModelValidationError(
                "ODE solver could not be initialized."
            ) from exc

        if not result.success:
            raise ModelValidationError(
                f"ODE integration failed: {result.message}"
            )

        return result

    def root_scalar(
        self,
        function: Callable[[float], float],
        bracket: tuple[float, float],
        *,
        method: str = "brentq",
        tolerance: float = 1e-10,
    ) -> float:
        """Find a scalar root using a bracketed method.

        Parameters
        ----------
        function:
            Scalar function.
        bracket:
            Two endpoints bracketing the root.
        method:
            Root-finding method supported by SciPy.
        tolerance:
            Solver tolerance.

        Returns
        -------
        float
            Estimated root.
        """
        self._validate_tolerance(tolerance)

        if len(bracket) != 2:
            raise ModelValidationError(
                "bracket must contain exactly two values."
            )

        try:
            result = optimize.root_scalar(
                function,
                bracket=bracket,
                method=method,
                xtol=tolerance,
                rtol=max(tolerance, 4 * np.finfo(float).eps),
            )
        except (TypeError, ValueError) as exc:
            raise ModelValidationError(
                "Scalar root solver failed."
            ) from exc

        if not result.converged:
            raise ModelValidationError(
                "Scalar root solver did not converge."
            )

        return float(result.root)

    def minimize(
        self,
        function: Callable[[np.ndarray], float],
        initial_point: Sequence[float] | np.ndarray,
        *,
        method: str = "BFGS",
        bounds: Sequence[tuple[float | None, float | None]] | None = None,
        tolerance: float | None = None,
        **options: Any,
    ) -> OptimizeResult:
        """Minimize a scalar objective function.

        Parameters
        ----------
        function:
            Objective function accepting a vector.
        initial_point:
            Initial optimization point.
        method:
            SciPy optimization method.
        bounds:
            Optional parameter bounds.
        tolerance:
            Optional optimization tolerance.
        **options:
            Additional SciPy optimizer options.

        Returns
        -------
        scipy.optimize.OptimizeResult
            Optimization result.
        """
        point = np.asarray(initial_point, dtype=float)

        if point.ndim != 1:
            raise ModelValidationError(
                "initial_point must be one-dimensional."
            )

        try:
            result = optimize.minimize(
                function,
                point,
                method=method,
                bounds=bounds,
                tol=tolerance,
                options=options or None,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ModelValidationError(
                "Numerical optimization failed."
            ) from exc

        if not result.success:
            raise ModelValidationError(
                f"Optimization failed: {result.message}"
            )

        return result

    def least_squares(
        self,
        function: Callable[[np.ndarray], np.ndarray],
        initial_point: Sequence[float] | np.ndarray,
        *,
        bounds: tuple[
            Sequence[float] | float,
            Sequence[float] | float,
        ] = (-np.inf, np.inf),
        relative_tolerance: float = 1e-8,
        absolute_tolerance: float = 1e-8,
        step_tolerance: float = 1e-8,
        **options: Any,
    ) -> OptimizeResult:
        """Solve a nonlinear least-squares problem.

        Parameters
        ----------
        function:
            Residual function.
        initial_point:
            Initial parameter vector.
        bounds:
            Lower and upper parameter bounds.
        relative_tolerance:
            Cost-function tolerance.
        absolute_tolerance:
            Step-function tolerance.
        step_tolerance:
            Parameter-step tolerance.
        **options:
            Additional SciPy least-squares options.

        Returns
        -------
        scipy.optimize.OptimizeResult
            Least-squares result.
        """
        self._validate_tolerance(relative_tolerance)
        self._validate_tolerance(absolute_tolerance)
        self._validate_tolerance(step_tolerance)

        point = np.asarray(initial_point, dtype=float)

        if point.ndim != 1:
            raise ModelValidationError(
                "initial_point must be one-dimensional."
            )

        try:
            result = optimize.least_squares(
                function,
                point,
                bounds=bounds,
                ftol=relative_tolerance,
                xtol=absolute_tolerance,
                gtol=step_tolerance,
                **options,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ModelValidationError(
                "Least-squares optimization failed."
            ) from exc

        if not result.success:
            raise ModelValidationError(
                f"Least-squares optimization failed: {result.message}"
            )

        return result

    def linear_solve(
        self,
        matrix: Any,
        vector: Any,
    ) -> np.ndarray:
        """Solve a linear system using SciPy.

        Parameters
        ----------
        matrix:
            Square coefficient matrix.
        vector:
            Right-hand-side vector or matrix.

        Returns
        -------
        numpy.ndarray
            Solution.
        """
        coefficients = np.asarray(matrix)
        rhs = np.asarray(vector)

        if coefficients.ndim != 2:
            raise ModelValidationError(
                "Coefficient matrix must be two-dimensional."
            )

        if coefficients.shape[0] != coefficients.shape[1]:
            raise ModelValidationError(
                "Coefficient matrix must be square."
            )

        if rhs.ndim == 0:
            raise ModelValidationError(
                "Right-hand side must be an array or vector."
            )

        if rhs.shape[0] != coefficients.shape[0]:
            raise ModelValidationError(
                "Right-hand-side dimension does not match the matrix."
            )

        try:
            return np.asarray(
                linalg.solve(
                    coefficients,
                    rhs,
                )
            )
        except linalg.LinAlgError as exc:
            raise ModelValidationError(
                "Linear system could not be solved."
            ) from exc

    def eig(
        self,
        matrix: Any,
        *,
        hermitian: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute eigenvalues and eigenvectors.

        Parameters
        ----------
        matrix:
            Square matrix.
        hermitian:
            Whether the matrix is Hermitian/symmetric.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray]
            Eigenvalues and eigenvectors.
        """
        values = np.asarray(matrix)

        if values.ndim != 2 or values.shape[0] != values.shape[1]:
            raise ModelValidationError(
                "Eigenvalue computation requires a square matrix."
            )

        try:
            if hermitian:
                eigenvalues, eigenvectors = linalg.eigh(values)
            else:
                eigenvalues, eigenvectors = linalg.eig(values)
        except linalg.LinAlgError as exc:
            raise ModelValidationError(
                "Eigenvalue computation failed."
            ) from exc

        return np.asarray(eigenvalues), np.asarray(eigenvectors)

    def interpolate_linear(
        self,
        x: Sequence[float] | np.ndarray,
        y: Sequence[float] | np.ndarray,
        evaluation_points: Sequence[float] | np.ndarray,
        *,
        extrapolate: bool = False,
    ) -> np.ndarray:
        """Perform one-dimensional linear interpolation.

        Parameters
        ----------
        x:
            Known x coordinates.
        y:
            Known y values.
        evaluation_points:
            Points at which to interpolate.
        extrapolate:
            Whether values outside the input range are extrapolated.

        Returns
        -------
        numpy.ndarray
            Interpolated values.
        """
        x_values = np.asarray(x, dtype=float)
        y_values = np.asarray(y, dtype=float)
        points = np.asarray(evaluation_points, dtype=float)

        if x_values.ndim != 1 or y_values.ndim != 1:
            raise ModelValidationError(
                "x and y must be one-dimensional."
            )

        if x_values.size != y_values.size:
            raise ModelValidationError(
                "x and y must have the same number of elements."
            )

        if x_values.size < 2:
            raise ModelValidationError(
                "At least two interpolation points are required."
            )

        if np.any(np.diff(x_values) <= 0):
            raise ModelValidationError(
                "x values must be strictly increasing."
            )

        if extrapolate:
            fill_value: Any = "extrapolate"
        else:
            fill_value = np.nan

        interpolator = interpolate.interp1d(
            x_values,
            y_values,
            kind="linear",
            bounds_error=False,
            fill_value=fill_value,
        )

        return np.asarray(interpolator(points))

    def distribution(
        self,
        distribution: str,
    ) -> Any:
        """Return a SciPy continuous probability distribution.

        Parameters
        ----------
        distribution:
            Name of a distribution exposed by ``scipy.stats``.

        Returns
        -------
        Any
            Frozen or configurable SciPy distribution object.

        Raises
        ------
        ModelValidationError
            If the distribution does not exist.
        """
        from scipy import stats

        candidate = getattr(stats, distribution, None)

        if candidate is None:
            raise ModelValidationError(
                f"Unknown SciPy distribution: {distribution!r}."
            )

        return candidate

    @staticmethod
    def _validate_tolerance(tolerance: float) -> None:
        """Validate a numerical tolerance."""
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ModelValidationError(
                "Tolerance must be a finite positive number."
            )
