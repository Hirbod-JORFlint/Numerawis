"""High-level numerical analysis tools for Numerawis.

This module provides reasoning-oriented numerical methods for approximation,
root finding, numerical differentiation and integration, interpolation,
conditioning, convergence, and stability analysis.

The public API intentionally exposes mathematical operations rather than
raw NumPy or SciPy functions.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import isfinite
from typing import Any

import numpy as np
from scipy import integrate as scipy_integrate
from scipy import interpolate as scipy_interpolate
from scipy import optimize as scipy_optimize

from numerawis.models.errors import ModelValidationError

ScalarFunction = Callable[[float], float]


class NumericalAnalysisTools:
    """High-level numerical analysis operations.

    The methods in this class are designed to return structured dictionaries
    compatible with the common Numerawis tool-result convention:

    ``status``, ``result``, ``method``, ``precision``,
    ``error_estimate``, ``assumptions``, ``warnings``, and ``verification``.
    """

    name = "numerical_analysis"

    # ------------------------------------------------------------------
    # Numerical differentiation
    # ------------------------------------------------------------------

    def differentiate(
        self,
        function: ScalarFunction,
        x: float,
        *,
        order: int = 1,
        step: float | None = None,
        method: str = "central",
    ) -> dict[str, Any]:
        """Approximate a derivative numerically.

        Parameters
        ----------
        function:
            Scalar-valued function.
        x:
            Evaluation point.
        order:
            Derivative order. Currently supported values are 1 and 2.
        step:
            Finite-difference step. If omitted, a scale-aware default is used.
        method:
            Difference scheme. Supported values are ``"forward"``,
            ``"backward"``, and ``"central"``.

        Returns
        -------
        dict
            Structured numerical result.
        """
        self._validate_function(function)
        self._validate_finite_scalar(x, "x")

        if order not in {1, 2}:
            raise ModelValidationError(
                "Only first and second derivatives are supported."
            )

        if method not in {
            "forward",
            "backward",
            "central",
        }:
            raise ModelValidationError(
                "method must be 'forward', 'backward', or 'central'."
            )

        h = (
            self._default_step(x)
            if step is None
            else self._validate_step(step)
        )

        try:
            if order == 1:
                value = self._first_derivative(
                    function,
                    x,
                    h,
                    method,
                )
            else:
                if method != "central":
                    raise ModelValidationError(
                        "Second derivatives require the central method."
                    )

                value = (
                    function(x + h)
                    - 2.0 * function(x)
                    + function(x - h)
                ) / (h * h)

            value = self._finite_result(
                value,
                "Derivative evaluation produced a non-finite result.",
            )
        except ModelValidationError:
            raise
        except Exception as exc:
            raise ModelValidationError(
                f"Numerical differentiation failed: {exc}"
            ) from exc

        return self._result(
            result=float(value),
            method=f"finite_difference_{method}",
            error_estimate=None,
            warnings=[
                "Finite-difference truncation and roundoff errors "
                "depend on the selected step size."
            ],
            verification={
                "finite": True,
                "method_validated": True,
            },
            assumptions=[
                "The function is sufficiently smooth near x."
            ],
        )

    def derivative_convergence(
        self,
        function: ScalarFunction,
        x: float,
        *,
        exact_derivative: float | None = None,
        steps: Sequence[float] | None = None,
        method: str = "central",
    ) -> dict[str, Any]:
        """Study finite-difference convergence as the step decreases.

        If ``exact_derivative`` is provided, absolute errors and an estimated
        convergence order are returned.
        """
        self._validate_function(function)
        self._validate_finite_scalar(x, "x")

        if method not in {
            "forward",
            "backward",
            "central",
        }:
            raise ModelValidationError(
                "method must be 'forward', 'backward', or 'central'."
            )

        if steps is None:
            steps = self._default_steps(x)

        normalized_steps = self._validate_steps(
            steps
        )

        values: list[float] = []

        for step in normalized_steps:
            value = self._first_derivative(
                function,
                x,
                step,
                method,
            )
            values.append(
                self._finite_result(
                    value,
                    "Derivative convergence produced a non-finite value.",
                )
            )

        errors: list[float | None]

        if exact_derivative is None:
            errors = [None] * len(values)
            estimated_order = None
        else:
            exact = self._validate_finite_scalar(
                exact_derivative,
                "exact_derivative",
            )

            errors = [
                abs(value - exact)
                for value in values
            ]

            estimated_order = self._estimate_convergence_order(
                normalized_steps,
                errors,
            )

        return self._result(
            result={
                "steps": normalized_steps,
                "values": values,
                "absolute_errors": errors,
                "estimated_order": estimated_order,
            },
            method=f"finite_difference_convergence_{method}",
            error_estimate=(
                None
                if exact_derivative is None
                else min(
                    error
                    for error in errors
                    if error is not None
                )
            ),
            warnings=[
                "Very small steps may be dominated by floating-point "
                "roundoff error."
            ],
            verification={
                "finite_values": all(
                    isfinite(value)
                    for value in values
                ),
                "convergence_order_estimated": (
                    estimated_order is not None
                ),
            },
            assumptions=[
                "The function is sufficiently smooth near x."
            ],
        )

    # ------------------------------------------------------------------
    # Numerical integration
    # ------------------------------------------------------------------

    def integrate(
        self,
        function: ScalarFunction,
        lower: float,
        upper: float,
        *,
        method: str = "adaptive",
        tolerance: float = 1e-10,
        max_subintervals: int = 1000,
    ) -> dict[str, Any]:
        """Numerically integrate a scalar function.

        Parameters
        ----------
        function:
            Scalar-valued integrand.
        lower:
            Lower integration bound.
        upper:
            Upper integration bound.
        method:
            ``"adaptive"`` for adaptive quadrature or ``"trapezoid"``
            for composite trapezoidal integration.
        tolerance:
            Absolute and relative tolerance for adaptive integration.
        max_subintervals:
            Maximum number of intervals for composite trapezoidal integration.
        """
        self._validate_function(function)

        a = self._validate_finite_scalar(
            lower,
            "lower",
        )
        b = self._validate_finite_scalar(
            upper,
            "upper",
        )

        if method not in {
            "adaptive",
            "trapezoid",
        }:
            raise ModelValidationError(
                "method must be 'adaptive' or 'trapezoid'."
            )

        if tolerance <= 0 or not isfinite(tolerance):
            raise ModelValidationError(
                "tolerance must be positive and finite."
            )

        if max_subintervals < 2:
            raise ModelValidationError(
                "max_subintervals must be at least 2."
            )

        if method == "adaptive":
            try:
                value, error = scipy_integrate.quad(
                    function,
                    a,
                    b,
                    epsabs=tolerance,
                    epsrel=tolerance,
                    limit=max_subintervals,
                )
            except Exception as exc:
                raise ModelValidationError(
                    f"Adaptive integration failed: {exc}"
                ) from exc

            value = self._finite_result(
                value,
                "Adaptive integration produced a non-finite result.",
            )

            error = self._finite_result(
                error,
                "Adaptive integration produced a non-finite error estimate.",
            )

            return self._result(
                result=float(value),
                method="scipy_adaptive_quadrature",
                precision="floating_point",
                error_estimate=float(error),
                warnings=[],
                verification={
                    "finite": True,
                    "quadrature_error_estimate": True,
                },
                assumptions=[
                    "The integrand is numerically evaluable on the "
                    "integration interval."
                ],
            )

        grid = np.linspace(
            a,
            b,
            max_subintervals + 1,
        )

        try:
            values = np.asarray(
                [function(float(point)) for point in grid],
                dtype=float,
            )
        except Exception as exc:
            raise ModelValidationError(
                f"Trapezoidal integration failed: {exc}"
            ) from exc

        if not np.all(np.isfinite(values)):
            raise ModelValidationError(
                "Function evaluation produced non-finite values."
            )

        value = np.trapezoid(
            values,
            grid,
        )

        return self._result(
            result=float(value),
            method="composite_trapezoid",
            error_estimate=None,
            warnings=[
                "No rigorous truncation-error bound is inferred without "
                "additional smoothness information."
            ],
            verification={
                "finite": True,
                "uniform_grid": True,
            },
            assumptions=[
                "The function is sufficiently smooth for trapezoidal approximation."
            ],
        )

    def compare_integration_methods(
        self,
        function: ScalarFunction,
        lower: float,
        upper: float,
        *,
        intervals: Sequence[int] = (16, 32, 64, 128),
        tolerance: float = 1e-10,
    ) -> dict[str, Any]:
        """Compare composite trapezoidal results with adaptive quadrature."""
        self._validate_function(function)

        adaptive = self.integrate(
            function,
            lower,
            upper,
            method="adaptive",
            tolerance=tolerance,
        )

        normalized_intervals = self._validate_positive_integers(
            intervals,
            "intervals",
            minimum=2,
        )

        trapezoid_results: list[dict[str, float]] = []

        reference = float(
            adaptive["result"]
        )

        for count in normalized_intervals:
            grid = np.linspace(
                lower,
                upper,
                count + 1,
            )

            values = np.asarray(
                [
                    function(float(point))
                    for point in grid
                ],
                dtype=float,
            )

            if not np.all(np.isfinite(values)):
                raise ModelValidationError(
                    "Function evaluation produced non-finite values."
                )

            approximation = float(
                np.trapezoid(
                    values,
                    grid,
                )
            )

            trapezoid_results.append(
                {
                    "intervals": count,
                    "value": approximation,
                    "absolute_error": abs(
                        approximation - reference
                    ),
                }
            )

        return self._result(
            result={
                "adaptive_reference": reference,
                "adaptive_error_estimate": adaptive[
                    "error_estimate"
                ],
                "trapezoid": trapezoid_results,
            },
            method="adaptive_vs_composite_trapezoid",
            error_estimate=adaptive[
                "error_estimate"
            ],
            warnings=[],
            verification={
                "adaptive_reference_available": True,
                "comparison_completed": True,
            },
            assumptions=[],
        )

    # ------------------------------------------------------------------
    # Root finding
    # ------------------------------------------------------------------

    def find_root(
        self,
        function: ScalarFunction,
        *,
        lower: float | None = None,
        upper: float | None = None,
        initial_guess: float | None = None,
        method: str = "brentq",
        tolerance: float = 1e-12,
        max_iterations: int = 100,
    ) -> dict[str, Any]:
        """Find a scalar root.

        Bracketing methods require ``lower`` and ``upper`` with opposite
        function signs. Newton's method requires ``initial_guess``.
        """
        self._validate_function(function)

        if tolerance <= 0 or not isfinite(tolerance):
            raise ModelValidationError(
                "tolerance must be positive and finite."
            )

        if max_iterations < 1:
            raise ModelValidationError(
                "max_iterations must be positive."
            )

        supported = {
            "brentq",
            "brenth",
            "bisect",
            "newton",
            "secant",
        }

        if method not in supported:
            raise ModelValidationError(
                f"Unsupported root-finding method '{method}'. "
                f"Supported methods: {', '.join(sorted(supported))}."
            )

        if method in {
            "brentq",
            "brenth",
            "bisect",
        }:
            if lower is None or upper is None:
                raise ModelValidationError(
                    f"{method} requires lower and upper bounds."
                )

            a = self._validate_finite_scalar(
                lower,
                "lower",
            )
            b = self._validate_finite_scalar(
                upper,
                "upper",
            )

            if a == b:
                raise ModelValidationError(
                    "Root bracket endpoints must be different."
                )

            try:
                fa = float(function(a))
                fb = float(function(b))
            except Exception as exc:
                raise ModelValidationError(
                    f"Root bracket evaluation failed: {exc}"
                ) from exc

            if not isfinite(fa) or not isfinite(fb):
                raise ModelValidationError(
                    "Function values at the bracket endpoints must be finite."
                )

            if fa == 0.0:
                root = a
            elif fb == 0.0:
                root = b
            elif fa * fb > 0.0:
                raise ModelValidationError(
                    "The supplied interval does not bracket a sign change."
                )
            else:
                solver = getattr(
                    scipy_optimize,
                    method,
                )

                try:
                    root = solver(
                        function,
                        a,
                        b,
                        xtol=tolerance,
                        rtol=max(
                            4.0 * np.finfo(float).eps,
                            tolerance,
                        ),
                        maxiter=max_iterations,
                    )
                except Exception as exc:
                    raise ModelValidationError(
                        f"Root finding failed: {exc}"
                    ) from exc

        else:
            if initial_guess is None:
                raise ModelValidationError(
                    f"{method} requires initial_guess."
                )

            x0 = self._validate_finite_scalar(
                initial_guess,
                "initial_guess",
            )

            try:
                if method == "secant":
                    if lower is not None:
                        x1 = self._validate_finite_scalar(
                            lower,
                            "lower",
                        )
                    elif upper is not None:
                        x1 = self._validate_finite_scalar(
                            upper,
                            "upper",
                        )
                    else:
                        x1 = x0 + max(
                            1e-6,
                            abs(x0) * 1e-4,
                        )

                    root = scipy_optimize.newton(
                        function,
                        x0,
                        x1=x1,
                        tol=tolerance,
                        maxiter=max_iterations,
                    )
                else:
                    root = scipy_optimize.newton(
                        function,
                        x0,
                        tol=tolerance,
                        maxiter=max_iterations,
                    )
            except Exception as exc:
                raise ModelValidationError(
                    f"Root finding failed: {exc}"
                ) from exc

        root = self._finite_result(
            root,
            "Root finder produced a non-finite result.",
        )

        residual = self._finite_result(
            function(root),
            "Root residual is non-finite.",
        )

        return self._result(
            result={
                "root": float(root),
                "residual": float(residual),
                "absolute_residual": abs(float(residual)),
            },
            method=f"scipy_{method}",
            error_estimate=abs(float(residual)),
            warnings=(
                []
                if abs(float(residual)) <= tolerance
                else [
                    "The final function residual exceeds the requested "
                    "tolerance."
                ]
            ),
            verification={
                "finite": True,
                "residual_within_tolerance": (
                    abs(float(residual)) <= tolerance
                ),
            },
            assumptions=[
                "The function evaluations required by the selected method "
                "are numerically stable."
            ],
        )

    def find_all_roots(
        self,
        function: ScalarFunction,
        lower: float,
        upper: float,
        *,
        n_points: int = 200,
        tolerance: float = 1e-12,
    ) -> dict[str, Any]:
        """Find all roots of a scalar function in a bracketed interval.

        Scans the interval for sign changes and refines each one using
        Brent's method.
        """
        self._validate_function(function)
        a = self._validate_finite_scalar(lower, "lower")
        b = self._validate_finite_scalar(upper, "upper")
        if a >= b:
            raise ModelValidationError("lower must be less than upper.")

        grid = np.linspace(a, b, n_points)
        try:
            values = np.asarray([function(float(x)) for x in grid], dtype=float)
        except Exception as exc:
            raise ModelValidationError(
                f"Function evaluation failed: {exc}"
            ) from exc

        if not np.all(np.isfinite(values)):
            raise ModelValidationError(
                "Function evaluation produced non-finite values."
            )

        roots: list[dict[str, Any]] = []
        for i in range(len(grid) - 1):
            if values[i] == 0.0:
                roots.append({"root": float(grid[i]), "residual": 0.0})
            elif values[i] * values[i + 1] < 0:
                try:
                    result = self.find_root(
                        function,
                        lower=float(grid[i]),
                        upper=float(grid[i + 1]),
                        method="brentq",
                        tolerance=tolerance,
                    )
                    roots.append(result["result"])
                except Exception:
                    continue

        if len(grid) > 0 and values[-1] == 0.0:
            roots.append({"root": float(grid[-1]), "residual": 0.0})

        unique_roots: list[dict[str, Any]] = []
        for r in roots:
            is_dup = False
            for u in unique_roots:
                if abs(r["root"] - u["root"]) < tolerance * 10:
                    is_dup = True
                    break
            if not is_dup:
                unique_roots.append(r)

        return self._result(
            result={
                "roots": unique_roots,
                "n_roots": len(unique_roots),
                "search_interval": [a, b],
                "n_points_scanned": n_points,
            },
            method="bracket_scan_brentq",
            precision="floating_point",
            error_estimate=None,
            warnings=(
                []
                if len(unique_roots) > 0
                else ["No roots found in the specified interval."]
            ),
            verification={"finite": True},
            assumptions=[
                "Roots are found by detecting sign changes on a uniform grid.",
                "Close roots separated by less than the grid spacing may be missed.",
            ],
        )

    def bracket_root(
        self,
        function: ScalarFunction,
        lower: float,
        upper: float,
        *,
        n_points: int = 100,
    ) -> dict[str, Any]:
        """Find intervals that bracket sign changes (potential roots)."""
        self._validate_function(function)
        a = self._validate_finite_scalar(lower, "lower")
        b = self._validate_finite_scalar(upper, "upper")
        if a >= b:
            raise ModelValidationError("lower must be less than upper.")

        grid = np.linspace(a, b, n_points)
        try:
            values = np.asarray([function(float(x)) for x in grid], dtype=float)
        except Exception as exc:
            raise ModelValidationError(
                f"Function evaluation failed: {exc}"
            ) from exc

        if not np.all(np.isfinite(values)):
            raise ModelValidationError(
                "Function evaluation produced non-finite values."
            )

        brackets: list[dict[str, Any]] = []
        for i in range(len(grid) - 1):
            if values[i] * values[i + 1] < 0:
                brackets.append({
                    "lower": float(grid[i]),
                    "upper": float(grid[i + 1]),
                    "f_lower": float(values[i]),
                    "f_upper": float(values[i + 1]),
                })

        return self._result(
            result={
                "brackets": brackets,
                "n_brackets": len(brackets),
                "search_interval": [a, b],
                "n_points_scanned": n_points,
            },
            method="sign_change_scan",
            precision="floating_point",
            error_estimate=None,
            warnings=[],
            verification={"finite": True},
            assumptions=["Each bracket contains exactly one sign change."],
        )

    def verify_root(
        self,
        function: ScalarFunction,
        candidate_root: float,
        *,
        tolerance: float = 1e-12,
    ) -> dict[str, Any]:
        """Verify a candidate root by evaluating residuals and sensitivity."""
        self._validate_function(function)
        x = self._validate_finite_scalar(candidate_root, "candidate_root")

        try:
            residual = float(function(x))
        except Exception as exc:
            raise ModelValidationError(
                f"Function evaluation failed: {exc}"
            ) from exc

        abs_residual = abs(residual)

        rel_residual = abs_residual / max(abs(residual), np.finfo(float).tiny)

        try:
            deriv = self.differentiate(function, x, method="central")
            derivative_val = float(deriv["result"])
        except Exception:
            derivative_val = None

        return self._result(
            result={
                "candidate_root": x,
                "residual": residual,
                "absolute_residual": abs_residual,
                "relative_residual": rel_residual,
                "derivative_at_root": derivative_val,
                "is_root": abs_residual <= tolerance,
                "precision_achieved": -np.log10(abs_residual) if abs_residual > 0 else float("inf"),
            },
            method="residual_verification",
            precision="floating_point",
            error_estimate=abs_residual,
            warnings=(
                []
                if abs_residual <= tolerance
                else ["The residual exceeds the tolerance; this may not be a root."]
            ),
            verification={"finite": True},
            assumptions=[
                "A small residual indicates a good approximate root.",
                "The derivative at the root indicates conditioning (smaller = more sensitive).",
            ],
        )

    # ------------------------------------------------------------------
    # Root sensitivity
    # ------------------------------------------------------------------

    def root_sensitivity(
        self,
        function: ScalarFunction,
        root: float,
        *,
        perturbations: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Analyze how a root shifts under small perturbations of the function.

        For a root x* of f(x), this estimates the perturbed roots of
        f(x) + epsilon for several small epsilon values, reporting the
        sensitivity dx*/d(epsilon) ≈ -1/f'(x*).

        Parameters
        ----------
        function:
            Scalar function with a known root.
        root:
            The candidate root.
        perturbations:
            List of perturbation magnitudes. Defaults to
            ``[1e-1, 1e-2, 1e-4, 1e-6, 1e-8]``.

        Returns
        -------
        dict with root shift data, estimated sensitivity, and verification.
        """
        self._validate_function(function)
        x0 = self._validate_finite_scalar(root, "root")

        if perturbations is None:
            perturbations = [1e-1, 1e-2, 1e-4, 1e-6, 1e-8]

        try:
            residual = float(function(x0))
        except Exception as exc:
            raise ModelValidationError(
                f"Function evaluation failed: {exc}"
            ) from exc

        try:
            deriv = self.differentiate(function, x0, method="central")
            derivative_val = float(deriv["result"])
        except Exception:
            derivative_val = None

        analytical_sensitivity = None
        if derivative_val is not None and abs(derivative_val) > np.finfo(float).tiny:
            analytical_sensitivity = -1.0 / derivative_val

        shifts: list[dict[str, Any]] = []
        observed_sensitivities: list[float] = []

        for eps in perturbations:
            perturbed_func = lambda x, _e=eps: float(function(x)) + _e
            try:
                result = self.find_root(
                    perturbed_func,
                    bracket=(
                        x0 - max(abs(x0), 1.0),
                        x0 + max(abs(x0), 1.0),
                    ),
                    tolerance=1e-10,
                    max_iterations=200,
                )
                perturbed_root = result["result"]["root"]
                shift = perturbed_root - x0
                shifts.append({
                    "perturbation": eps,
                    "perturbed_root": perturbed_root,
                    "shift": shift,
                })
                if abs(eps) > np.finfo(float).tiny:
                    observed_sensitivities.append(shift / eps)
            except Exception:
                shifts.append({
                    "perturbation": eps,
                    "perturbed_root": None,
                    "shift": None,
                })

        mean_obs_sens = (
            float(np.mean(observed_sensitivities))
            if observed_sensitivities
            else None
        )

        return self._result(
            result={
                "root": x0,
                "residual": residual,
                "derivative_at_root": derivative_val,
                "analytical_sensitivity": analytical_sensitivity,
                "observed_sensitivity": mean_obs_sens,
                "perturbation_analysis": shifts,
            },
            method="perturbation_analysis",
            precision="floating_point",
            error_estimate=abs(residual),
            warnings=(
                []
                if abs(residual) < 1e-6
                else [
                    "The residual at the root is large; sensitivity "
                    "analysis may be unreliable."
                ]
            ),
            verification={"finite": True},
            assumptions=[
                "Sensitivity ≈ -1/f'(x*) for simple roots.",
                "A large derivative magnitude indicates a well-conditioned root.",
                "A small derivative magnitude indicates a sensitive root.",
            ],
        )

    # ------------------------------------------------------------------
    # Interpolation
    # ------------------------------------------------------------------

    def interpolate(
        self,
        x: Sequence[float],
        y: Sequence[float],
        query: float | Sequence[float],
        *,
        method: str = "linear",
    ) -> dict[str, Any]:
        """Interpolate sampled data.

        Supported methods are ``"linear"``, ``"nearest"``, ``"cubic"``,
        and ``"polynomial"``.
        """
        x_values, y_values = self._paired_arrays(
            x,
            y,
        )

        if np.any(
            np.diff(x_values) <= 0
        ):
            raise ModelValidationError(
                "x values must be strictly increasing."
            )

        if method not in {
            "linear",
            "nearest",
            "cubic",
            "polynomial",
        }:
            raise ModelValidationError(
                "method must be 'linear', 'nearest', 'cubic', "
                "or 'polynomial'."
            )

        query_values = np.asarray(
            query,
            dtype=float,
        )

        if query_values.ndim > 1:
            raise ModelValidationError(
                "query must be a scalar or one-dimensional sequence."
            )

        if not np.all(
            np.isfinite(query_values)
        ):
            raise ModelValidationError(
                "query values must be finite."
            )

        if method == "linear":
            result = np.interp(
                query_values,
                x_values,
                y_values,
            )

        elif method == "nearest":
            interpolator = scipy_interpolate.interp1d(
                x_values,
                y_values,
                kind="nearest",
                bounds_error=True,
            )
            result = interpolator(query_values)

        elif method == "cubic":
            if x_values.size < 4:
                raise ModelValidationError(
                    "Cubic interpolation requires at least four points."
                )

            interpolator = scipy_interpolate.CubicSpline(
                x_values,
                y_values,
            )
            result = interpolator(query_values)

        else:
            degree = min(
                x_values.size - 1,
                10,
            )

            coefficients = np.polynomial.polynomial.polyfit(
                x_values,
                y_values,
                degree,
            )

            result = np.polynomial.polynomial.polyval(
                query_values,
                coefficients,
            )

        result_array = np.asarray(
            result,
            dtype=float,
        )

        if not np.all(
            np.isfinite(result_array)
        ):
            raise ModelValidationError(
                "Interpolation produced non-finite values."
            )

        output: float | list[float]

        if query_values.ndim == 0:
            output = float(
                result_array
            )
        else:
            output = [
                float(value)
                for value in result_array
            ]

        return self._result(
            result=output,
            method=f"interpolation_{method}",
            error_estimate=None,
            warnings=(
                [
                    "Extrapolation is not permitted by this operation."
                ]
                if np.any(
                    (query_values < x_values[0])
                    | (query_values > x_values[-1])
                )
                else []
            ),
            verification={
                "finite": True,
                "query_inside_domain": bool(
                    np.all(
                        (query_values >= x_values[0])
                        & (query_values <= x_values[-1])
                    )
                ),
            },
            assumptions=[
                "The sampled data are ordered by x.",
            ],
        )

    # ------------------------------------------------------------------
    # Conditioning and stability
    # ------------------------------------------------------------------

    def condition_number(
        self,
        matrix: Sequence[Sequence[float]] | np.ndarray,
        *,
        norm: str | int | float = 2,
    ) -> dict[str, Any]:
        """Compute a matrix condition number."""
        values = self._as_2d_array(
            matrix,
            name="matrix",
        )

        if values.shape[0] != values.shape[1]:
            raise ModelValidationError(
                "Condition number requires a square matrix."
            )

        try:
            condition = np.linalg.cond(
                values,
                p=norm,
            )
        except Exception as exc:
            raise ModelValidationError(
                f"Condition-number computation failed: {exc}"
            ) from exc

        condition = self._finite_result(
            condition,
            "Condition number is non-finite.",
        )

        if condition == float("inf"):
            warning = (
                "The matrix is numerically singular or extremely ill-conditioned."
            )
        elif condition > 1e12:
            warning = (
                "The matrix is severely ill-conditioned; numerical solutions "
                "may lose substantial precision."
            )
        elif condition > 1e8:
            warning = (
                "The matrix is ill-conditioned; numerical sensitivity "
                "may be significant."
            )
        else:
            warning = None

        warnings = (
            []
            if warning is None
            else [warning]
        )

        return self._result(
            result=float(condition),
            method="numpy_condition_number",
            precision="floating_point",
            error_estimate=None,
            warnings=warnings,
            verification={
                "square_matrix": True,
                "finite": isfinite(condition),
                "ill_conditioned": (
                    condition > 1e8
                ),
            },
            assumptions=[],
        )

    def stability_analysis(
        self,
        matrix: Sequence[Sequence[float]] | np.ndarray,
        *,
        perturbation: float = 1e-8,
        samples: int = 10,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Estimate numerical sensitivity of a matrix inverse.

        The analysis perturbs the matrix by small random relative
        perturbations and measures the relative change in its inverse.

        This is a diagnostic rather than a rigorous perturbation bound.
        """
        values = self._as_2d_array(
            matrix,
            name="matrix",
        )

        if values.shape[0] != values.shape[1]:
            raise ModelValidationError(
                "stability_analysis requires a square matrix."
            )

        if perturbation <= 0 or not isfinite(perturbation):
            raise ModelValidationError(
                "perturbation must be positive and finite."
            )

        if samples < 1:
            raise ModelValidationError(
                "samples must be positive."
            )

        if not isinstance(seed, int):
            raise ModelValidationError(
                "seed must be an integer."
            )

        try:
            inverse = np.linalg.inv(
                values
            )
        except np.linalg.LinAlgError as exc:
            raise ModelValidationError(
                "The matrix is singular and cannot be inverted."
            ) from exc

        scale = max(
            1.0,
            float(
                np.linalg.norm(
                    values,
                    ord=2,
                )
            ),
        )

        rng = np.random.default_rng(
            seed
        )

        relative_changes: list[float] = []

        for _ in range(samples):
            noise = rng.normal(
                loc=0.0,
                scale=perturbation,
                size=values.shape,
            )

            perturbed = values + scale * noise

            try:
                perturbed_inverse = np.linalg.inv(
                    perturbed
                )
            except np.linalg.LinAlgError:
                relative_changes.append(
                    float("inf")
                )
                continue

            denominator = max(
                float(
                    np.linalg.norm(
                        inverse,
                        ord=2,
                    )
                ),
                np.finfo(float).tiny,
            )

            change = (
                np.linalg.norm(
                    perturbed_inverse - inverse,
                    ord=2,
                )
                / denominator
            )

            relative_changes.append(
                float(change)
            )

        finite_changes = [
            value
            for value in relative_changes
            if isfinite(value)
        ]

        if finite_changes:
            mean_change = float(
                np.mean(
                    finite_changes
                )
            )
            maximum_change = float(
                np.max(
                    finite_changes
                )
            )
        else:
            mean_change = float("inf")
            maximum_change = float("inf")

        return self._result(
            result={
                "mean_relative_inverse_change": mean_change,
                "maximum_relative_inverse_change": maximum_change,
                "perturbation": perturbation,
                "samples": samples,
                "failed_inversions": (
                    samples - len(finite_changes)
                ),
            },
            method="randomized_inverse_sensitivity",
            precision="floating_point",
            error_estimate=None,
            warnings=(
                [
                    "At least one perturbed matrix became singular."
                ]
                if len(finite_changes) != samples
                else []
            ),
            verification={
                "baseline_inverse_exists": True,
                "finite_diagnostics": bool(finite_changes),
            },
            assumptions=[
                "Random perturbations are representative of the local "
                "numerical sensitivity being investigated."
            ],
        )

    # ------------------------------------------------------------------
    # Convergence analysis
    # ------------------------------------------------------------------

    def convergence_analysis(
        self,
        resolutions: Sequence[float],
        errors: Sequence[float],
        *,
        expected_order: float | None = None,
    ) -> dict[str, Any]:
        """Estimate empirical convergence order from resolution/error pairs.

        For a power-law error model

        ``E(h) = C h^p``

        the returned ``p`` estimates the observed convergence order.
        """
        h_values = self._as_positive_array(
            resolutions,
            "resolutions",
        )
        error_values = self._as_positive_array(
            errors,
            "errors",
        )

        if h_values.size != error_values.size:
            raise ModelValidationError(
                "resolutions and errors must have equal length."
            )

        if h_values.size < 2:
            raise ModelValidationError(
                "At least two resolution/error pairs are required."
            )

        orders: list[float] = []

        for index in range(
            h_values.size - 1
        ):
            ratio_h = (
                h_values[index]
                / h_values[index + 1]
            )
            ratio_error = (
                error_values[index]
                / error_values[index + 1]
            )

            if ratio_h <= 1.0:
                raise ModelValidationError(
                    "resolutions must decrease strictly."
                )

            if ratio_error <= 0.0:
                continue

            order = (
                np.log(ratio_error)
                / np.log(ratio_h)
            )

            if isfinite(float(order)):
                orders.append(
                    float(order)
                )

        if not orders:
            raise ModelValidationError(
                "Unable to estimate a finite convergence order."
            )

        observed_order = float(
            np.median(
                np.asarray(
                    orders,
                    dtype=float,
                )
            )
        )

        result: dict[str, Any] = {
            "pairwise_orders": orders,
            "observed_order": observed_order,
        }

        warnings: list[str] = []

        if expected_order is not None:
            expected = self._validate_finite_scalar(
                expected_order,
                "expected_order",
            )

            deviation = abs(
                observed_order - expected
            )

            result["expected_order"] = expected
            result["absolute_order_deviation"] = deviation

            if deviation > 0.5:
                warnings.append(
                    "Observed convergence order differs substantially "
                    "from the expected order."
                )

        return self._result(
            result=result,
            method="log_ratio_convergence_analysis",
            precision="floating_point",
            error_estimate=None,
            warnings=warnings,
            verification={
                "order_finite": isfinite(
                    observed_order
                ),
                "strict_resolution_sequence": True,
            },
            assumptions=[
                "The asymptotic error behaves approximately like a power law."
            ],
        )

    # ------------------------------------------------------------------
    # Richardson extrapolation
    # ------------------------------------------------------------------

    def richardson_extrapolation(
        self,
        coarse_value: float,
        fine_value: float,
        refinement_ratio: float,
        order: float,
    ) -> dict[str, Any]:
        """Perform Richardson extrapolation.

        Assuming

        ``A(h) = A + C h^p``

        and ``h_fine = h_coarse / r``, the extrapolated value is

        ``A ≈ A_fine + (A_fine - A_coarse) / (r^p - 1)``.
        """
        coarse = self._validate_finite_scalar(
            coarse_value,
            "coarse_value",
        )
        fine = self._validate_finite_scalar(
            fine_value,
            "fine_value",
        )
        ratio = self._validate_finite_scalar(
            refinement_ratio,
            "refinement_ratio",
        )
        convergence_order = self._validate_finite_scalar(
            order,
            "order",
        )

        if ratio <= 1.0:
            raise ModelValidationError(
                "refinement_ratio must be greater than 1."
            )

        if convergence_order <= 0.0:
            raise ModelValidationError(
                "order must be positive."
            )

        denominator = (
            ratio ** convergence_order
            - 1.0
        )

        if denominator == 0.0:
            raise ModelValidationError(
                "Richardson extrapolation denominator is zero."
            )

        extrapolated = (
            fine
            + (fine - coarse)
            / denominator
        )

        correction = (
            extrapolated - fine
        )

        return self._result(
            result={
                "extrapolated_value": float(
                    extrapolated
                ),
                "correction": float(
                    correction
                ),
                "coarse_value": coarse,
                "fine_value": fine,
            },
            method="richardson_extrapolation",
            precision="floating_point",
            error_estimate=abs(
                correction
            ),
            warnings=[
                "The extrapolation assumes the supplied asymptotic order "
                "is valid in the current resolution regime."
            ],
            verification={
                "finite": isfinite(
                    extrapolated
                ),
                "positive_order": True,
                "valid_refinement_ratio": True,
            },
            assumptions=[
                "The leading discretization error follows a power law "
                "with the supplied order."
            ],
        )

    # ------------------------------------------------------------------
    # Utility operations
    # ------------------------------------------------------------------

    def residual(
        self,
        function: ScalarFunction,
        x: float,
    ) -> dict[str, Any]:
        """Evaluate a scalar function and report its residual."""
        self._validate_function(function)
        point = self._validate_finite_scalar(
            x,
            "x",
        )

        try:
            value = function(point)
        except Exception as exc:
            raise ModelValidationError(
                f"Function evaluation failed: {exc}"
            ) from exc

        value = self._finite_result(
            value,
            "Function evaluation produced a non-finite residual.",
        )

        return self._result(
            result={
                "x": point,
                "residual": float(value),
                "absolute_residual": abs(
                    float(value)
                ),
            },
            method="direct_function_evaluation",
            precision="floating_point",
            error_estimate=None,
            warnings=[],
            verification={
                "finite": True,
            },
            assumptions=[],
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_function(
        function: ScalarFunction,
    ) -> None:
        """Validate a callable scalar function."""
        if not callable(function):
            raise ModelValidationError(
                "function must be callable."
            )

    @staticmethod
    def _validate_finite_scalar(
        value: float,
        name: str,
    ) -> float:
        """Validate and normalize a finite scalar."""
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ModelValidationError(
                f"{name} must be numeric."
            ) from exc

        if not isfinite(numeric):
            raise ModelValidationError(
                f"{name} must be finite."
            )

        return numeric

    @staticmethod
    def _validate_step(
        step: float,
    ) -> float:
        """Validate a finite positive finite-difference step."""
        try:
            value = float(step)
        except (TypeError, ValueError) as exc:
            raise ModelValidationError(
                "step must be numeric."
            ) from exc

        if not isfinite(value) or value <= 0.0:
            raise ModelValidationError(
                "step must be positive and finite."
            )

        return value

    @staticmethod
    def _default_step(
        x: float,
    ) -> float:
        """Return a scale-aware finite-difference step."""
        epsilon = np.finfo(float).eps

        return float(
            epsilon ** (1.0 / 3.0)
            * max(
                1.0,
                abs(x),
            )
        )

    @staticmethod
    def _default_steps(
        x: float,
    ) -> tuple[float, ...]:
        """Generate a practical geometric sequence of steps."""
        base = NumericalAnalysisTools._default_step(
            x
        )

        return tuple(
            base * (2.0 ** power)
            for power in range(
                6,
                -5,
                -1,
            )
        )

    @staticmethod
    def _first_derivative(
        function: ScalarFunction,
        x: float,
        step: float,
        method: str,
    ) -> float:
        """Compute a first derivative with a finite-difference stencil."""
        if method == "forward":
            return (
                function(x + step)
                - function(x)
            ) / step

        if method == "backward":
            return (
                function(x)
                - function(x - step)
            ) / step

        return (
            function(x + step)
            - function(x - step)
        ) / (
            2.0 * step
        )

    @staticmethod
    def _finite_result(
        value: float,
        message: str,
    ) -> float:
        """Validate a numerical result."""
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ModelValidationError(
                message
            ) from exc

        if not isfinite(numeric):
            raise ModelValidationError(
                message
            )

        return numeric

    @staticmethod
    def _validate_steps(
        steps: Sequence[float],
    ) -> tuple[float, ...]:
        """Validate a finite sequence of positive steps."""
        if len(steps) < 2:
            raise ModelValidationError(
                "At least two steps are required."
            )

        normalized = tuple(
            NumericalAnalysisTools._validate_step(
                step
            )
            for step in steps
        )

        if len(
            set(normalized)
        ) != len(normalized):
            raise ModelValidationError(
                "steps must contain unique values."
            )

        return normalized

    @staticmethod
    def _validate_positive_integers(
        values: Sequence[int],
        name: str,
        *,
        minimum: int,
    ) -> tuple[int, ...]:
        """Validate a sequence of positive integer values."""
        if not values:
            raise ModelValidationError(
                f"{name} cannot be empty."
            )

        normalized: list[int] = []

        for value in values:
            if not isinstance(value, int):
                raise ModelValidationError(
                    f"{name} must contain integers."
                )

            if value < minimum:
                raise ModelValidationError(
                    f"{name} values must be at least {minimum}."
                )

            normalized.append(value)

        return tuple(normalized)

    @staticmethod
    def _paired_arrays(
        x: Sequence[float],
        y: Sequence[float],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Validate paired one-dimensional numerical arrays."""
        try:
            x_values = np.asarray(
                x,
                dtype=float,
            )
            y_values = np.asarray(
                y,
                dtype=float,
            )
        except (TypeError, ValueError) as exc:
            raise ModelValidationError(
                "x and y must contain numeric values."
            ) from exc

        if x_values.ndim != 1 or y_values.ndim != 1:
            raise ModelValidationError(
                "x and y must be one-dimensional."
            )

        if x_values.size == 0:
            raise ModelValidationError(
                "x and y cannot be empty."
            )

        if x_values.size != y_values.size:
            raise ModelValidationError(
                "x and y must have equal length."
            )

        if not np.all(
            np.isfinite(x_values)
        ) or not np.all(
            np.isfinite(y_values)
        ):
            raise ModelValidationError(
                "x and y must contain only finite values."
            )

        return x_values, y_values

    @staticmethod
    def _as_2d_array(
        values: Sequence[Sequence[float]] | np.ndarray,
        *,
        name: str,
    ) -> np.ndarray:
        """Validate a finite two-dimensional numeric array."""
        try:
            array = np.asarray(
                values,
                dtype=float,
            )
        except (TypeError, ValueError) as exc:
            raise ModelValidationError(
                f"{name} must contain numeric values."
            ) from exc

        if array.ndim != 2:
            raise ModelValidationError(
                f"{name} must be two-dimensional."
            )

        if array.size == 0:
            raise ModelValidationError(
                f"{name} cannot be empty."
            )

        if not np.all(
            np.isfinite(array)
        ):
            raise ModelValidationError(
                f"{name} must contain only finite values."
            )

        return array

    @staticmethod
    def _as_positive_array(
        values: Sequence[float],
        name: str,
    ) -> np.ndarray:
        """Validate a finite strictly positive one-dimensional array."""
        try:
            array = np.asarray(
                values,
                dtype=float,
            )
        except (TypeError, ValueError) as exc:
            raise ModelValidationError(
                f"{name} must contain numeric values."
            ) from exc

        if array.ndim != 1:
            raise ModelValidationError(
                f"{name} must be one-dimensional."
            )

        if array.size == 0:
            raise ModelValidationError(
                f"{name} cannot be empty."
            )

        if not np.all(
            np.isfinite(array)
        ):
            raise ModelValidationError(
                f"{name} must contain only finite values."
            )

        if np.any(
            array <= 0.0
        ):
            raise ModelValidationError(
                f"{name} must contain only positive values."
            )

        return array

    @staticmethod
    def _estimate_convergence_order(
        steps: Sequence[float],
        errors: Sequence[float | None],
    ) -> float | None:
        """Estimate convergence order from successive error ratios."""
        orders: list[float] = []

        for index in range(
            len(steps) - 1
        ):
            error_a = errors[index]
            error_b = errors[index + 1]

            if (
                error_a is None
                or error_b is None
                or error_a <= 0.0
                or error_b <= 0.0
            ):
                continue

            ratio_h = (
                steps[index]
                / steps[index + 1]
            )

            if ratio_h <= 1.0:
                continue

            order = (
                np.log(
                    error_a / error_b
                )
                / np.log(ratio_h)
            )

            if isfinite(
                float(order)
            ):
                orders.append(
                    float(order)
                )

        if not orders:
            return None

        return float(
            np.median(
                np.asarray(
                    orders,
                    dtype=float,
                )
            )
        )

    @staticmethod
    def _result(
        *,
        result: Any,
        method: str,
        precision: str = "floating_point",
        error_estimate: float | None,
        warnings: Sequence[str],
        verification: dict[str, Any],
        assumptions: Sequence[str],
    ) -> dict[str, Any]:
        """Build a standardized Numerawis result."""
        return {
            "status": "success",
            "result": result,
            "method": method,
            "precision": precision,
            "error_estimate": error_estimate,
            "assumptions": list(
                assumptions
            ),
            "warnings": list(
                warnings
            ),
            "verification": dict(
                verification
            ),
        }


# ----------------------------------------------------------------------
# Module-level convenience functions
# ----------------------------------------------------------------------


_default_tool: NumericalAnalysisTools | None = None


def get_numerical_analysis_tool() -> NumericalAnalysisTools:
    """Return the lazily initialized default numerical-analysis tool."""
    global _default_tool

    if _default_tool is None:
        _default_tool = NumericalAnalysisTools()

    return _default_tool


def differentiate(
    function: ScalarFunction,
    x: float,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience wrapper for numerical differentiation."""
    return NumericalAnalysisTools().differentiate(
        function,
        x,
        **kwargs,
    )


def integrate(
    function: ScalarFunction,
    lower: float,
    upper: float,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience wrapper for numerical integration."""
    return NumericalAnalysisTools().integrate(
        function,
        lower,
        upper,
        **kwargs,
    )


def find_root(
    function: ScalarFunction,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience wrapper for scalar root finding."""
    return NumericalAnalysisTools().find_root(
        function,
        **kwargs,
    )


def interpolate(
    x: Sequence[float],
    y: Sequence[float],
    query: float | Sequence[float],
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience wrapper for interpolation."""
    return NumericalAnalysisTools().interpolate(
        x,
        y,
        query,
        **kwargs,
    )


def condition_number(
    matrix: Sequence[Sequence[float]] | np.ndarray,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience wrapper for matrix conditioning."""
    return NumericalAnalysisTools().condition_number(
        matrix,
        **kwargs,
    )


def stability_analysis(
    matrix: Sequence[Sequence[float]] | np.ndarray,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience wrapper for numerical stability analysis."""
    return NumericalAnalysisTools().stability_analysis(
        matrix,
        **kwargs,
    )


def convergence_analysis(
    resolutions: Sequence[float],
    errors: Sequence[float],
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience wrapper for convergence analysis."""
    return NumericalAnalysisTools().convergence_analysis(
        resolutions,
        errors,
        **kwargs,
    )


def richardson_extrapolation(
    coarse_value: float,
    fine_value: float,
    refinement_ratio: float,
    order: float,
) -> dict[str, Any]:
    """Convenience wrapper for Richardson extrapolation."""
    return NumericalAnalysisTools().richardson_extrapolation(
        coarse_value,
        fine_value,
        refinement_ratio,
        order,
    )


def find_all_roots(
    function: ScalarFunction,
    lower: float,
    upper: float,
    **kwargs: Any,
) -> dict[str, Any]:
    """Find all roots of a scalar function in a bracketed interval."""
    return NumericalAnalysisTools().find_all_roots(
        function, lower, upper, **kwargs,
    )


def bracket_root(
    function: ScalarFunction,
    lower: float,
    upper: float,
    **kwargs: Any,
) -> dict[str, Any]:
    """Find intervals that bracket sign changes."""
    return NumericalAnalysisTools().bracket_root(
        function, lower, upper, **kwargs,
    )


def verify_root(
    function: ScalarFunction,
    candidate_root: float,
    **kwargs: Any,
) -> dict[str, Any]:
    """Verify a candidate root by evaluating residuals."""
    return NumericalAnalysisTools().verify_root(
        function, candidate_root, **kwargs,
    )


def derivative_convergence(
    function: ScalarFunction,
    x: float,
    *,
    exact_derivative: float | None = None,
    steps: Sequence[float] | None = None,
    method: str = "central",
) -> dict[str, Any]:
    """Study finite-difference convergence as the step decreases."""
    return get_numerical_analysis_tool().derivative_convergence(
        function,
        x,
        exact_derivative=exact_derivative,
        steps=steps,
        method=method,
    )


def compare_integration_methods(
    function: ScalarFunction,
    lower: float,
    upper: float,
    *,
    intervals: Sequence[int] = (16, 32, 64, 128),
    tolerance: float = 1e-10,
) -> dict[str, Any]:
    """Compare composite trapezoidal results with adaptive quadrature."""
    return get_numerical_analysis_tool().compare_integration_methods(
        function,
        lower,
        upper,
        intervals=intervals,
        tolerance=tolerance,
    )


def residual(
    function: ScalarFunction,
    x: float,
) -> dict[str, Any]:
    """Evaluate a scalar function and report its residual."""
    return get_numerical_analysis_tool().residual(function, x)


def root_sensitivity(
    function: ScalarFunction,
    root: float,
    **kwargs: Any,
) -> dict[str, Any]:
    """Analyze how a root shifts under small function perturbations."""
    return get_numerical_analysis_tool().root_sensitivity(
        function, root, **kwargs,
    )


__all__ = [
    "NumericalAnalysisTools",
    "bracket_root",
    "compare_integration_methods",
    "condition_number",
    "convergence_analysis",
    "derivative_convergence",
    "differentiate",
    "find_all_roots",
    "find_root",
    "get_numerical_analysis_tool",
    "integrate",
    "interpolate",
    "residual",
    "richardson_extrapolation",
    "root_sensitivity",
    "stability_analysis",
    "verify_root",
]
