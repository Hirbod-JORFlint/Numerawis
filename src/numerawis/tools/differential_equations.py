"""High-level differential-equation operations for Numerawis."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from numerawis.engines.scipy import ScipyEngine
from numerawis.models.errors import ModelValidationError

ODEFunction = Callable[[float, np.ndarray], np.ndarray]
EventFunction = Callable[[float, np.ndarray], float]


class DifferentialEquationsTool:
    """Reasoning-oriented interface for numerical differential equations.

    The tool layer provides mathematical operations such as initial-value
    problem solving, trajectory evaluation, and event detection while
    delegating numerical integration to the SciPy backend.
    """

    name = "differential_equations"

    def __init__(
        self,
        *,
        engine: ScipyEngine | None = None,
    ) -> None:
        """Initialize the differential-equations tool."""
        self.engine = engine or ScipyEngine()

    def solve_ode(
        self,
        function: ODEFunction,
        t_span: tuple[float, float],
        initial_state: Sequence[float],
        *,
        method: str = "RK45",
        t_eval: Sequence[float] | None = None,
        relative_tolerance: float = 1e-6,
        absolute_tolerance: float | Sequence[float] = 1e-9,
        max_step: float = np.inf,
        first_step: float | None = None,
        dense_output: bool = False,
        events: Sequence[EventFunction] | None = None,
    ) -> dict[str, Any]:
        """Solve an ordinary differential equation initial-value problem.

        The mathematical problem is

        $$\\frac{d y}{d t} = f(t,y), \\qquad y(t_0)=y_0.$$

        Parameters
        ----------
        function:
            Callable implementing the right-hand side.
        t_span:
            Integration interval ``(t_start, t_end)``.
        initial_state:
            Initial state vector $y_0$.
        method:
            Numerical integration method.
        t_eval:
            Optional output times.
        relative_tolerance:
            Relative integration tolerance.
        absolute_tolerance:
            Absolute integration tolerance.
        max_step:
            Maximum integration step.
        first_step:
            Optional first integration step.
        dense_output:
            Whether a continuous solution interpolant should be created.
        events:
            Optional event functions.

        Returns
        -------
        dict[str, Any]
            Standard Numerawis result envelope.
        """
        initial = self._validate_state(
            initial_state
        )

        self._validate_time_span(
            t_span
        )

        if relative_tolerance <= 0:
            raise ModelValidationError(
                "relative_tolerance must be positive."
            )

        if not np.isfinite(relative_tolerance):
            raise ModelValidationError(
                "relative_tolerance must be finite."
            )

        if max_step <= 0:
            raise ModelValidationError(
                "max_step must be positive."
            )

        if not np.isfinite(max_step):
            normalized_max_step = np.inf
        else:
            normalized_max_step = float(max_step)

        if first_step is not None:
            if first_step <= 0 or not np.isfinite(first_step):
                raise ModelValidationError(
                    "first_step must be finite and positive."
                )

        normalized_t_eval = self._validate_t_eval(
            t_eval,
            t_span,
        )

        try:
            result = self.engine.solve_ivp(
                function,
                t_span,
                initial,
                method=method,
                t_eval=normalized_t_eval,
                rtol=relative_tolerance,
                atol=absolute_tolerance,
                max_step=normalized_max_step,
                first_step=first_step,
                dense_output=dense_output,
                events=events,
            )
        except (
            ValueError,
            TypeError,
            RuntimeError,
        ) as exc:
            raise ModelValidationError(
                f"ODE integration failed: {exc}"
            ) from exc

        warnings: list[str] = []

        if not result["success"]:
            warnings.append(
                "The numerical integrator did not report successful "
                "termination."
            )

        if result["event_times"]:
            warnings.append(
                "One or more event functions terminated or marked the "
                "integration trajectory."
            )

        output = dict(result)

        # ``OdeSolution`` contains Python callables and therefore is not
        # suitable for the JSON-oriented result contract. The trajectory
        # itself remains available in ``t`` and ``y``.
        output.pop(
            "dense_output",
            None,
        )

        return self._result(
            result=output,
            method=f"scipy.solve_ivp[{method}]",
            precision="floating_point",
            error_estimate={
                "relative_tolerance": relative_tolerance,
                "absolute_tolerance": (
                    np.asarray(
                        absolute_tolerance,
                        dtype=float,
                    ).tolist()
                    if not np.isscalar(absolute_tolerance)
                    else float(absolute_tolerance)
                ),
            },
            assumptions=[
                "The supplied right-hand side is numerically evaluable.",
                "The requested initial-value problem has a numerical "
                "solution over the integration interval.",
                "Reported tolerances control numerical integration error "
                "rather than providing a formal global error proof.",
            ],
            warnings=warnings,
            verification={
                "numerical": True,
                "converged": result["success"],
                "solver_status": result["status"],
                "function_evaluations": result[
                    "n_function_evaluations"
                ],
            },
        )

    def trajectory(
        self,
        function: ODEFunction,
        t_span: tuple[float, float],
        initial_state: Sequence[float],
        output_times: Sequence[float],
        *,
        method: str = "RK45",
        relative_tolerance: float = 1e-6,
        absolute_tolerance: float | Sequence[float] = 1e-9,
    ) -> dict[str, Any]:
        """Evaluate an ODE solution on an explicitly specified time grid.

        This is a convenience operation for problems where the desired
        output trajectory is known in advance.
        """
        output_times_array = self._validate_t_eval(
            output_times,
            t_span,
        )

        return self.solve_ode(
            function,
            t_span,
            initial_state,
            method=method,
            t_eval=output_times_array,
            relative_tolerance=relative_tolerance,
            absolute_tolerance=absolute_tolerance,
        )

    def compare_methods(
        self,
        function: ODEFunction,
        t_span: tuple[float, float],
        initial_state: Sequence[float],
        *,
        methods: Sequence[str] = (
            "RK45",
            "DOP853",
        ),
        t_eval: Sequence[float] | None = None,
        relative_tolerance: float = 1e-8,
        absolute_tolerance: float = 1e-10,
    ) -> dict[str, Any]:
        """Solve the same IVP with multiple numerical methods.

        The comparison is useful as an independent numerical consistency
        diagnostic. Agreement between methods is evidence of numerical
        stability, not a proof of correctness.
        """
        if len(methods) < 2:
            raise ModelValidationError(
                "At least two methods are required for comparison."
            )

        normalized_methods = [
            method.strip()
            for method in methods
        ]

        if any(
            not method
            for method in normalized_methods
        ):
            raise ModelValidationError(
                "ODE method names cannot be empty."
            )

        solutions: dict[str, Any] = {}
        failures: dict[str, str] = {}

        for method in normalized_methods:
            try:
                solutions[method] = self.solve_ode(
                    function,
                    t_span,
                    initial_state,
                    method=method,
                    t_eval=t_eval,
                    relative_tolerance=relative_tolerance,
                    absolute_tolerance=absolute_tolerance,
                )
            except ModelValidationError as exc:
                failures[method] = str(exc)

        if not solutions:
            raise ModelValidationError(
                "All requested ODE methods failed."
            )

        discrepancy = self._trajectory_discrepancy(
            solutions
        )

        return self._result(
            result={
                "solutions": solutions,
                "failed_methods": failures,
                "max_pairwise_discrepancy": discrepancy,
            },
            method="multi_method_ode_comparison",
            precision="floating_point",
            assumptions=[
                "All successful methods solve the same supplied IVP.",
                "Pairwise agreement is a diagnostic rather than a formal proof.",
            ],
            warnings=(
                ["Some requested methods failed."]
                if failures
                else []
            ),
            verification={
                "numerical": True,
                "independent_methods": len(solutions),
                "consistent": discrepancy is not None
                and discrepancy < 1e-6,
            },
        )

    @staticmethod
    def _validate_state(
        initial_state: Sequence[float],
    ) -> np.ndarray:
        """Validate an initial ODE state vector."""
        state = np.asarray(
            initial_state,
            dtype=float,
        )

        if state.ndim != 1:
            raise ModelValidationError(
                "initial_state must be one-dimensional."
            )

        if state.size == 0:
            raise ModelValidationError(
                "initial_state cannot be empty."
            )

        if not np.all(np.isfinite(state)):
            raise ModelValidationError(
                "initial_state must contain only finite values."
            )

        return state

    @staticmethod
    def _validate_time_span(
        t_span: tuple[float, float],
    ) -> None:
        """Validate an ODE integration interval."""
        if len(t_span) != 2:
            raise ModelValidationError(
                "t_span must contain exactly two values."
            )

        start, end = map(float, t_span)

        if not np.isfinite(start) or not np.isfinite(end):
            raise ModelValidationError(
                "ODE time bounds must be finite."
            )

        if start == end:
            raise ModelValidationError(
                "ODE time bounds must be distinct."
            )

    @staticmethod
    def _validate_t_eval(
        t_eval: Sequence[float] | None,
        t_span: tuple[float, float],
    ) -> np.ndarray | None:
        """Validate optional ODE output times."""
        if t_eval is None:
            return None

        values = np.asarray(
            t_eval,
            dtype=float,
        )

        if values.ndim != 1:
            raise ModelValidationError(
                "t_eval must be one-dimensional."
            )

        if values.size == 0:
            raise ModelValidationError(
                "t_eval cannot be empty."
            )

        if not np.all(np.isfinite(values)):
            raise ModelValidationError(
                "t_eval must contain only finite values."
            )

        start, end = map(float, t_span)

        lower = min(start, end)
        upper = max(start, end)

        if np.any(
            (values < lower)
            | (values > upper)
        ):
            raise ModelValidationError(
                "Every t_eval value must lie inside t_span."
            )

        differences = np.diff(values)

        if start < end and np.any(differences < 0):
            raise ModelValidationError(
                "t_eval must be monotonically increasing for forward "
                "integration."
            )

        if start > end and np.any(differences > 0):
            raise ModelValidationError(
                "t_eval must be monotonically decreasing for backward "
                "integration."
            )

        return values

    @staticmethod
    def _trajectory_discrepancy(
        solutions: dict[str, dict[str, Any]],
    ) -> float | None:
        """Calculate the largest pairwise trajectory discrepancy."""
        successful = [
            solution
            for solution in solutions.values()
            if solution.get("status") == "success"
            and solution["result"].get("success", False)
        ]

        if len(successful) < 2:
            return None

        reference = np.asarray(
            successful[0]["result"]["y"],
            dtype=float,
        )

        maximum = 0.0

        for solution in successful[1:]:
            candidate = np.asarray(
                solution["result"]["y"],
                dtype=float,
            )

            if reference.shape != candidate.shape:
                return float("inf")

            difference = np.max(
                np.abs(reference - candidate)
            )

            maximum = max(
                maximum,
                float(difference),
            )

        return maximum

    @staticmethod
    def _result(
        *,
        result: Any,
        method: str,
        precision: str,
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


_default_tool: DifferentialEquationsTool | None = None


def get_differential_equations_tool() -> DifferentialEquationsTool:
    """Return the lazily initialized default differential-equations tool."""
    global _default_tool

    if _default_tool is None:
        _default_tool = DifferentialEquationsTool()

    return _default_tool


def solve_ode(
    function: ODEFunction,
    t_span: tuple[float, float],
    initial_state: Sequence[float],
    *,
    method: str = "RK45",
    t_eval: Sequence[float] | None = None,
    relative_tolerance: float = 1e-6,
    absolute_tolerance: float | Sequence[float] = 1e-9,
    max_step: float = float("inf"),
    first_step: float | None = None,
    dense_output: bool = False,
    events: Sequence[EventFunction] | None = None,
) -> dict[str, Any]:
    """Solve an initial-value problem numerically."""
    return get_differential_equations_tool().solve_ode(
        function,
        t_span,
        initial_state,
        method=method,
        t_eval=t_eval,
        relative_tolerance=relative_tolerance,
        absolute_tolerance=absolute_tolerance,
        max_step=max_step,
        first_step=first_step,
        dense_output=dense_output,
        events=events,
    )


__all__ = [
    "DifferentialEquationsTool",
    "get_differential_equations_tool",
    "solve_ode",
]
