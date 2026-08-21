"""MCP-compatible wrappers for tools that accept Callable parameters.

These wrappers convert string mathematical expressions into callable
functions, enabling tools that originally require ``Callable`` parameters
to be exposed through the MCP interface where only JSON-serializable
types are available.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from numerawis.engines import SympyEngine

_sympy_engine: SympyEngine | None = None


def _get_sympy_engine() -> SympyEngine:
    """Return the lazily initialized SymPy engine."""
    global _sympy_engine
    if _sympy_engine is None:
        _sympy_engine = SympyEngine()
    return _sympy_engine


def _expression_to_callable(
    expression: str,
    variable: str,
) -> Any:
    """Convert a string expression to a numpy-callable function.

    Parameters
    ----------
    expression:
        Mathematical expression string, e.g. ``'x**2 + 1'``.
    variable:
        The independent variable name.

    Returns
    -------
    A callable suitable for numerical evaluation.
    """
    engine = _get_sympy_engine()
    parsed = engine.parse(expression)
    sym_var = engine.coerce_symbol(variable)
    sympy_expr = parsed.symbolic

    def _func(x: float) -> float:
        return float(sympy_expr.subs({sym_var: x}))

    return _func


def _expression_to_multivar_callable(
    expression: str,
    variables: list[str],
) -> Any:
    """Convert a string expression to a multivariable callable.

    Parameters
    ----------
    expression:
        Mathematical expression string, e.g. ``'x**2 + y**2'``.
    variables:
        List of variable names.

    Returns
    -------
    A callable that takes a numpy array and returns a float.
    """
    engine = _get_sympy_engine()
    parsed = engine.parse(expression)
    sympy_vars = [engine.coerce_symbol(v) for v in variables]
    sympy_expr = parsed.symbolic

    def _func(params: Any) -> float:
        subs = {
            sv: float(p)
            for sv, p in zip(sympy_vars, params, strict=True)
        }
        return float(sympy_expr.subs(subs))

    return _func


def _expression_to_ode_callable(
    expression: str,
    dependent_var: str,
    independent_var: str,
    n_states: int = 1,
) -> Any:
    """Convert a string expression to an ODE right-hand-side callable.

    Parameters
    ----------
    expression:
        ODE right-hand-side expression, e.g. ``'-y'`` for dy/dt = -y.
    dependent_var:
        Name of the dependent variable (or ``y``, ``y0``, ``y1``, ...).
    independent_var:
        Name of the independent variable (typically ``t``).
    n_states:
        Number of state variables.

    Returns
    -------
    A callable ``f(t, y) -> dy/dt`` suitable for SciPy ODE solvers.
    """
    engine = _get_sympy_engine()
    parsed = engine.parse(expression)
    sympy_ind = engine.coerce_symbol(independent_var)
    sympy_expr = parsed.symbolic

    if n_states == 1:
        sympy_dep = engine.coerce_symbol(dependent_var)

        def _func(t: float, y: Any) -> Any:
            state = float(y) if np.ndim(y) == 0 else float(y[0])
            result = sympy_expr.subs({
                sympy_ind: t,
                sympy_dep: state,
            })
            return np.array([float(result)])

    else:
        dep_symbols = [
            engine.coerce_symbol(f"{dependent_var}{i}")
            for i in range(n_states)
        ]

        def _func(t: float, y: Any) -> Any:
            subs = {sympy_ind: t}
            for i, sym in enumerate(dep_symbols):
                subs[sym] = float(y[i]) if i < len(y) else 0.0
            result = sympy_expr.subs(subs)
            return np.array([float(result)])

    return _func


def solve_ode(
    expression: str,
    independent_variable: str,
    dependent_variable: str,
    t_span: list[float],
    initial_state: list[float],
    *,
    method: str = "RK45",
    t_eval: list[float] | None = None,
    relative_tolerance: float = 1e-6,
    absolute_tolerance: float = 1e-9,
) -> dict[str, Any]:
    """Solve an ODE given by a string expression.

    Parameters
    ----------
    expression:
        Right-hand side expression, e.g. ``'-y'`` for dy/dt = -y.
    independent_variable:
        Independent variable name, typically ``'t'``.
    dependent_variable:
        Dependent variable name, e.g. ``'y'``.
    t_span:
        Integration interval ``[t_start, t_end]``.
    initial_state:
        Initial state vector ``[y0]`` or ``[y0_1, y0_2, ...]``.
    method:
        Numerical integration method.
    t_eval:
        Optional output times.
    relative_tolerance:
        Relative tolerance.
    absolute_tolerance:
        Absolute tolerance.

    Returns
    -------
    dict[str, Any]
        Structured ODE solution result.
    """
    from numerawis.tools.differential_equations import (
        DifferentialEquationsTool,
    )

    n_states = len(initial_state)
    ode_func = _expression_to_ode_callable(
        expression,
        dependent_variable,
        independent_variable,
        n_states=n_states,
    )

    tool = DifferentialEquationsTool()
    return tool.solve_ode(
        ode_func,
        t_span=tuple(t_span),
        initial_state=initial_state,
        method=method,
        t_eval=t_eval if t_eval is not None else None,
        relative_tolerance=relative_tolerance,
        absolute_tolerance=absolute_tolerance,
    )


def trajectory(
    expression: str,
    independent_variable: str,
    dependent_variable: str,
    t_span: list[float],
    initial_state: list[float],
    output_times: list[float],
    *,
    method: str = "RK45",
    relative_tolerance: float = 1e-6,
    absolute_tolerance: float = 1e-9,
) -> dict[str, Any]:
    """Evaluate an ODE solution on an explicitly specified time grid.

    Parameters
    ----------
    expression:
        Right-hand side expression, e.g. ``'-y'`` for dy/dt = -y.
    independent_variable:
        Independent variable name, typically ``'t'``.
    dependent_variable:
        Dependent variable name, e.g. ``'y'``.
    t_span:
        Integration interval ``[t_start, t_end]``.
    initial_state:
        Initial state vector ``[y0]`` or ``[y0_1, y0_2, ...]``.
    output_times:
        Explicit times at which the solution is reported. All times
        must lie within ``t_span``.
    method:
        Numerical integration method (default ``'RK45'``).
    relative_tolerance:
        Relative tolerance (default 1e-6).
    absolute_tolerance:
        Absolute tolerance (default 1e-9).

    Returns
    -------
    dict[str, Any]
        Structured ODE trajectory result with times and state values.
    """
    from numerawis.tools.differential_equations import (
        DifferentialEquationsTool,
    )

    n_states = len(initial_state)
    ode_func = _expression_to_ode_callable(
        expression,
        dependent_variable,
        independent_variable,
        n_states=n_states,
    )

    tool = DifferentialEquationsTool()
    return tool.trajectory(
        ode_func,
        t_span=tuple(t_span),
        initial_state=initial_state,
        output_times=output_times,
        method=method,
        relative_tolerance=relative_tolerance,
        absolute_tolerance=absolute_tolerance,
    )


def optimize(
    expression: str,
    variable: str,
    initial_guess: list[float],
    *,
    method: str | None = None,
    lower_bound: float | None = None,
    upper_bound: float | None = None,
) -> dict[str, Any]:
    """Minimize a mathematical expression given as a string.

    Parameters
    ----------
    expression:
        Objective expression to minimize, e.g. ``'(x - 3)**2 + 1'``.
    variable:
        Optimization variable name.
    initial_guess:
        Initial parameter vector.
    method:
        Optional optimization method.
    lower_bound:
        Optional lower bound for the variable.
    upper_bound:
        Optional upper bound for the variable.

    Returns
    -------
    dict[str, Any]
        Structured optimization result.
    """
    from numerawis.tools.optimization import OptimizationTool

    if isinstance(initial_guess, (int, float)):
        initial_guess = [float(initial_guess)]

    objective = _expression_to_multivar_callable(
        expression,
        [variable],
    )

    bounds = None
    if lower_bound is not None or upper_bound is not None:
        bounds = [(lower_bound, upper_bound)]

    tool = OptimizationTool()
    return tool.minimize(
        objective,
        [float(x) for x in initial_guess],
        method=method,
        bounds=bounds,
    )


def minimize_scalar(
    expression: str,
    variable: str,
    *,
    lower_bound: float | None = None,
    upper_bound: float | None = None,
    method: str | None = None,
) -> dict[str, Any]:
    """Minimize a one-dimensional scalar expression.

    Parameters
    ----------
    expression:
        Objective expression to minimize, e.g. ``'(x - 3)**2 + 1'``.
    variable:
        Optimization variable name.
    lower_bound:
        Optional lower bound for bounded optimization.
    upper_bound:
        Optional upper bound for bounded optimization.
    method:
        Optional optimization method ('brent', 'bounded', 'golden').

    Returns
    -------
    dict[str, Any]
        Structured scalar optimization result.
    """
    from numerawis.tools.optimization import OptimizationTool

    func = _expression_to_callable(expression, variable)

    bounds = None
    if lower_bound is not None and upper_bound is not None:
        bounds = (lower_bound, upper_bound)

    tool = OptimizationTool()
    return tool.minimize_scalar(
        func,
        bounds=bounds,
        method=method,
    )


def global_optimize(
    expression: str,
    variables: list[str],
    bounds: list[list[float]],
    *,
    seed: int | None = None,
    max_iterations: int = 1000,
    population_size: int = 15,
    tolerance: float = 0.01,
) -> dict[str, Any]:
    """Perform bounded global optimization using differential evolution.

    Parameters
    ----------
    expression:
        Objective expression to minimize, e.g. ``'x**2 + y**2'``.
    variables:
        List of variable names.
    bounds:
        List of [lower, upper] bounds for each variable.
    seed:
        Optional random seed for reproducibility.
    max_iterations:
        Maximum number of iterations.
    population_size:
        Population size multiplier.
    tolerance:
        Convergence tolerance.

    Returns
    -------
    dict[str, Any]
        Structured global optimization result.
    """
    from numerawis.tools.optimization import OptimizationTool

    objective = _expression_to_multivar_callable(
        expression, variables
    )

    finite_bounds = [(float(b[0]), float(b[1])) for b in bounds]

    tool = OptimizationTool()
    return tool.global_minimize(
        objective,
        finite_bounds,
        seed=seed,
        max_iterations=max_iterations,
        population_size=population_size,
        tolerance=tolerance,
    )


def least_squares(
    residual_expressions: list[str],
    variables: list[str],
    initial_guess: list[float],
    *,
    method: str = "trf",
) -> dict[str, Any]:
    """Fit parameters by nonlinear least squares.

    Parameters
    ----------
    residual_expressions:
        List of residual expressions, one per equation.
    variables:
        List of parameter variable names.
    initial_guess:
        Initial parameter vector.
    method:
        Optimization method ('trf' or 'dogbox').

    Returns
    -------
    dict[str, Any]
        Structured least-squares result.
    """
    from numerawis.tools.optimization import OptimizationTool

    engine = _get_sympy_engine()
    sympy_vars = [engine.coerce_symbol(v) for v in variables]
    parsed_expressions = [
        engine.parse(expr).symbolic for expr in residual_expressions
    ]

    def _residual(params: Any) -> Any:
        subs = {
            sv: float(p)
            for sv, p in zip(sympy_vars, params, strict=True)
        }
        return np.array(
            [float(expr.subs(subs)) for expr in parsed_expressions]
        )

    tool = OptimizationTool()
    return tool.least_squares(
        _residual,
        [float(x) for x in initial_guess],
        method=method,
    )


def grid_search(
    expression: str,
    variables: list[str],
    bounds: list[list[float]],
    *,
    points_per_dimension: int = 25,
) -> dict[str, Any]:
    """Perform a deterministic coarse grid search.

    Parameters
    ----------
    expression:
        Objective expression to minimize.
    variables:
        List of variable names.
    bounds:
        List of [lower, upper] bounds for each variable.
    points_per_dimension:
        Number of grid points per dimension.

    Returns
    -------
    dict[str, Any]
        Structured grid search result.
    """
    from numerawis.tools.optimization import OptimizationTool

    objective = _expression_to_multivar_callable(
        expression, variables
    )

    finite_bounds = [(float(b[0]), float(b[1])) for b in bounds]

    tool = OptimizationTool()
    return tool.grid_search(
        objective,
        finite_bounds,
        points_per_dimension=points_per_dimension,
    )


def monte_carlo_integral(
    expression: str,
    variable: str,
    lower: float,
    upper: float,
    n_samples: int = 10000,
    *,
    seed: int | None = None,
) -> dict[str, Any]:
    """Estimate a definite integral using Monte Carlo sampling.

    Parameters
    ----------
    expression:
        Integrand expression, e.g. ``'x**2'``.
    variable:
        Integration variable.
    lower:
        Lower bound.
    upper:
        Upper bound.
    n_samples:
        Number of samples.
    seed:
        Optional random seed.

    Returns
    -------
    dict[str, Any]
        Structured Monte Carlo integral result.
    """
    from numerawis.tools.simulation import SimulationTool

    func = _expression_to_callable(expression, variable)
    tool = SimulationTool()
    return tool.monte_carlo_integral(
        func,
        lower,
        upper,
        n_samples=n_samples,
        seed=seed,
    )


def find_root(
    expression: str,
    variable: str,
    initial_guess: float,
    *,
    tolerance: float = 1e-10,
) -> dict[str, Any]:
    """Find a root of a function numerically.

    Parameters
    ----------
    expression:
        Function expression, e.g. ``'x**2 - 4'``.
    variable:
        Variable name.
    initial_guess:
        Starting point.
    tolerance:
        Convergence tolerance.

    Returns
    -------
    dict[str, Any]
        Structured root-finding result.
    """
    from numerawis.tools.numerical_analysis import NumericalAnalysisTools

    func = _expression_to_callable(expression, variable)
    tool = NumericalAnalysisTools()
    return tool.find_root(
        func,
        initial_guess=initial_guess,
        method="newton",
        tolerance=tolerance,
    )


def numerical_differentiate(
    expression: str,
    variable: str,
    point: float,
    *,
    order: int = 1,
    step: float | None = None,
) -> dict[str, Any]:
    """Approximate the derivative of a function at a point.

    Parameters
    ----------
    expression:
        Function expression, e.g. ``'sin(x)'``.
    variable:
        Differentiation variable.
    point:
        Evaluation point.
    order:
        Derivative order.
    step:
        Finite difference step size.

    Returns
    -------
    dict[str, Any]
        Structured numerical derivative result.
    """
    from numerawis.tools.numerical_analysis import NumericalAnalysisTools

    func = _expression_to_callable(expression, variable)
    tool = NumericalAnalysisTools()

    kwargs: dict[str, Any] = {"order": order}
    if step is not None:
        kwargs["step"] = step

    return tool.differentiate(
        func,
        point,
        **kwargs,
    )


def numerical_integrate(
    expression: str,
    variable: str,
    lower: float,
    upper: float,
    *,
    steps: int = 1000,
) -> dict[str, Any]:
    """Approximate a definite integral numerically.

    Parameters
    ----------
    expression:
        Integrand expression, e.g. ``'x**2'``.
    variable:
        Integration variable.
    lower:
        Lower bound.
    upper:
        Upper bound.
    steps:
        Number of subintervals.

    Returns
    -------
    dict[str, Any]
        Structured numerical integral result.
    """
    from numerawis.tools.numerical_analysis import NumericalAnalysisTools

    func = _expression_to_callable(expression, variable)
    tool = NumericalAnalysisTools()
    return tool.integrate(
        func,
        lower,
        upper,
        method="trapezoid",
        max_subintervals=steps,
    )


def monte_carlo_mean(
    expression: str,
    variable: str,
    n_samples: int,
    *,
    seed: int | None = None,
) -> dict[str, Any]:
    """Estimate the mean of a function using Monte Carlo sampling.

    Parameters
    ----------
    expression:
        Function expression, e.g. ``'x**2'``.
    variable:
        Random variable name.
    n_samples:
        Number of Monte Carlo samples.
    seed:
        Optional random seed for reproducibility.

    Returns
    -------
    dict[str, Any]
        Structured Monte Carlo mean estimate result.
    """
    from numerawis.tools.simulation import SimulationTool

    func = _expression_to_callable(expression, variable)
    tool = SimulationTool()
    return tool.monte_carlo_mean(
        lambda rng: func(rng.random()),
        n_samples,
        seed=seed,
    )


def derivative_convergence(
    expression: str,
    variable: str,
    point: float,
    *,
    exact_derivative: float | None = None,
    method: str = "central",
) -> dict[str, Any]:
    """Study how finite-difference derivatives converge as step size decreases.

    Parameters
    ----------
    expression:
        Function expression, e.g. ``'sin(x)'``.
    variable:
        Differentiation variable.
    point:
        Evaluation point.
    exact_derivative:
        Optional known exact derivative for error computation.
    method:
        Difference scheme: ``'forward'``, ``'backward'``, or ``'central'``.

    Returns
    -------
    dict[str, Any]
        Structured derivative convergence result.
    """
    from numerawis.tools.numerical_analysis import NumericalAnalysisTools

    func = _expression_to_callable(expression, variable)
    tool = NumericalAnalysisTools()
    return tool.derivative_convergence(
        func,
        point,
        exact_derivative=exact_derivative,
        method=method,
    )


def compare_integration_methods(
    expression: str,
    variable: str,
    lower: float,
    upper: float,
    *,
    tolerance: float = 1e-10,
) -> dict[str, Any]:
    """Compare numerical integration results across different step sizes.

    Parameters
    ----------
    expression:
        Integrand expression, e.g. ``'x**2'``.
    variable:
        Integration variable.
    lower:
        Lower bound.
    upper:
        Upper bound.
    tolerance:
        Adaptive integration tolerance.

    Returns
    -------
    dict[str, Any]
        Structured integration comparison result.
    """
    from numerawis.tools.numerical_analysis import NumericalAnalysisTools

    func = _expression_to_callable(expression, variable)
    tool = NumericalAnalysisTools()
    return tool.compare_integration_methods(
        func,
        lower,
        upper,
        tolerance=tolerance,
    )


def compare_methods(
    expression: str,
    independent_variable: str,
    dependent_variable: str,
    t_span: list[float],
    initial_state: list[float],
    *,
    methods: list[str] | None = None,
    t_eval: list[float] | None = None,
    relative_tolerance: float = 1e-8,
    absolute_tolerance: float = 1e-10,
) -> dict[str, Any]:
    """Compare multiple ODE numerical methods on the same initial-value problem.

    Parameters
    ----------
    expression:
        Right-hand side expression, e.g. ``'-y'`` for dy/dt = -y.
    independent_variable:
        Independent variable name, typically ``'t'``.
    dependent_variable:
        Dependent variable name, e.g. ``'y'``.
    t_span:
        Integration interval ``[t_start, t_end]``.
    initial_state:
        Initial state vector.
    methods:
        List of ODE methods to compare (default: ``['RK45', 'DOP853']``).
    t_eval:
        Optional output times.
    relative_tolerance:
        Relative tolerance.
    absolute_tolerance:
        Absolute tolerance.

    Returns
    -------
    dict[str, Any]
        Comparison results including solutions and discrepancies.
    """
    from numerawis.tools.differential_equations import (
        DifferentialEquationsTool,
    )

    if methods is None:
        methods = ["RK45", "DOP853"]

    n_states = len(initial_state)
    ode_func = _expression_to_ode_callable(
        expression,
        dependent_variable,
        independent_variable,
        n_states=n_states,
    )

    tool = DifferentialEquationsTool()
    return tool.compare_methods(
        ode_func,
        tuple(t_span),
        initial_state,
        methods=methods,
        t_eval=t_eval if t_eval is not None else None,
        relative_tolerance=relative_tolerance,
        absolute_tolerance=absolute_tolerance,
    )


def find_all_roots(
    expression: str,
    variable: str,
    lower: float,
    upper: float,
    *,
    n_points: int = 200,
    tolerance: float = 1e-12,
) -> dict[str, Any]:
    """Find all roots of a function in a bracketed interval.

    Parameters
    ----------
    expression:
        Function expression, e.g. ``'x**2 - 4'``.
    variable:
        Variable name.
    lower:
        Left endpoint of the search interval.
    upper:
        Right endpoint of the search interval.
    n_points:
        Grid resolution for sign-change scanning.
    tolerance:
        Root precision tolerance.

    Returns
    -------
    dict[str, Any]
        Structured result with all found roots and residuals.
    """
    from numerawis.tools.numerical_analysis import NumericalAnalysisTools

    func = _expression_to_callable(expression, variable)
    tool = NumericalAnalysisTools()
    return tool.find_all_roots(
        func,
        lower,
        upper,
        n_points=n_points,
        tolerance=tolerance,
    )


def bracket_root(
    expression: str,
    variable: str,
    lower: float,
    upper: float,
    *,
    n_points: int = 100,
) -> dict[str, Any]:
    """Find intervals that bracket sign changes (potential roots).

    Parameters
    ----------
    expression:
        Function expression, e.g. ``'x**2 - 4'``.
    variable:
        Variable name.
    lower:
        Left endpoint of the search interval.
    upper:
        Right endpoint of the search interval.
    n_points:
        Grid resolution for scanning.

    Returns
    -------
    dict[str, Any]
        Structured result with bracket intervals and function values.
    """
    from numerawis.tools.numerical_analysis import NumericalAnalysisTools

    func = _expression_to_callable(expression, variable)
    tool = NumericalAnalysisTools()
    return tool.bracket_root(
        func,
        lower,
        upper,
        n_points=n_points,
    )


def verify_root(
    expression: str,
    variable: str,
    candidate_root: float,
    *,
    tolerance: float = 1e-12,
) -> dict[str, Any]:
    """Verify a candidate root by evaluating residuals and conditioning.

    Parameters
    ----------
    expression:
        Function expression, e.g. ``'x**2 - 4'``.
    variable:
        Variable name.
    candidate_root:
        The proposed root value to verify.
    tolerance:
        Acceptable residual threshold.

    Returns
    -------
    dict[str, Any]
        Structured result with residual, derivative, precision, and
        verification status.
    """
    from numerawis.tools.numerical_analysis import NumericalAnalysisTools

    func = _expression_to_callable(expression, variable)
    tool = NumericalAnalysisTools()
    return tool.verify_root(
        func,
        candidate_root,
        tolerance=tolerance,
    )


def linear_program(
    objective: list[float],
    *,
    inequality_matrix: list[list[float]] | None = None,
    inequality_bounds: list[list[float]] | None = None,
    equality_matrix: list[list[float]] | None = None,
    equality_bounds: list[list[float]] | None = None,
    bounds: list[list[float]] | None = None,
) -> dict[str, Any]:
    """Solve a linear programming problem (minimize c^T x).

    Parameters
    ----------
    objective:
        Coefficients of the linear objective function to minimize.
    inequality_matrix:
        Left-hand side matrix for inequality constraints (A_ub @ x <= b_ub).
    inequality_bounds:
        Right-hand side vector for inequality constraints.
    equality_matrix:
        Left-hand side matrix for equality constraints (A_eq @ x = b_eq).
    equality_bounds:
        Right-hand side vector for equality constraints.
    bounds:
        List of [lower, upper] bounds for each variable. Use None for
        unbounded.

    Returns
    -------
    dict[str, Any]
        Structured result with optimal value, solution vector, status,
        and solver diagnostics.
    """
    from numerawis.tools.optimization import OptimizationTool

    tool = OptimizationTool()
    return tool.linear_program(
        objective,
        inequality_matrix=inequality_matrix,
        inequality_bounds=inequality_bounds,
        equality_matrix=equality_matrix,
        equality_bounds=equality_bounds,
        bounds=bounds,
    )


def find_counterexample(
    predicate: str,
    variable: str,
    *,
    lower_bound: float = -10.0,
    upper_bound: float = 10.0,
    n_samples: int = 10000,
    seed: int = 0,
    variables: list[str] | None = None,
    bounds: list[list[float]] | None = None,
    methods: list[str] | None = None,
    shrink: bool = True,
    boundary_points: int = 50,
) -> dict[str, Any]:
    """Search for a counterexample where a mathematical predicate is false.

    Uses multiple independent search strategies to find values for which the
    predicate evaluates to false or negative.  Methods include random
    sampling, interval/grid search, boundary evaluation, and symbolic
    contradiction attempts.

    A single counterexample is sufficient to refute a universal claim; the
    absence of a counterexample is never treated as a proof.

    Parameters
    ----------
    predicate:
        Expression that should be non-negative for all values in the
        domain.  E.g. ``'x**2'`` is always >= 0, so no counterexample
        exists.
    variable:
        Primary variable name (used when *variables* is not given).
    lower_bound:
        Lower bound of the search domain (scalar case).
    upper_bound:
        Upper bound of the search domain (scalar case).
    n_samples:
        Number of random samples per strategy.
    seed:
        Random seed for reproducibility.
    variables:
        List of variable names for multivariate predicates.  When
        provided, *variable* is ignored and *bounds* (or the scalar
        defaults expanded to every dimension) defines the domain.
    bounds:
        Per-dimension ``[[lo, hi], ...]`` bounds.  Required when
        *variables* has more than one element; when omitted for a
        scalar problem, ``[[lower_bound, upper_bound]]`` is used.
    methods:
        Search strategies to employ.  Supported values:
        ``'random'``, ``'grid'``, ``'boundary'``, ``'symbolic'``.
        ``None`` (default) runs all available strategies.
    shrink:
        Attempt to shrink any discovered counterexample to a simpler
        value that still violates the predicate.
    boundary_points:
        Number of equally-spaced boundary samples along each edge
        of the search domain (used by the ``'boundary'`` strategy).

    Returns
    -------
    dict[str, Any]
        Structured counterexample-search result with fields for each
        method attempted, any counterexamples found, limitations, and
        whether the absence of a counterexample constitutes proof.
    """
    import math
    import random as _random

    import numpy as _np

    from numerawis.verification.counterexamples import (
        CounterexampleSearcher as _CES,
    )

    # -- Resolve variables and bounds --------------------------------------
    effective_variables: list[str] = (
        list(variables) if variables else [variable]
    )

    n_dims = len(effective_variables)

    if bounds is not None:
        if len(bounds) != n_dims:
            return {
                "status": "error",
                "result": "bounds_length_mismatch",
                "message": (
                    f"Expected {n_dims} bound pairs for "
                    f"{n_dims} variable(s), got {len(bounds)}."
                ),
            }
        effective_bounds = [(float(b[0]), float(b[1])) for b in bounds]
    else:
        effective_bounds = [
            (lower_bound, upper_bound)
        ] * n_dims

    all_methods = (
        methods
        if methods is not None
        else ["random", "grid", "boundary", "symbolic"]
    )

    # -- Build callable ---------------------------------------------------
    if n_dims == 1:
        func = _expression_to_callable(
            predicate, effective_variables[0]
        )

        def _eval_single(x: float) -> float:
            return func(x)

        def _eval_vec(arr: _np.ndarray) -> _np.ndarray:
            return _np.asarray(
                [_eval_single(float(v)) for v in arr.flat]
            ).reshape(arr.shape)
    else:
        raw_func = _expression_to_multivar_callable(
            predicate, effective_variables
        )

        def _eval_single(*xs: float) -> float:
            return raw_func(list(xs))

        def _eval_vec(arr: _np.ndarray) -> _np.ndarray:
            flat = arr.reshape(-1, n_dims)
            out = _np.empty(flat.shape[0])
            for i, row in enumerate(flat):
                out[i] = _eval_single(*row.tolist())
            return out.reshape(arr.shape[:-1]) if arr.ndim > 2 else out

    # -- Helper: create the search from raw points ------------------------
    searcher = _CES(seed=seed)

    methods_used: list[dict[str, Any]] = []
    all_counterexamples: list[dict[str, Any]] = []
    warnings: list[str] = []

    def _is_counterexample_value(val: float) -> bool:
        """A counterexample exists where the predicate is < 0 or False."""
        return bool(val < 0.0) or val is False  # noqa: E712

    # -- Method: random sampling ------------------------------------------
    if "random" in all_methods:
        try:
            rng = _random.Random(seed)
            total = 0
            ce_point = None
            ce_val = None

            if n_dims == 1:
                lo, hi = effective_bounds[0]
                for _ in range(n_samples):
                    x = rng.uniform(lo, hi)
                    val = _eval_single(x)
                    total += 1
                    if _is_counterexample_value(val):
                        ce_point = x
                        ce_val = val
                        break
            else:
                for _ in range(n_samples):
                    pt = tuple(
                        rng.uniform(lo, hi)
                        for lo, hi in effective_bounds
                    )
                    val = _eval_single(*pt)
                    total += 1
                    if _is_counterexample_value(val):
                        ce_point = list(pt)
                        ce_val = val
                        break

            random_result: dict[str, Any] = {
                "method": "random",
                "samples": total,
                "counterexample_found": ce_point is not None,
            }

            if ce_point is not None:
                if shrink and n_dims == 1:
                    shrunk = _shrink_scalar(
                        _eval_single,
                        float(ce_point),
                        effective_bounds[0],
                    )
                    random_result["counterexample"] = {
                        "point": shrunk,
                        "value": _eval_single(shrunk),
                    }
                else:
                    random_result["counterexample"] = {
                        "point": ce_point,
                        "value": _serialize_num(ce_val),
                    }
                all_counterexamples.append(
                    random_result["counterexample"]
                )
            else:
                random_result["message"] = (
                    "No counterexample found by random sampling."
                )

            methods_used.append(random_result)
        except Exception as exc:
            warnings.append(f"Random sampling failed: {exc}")

    # -- Method: grid search ----------------------------------------------
    if "grid" in all_methods:
        try:
            grid_n = max(
                2,
                int(round(n_samples ** (1.0 / max(n_dims, 1)))),
            )
            grids = [
                _np.linspace(lo, hi, grid_n)
                for lo, hi in effective_bounds
            ]
            mesh = _np.meshgrid(*grids, indexing="ij")
            coords = _np.stack(mesh, axis=-1)
            flat_coords = coords.reshape(-1, n_dims)
            vals = _eval_vec(coords)

            flat_vals = vals.ravel()
            mask = _np.array(
                [_is_counterexample_value(v) for v in flat_vals],
                dtype=bool,
            )
            ce_idx = _np.where(mask)[0]

            grid_result: dict[str, Any] = {
                "method": "grid",
                "grid_resolution": grid_n,
                "total_points": int(flat_coords.shape[0]),
                "counterexample_found": len(ce_idx) > 0,
            }

            if len(ce_idx) > 0:
                best = ce_idx[0]
                pt = flat_coords[best].tolist()
                grid_result["counterexample"] = {
                    "point": pt if n_dims > 1 else pt[0],
                    "value": _serialize_num(flat_vals[best]),
                }
                all_counterexamples.append(
                    grid_result["counterexample"]
                )
            else:
                grid_result["message"] = (
                    "No counterexample found on the grid."
                )

            methods_used.append(grid_result)
        except Exception as exc:
            warnings.append(f"Grid search failed: {exc}")

    # -- Method: boundary search ------------------------------------------
    if "boundary" in all_methods:
        try:
            boundary_found = False
            boundary_pt = None
            boundary_val = None
            total_boundary = 0

            if n_dims == 1:
                lo, hi = effective_bounds[0]
                candidates = []
                step = (hi - lo) / max(boundary_points, 1)
                for i in range(boundary_points + 1):
                    candidates.append(lo + i * step)
                # Also add immediate neighbours of boundaries
                eps = step * 0.01 if step > 0 else 1e-6
                candidates.extend([lo + eps, hi - eps, lo, hi])

                for x in candidates:
                    total_boundary += 1
                    val = _eval_single(x)
                    if _is_counterexample_value(val):
                        boundary_found = True
                        boundary_pt = x
                        boundary_val = val
                        break
            else:
                # For multi-dim: evaluate along edges of the box
                for dim in range(n_dims):
                    n_edge = boundary_points
                    lo_edge = list(effective_bounds[dim])
                    grids_edge = _np.linspace(
                        lo_edge[0], lo_edge[1], n_edge
                    )
                    for val_at in grids_edge:
                        pt = list(effective_bounds)
                        pt[dim] = (val_at, val_at)
                        pt_tuples = tuple(
                            p[0] for p in pt
                        )
                        total_boundary += 1
                        val = _eval_single(*pt_tuples)
                        if _is_counterexample_value(val):
                            boundary_found = True
                            boundary_pt = list(pt_tuples)
                            boundary_val = val
                            break
                    if boundary_found:
                        break

            boundary_result: dict[str, Any] = {
                "method": "boundary",
                "samples": total_boundary,
                "counterexample_found": boundary_found,
            }

            if boundary_found:
                boundary_result["counterexample"] = {
                    "point": boundary_pt,
                    "value": _serialize_num(boundary_val),
                }
                all_counterexamples.append(
                    boundary_result["counterexample"]
                )
            else:
                boundary_result["message"] = (
                    "No counterexample found at boundary points."
                )

            methods_used.append(boundary_result)
        except Exception as exc:
            warnings.append(f"Boundary search failed: {exc}")

    # -- Method: symbolic contradiction -----------------------------------
    if "symbolic" in all_methods and n_dims == 1:
        try:
            sym_result = _symbolic_counterexample_search(
                predicate,
                effective_variables[0],
                effective_bounds[0],
            )
            methods_used.append(sym_result)
            if sym_result.get("counterexample_found"):
                all_counterexamples.append(
                    sym_result["counterexample"]
                )
        except Exception as exc:
            warnings.append(f"Symbolic search failed: {exc}")

    # -- Aggregate results ------------------------------------------------
    found = len(all_counterexamples) > 0
    strongest = None
    if all_counterexamples:
        # Pick the one with the most negative value (strongest refutation)
        best_score = float("inf")
        for ce in all_counterexamples:
            v = ce.get("value")
            if v is not None and _is_numeric_val(v):
                if float(v) < best_score:
                    best_score = float(v)
                    strongest = ce
        if strongest is None:
            strongest = all_counterexamples[0]

    return {
        "status": "success",
        "result": "counterexample_found" if found else "none_found",
        "counterexample_found": found,
        "counterexamples": all_counterexamples,
        "strongest_counterexample": strongest,
        "methods": methods_used,
        "search_domain": {
            "variables": effective_variables,
            "bounds": [
                {"variable": v, "lower": b[0], "upper": b[1]}
                for v, b in zip(
                    effective_variables,
                    effective_bounds,
                    strict=True,
                )
            ],
        },
        "total_methods": len(methods_used),
        "seed": seed,
        "assumptions": [
            "Counterexample search is finite and incomplete.",
            "Absence of counterexample does not constitute proof.",
        ],
        "limitations": [
            f"Searched using {len(methods_used)} method(s): "
            + ", ".join(m["method"] for m in methods_used)
            + ".",
            "Results are limited to the specified search domain.",
            "A more exhaustive search might find counterexamples "
            "outside the tested domain or with more samples.",
        ],
        "warnings": warnings,
    }


def _is_counterexample_value(val: Any) -> bool:
    """A counterexample exists where the predicate is < 0 or False."""
    return bool(val < 0.0) or val is False  # noqa: E712


def _is_numeric_val(val: Any) -> bool:
    """Check if a value is numeric (int, float, or numpy number)."""
    import numpy as _np

    if isinstance(val, (int, float)):
        return True
    if isinstance(val, _np.integer):
        return True
    if isinstance(val, _np.floating):
        return True
    return False


def _serialize_num(val: Any) -> Any:
    """Serialize a numeric value for JSON output."""
    import numpy as _np

    if isinstance(val, _np.integer):
        return int(val)
    if isinstance(val, _np.floating):
        return float(val)
    return val


def _shrink_scalar(
    func: Any,
    ce: float,
    bounds: tuple[float, float],
    n_steps: int = 20,
) -> float:
    """Try to shrink a 1-D counterexample toward a simpler value."""
    lo, hi = bounds
    best = ce
    best_val = func(ce)
    eps = (hi - lo) / max(n_steps, 1)

    for candidate in [0.0, ce / 2, ce * 0.1, ce * 0.9]:
        if lo <= candidate <= hi:
            val = func(candidate)
            if _is_counterexample_value(val) and abs(val) > abs(best_val):
                best = candidate
                best_val = val

    # Try points between 0 and counterexample
    if ce != 0:
        for frac in (0.1, 0.25, 0.5, 0.75, 0.9):
            x = ce * frac
            if lo <= x <= hi:
                val = func(x)
                if _is_counterexample_value(val):
                    if abs(val) > abs(best_val):
                        best = x
                        best_val = val

    return best


def _symbolic_counterexample_search(
    predicate: str,
    variable: str,
    bounds: tuple[float, float],
) -> dict[str, Any]:
    """Attempt symbolic analysis to find or characterize counterexamples."""
    engine = _get_sympy_engine()
    parsed = engine.parse(predicate)
    sym_var = engine.coerce_symbol(variable)
    sympy_expr = parsed.symbolic

    try:
        from sympy import (
            S,
            diff,
            solve,
            oo,
            Interval,
            Union,
        )

        # Try to find zeros (where predicate = 0)
        zeros = solve(sympy_expr, sym_var)

        # Try to find where predicate < 0
        negative_set = None
        try:
            from sympy import StrictLessThan, LessThan
            neg_cond = sympy_expr < 0
            neg_solutions = solve(neg_cond, sym_var)
            negative_set = neg_solutions
        except Exception:
            pass

        # Evaluate at zeros to find sign changes
        counterexample = None
        for z in zeros:
            try:
                val = float(sympy_expr.subs({sym_var: z}))
                if _is_counterexample_value(val):
                    counterexample = {
                        "point": float(z),
                        "value": val,
                        "origin": "symbolic_zero",
                    }
                    break
            except (TypeError, ValueError):
                continue

        # Check sign of expression between zeros
        if counterexample is None:
            test_points = [bounds[0], bounds[1]]
            for z in zeros:
                try:
                    z_val = float(z)
                    if bounds[0] <= z_val <= bounds[1]:
                        test_points.extend(
                            [z_val - 0.01, z_val + 0.01]
                        )
                except (TypeError, ValueError):
                    continue

            for x in test_points:
                try:
                    val = float(sympy_expr.subs({sym_var: x}))
                    if _is_counterexample_value(val):
                        counterexample = {
                            "point": x,
                            "value": val,
                            "origin": "symbolic_sign_test",
                        }
                        break
                except (TypeError, ValueError):
                    continue

        found = counterexample is not None
        result: dict[str, Any] = {
            "method": "symbolic",
            "counterexample_found": found,
        }

        if found:
            result["counterexample"] = counterexample
            result["message"] = (
                "Symbolic analysis found a point where the predicate "
                "evaluates to a negative value."
            )
        else:
            symbolic_zeros = [
                float(z) for z in zeros
                if _is_numeric_val(z)
            ]
            result["message"] = (
                "Symbolic analysis did not find a contradiction. "
                f"Zeros found at {symbolic_zeros}. "
                "The expression may be non-negative everywhere."
            )
            result["symbolic_zeros"] = symbolic_zeros

        return result
    except Exception as exc:
        return {
            "method": "symbolic",
            "counterexample_found": False,
            "message": f"Symbolic analysis could not complete: {exc}",
        }


def numerical_residual(
    expression: str,
    variable: str,
    candidate_root: float,
) -> dict[str, Any]:
    """Evaluate a scalar function at a candidate root and report the residual.

    Parameters
    ----------
    expression:
        Function expression, e.g. ``'x**2 - 4'``.
    variable:
        Variable name.
    candidate_root:
        The proposed root value.

    Returns
    -------
    dict[str, Any]
        Structured result with residual, absolute residual, and
        verification status.
    """
    from numerawis.tools.numerical_analysis import NumericalAnalysisTools

    func = _expression_to_callable(expression, variable)
    tool = NumericalAnalysisTools()
    return tool.residual(func, candidate_root)


def numerical_derivative_convergence(
    expression: str,
    variable: str,
    point: float,
    *,
    exact_derivative: float | None = None,
    step_sizes: list[float] | None = None,
    order: int = 1,
) -> dict[str, Any]:
    """Analyze convergence of numerical derivative approximations.

    Parameters
    ----------
    expression:
        Function expression, e.g. ``'sin(x)'``.
    variable:
        Differentiation variable.
    point:
        Evaluation point.
    exact_derivative:
        Optional known exact derivative for error computation.
    step_sizes:
        Optional list of step sizes to test.
    order:
        Derivative order.

    Returns
    -------
    dict[str, Any]
        Structured result with convergence analysis, observed order,
        extrapolated value, and error estimates.
    """
    from numerawis.tools.numerical_analysis import NumericalAnalysisTools

    func = _expression_to_callable(expression, variable)
    tool = NumericalAnalysisTools()
    return tool.derivative_convergence(
        func,
        point,
        exact_derivative=exact_derivative,
        step_sizes=step_sizes,
        order=order,
    )


def numerical_compare_integration_methods(
    expression: str,
    variable: str,
    lower: float,
    upper: float,
) -> dict[str, Any]:
    """Compare multiple numerical integration methods on the same integrand.

    Parameters
    ----------
    expression:
        Integrand expression, e.g. ``'x**2'``.
    variable:
        Integration variable.
    lower:
        Lower bound.
    upper:
        Upper bound.

    Returns
    -------
    dict[str, Any]
        Structured results from each method with comparison and
        discrepancy analysis.
    """
    from numerawis.tools.numerical_analysis import NumericalAnalysisTools

    func = _expression_to_callable(expression, variable)
    tool = NumericalAnalysisTools()
    return tool.compare_integration_methods(func, lower, upper)


def simulate_ode_euler(
    expression: str,
    independent_variable: str,
    dependent_variable: str,
    t_span: list[float],
    initial_state: list[float],
    dt: float,
) -> dict[str, Any]:
    """Simulate an ODE using the forward Euler method.

    Parameters
    ----------
    expression:
        Right-hand side expression, e.g. ``'-y'`` for dy/dt = -y.
    independent_variable:
        Independent variable name, typically ``'t'``.
    dependent_variable:
        Dependent variable name, e.g. ``'y'``.
    t_span:
        Integration interval ``[t_start, t_end]``.
    initial_state:
        Initial state vector ``[y0]``.
    dt:
        Time step for the Euler method.

    Returns
    -------
    dict[str, Any]
        Structured ODE solution result.
    """
    from numerawis.tools.simulation import SimulationTool

    n_states = len(initial_state)
    ode_func = _expression_to_ode_callable(
        expression,
        dependent_variable,
        independent_variable,
        n_states=n_states,
    )
    tool = SimulationTool()
    return tool.simulate_ode_euler(
        ode_func,
        t_span[0],
        initial_state[0],
        t_span[1],
        max(1, int((t_span[1] - t_span[0]) / dt)),
    )


def simulate_ode_rk4(
    expression: str,
    independent_variable: str,
    dependent_variable: str,
    t_span: list[float],
    initial_state: list[float],
    dt: float,
) -> dict[str, Any]:
    """Simulate an ODE using the classical 4th-order Runge-Kutta method.

    Parameters
    ----------
    expression:
        Right-hand side expression, e.g. ``'-y'`` for dy/dt = -y.
    independent_variable:
        Independent variable name, typically ``'t'``.
    dependent_variable:
        Dependent variable name, e.g. ``'y'``.
    t_span:
        Integration interval ``[t_start, t_end]``.
    initial_state:
        Initial state vector ``[y0]``.
    dt:
        Time step for the RK4 method.

    Returns
    -------
    dict[str, Any]
        Structured ODE solution result.
    """
    from numerawis.tools.simulation import SimulationTool

    n_states = len(initial_state)
    ode_func = _expression_to_ode_callable(
        expression,
        dependent_variable,
        independent_variable,
        n_states=n_states,
    )
    tool = SimulationTool()
    return tool.simulate_ode_rk4(
        ode_func,
        t_span[0],
        initial_state[0],
        t_span[1],
        max(1, int((t_span[1] - t_span[0]) / dt)),
    )


def simulation_compare_ode_methods(
    expression: str,
    independent_variable: str,
    dependent_variable: str,
    t_span: list[float],
    initial_state: list[float],
    dt: float,
) -> dict[str, Any]:
    """Compare Euler, RK4, and scipy integrators on the same ODE problem.

    Parameters
    ----------
    expression:
        Right-hand side expression, e.g. ``'-y'`` for dy/dt = -y.
    independent_variable:
        Independent variable name, typically ``'t'``.
    dependent_variable:
        Dependent variable name, e.g. ``'y'``.
    t_span:
        Integration interval ``[t_start, t_end]``.
    initial_state:
        Initial state vector ``[y0]``.
    dt:
        Time step for fixed-step methods.

    Returns
    -------
    dict[str, Any]
        Comparison results including solutions and discrepancy analysis.
    """
    from numerawis.tools.simulation import SimulationTool

    n_states = len(initial_state)
    ode_func = _expression_to_ode_callable(
        expression,
        dependent_variable,
        independent_variable,
        n_states=n_states,
    )
    tool = SimulationTool()
    return tool.compare_ode_methods(
        ode_func,
        t_span[0],
        initial_state[0],
        t_span[1],
        max(1, int((t_span[1] - t_span[0]) / dt)),
    )


def estimate_probability(
    expression: str,
    variable: str,
    samples: int,
    *,
    lower_bound: float = -10.0,
    upper_bound: float = 10.0,
    seed: int | None = 0,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Estimate the probability that a predicate holds over a domain.

    Parameters
    ----------
    expression:
        Expression that should be non-negative when true,
        e.g. ``'x**2 - 4'`` is true when the expression is >= 0.
    variable:
        Variable name.
    samples:
        Number of Monte Carlo samples.
    lower_bound:
        Domain lower bound.
    upper_bound:
        Domain upper bound.
    seed:
        Optional random seed for reproducibility.
    confidence:
        Confidence level for the interval.

    Returns
    -------
    dict[str, Any]
        Estimated probability, standard error, and confidence interval.
    """
    from numerawis.tools.simulation import SimulationTool

    func = _expression_to_callable(expression, variable)

    def _event(rng: Any) -> bool:
        x = lower_bound + rng.random() * (upper_bound - lower_bound)
        return float(func(x)) >= 0

    tool = SimulationTool()
    return tool.estimate_probability(
        _event,
        samples,
        seed=seed,
        confidence=confidence,
    )


def angle(
    vector_a: list[float],
    vector_b: list[float],
    *,
    unit: str = "radians",
) -> dict[str, Any]:
    """Compute the angle between two vectors (MCP-compatible)."""
    from numerawis.tools.geometry import get_geometry_tool
    return get_geometry_tool().angle(vector_a, vector_b, unit=unit)


def vector(
    point_a: list[float],
    point_b: list[float],
) -> dict[str, Any]:
    """Compute the vector from point_a to point_b (MCP-compatible)."""
    from numerawis.tools.geometry import get_geometry_tool
    return get_geometry_tool().vector(point_a, point_b)


def norm(
    vector: list[float],
    *,
    order: float = 2.0,
) -> dict[str, Any]:
    """Compute the norm (magnitude) of a vector (MCP-compatible)."""
    from numerawis.tools.geometry import get_geometry_tool
    return get_geometry_tool().norm(vector, order=order)


def median(values: list[float]) -> dict[str, Any]:
    """Compute the median of a dataset (MCP-compatible)."""
    from numerawis.tools.statistics import get_statistics_tool
    return get_statistics_tool().median(values)


def mode(values: list[float]) -> dict[str, Any]:
    """Compute the mode(s) of a dataset (MCP-compatible)."""
    from numerawis.tools.statistics import get_statistics_tool
    return get_statistics_tool().mode(values)


def percentile(values: list[float], percentile: float) -> dict[str, Any]:
    """Compute a specific percentile of a dataset (MCP-compatible)."""
    from numerawis.tools.statistics import get_statistics_tool
    return get_statistics_tool().percentile(values, percentile)


def quantile(values: list[float], probability: float) -> dict[str, Any]:
    """Compute a quantile of a dataset (MCP-compatible)."""
    from numerawis.tools.statistics import get_statistics_tool
    return get_statistics_tool().quantile(values, probability)


def normalize(expression: str) -> dict[str, Any]:
    """Normalize a logical expression (MCP-compatible, accepts str only)."""
    from numerawis.tools.logic import get_logic_tool
    return get_logic_tool().normalize(expression)


def integer_programming(
    objective: list[float],
    *,
    inequality_matrix: list[list[float]] | None = None,
    inequality_bounds: list[list[float]] | None = None,
    equality_matrix: list[list[float]] | None = None,
    equality_bounds: list[list[float]] | None = None,
    bounds: list[list[float]] | None = None,
) -> dict[str, Any]:
    """Solve an all-integer linear program (MCP-compatible).

    Parameters
    ----------
    objective:
        Coefficients of the linear objective to minimize.
    inequality_matrix:
        Left-hand side of inequality constraints A_ub @ x <= b_ub.
    inequality_bounds:
        Right-hand side of inequality constraints.
    equality_matrix:
        Left-hand side of equality constraints A_eq @ x = b_eq.
    equality_bounds:
        Right-hand side of equality constraints.
    bounds:
        List of [lower, upper] for each variable.

    Returns
    -------
    dict[str, Any]
        Structured result with optimal value, solution vector, status,
        and diagnostics.
    """
    from numerawis.tools.optimization import OptimizationTool

    tool = OptimizationTool()
    return tool.integer_programming(
        objective,
        inequality_matrix=inequality_matrix,
        inequality_bounds=inequality_bounds,
        equality_matrix=equality_matrix,
        equality_bounds=equality_bounds,
        bounds=bounds,
    )


def mixed_integer_programming(
    objective: list[float],
    *,
    integer_variables: list[int] | None = None,
    inequality_matrix: list[list[float]] | None = None,
    inequality_bounds: list[list[float]] | None = None,
    equality_matrix: list[list[float]] | None = None,
    equality_bounds: list[list[float]] | None = None,
    bounds: list[list[float]] | None = None,
) -> dict[str, Any]:
    """Solve a mixed-integer linear program (MCP-compatible).

    Parameters
    ----------
    objective:
        Coefficients of the linear objective to minimize.
    integer_variables:
        Indices of variables that must be integers. If None, all are integer.
    inequality_matrix:
        Left-hand side of inequality constraints A_ub @ x <= b_ub.
    inequality_bounds:
        Right-hand side of inequality constraints.
    equality_matrix:
        Left-hand side of equality constraints A_eq @ x = b_eq.
    equality_bounds:
        Right-hand side of equality constraints.
    bounds:
        List of [lower, upper] for each variable.

    Returns
    -------
    dict[str, Any]
        Structured result with optimal value, solution vector, status,
        and diagnostics.
    """
    from numerawis.tools.optimization import OptimizationTool

    tool = OptimizationTool()
    return tool.mixed_integer_programming(
        objective,
        integer_variables=integer_variables,
        inequality_matrix=inequality_matrix,
        inequality_bounds=inequality_bounds,
        equality_matrix=equality_matrix,
        equality_bounds=equality_bounds,
        bounds=bounds,
    )


def constraint_optimization(
    objective: str,
    variables: list[str],
    *,
    equalities: list[str] | None = None,
    inequalities: list[str] | None = None,
    bounds: list[list[float]] | None = None,
    initial_guess: list[float] | None = None,
    method: str | None = None,
) -> dict[str, Any]:
    """Minimize an expression subject to expression-based constraints.

    Parameters
    ----------
    objective:
        Expression to minimize, e.g. ``'(x-1)**2 + (y-2)**2'``.
    variables:
        Declared variable names.
    equalities:
        Expressions that must equal zero (or ``lhs = rhs`` forms).
    inequalities:
        Expressions that must be >= 0 (or ``lhs >= rhs`` forms).
    bounds:
        List of [lower, upper] for each variable.
    initial_guess:
        Optional starting point.
    method:
        Optional SciPy method (SLSQP default with constraints).

    Returns
    -------
    dict[str, Any]
        Structured result with solution point, objective value,
        constraint residuals, active constraints, and convergence status.
    """
    from numerawis.tools.optimization import OptimizationTool

    tool = OptimizationTool()
    return tool.constraint_optimization(
        objective,
        variables,
        equalities=equalities,
        inequalities=inequalities,
        bounds=bounds,
        initial_guess=initial_guess,
        method=method,
    )


def root_sensitivity(
    expression: str,
    variable: str,
    root: float,
    *,
    perturbations: list[float] | None = None,
) -> dict[str, Any]:
    """Analyze how a root shifts under small function perturbations.

    Parameters
    ----------
    expression:
        Function expression, e.g. ``'x**2 - 4'``.
    variable:
        Variable name.
    root:
        The candidate root to analyze.
    perturbations:
        Optional list of perturbation magnitudes.

    Returns
    -------
    dict[str, Any]
        Root shift data, estimated sensitivity, and verification.
    """
    from numerawis.tools.numerical_analysis import NumericalAnalysisTools

    func = _expression_to_callable(expression, variable)
    tool = NumericalAnalysisTools()
    return tool.root_sensitivity(
        func,
        root,
        perturbations=perturbations,
    )


def schur_decomposition(
    matrix: list[list[float]],
) -> dict[str, Any]:
    """Compute the Schur decomposition of a square matrix.

    Parameters
    ----------
    matrix:
        Square matrix as a list of lists.

    Returns
    -------
    dict[str, Any]
        T (quasi-upper-triangular) and Z (unitary) such that A = Z T Z^H.
    """
    from numerawis.tools.linear_algebra import LinearAlgebraTool

    tool = LinearAlgebraTool()
    return tool.schur_decomposition(matrix)


__all__ = [
    "angle",
    "bracket_root",
    "compare_integration_methods",
    "compare_methods",
    "constraint_optimization",
    "derivative_convergence",
    "estimate_probability",
    "find_all_roots",
    "find_counterexample",
    "find_root",
    "global_optimize",
    "grid_search",
    "integer_programming",
    "least_squares",
    "linear_program",
    "median",
    "minimize_scalar",
    "mixed_integer_programming",
    "mode",
    "norm",
    "normalize",
    "monte_carlo_integral",
    "monte_carlo_mean",
    "numerical_compare_integration_methods",
    "numerical_derivative_convergence",
    "numerical_differentiate",
    "numerical_integrate",
    "numerical_residual",
    "optimize",
    "percentile",
    "quantile",
    "root_sensitivity",
    "schur_decomposition",
    "simulate_ode_euler",
    "simulate_ode_rk4",
    "simulation_compare_ode_methods",
    "solve_ode",
    "vector",
    "verify_root",
]
