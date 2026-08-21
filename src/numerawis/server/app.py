"""MCP application entry point for Numerawis.

This module composes the Numerawis mathematical tools with the MCP server.

The application layer owns protocol-facing registration and transport
startup. Mathematical implementations remain in ``tools/``, ``engines/``,
and ``verification/``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from mcp.server import MCPServer

from numerawis.server.config import ServerConfig, load_config
from numerawis.server.errors import (
    ServerInitializationError,
    ToolRegistrationError,
)
from numerawis.server.registry import (
    RegisteredTool,
    ToolRegistry,
)
from numerawis.tools import (
    add,
    add_quantities,
    algebraic_continued_fraction,
    algebraic_simplify,
    all_pairs_shortest_paths,
    analyticity_check,
    analyze_distribution,
    analyze_dynamical_system,
    analyze_expression,
    analyze_function,
    analyze_matrix,
    angle,
    anova,
    asymptotic_behavior,
    autodiff_gradient,
    autodiff_hessian,
    autodiff_jacobian,
    autodiff_jvp,
    autodiff_vjp,
    bayes_theorem,
    bell,
    bifurcation_analysis,
    binomial_coefficient,
    binomial_distribution,
    binomial_mean,
    binomial_probability,
    binomial_variance,
    bootstrap_mean,
    bracket_root,
    branching_process,
    calculate,
    calculus_differentiate,
    calculus_integrate,
    calculus_limit,
    calculus_series,
    catalan,
    centrality_degree,
    characteristic_polynomial,
    check_dimensions,
    check_sat,
    check_solution,
    chi_square_test,
    cholesky_decomposition,
    circle,
    classify_singularity,
    cohens_d,
    combinations,
    combinations_with_replacement,
    compare_derivatives,
    compare_numerical_methods,
    compare_distributions,
    compare_expressions,
    compare_growth_rates,
    compare_optimizers,
    compare_root_methods,
    compare_series,
    complex_conjugate,
    complex_polar_form,
    complex_residue,
    complex_roots,
    complex_simplify,
    compositions,
    condition_number,
    conditional_probability,
    confidence_interval_mean,
    connected_components,
    contour_integral,
    convergence_analysis,
    convert_units,
    correlation,
    correlation_test,
    covariance,
    cross_product,
    derangements,
    determinant,
    directional_derivative,
    discrete_variance,
    distance,
    distribution_cdf,
    distribution_entropy,
    distribution_mean,
    distribution_pdf,
    distribution_pmf,
    distribution_quantile,
    distribution_sample,
    distribution_variance,
    divide,
    divisors,
    domain_analysis,
    dot_product,
    durbin_watson,
    eigenvalues,
    eigenvectors,
    einsum,
    entails,
    equivalent,
    estimate_probability,
    euler_totient,
    evaluate,
    exact_compare,
    expand,
    expectation,
    expression_symbols,
    expression_to_latex,
    extended_gcd,
    factor,
    factorial,
    find_all_roots,
    find_equilibria,
    find_model,
    find_root,
    find_singularities,
    fisher_exact_test,
    fit_distribution,
    compare_distributions,
    fourier_transform,
    gcd,
    geometric_brownian_motion,
    gradient,
    graph_coloring,
    hessian,
    horizontal_asymptotes,
    independent_t_test,
    integer_partition_number,
    integer_roots,
    interpolate,
    inverse_fourier_transform,
    inverse_laplace_transform,
    inverse_matrix,
    inverse_z_transform,
    is_bipartite,
    is_contradiction,
    is_invertible,
    is_orthogonal,
    is_positive_definite,
    is_positive_semidefinite,
    is_unitary,
    is_prime,
    is_symmetric,
    is_tautology,
    is_tree,
    integer_programming,
    interval_add,
    interval_evaluate,
    interval_integrate,
    interval_multiply,
    interval_root,
    interval_solve,
    jacobi_symbol,
    jacobian_at_equilibrium,
    kronecker_product,
    kurtosis,
    laplace_transform,
    lcm,
    legendre_symbol,
    line_intersection,
    linear_regression,
    linearize_system,
    logistic_regression,
    lu_decomposition,
    lyapunov_exponent,
    mann_whitney,
    markov_chain,
    matrix_add,
    matrix_condition,
    matrix_multiply,
    matrix_norm,
    matrix_power,
    matrix_rank,
    matrix_subtract,
    maximum_flow,
    mean,
    median,
    midpoint,
    minimal_polynomial,
    minimum_spanning_tree,
    mixed_integer_programming,
    mobius,
    mode,
    modular_inverse,
    modular_power,
    moebius_mu,
    monte_carlo_integral,
    monte_carlo_mean,
    multinomial,
    multinomial_from_total,
    multiply,
    multiply_quantities,
    next_prime,
    norm,
    normality_test,
    normalize,
    nullclines,
    numerical_compare_integration_methods,
    numerical_derivative_convergence,
    numerical_differentiate,
    numerical_integrate,
    numerical_residual,
    oblique_asymptotes,
    occupancy_count,
    one_sample_t_test,
    optimization_diagnostics,
    optimize,
    paired_t_test,
    percentile,
    permutations,
    phase_portrait,
    plot_convergence,
    plot_error,
    plot_function,
    plot_heatmap,
    plot_histogram,
    plot_lines,
    plot_scatter,
    polygon_area,
    polygon_centroid,
    polynomial_regression,
    previous_prime,
    prime_factors,
    probability_mass_check,
    project_point_onto_line,
    robust_regression,
    proof_evidence,
    qr_decomposition,
    quantile,
    random_walk,
    random_walk_ensemble,
    rational_approximation,
    recurrence_generate,
    recurrence_solve,
    regression_diagnostics,
    richardson_extrapolation,
    root_sensitivity,
    sample_distribution,
    satisfiable_with,
    schur_decomposition,
    sequence_convergence,
    sequence_generate,
    sequence_limit,
    series_convergence,
    series_sum,
    identify_sequence,
    shortest_path,
    simplify,
    simplify_units,
    simulate_ode_euler,
    simulate_ode_rk4,
    simulation_compare_ode_methods,
    skewness,
    solve_equation,
    solve_heat_equation,
    solve_inequality,
    solve_laplace_equation,
    solve_linear_system,
    solve_numeric,
    solve_ode,
    solve_polynomial,
    solve_poisson_equation,
    solve_system,
    solve_wave_equation,
    spearman_correlation,
    sphere,
    sphere_distance,
    stability_analysis,
    stability_of_equilibrium,
    standard_deviation,
    stationary_points,
    statistics_covariance,
    statistics_entropy,
    statistics_variance,
    stirling_first_kind,
    stirling_second_kind,
    strongly_connected_components,
    substitute,
    subtract,
    summary,
    svd_decomposition,
    symbolic_apart,
    symbolic_cancel,
    symbolic_solve,
    symbolic_together,
    taylor_polynomial,
    tensor_contract,
    tensor_dot,
    tensor_norm,
    tensor_product,
    tensor_trace,
    tensor_transpose,
    topological_sort,
    totient,
    trace,
    transpose,
    triangle_area,
    truth_table,
    vector,
    verify_claim,
    verify_numerical_result,
    verify_physical_equation,
    verify_root,
    vertical_asymptotes,
    wilcoxon,
    z_scores,
    z_transform,
)
from numerawis.tools.mcp_wrappers import (
    angle as mcp_angle,
    bracket_root as mcp_bracket_root,
    compare_integration_methods as mcp_compare_integration_methods,
    compare_methods as mcp_compare_methods,
    derivative_convergence as mcp_derivative_convergence,
    estimate_probability as mcp_estimate_probability,
    find_all_roots as mcp_find_all_roots,
    find_counterexample as mcp_find_counterexample,
    find_root as mcp_find_root,
    global_optimize as mcp_global_optimize,
    grid_search as mcp_grid_search,
    integer_programming as mcp_integer_programming,
    least_squares as mcp_least_squares,
    linear_program as mcp_linear_program,
    constraint_optimization as mcp_constraint_optimization,
    median as mcp_median,
    minimize_scalar as mcp_minimize_scalar,
    mixed_integer_programming as mcp_mixed_integer_programming,
    mode as mcp_mode,
    norm as mcp_norm,
    normalize as mcp_normalize,
    monte_carlo_integral as mcp_monte_carlo_integral,
    monte_carlo_mean as mcp_monte_carlo_mean,
    numerical_compare_integration_methods as mcp_numerical_compare_integration_methods,
    numerical_derivative_convergence as mcp_numerical_derivative_convergence,
    numerical_differentiate as mcp_numerical_differentiate,
    numerical_integrate as mcp_numerical_integrate,
    numerical_residual as mcp_numerical_residual,
    optimize as mcp_optimize,
    percentile as mcp_percentile,
    quantile as mcp_quantile,
    root_sensitivity as mcp_root_sensitivity,
    schur_decomposition as mcp_schur_decomposition,
    simulate_ode_euler as mcp_simulate_ode_euler,
    simulate_ode_rk4 as mcp_simulate_ode_rk4,
    simulation_compare_ode_methods as mcp_simulation_compare_ode_methods,
    solve_ode as mcp_solve_ode,
    trajectory as mcp_trajectory,
    vector as mcp_vector,
    verify_root as mcp_verify_root,
)


class NumerawisServer:
    """Compose the Numerawis registry with an MCP v2 server."""

    def __init__(
        self,
        *,
        config: ServerConfig | None = None,
        registry: ToolRegistry | None = None,
    ) -> None:
        """Initialize the Numerawis server."""
        self.config = (
            config
            if config is not None
            else load_config()
        )

        self.config.validate()

        self.registry = (
            registry
            if registry is not None
            else ToolRegistry()
        )

        try:
            self.mcp = MCPServer(
                self.config.name,
                version=self.config.version,
                debug=self.config.debug,
                log_level=self.config.log_level,
            )
        except Exception as exc:
            raise ServerInitializationError(
                "Unable to initialize MCPServer.",
                code="mcp_initialization_failed",
                details={
                    "server_name": self.config.name,
                },
            ) from exc

        self._register_builtin_tools()

    def register_tool(
        self,
        name: str,
        tool: Callable[..., Any],
        *,
        description: str | None = None,
        replace: bool = False,
    ) -> RegisteredTool:
        """Register a callable in the internal registry and MCP server."""
        if (
            replace
            and name in self.registry
        ):
            try:
                self.registry.unregister(
                    name
                )
            except KeyError:
                pass

        registered = self.registry.register(
            tool,
            name=name,
            description=description,
        )

        try:
            self.mcp.add_tool(
                registered.function,
                name=registered.name,
                description=registered.description,
                structured_output=True,
            )
        except Exception as exc:
            if not replace:
                try:
                    self.registry.unregister(
                        registered.name
                    )
                except Exception:
                    pass

            raise ToolRegistrationError(
                f"Unable to register MCP tool "
                f"{registered.name!r}.",
                code="mcp_tool_registration_failed",
                details={
                    "tool": registered.name,
                },
            ) from exc

        return registered

    def register_registered_tools(self) -> None:
        """Register all currently registered tools with MCP."""
        for registered in self.registry.values():
            self._register_mcp_tool(
                registered
            )

    def _register_mcp_tool(
        self,
        registered: RegisteredTool,
    ) -> None:
        """Register one internal registration with MCP."""
        try:
            self.mcp.add_tool(
                registered.function,
                name=registered.name,
                description=registered.description,
                structured_output=True,
            )
        except Exception as exc:
            raise ToolRegistrationError(
                f"Unable to register MCP tool "
                f"{registered.name!r}.",
                code="mcp_tool_registration_failed",
                details={
                    "tool": registered.name,
                },
            ) from exc

    def _register_builtin_tools(self) -> None:
        """Register all public mathematical tools with MCP.

        Each tool is registered with a unique MCP name and a description
        that helps the LLM understand the mathematical operation it
        performs, including the parameters it accepts.
        """
        builtin_tools: tuple[tuple[str, Callable[..., Any], str], ...] = (
            # ------------------------------------------------------------------
            # Arithmetic
            # ------------------------------------------------------------------
            (
                "calculate",
                calculate,
                (
                    "Evaluate an arithmetic expression and return the result. "
                    "Parameters: expression (str) – the mathematical expression "
                    "to evaluate, e.g. '2 + 3 * 4'; precision (int, optional) "
                    "– decimal digits for arbitrary-precision evaluation. "
                    "Returns a structured result with status, result value, "
                    "method, and precision info."
                ),
            ),
            (
                "add",
                add,
                (
                    "Add two mathematical expressions together. "
                    "Parameters: left (str) – first expression; "
                    "right (str) – second expression. "
                    "Returns the sum as a structured result."
                ),
            ),
            (
                "subtract",
                subtract,
                (
                    "Subtract the second mathematical expression from the first. "
                    "Parameters: left (str) – expression to subtract from; "
                    "right (str) – expression to subtract. "
                    "Returns the difference as a structured result."
                ),
            ),
            (
                "multiply",
                multiply,
                (
                    "Multiply two mathematical expressions. "
                    "Parameters: left (str) – first expression; "
                    "right (str) – second expression. "
                    "Returns the product as a structured result."
                ),
            ),
            (
                "divide",
                divide,
                (
                    "Divide two mathematical expressions. "
                    "Parameters: numerator (str) – dividend expression; "
                    "denominator (str) – divisor expression. "
                    "Returns the quotient as a structured result."
                ),
            ),
            # ------------------------------------------------------------------
            # Symbolic Mathematics
            # ------------------------------------------------------------------
            (
                "simplify",
                simplify,
                (
                    "Simplify a symbolic mathematical expression to its "
                    "simplest form. "
                    "Parameters: expression (str) – the expression to simplify, "
                    "e.g. 'x**2 + 2*x + 1'. "
                    "Returns the simplified expression as a structured result."
                ),
            ),
            (
                "expand",
                expand,
                (
                    "Expand products and powers in a symbolic expression. "
                    "Parameters: expression (str) – the expression to expand, "
                    "e.g. '(x + 1)**2'. "
                    "Returns the expanded form as a structured result."
                ),
            ),
            (
                "factor",
                factor,
                (
                    "Factor an algebraic expression into its constituent factors. "
                    "Parameters: expression (str) – the expression to factor, "
                    "e.g. 'x**2 - 1'. "
                    "Returns the factored form as a structured result."
                ),
            ),
            (
                "substitute",
                substitute,
                (
                    "Perform symbolic substitution in an expression, replacing "
                    "specified variables with given expressions. "
                    "Parameters: expression (str) – the expression; "
                    "substitutions (dict[str,str]) – mapping from variable names "
                    "to replacement expressions, e.g. {'x': '2'}. "
                    "Returns the substituted expression as a structured result."
                ),
            ),
            # ------------------------------------------------------------------
            # Calculus
            # ------------------------------------------------------------------
            (
                "differentiate",
                calculus_differentiate,
                (
                    "Compute the symbolic derivative of an expression with "
                    "respect to a variable. "
                    "Parameters: expression (str) – the expression to "
                    "differentiate, e.g. 'x**3 + x'; variable (str) – the "
                    "differentiation variable, e.g. 'x'; order (int, optional, "
                    "default 1) – differentiation order. "
                    "Returns the derivative as a structured result."
                ),
            ),
            (
                "integrate",
                calculus_integrate,
                (
                    "Compute the symbolic indefinite or definite integral of "
                    "an expression. "
                    "Parameters: expression (str) – the expression to integrate, "
                    "e.g. 'x**2'; variable (str) – the integration variable; "
                    "lower (str|int|float, optional) – lower bound for definite "
                    "integral; upper (str|int|float, optional) – upper bound. "
                    "Returns the integral as a structured result."
                ),
            ),
            (
                "limit",
                calculus_limit,
                (
                    "Compute the symbolic limit of an expression as a variable "
                    "approaches a point. "
                    "Parameters: expression (str) – the expression; "
                    "variable (str) – the limit variable; "
                    "point (str|int|float) – the point to approach, e.g. '0' "
                    "or 'oo'; direction (str, optional, default '+-') – one-sided "
                    "direction '+', '-', or '+-'. "
                    "Returns the limit as a structured result."
                ),
            ),
            (
                "series",
                calculus_series,
                (
                    "Compute the Taylor or Laurent series expansion of an "
                    "expression around a point. "
                    "Parameters: expression (str) – the expression to expand; "
                    "variable (str) – the expansion variable; "
                    "point (str|int|float, optional, default 0) – expansion "
                    "point; order (int, optional, default 6) – expansion order. "
                    "Returns the series as a structured result."
                ),
            ),
            (
                "gradient",
                gradient,
                (
                    "Compute the symbolic gradient of a scalar expression. "
                    "Parameters: expression (str) – the scalar expression; "
                    "variables (list[str]) – list of variables to differentiate "
                    "with respect to; simplify (bool, optional, default True) – "
                    "whether to simplify the result. "
                    "Returns a dictionary mapping each variable to its partial "
                    "derivative."
                ),
            ),
            (
                "hessian",
                hessian,
                (
                    "Compute the symbolic Hessian matrix of second partial "
                    "derivatives. "
                    "Parameters: expression (str) – the scalar expression; "
                    "variables (list[str]) – list of variables; "
                    "simplify (bool, optional, default True) – whether to "
                    "simplify the result. "
                    "Returns the Hessian matrix as a list of lists."
                ),
            ),
            (
                "taylor_polynomial",
                taylor_polynomial,
                (
                    "Compute a Taylor polynomial approximation of an expression. "
                    "Parameters: expression (str) – the expression to approximate; "
                    "variable (str) – the expansion variable; "
                    "point (str|int|float, optional, default 0) – expansion point; "
                    "degree (int, optional, default 5) – polynomial degree. "
                    "Returns the Taylor polynomial as a structured result."
                ),
            ),
            (
                "directional_derivative",
                directional_derivative,
                (
                    "Compute the directional derivative of an expression in a "
                    "given direction. "
                    "Parameters: expression (str) – the scalar expression; "
                    "variables (list[str]) – list of variables; "
                    "direction (list) – direction vector components. "
                    "Returns the directional derivative as a structured result."
                ),
            ),
            (
                "stationary_points",
                stationary_points,
                (
                    "Find stationary points (where derivative equals zero) of a "
                    "one-variable function. "
                    "Parameters: expression (str) – the function expression; "
                    "variable (str) – the variable. "
                    "Returns the derivative and list of stationary points."
                ),
            ),
            # ------------------------------------------------------------------
            # Equation Solving
            # ------------------------------------------------------------------
            (
                "solve_equation",
                solve_equation,
                (
                    "Solve a symbolic equation for a variable. The equation "
                    "should be an expression equal to zero, e.g. "
                    "'x**2 - 5*x + 6 = 0'. "
                    "Parameters: equation (str) – the equation to solve; "
                    "variable (str, optional) – variable to solve for. "
                    "Returns candidate solutions as a structured result."
                ),
            ),
            (
                "solve_ode",
                mcp_solve_ode,
                (
                    "Solve an ordinary differential equation (ODE) given as a "
                    "string expression. "
                    "Parameters: expression (str) – the ODE right-hand side "
                    "expression, e.g. '-y' for dy/dt = -y; "
                    "independent_variable (str) – independent variable name, "
                    "e.g. 't'; dependent_variable (str) – dependent variable "
                    "name, e.g. 'y'; t_span (list[float]) – integration "
                    "interval [t_start, t_end]; initial_state (list[float]) – "
                    "initial state vector; method (str, optional, default "
                    "'RK45') – integration method; t_eval (list[float], "
                    "optional) – output times; relative_tolerance (float, "
                    "optional, default 1e-6); absolute_tolerance (float, "
                    "optional, default 1e-9). "
                    "Returns the solution as a structured result."
                ),
            ),
            (
                "trajectory",
                mcp_trajectory,
                (
                    "Evaluate an ODE solution on an explicitly specified "
                    "time grid. Useful when the desired output times are "
                    "known in advance. "
                    "Parameters: expression (str) – the ODE right-hand side "
                    "expression, e.g. '-y' for dy/dt = -y; "
                    "independent_variable (str) – independent variable name, "
                    "e.g. 't'; dependent_variable (str) – dependent variable "
                    "name, e.g. 'y'; t_span (list[float]) – integration "
                    "interval [t_start, t_end]; initial_state (list[float]) – "
                    "initial state vector; output_times (list[float]) – "
                    "explicit times at which the solution is reported, all "
                    "within t_span; method (str, optional, default 'RK45') – "
                    "integration method; relative_tolerance (float, optional, "
                    "default 1e-6); absolute_tolerance (float, optional, "
                    "default 1e-9). "
                    "Returns the solution trajectory as a structured result."
                ),
            ),
            # ------------------------------------------------------------------
            # Equation Solving (extended)
            # ------------------------------------------------------------------
            (
                "check_solution",
                check_solution,
                (
                    "Check whether a given value or set of values satisfies "
                    "one or more equations. "
                    "Parameters: equations (list[str]) – equations to check, "
                    "e.g. ['x**2 - 4 = 0']; solutions (dict[str, float]) – "
                    "proposed solution mapping, e.g. {'x': 2}. "
                    "Returns whether each equation is satisfied and residual "
                    "values."
                ),
            ),
            (
                "solve_inequality",
                solve_inequality,
                (
                    "Solve a symbolic inequality for a variable. "
                    "Parameters: inequality (str) – the inequality expression, "
                    "e.g. 'x**2 - 4 > 0'; variable (str) – variable to solve "
                    "for. "
                    "Returns the solution set as a structured result."
                ),
            ),
            (
                "solve_numeric",
                solve_numeric,
                (
                    "Solve a single equation numerically for a variable using "
                    "a specified initial guess. "
                    "Parameters: equation (str) – equation equal to zero; "
                    "variable (str) – variable to solve for; "
                    "initial_guess (float) – starting point. "
                    "Returns the numerical root as a structured result."
                ),
            ),
            (
                "solve_polynomial",
                solve_polynomial,
                (
                    "Find all roots (real and complex) of a polynomial "
                    "equation. "
                    "Parameters: expression (str) – polynomial expression "
                    "equal to zero; variable (str) – the variable. "
                    "Returns all roots with exact, numeric, and modulus info."
                ),
            ),
            (
                "solve_system",
                solve_system,
                (
                    "Solve a system of symbolic equations simultaneously. "
                    "Parameters: equations (list[str]) – equations equal to "
                    "zero; variables (list[str]) – variables to solve for. "
                    "Returns all solution sets as a structured result."
                ),
            ),
            # ------------------------------------------------------------------
            # Linear Algebra
            # ------------------------------------------------------------------
            (
                "eigenvalues",
                eigenvalues,
                (
                    "Compute the eigenvalues of a square matrix. "
                    "Parameters: matrix (list[list]) – a square matrix given "
                    "as a list of lists of numbers or expressions. "
                    "Returns the eigenvalues as a structured result."
                ),
            ),
            (
                "eigenvectors",
                eigenvectors,
                (
                    "Compute the eigenvalues and eigenvectors of a square matrix. "
                    "Parameters: matrix (list[list]) – a square matrix given "
                    "as a list of lists. "
                    "Returns eigenvalues and their corresponding eigenvectors."
                ),
            ),
            (
                "determinant",
                determinant,
                (
                    "Compute the exact determinant of a square matrix. "
                    "Parameters: matrix (list[list]) – a square matrix. "
                    "Returns the determinant as a structured result."
                ),
            ),
            (
                "inverse_matrix",
                inverse_matrix,
                (
                    "Compute the exact inverse of a nonsingular matrix. "
                    "Parameters: matrix (list[list]) – a square invertible matrix. "
                    "Returns the inverse matrix as a list of lists."
                ),
            ),
            (
                "solve_linear_system",
                solve_linear_system,
                (
                    "Solve a linear system of equations Ax = b. "
                    "Parameters: matrix (list[list]) – coefficient matrix A; "
                    "vector (list) – right-hand side vector b. "
                    "Returns the solution vector x."
                ),
            ),
            (
                "matrix_rank",
                matrix_rank,
                (
                    "Compute the exact rank of a matrix. "
                    "Parameters: matrix (list[list]) – any matrix. "
                    "Returns the rank as an integer."
                ),
            ),
            (
                "trace",
                trace,
                (
                    "Compute the trace (sum of diagonal elements) of a square "
                    "matrix. "
                    "Parameters: matrix (list[list]) – a square matrix. "
                    "Returns the trace as a structured result."
                ),
            ),
            (
                "transpose",
                transpose,
                (
                    "Transpose a matrix (swap rows and columns). "
                    "Parameters: matrix (list[list]) – any matrix. "
                    "Returns the transposed matrix."
                ),
            ),
            (
                "matrix_multiply",
                matrix_multiply,
                (
                    "Multiply two compatible matrices. "
                    "Parameters: left (list[list]) – first matrix; "
                    "right (list[list]) – second matrix. "
                    "Returns the product matrix."
                ),
            ),
            (
                "is_symmetric",
                is_symmetric,
                (
                    "Check if a matrix is symmetric (equal to its transpose). "
                    "Parameters: matrix (list[list]) – a square matrix. "
                    "Returns True if symmetric, False otherwise."
                ),
            ),
            (
                "is_invertible",
                is_invertible,
                (
                    "Check if a square matrix is invertible (nonsingular). "
                    "Parameters: matrix (list[list]) – a square matrix. "
                    "Returns True if invertible, False otherwise."
                ),
            ),
            (
                "characteristic_polynomial",
                characteristic_polynomial,
                (
                    "Compute the characteristic polynomial of a square matrix. "
                    "Parameters: matrix (list[list]) – a square matrix; "
                    "variable (str, optional, default 'lambda') – variable name. "
                    "Returns the characteristic polynomial as a string."
                ),
            ),
            (
                "matrix_norm",
                matrix_norm,
                (
                    "Compute the norm of a matrix. "
                    "Parameters: matrix (list[list]) – input matrix; "
                    "ord (str|int, optional, default 'fro') – norm order: "
                    "'fro' (Frobenius), 1, 2, 'inf' (infinity), 'nuc' (nuclear). "
                    "Returns the norm value as a structured result."
                ),
            ),
            (
                "matrix_condition",
                matrix_condition,
                (
                    "Compute the condition number of a square matrix, which "
                    "measures sensitivity to input perturbations. A high "
                    "condition number indicates an ill-conditioned matrix. "
                    "Parameters: matrix (list[list[float]]) – a square matrix "
                    "given as a list of lists of numbers; "
                    "ord (str|int, optional, default 2) – the norm type used "
                    "for computation (e.g. 2 for spectral norm, 1 for 1-norm, "
                    "inf for infinity-norm, 'fro' for Frobenius norm). "
                    "Returns the condition number as a structured result with "
                    "diagnostics about ill-conditioning."
                ),
            ),
            # ------------------------------------------------------------------
            # Symbolic Mathematics (extended)
            # ------------------------------------------------------------------
            (
                "cancel_expression",
                symbolic_cancel,
                (
                    "Cancel common symbolic factors in a rational expression. "
                    "Parameters: expression (str) – the rational expression to "
                    "cancel, e.g. '(x**2 - 1)/(x - 1)'. "
                    "Returns the cancelled expression as a structured result."
                ),
            ),
            (
                "apart_expression",
                symbolic_apart,
                (
                    "Perform partial-fraction decomposition of a rational "
                    "expression. "
                    "Parameters: expression (str) – the rational expression; "
                    "variable (str, optional) – variable for decomposition. "
                    "Returns the partial-fraction form as a structured result."
                ),
            ),
            (
                "together_expression",
                symbolic_together,
                (
                    "Combine rational terms into a common denominator. "
                    "Parameters: expression (str) – the expression with "
                    "separate rational terms, e.g. '1/x + 1/(x+1)'. "
                    "Returns the combined expression as a structured result."
                ),
            ),
            (
                "compare_expressions",
                compare_expressions,
                (
                    "Determine whether two expressions are symbolically "
                    "equivalent. "
                    "Parameters: left (str) – first expression; "
                    "right (str) – second expression. "
                    "Returns 'equal', 'not_equal', or 'indeterminate'."
                ),
            ),
            (
                "expression_symbols",
                expression_symbols,
                (
                    "Extract the free symbolic variables from an expression. "
                    "Parameters: expression (str) – the expression, e.g. "
                    "'x**2 + y*z'. "
                    "Returns the list of variable names as a structured result."
                ),
            ),
            (
                "expression_to_latex",
                expression_to_latex,
                (
                    "Convert a symbolic mathematical expression to LaTeX "
                    "representation. "
                    "Parameters: expression (str) – the expression, e.g. "
                    "'x**2 + sin(x)'. "
                    "Returns the LaTeX string as a structured result."
                ),
            ),
            (
                "symbolic_solve",
                symbolic_solve,
                (
                    "Solve a symbolic expression for a variable using SymPy's "
                    "algebraic solver. The expression is treated as equal to "
                    "zero (expression = 0). "
                    "Parameters: expression (str) – the expression to solve, "
                    "e.g. 'x**2 - 5*x + 6'; variable (str) – the variable "
                    "to solve for, e.g. 'x'. "
                    "Returns candidate solutions as a structured result. "
                    "This differs from solve_equation in that it takes a pure "
                    "expression (no '=' sign) and requires the variable to be "
                    "specified."
                ),
            ),
            # ------------------------------------------------------------------
            # Probability (extended)
            # ------------------------------------------------------------------
            (
                "sample_distribution",
                sample_distribution,
                (
                    "Draw random samples from a named probability distribution. "
                    "Parameters: distribution (str) – distribution name, e.g. "
                    "'normal', 'uniform', 'binomial', 'poisson', 'exponential', "
                    "'beta', 'gamma'; size (int) – number of samples; "
                    "seed (int, optional) – random seed for reproducibility; "
                    "plus distribution-specific keyword parameters (e.g. "
                    "mean, std, low, high, n, p, lam). "
                    "Returns the samples and distribution metadata as a "
                    "structured result."
                ),
            ),
            (
                "bayes_theorem",
                bayes_theorem,
                (
                    "Apply Bayes' theorem to compute the posterior probability. "
                    "Parameters: prior (float) – prior probability P(A); "
                    "likelihood (float) – conditional probability P(B|A); "
                    "evidence (float) – marginal probability P(B). "
                    "Returns the posterior probability P(A|B) as a structured "
                    "result."
                ),
            ),
            (
                "binomial_probability",
                binomial_probability,
                (
                    "Compute the probability P(X=k) for a binomial random "
                    "variable with parameters n (trials) and p (success "
                    "probability). "
                    "Parameters: n (int) – number of trials; "
                    "k (int) – number of successes; "
                    "p (float) – probability of success on each trial. "
                    "Returns the probability as a structured result."
                ),
            ),
            (
                "binomial_distribution",
                binomial_distribution,
                (
                    "Return the symbolic probability mass function (PMF) of a "
                    "binomial distribution. "
                    "Parameters: n (int) – number of trials; "
                    "p (float) – success probability; "
                    "variable (str, optional, default 'x') – variable name. "
                    "Returns the PMF expression and support as a structured "
                    "result."
                ),
            ),
            (
                "binomial_mean",
                binomial_mean,
                (
                    "Compute the mean (expected value) of a binomial random "
                    "variable. E[X] = n*p. "
                    "Parameters: n (int) – number of trials; "
                    "p (float) – success probability. "
                    "Returns the mean as a structured result."
                ),
            ),
            (
                "binomial_variance",
                binomial_variance,
                (
                    "Compute the variance of a binomial random variable. "
                    "Var(X) = n*p*(1-p). "
                    "Parameters: n (int) – number of trials; "
                    "p (float) – success probability. "
                    "Returns the variance as a structured result."
                ),
            ),
            (
                "expectation",
                expectation,
                (
                    "Compute the expected value (mean) of a discrete random "
                    "variable given its values and corresponding probabilities. "
                    "Parameters: values (list) – possible outcomes; "
                    "probabilities (list) – corresponding probabilities "
                    "(must sum to 1). "
                    "Returns the expectation as a structured result."
                ),
            ),
            (
                "discrete_variance",
                discrete_variance,
                (
                    "Compute the variance of a discrete random variable given "
                    "its values and probabilities. "
                    "Parameters: values (list) – possible outcomes; "
                    "probabilities (list) – corresponding probabilities "
                    "(must sum to 1). "
                    "Returns the variance as a structured result."
                ),
            ),
            (
                "covariance",
                covariance,
                (
                    "Compute the covariance of two discrete random variables "
                    "given joint probabilities. "
                    "Parameters: x_values (list) – outcomes of X; "
                    "y_values (list) – outcomes of Y; "
                    "probabilities (list) – joint probabilities (must sum to 1). "
                    "Returns the covariance as a structured result."
                ),
            ),
            (
                "conditional_probability",
                conditional_probability,
                (
                    "Compute conditional probability P(A|B) = P(A∩B) / P(B). "
                    "Parameters: intersection (float) – P(A∩B), the joint "
                    "probability; conditioning_event (float) – P(B), the "
                    "conditioning probability (must be nonzero). "
                    "Returns the conditional probability as a structured result."
                ),
            ),
            (
                "probability_mass_check",
                probability_mass_check,
                (
                    "Check whether a list of probabilities forms a valid "
                    "probability mass function (non-negative, sum to 1). "
                    "Parameters: probabilities (list[float]) – the probability "
                    "values to check. "
                    "Returns validation result with sum as a structured result."
                ),
            ),
            # ------------------------------------------------------------------
            # Statistics
            # ------------------------------------------------------------------
            (
                "statistics_mean",
                mean,
                (
                    "Compute the arithmetic mean of a list of numbers. "
                    "Parameters: values (list[float]) – the data values. "
                    "Returns the mean as a structured result."
                ),
            ),
            (
                "statistics_variance",
                statistics_variance,
                (
                    "Compute the variance of a list of numbers. "
                    "Parameters: values (list[float]) – the data values; "
                    "ddof (int, optional) – degrees of freedom adjustment "
                    "(0 for population, 1 for sample). "
                    "Returns the variance as a structured result."
                ),
            ),
            (
                "statistics_correlation",
                correlation,
                (
                    "Compute the Pearson correlation coefficient between two "
                    "lists of numbers. "
                    "Parameters: x (list[float]) – first data set; "
                    "y (list[float]) – second data set. "
                    "Returns the correlation as a structured result."
                ),
            ),
            (
                "statistics_summary",
                summary,
                (
                    "Compute a compact descriptive-statistics summary including "
                    "mean, median, standard deviation, min, max, and other "
                    "quantiles. "
                    "Parameters: values (list[float]) – the data values. "
                    "Returns a dictionary of summary statistics as a structured "
                    "result."
                ),
            ),
            (
                "confidence_interval_mean",
                confidence_interval_mean,
                (
                    "Compute the confidence interval for the population mean "
                    "using the Student-t distribution. "
                    "Parameters: values (list[float]) – the data values; "
                    "confidence (float, optional, default 0.95) – confidence "
                    "level (0 < confidence < 1). "
                    "Returns the confidence interval [lower, upper] as a "
                    "structured result."
                ),
            ),
            (
                "entropy",
                statistics_entropy,
                (
                    "Compute Shannon entropy of a discrete probability "
                    "distribution. Higher entropy indicates greater "
                    "uncertainty. "
                    "Parameters: probabilities (list[float]) – probability "
                    "values (must sum to 1). "
                    "Returns the entropy in bits as a structured result."
                ),
            ),
            (
                "independent_t_test",
                independent_t_test,
                (
                    "Perform an independent two-sample t-test to compare "
                    "the means of two populations. "
                    "Parameters: first (list[float]) – first sample; "
                    "second (list[float]) – second sample; "
                    "equal_variance (bool, optional, default False) – if True, "
                    "assume equal population variances (Student's t-test); "
                    "if False, use Welch's t-test. "
                    "Returns t-statistic, p-value, and conclusion as a "
                    "structured result."
                ),
            ),
            (
                "kurtosis",
                kurtosis,
                (
                    "Compute the kurtosis (peakedness) of a dataset. "
                    "Parameters: values (list[float]) – the data values; "
                    "fisher (bool, optional, default True) – if True, use "
                    "Fisher's definition (normal = 0); if False, use Pearson's "
                    "(normal = 3); "
                    "bias (bool, optional, default True) – if True, apply "
                    "bias correction. "
                    "Returns the kurtosis value as a structured result."
                ),
            ),
            (
                "normality_test",
                normality_test,
                (
                    "Perform the Shapiro-Wilk test for normality. The null "
                    "hypothesis is that the data comes from a normal "
                    "distribution. "
                    "Parameters: values (list[float]) – the data values "
                    "(3 ≤ n ≤ 5000). "
                    "Returns the test statistic and p-value as a structured "
                    "result."
                ),
            ),
            (
                "one_sample_t_test",
                one_sample_t_test,
                (
                    "Perform a one-sample t-test to compare the mean of a "
                    "sample to a known population mean. "
                    "Parameters: values (list[float]) – the sample data; "
                    "population_mean (float) – the hypothesized population "
                    "mean. "
                    "Returns t-statistic, p-value, and conclusion as a "
                    "structured result."
                ),
            ),
            (
                "skewness",
                skewness,
                (
                    "Compute the skewness (asymmetry) of a dataset. "
                    "Parameters: values (list[float]) – the data values; "
                    "bias (bool, optional, default True) – if True, apply "
                    "bias correction. "
                    "Returns the skewness value as a structured result."
                ),
            ),
            (
                "spearman_correlation",
                spearman_correlation,
                (
                    "Compute Spearman's rank-order correlation coefficient, "
                    "a nonparametric measure of monotonic association. "
                    "Parameters: x (list[float]) – first data set; "
                    "y (list[float]) – second data set. "
                    "Returns the correlation coefficient and p-value as a "
                    "structured result."
                ),
            ),
            (
                "standard_deviation",
                standard_deviation,
                (
                    "Compute the standard deviation of a dataset. "
                    "Parameters: values (list[float]) – the data values; "
                    "sample (bool, optional, default True) – if True, use "
                    "sample standard deviation (ddof=1); if False, use "
                    "population standard deviation (ddof=0). "
                    "Returns the standard deviation as a structured result."
                ),
            ),
            (
                "z_scores",
                z_scores,
                (
                    "Compute z-scores for a dataset (standardized values "
                    "showing how many standard deviations each observation "
                    "is from the mean). "
                    "Parameters: values (list[float]) – the data values; "
                    "ddof (int, optional, default 0) – degrees of freedom "
                    "adjustment for standard deviation. "
                    "Returns the z-score array as a structured result."
                ),
            ),
            (
                "linear_regression",
                linear_regression,
                (
                    "Fit an ordinary least-squares (OLS) linear regression model. "
                    "Supports simple (one predictor) and multiple regression. "
                    "Parameters: x (list[float] or list[list[float]]) – "
                    "predictor values or matrix of predictors; "
                    "y (list[float]) – response variable; "
                    "add_intercept (bool, optional, default True) – include "
                    "intercept term. "
                    "Returns coefficients, standard errors, p-values, R-squared, "
                    "adjusted R-squared, AIC, BIC, F-statistic, and residual "
                    "diagnostics."
                ),
            ),
            (
                "logistic_regression",
                logistic_regression,
                (
                    "Fit a binary logistic regression model by maximum "
                    "likelihood. Parameters: x (list[float] or "
                    "list[list[float]]) – predictor values or matrix of "
                    "predictors; y (list[float]) – binary response variable "
                    "(0/1); add_intercept (bool, optional, default True). "
                    "Returns coefficients, odds ratios, standard errors, "
                    "p-values, confidence intervals, McFadden pseudo "
                    "R-squared, log-likelihood, AIC, BIC, accuracy, and "
                    "confusion-matrix metrics."
                ),
            ),
            (
                "polynomial_regression",
                polynomial_regression,
                (
                    "Fit a polynomial regression of specified degree. "
                    "Parameters: x (list[float]) – predictor values; "
                    "y (list[float]) – response variable; "
                    "degree (int, optional, default 2) – polynomial degree; "
                    "add_intercept (bool, optional, default True). "
                    "Returns polynomial coefficients, diagnostics, and fit "
                    "statistics."
                ),
            ),
            (
                "robust_regression",
                robust_regression,
                (
                    "Fit a robust linear regression model (M-estimation) "
                    "using statsmodels RLM. Less sensitive to outliers than "
                    "ordinary least squares. "
                    "Parameters: x (list[float] or list[list[float]]) – "
                    "predictor(s), 1-D for simple or 2-D columns for multiple "
                    "regression; y (list[float]) – response variable; "
                    "add_intercept (bool, optional, default True); "
                    "norm (str, optional, default 'huber') – robust norm, one "
                    "of 'huber', 'least_squares', 'hampel', 'andrew_wave', "
                    "'ramsay_e', 'tukey'. "
                    "Returns coefficients, standard errors, t/p values, "
                    "confidence intervals, residual scale, and iteration "
                    "count. R-squared and likelihood criteria are not "
                    "defined for M-estimators and are not reported."
                ),
            ),
            (
                "fit_distribution",
                fit_distribution,
                (
                    "Fit candidate probability distributions to observed data "
                    "using maximum likelihood estimation. Reports AIC/BIC for "
                    "each candidate to identify the best-fitting distribution. "
                    "Parameters: values (list[float]) – observed data; "
                    "distributions (list[str], optional) – candidate "
                    "distribution names (default: norm, expon, gamma, lognorm, "
                    "beta, uniform). "
                    "Returns fitted parameters, log-likelihood, AIC, BIC for "
                    "each distribution and best fit by AIC."
                ),
            ),
            (
                "compare_distributions",
                compare_distributions,
                (
                    "Compare candidate distribution fits to observed data "
                    "using maximum likelihood and Kolmogorov-Smirnov "
                    "goodness-of-fit statistics. Rankings are reported per "
                    "criterion (AIC, BIC, KS statistic); no single best "
                    "distribution is claimed without stating the criterion. "
                    "Parameters: values (list[float]) – observed data (at "
                    "least three); distributions (list[str], optional) – "
                    "candidate scipy.stats names (default: norm, expon, "
                    "gamma, lognorm, beta, uniform). "
                    "Returns per-distribution fitted parameters, "
                    "log-likelihood, AIC, BIC, KS statistic and p-value, "
                    "rankings by each criterion, and limitations."
                ),
            ),
            # ------------------------------------------------------------------
            # Units and Dimensional Analysis
            # ------------------------------------------------------------------
            (
                "convert_units",
                convert_units,
                (
                    "Convert a numeric value between compatible units using "
                    "SymPy's physical-units subsystem. "
                    "Parameters: value (float) – numeric magnitude; "
                    "from_unit (str) – source unit expression, e.g. 'km/h'; "
                    "to_unit (str) – target unit expression, e.g. 'm/s'. "
                    "Returns converted_value, the conversion factor, and the "
                    "physical dimension. Raises an error for incompatible "
                    "dimensions."
                ),
            ),
            (
                "check_dimensions",
                check_dimensions,
                (
                    "Compute the physical dimensions of a unit expression as "
                    "base-dimension exponents (mass, length, time, current, "
                    "temperature, amount_of_substance, luminous_intensity). "
                    "Parameters: expression (str) – unit expression such as "
                    "'kg*m/s**2' or 'N*m'. Unknown symbols are reported as "
                    "independent dimensions. "
                    "Returns dimensions mapping, a compact dimension string, "
                    "and whether the expression is dimensionless."
                ),
            ),
            (
                "simplify_units",
                simplify_units,
                (
                    "Simplify a unit expression by cancelling compatible "
                    "units. "
                    "Parameters: expression (str) – unit expression such as "
                    "'N*m/J' or 'km/h*h/km'. "
                    "Returns the simplified expression text and its remaining "
                    "dimensions."
                ),
            ),
            (
                "add_quantities",
                add_quantities,
                (
                    "Add quantities that share the same physical dimension. "
                    "Parameters: quantities (list[str]) – quantity strings "
                    "such as ['3 m', '50 cm', '1.2 km']. "
                    "Returns the sum expressed in the first term's units plus "
                    "the common dimension. Raises an error on dimension "
                    "mismatch."
                ),
            ),
            (
                "multiply_quantities",
                multiply_quantities,
                (
                    "Multiply quantities, combining their units. "
                    "Parameters: quantities (list[str]) – quantity strings "
                    "such as ['5 N', '3 m']. "
                    "Returns the product with simplified units and the "
                    "combined dimension."
                ),
            ),
            (
                "verify_physical_equation",
                verify_physical_equation,
                (
                    "Check an equation for dimensional and symbolic/numeric "
                    "consistency. Dimensional consistency is necessary but "
                    "never sufficient for correctness; limitations are "
                    "reported explicitly. "
                    "Parameters: lhs (str) – left-hand side, e.g. 'F' or "
                    "'m*a'; rhs (str) – right-hand side; symbol_dimensions "
                    "(dict[str,str], optional) – mapping from identifier names "
                    "to dimension names, e.g. {'F': 'force', 'm': 'mass', "
                    "'a': 'acceleration'}; declared names override same-named "
                    "units during parsing, so physics symbols colliding with "
                    "unit abbreviations (F, m, T, ...) should be declared. "
                    "Implicit multiplication is supported ('9.81 m/s**2 * 2 "
                    "kg'). "
                    "Returns per-side dimensions, dimensionally_consistent, "
                    "symbolically_consistent (None when not evaluable), and "
                    "limitations."
                ),
            ),
            # ------------------------------------------------------------------
            # Interval Arithmetic and Certified Bounds
            # ------------------------------------------------------------------
            (
                "interval_add",
                interval_add,
                (
                    "Compute the interval sum of two intervals with certified "
                    "bounds: the true sum is guaranteed to lie within the "
                    "reported enclosure. "
                    "Parameters: first (list[float]) – number or [lower, "
                    "upper] pair; second (list[float]) – number or [lower, "
                    "upper] pair. "
                    "Returns lower, upper, and width of the enclosure."
                ),
            ),
            (
                "interval_multiply",
                interval_multiply,
                (
                    "Compute the interval product of two intervals with "
                    "certified bounds: the true product is guaranteed to lie "
                    "within the reported enclosure. "
                    "Parameters: first (list[float]) – number or [lower, "
                    "upper] pair; second (list[float]) – number or [lower, "
                    "upper] pair. "
                    "Returns lower, upper, and width of the enclosure."
                ),
            ),
            (
                "interval_evaluate",
                interval_evaluate,
                (
                    "Evaluate an expression over an interval using interval "
                    "arithmetic, producing a certified enclosure of the true "
                    "range over every point of the input interval. Supported "
                    "functions: sin, cos, tan, exp, log, sqrt, abs. "
                    "Parameters: expression (str) – expression of one "
                    "variable, e.g. 'sin(x) + x**2'; variable (str) – variable "
                    "name; lower (float) – lower end of the input interval; "
                    "upper (float) – upper end. "
                    "Returns the enclosure {lower, upper}, its width, and "
                    "whether it is finite (unbounded ranges indicate a "
                    "singularity)."
                ),
            ),
            (
                "interval_integrate",
                interval_integrate,
                (
                    "Bound a definite integral with rigorous interval bounds: "
                    "the true integral is guaranteed to lie between "
                    "lower_bound and upper_bound. The interval is partitioned "
                    "into panels; increase panels to tighten the bounds. "
                    "Parameters: expression (str) – integrand in one variable; "
                    "variable (str) – variable name; lower (float) – lower "
                    "integration limit; upper (float) – upper limit; panels "
                    "(int, optional, default 64) – number of subintervals. "
                    "Returns rigorous bounds, a midpoint point estimate, and "
                    "the bound width."
                ),
            ),
            (
                "interval_solve",
                interval_solve,
                (
                    "Find certified enclosures of roots of f(x)=0 within an "
                    "interval. Combines rigorous interval screening (excluding "
                    "panels that cannot contain zero) with bisection "
                    "refinement inside confirmed sign changes. Regions where "
                    "zero cannot be excluded are reported as indeterminate "
                    "rather than silently ignored. "
                    "Parameters: expression (str) – function whose zeros are "
                    "sought, e.g. 'x**2 - 2'; variable (str) – variable name; "
                    "lower (float) – lower end of the search bracket; upper "
                    "(float) – upper end; tolerance (float, optional, default "
                    "1e-9) – maximum enclosure width; max_panels (int, "
                    "optional, default 256) – screening resolution. "
                    "Returns root enclosures with residual bounds, "
                    "indeterminate regions, and limitations."
                ),
            ),
            (
                "interval_root",
                interval_root,
                (
                    "Compute a certified enclosure of the degree-th root of a "
                    "number using interval arithmetic. "
                    "Parameters: value (float) – radicand; degree (int) – root "
                    "degree of at least 2; even degrees require a non-negative "
                    "radicand. "
                    "Returns the guaranteed enclosure {lower, upper} of "
                    "value ** (1 / degree)."
                ),
            ),
            # ------------------------------------------------------------------
            # Optimization
            # ------------------------------------------------------------------
            (
                "optimize",
                mcp_optimize,
                (
                    "Minimize a multivariable mathematical expression using "
                    "numerical optimization. "
                    "Parameters: expression (str) – the objective expression to "
                    "minimize, e.g. '(x - 3)**2 + 1'; variable (str) – the "
                    "optimization variable; initial_guess (list[float]) – "
                    "initial parameter vector; method (str, optional) – "
                    "optimization method (e.g. 'BFGS', 'Nelder-Mead'); "
                    "lower_bound (float, optional) – "
                    "lower bound; upper_bound (float, optional) – upper "
                    "bound. "
                    "Returns the optimal value, optimal point, and convergence "
                    "info as a structured result."
                ),
            ),
            (
                "minimize_scalar",
                mcp_minimize_scalar,
                (
                    "Minimize a one-dimensional scalar expression using bounded "
                    "or unbounded optimization. "
                    "Parameters: expression (str) – the objective expression, "
                    "e.g. '(x - 3)**2 + 1'; variable (str) – the optimization "
                    "variable; lower_bound (float, optional) – lower bound for "
                    "bounded optimization; upper_bound (float, optional) – "
                    "upper bound; method (str, optional) – optimization method "
                    "('brent', 'bounded', 'golden'). "
                    "Returns the optimal point and value as a structured result."
                ),
            ),
            (
                "global_optimize",
                mcp_global_optimize,
                (
                    "Perform bounded global optimization using differential "
                    "evolution. Suitable for non-convex objectives. "
                    "Parameters: expression (str) – the objective expression; "
                    "variables (list[str]) – variable names; "
                    "bounds (list[list[float]]) – [lower, upper] bounds for "
                    "each variable; seed (int, optional) – random seed; "
                    "max_iterations (int, optional, default 1000); "
                    "population_size (int, optional, default 15); "
                    "tolerance (float, optional, default 0.01). "
                    "Returns the optimal point, value, and convergence info."
                ),
            ),
            (
                "least_squares",
                mcp_least_squares,
                (
                    "Fit parameters by nonlinear least squares. "
                    "Parameters: residual_expressions (list[str]) – residual "
                    "expressions, one per equation; "
                    "variables (list[str]) – parameter variable names; "
                    "initial_guess (list[float]) – initial parameter vector; "
                    "method (str, optional, default 'trf') – optimization "
                    "method ('trf' or 'dogbox'). "
                    "Returns the optimal parameters, cost, and convergence info."
                ),
            ),
            (
                "grid_search",
                mcp_grid_search,
                (
                    "Perform a deterministic coarse grid search over bounded "
                    "parameter space. Useful for diagnostics and verifying "
                    "optimizer solutions on low-dimensional problems. "
                    "Parameters: expression (str) – objective expression; "
                    "variables (list[str]) – variable names; "
                    "bounds (list[list[float]]) – [lower, upper] bounds; "
                    "points_per_dimension (int, optional, default 25). "
                    "Returns the best point found and objective value."
                ),
            ),
            # ------------------------------------------------------------------
            # Number Theory
            # ------------------------------------------------------------------
            (
                "gcd",
                gcd,
                (
                    "Compute the greatest common divisor of two integers. "
                    "Parameters: a (int) – first integer; b (int) – second "
                    "integer. "
                    "Returns the GCD as a structured result."
                ),
            ),
            (
                "lcm",
                lcm,
                (
                    "Compute the least common multiple of two integers. "
                    "Parameters: a (int) – first integer; b (int) – second "
                    "integer. "
                    "Returns the LCM as a structured result."
                ),
            ),
            (
                "is_prime",
                is_prime,
                (
                    "Determine whether a positive integer is a prime number. "
                    "Parameters: n (int) – the integer to test. "
                    "Returns True if prime, False otherwise, as a structured "
                    "result."
                ),
            ),
            (
                "prime_factors",
                prime_factors,
                (
                    "Return the prime factorization of a positive integer. "
                    "Parameters: n (int) – the integer to factor. "
                    "Returns the prime factors as a structured result."
                ),
            ),
            (
                "modular_power",
                modular_power,
                (
                    "Compute (base^exponent) mod modulus efficiently. "
                    "Parameters: base (int) – the base; exponent (int) – the "
                    "exponent; modulus (int) – the modulus. "
                    "Returns the modular power as a structured result."
                ),
            ),
            # ------------------------------------------------------------------
            # Number Theory (extended)
            # ------------------------------------------------------------------
            (
                "binomial_coefficient",
                binomial_coefficient,
                (
                    "Compute the binomial coefficient C(n, k) = n! / (k! * "
                    "(n-k)!). "
                    "Parameters: n (int) – total items; k (int) – items to "
                    "choose. "
                    "Returns the binomial coefficient as a structured result."
                ),
            ),
            (
                "divisors",
                divisors,
                (
                    "Find all positive divisors of an integer. "
                    "Parameters: n (int) – the integer. "
                    "Returns the list of divisors and their count."
                ),
            ),
            (
                "extended_gcd",
                extended_gcd,
                (
                    "Compute the extended greatest common divisor, returning "
                    "gcd(a,b) and the Bezout coefficients x, y such that "
                    "a*x + b*y = gcd(a,b). "
                    "Parameters: a (int) – first integer; b (int) – second "
                    "integer. "
                    "Returns gcd, x, and y as a structured result."
                ),
            ),
            (
                "integer_roots",
                integer_roots,
                (
                    "Find all integer roots of a polynomial expression. "
                    "Parameters: expression (str) – polynomial equal to zero; "
                    "variable (str) – the variable. "
                    "Returns integer roots as a structured result."
                ),
            ),
            (
                "jacobi_symbol",
                jacobi_symbol,
                (
                    "Compute the Jacobi symbol (a|n), a generalization of "
                    "the Legendre symbol to composite moduli. "
                    "Parameters: a (int) – numerator; n (int) – odd positive "
                    "denominator. "
                    "Returns -1, 0, or 1 as a structured result."
                ),
            ),
            (
                "legendre_symbol",
                legendre_symbol,
                (
                    "Compute the Legendre symbol (a|p) for an odd prime p. "
                    "Returns 0 if a is divisible by p, 1 if a is a quadratic "
                    "residue, or -1 otherwise. "
                    "Parameters: a (int) – numerator; p (int) – odd prime. "
                    "Returns -1, 0, or 1 as a structured result."
                ),
            ),
            (
                "mobius",
                mobius,
                (
                    "Compute the Mobius function mu(n): returns 0 if n has a "
                    "squared prime factor, (-1)^k if n is a product of k "
                    "distinct primes, and 1 if n=1. "
                    "Parameters: n (int) – positive integer. "
                    "Returns mu(n) as a structured result."
                ),
            ),
            (
                "modular_inverse",
                modular_inverse,
                (
                    "Compute the modular multiplicative inverse of a modulo m, "
                    "i.e. x such that a*x = 1 (mod m). "
                    "Parameters: a (int) – the integer; m (int) – the modulus. "
                    "Returns the inverse or indicates non-existence."
                ),
            ),
            (
                "next_prime",
                next_prime,
                (
                    "Find the smallest prime strictly greater than n. "
                    "Parameters: n (int) – starting integer. "
                    "Returns the next prime as a structured result."
                ),
            ),
            (
                "previous_prime",
                previous_prime,
                (
                    "Find the largest prime strictly less than n. "
                    "Parameters: n (int) – starting integer. "
                    "Returns the previous prime as a structured result."
                ),
            ),
            (
                "totient",
                totient,
                (
                    "Compute Euler's totient function phi(n), counting "
                    "integers from 1 to n that are coprime to n. "
                    "Parameters: n (int) – positive integer. "
                    "Returns phi(n) as a structured result."
                ),
            ),
            # ------------------------------------------------------------------
            # Combinatorics
            # ------------------------------------------------------------------
            (
                "factorial",
                factorial,
                (
                    "Compute the factorial of a non-negative integer n! = "
                    "n * (n-1) * ... * 1. "
                    "Parameters: n (int) – the non-negative integer. "
                    "Returns the factorial as a structured result."
                ),
            ),
            (
                "permutations",
                permutations,
                (
                    "Compute the number of ordered arrangements (permutations) "
                    "of r items chosen from n items. "
                    "Parameters: n (int) – total items; r (int, optional) – "
                    "items to arrange (defaults to n). "
                    "Returns the permutation count as a structured result."
                ),
            ),
            (
                "combinations",
                combinations,
                (
                    "Compute the number of unordered selections (combinations) "
                    "of r items chosen from n items. "
                    "Parameters: n (int) – total items; r (int) – items to "
                    "select. "
                    "Returns the combination count as a structured result."
                ),
            ),
            # ------------------------------------------------------------------
            # Combinatorics (extended)
            # ------------------------------------------------------------------
            (
                "bell",
                bell,
                (
                    "Compute the nth Bell number, which counts the number of "
                    "partitions of a set of n elements. "
                    "Parameters: n (int) – non-negative integer. "
                    "Returns the Bell number as a structured result."
                ),
            ),
            (
                "catalan",
                catalan,
                (
                    "Compute the nth Catalan number, which appears in many "
                    "counting problems (e.g. balanced parentheses, binary "
                    "trees). "
                    "Parameters: n (int) – non-negative integer. "
                    "Returns the Catalan number as a structured result."
                ),
            ),
            (
                "combinations_with_replacement",
                combinations_with_replacement,
                (
                    "Compute the number of combinations with replacement: "
                    "choosing r items from n with repetition allowed. "
                    "Parameters: n (int) – total items; r (int) – items to "
                    "select. "
                    "Returns the count as a structured result."
                ),
            ),
            (
                "compositions",
                compositions,
                (
                    "Generate all compositions (ordered partitions) of a "
                    "positive integer n into parts. Optionally restrict to "
                    "exactly k parts. "
                    "Parameters: n (int) – positive integer; k (int, optional) "
                    "– number of parts. "
                    "Returns the list of compositions and total count."
                ),
            ),
            (
                "derangements",
                derangements,
                (
                    "Compute the number of derangements (permutations with no "
                    "fixed points) of n elements. "
                    "Parameters: n (int) – non-negative integer. "
                    "Returns the derangement count as a structured result."
                ),
            ),
            (
                "integer_partition_number",
                integer_partition_number,
                (
                    "Count the number of integer partitions of n, i.e. the "
                    "number of ways to write n as a sum of positive integers. "
                    "Parameters: n (int) – non-negative integer. "
                    "Returns the partition count as a structured result."
                ),
            ),
            (
                "multinomial",
                multinomial,
                (
                    "Compute the multinomial coefficient (n1+n2+...+nk)! / "
                    "(n1! * n2! * ... * nk!). "
                    "Parameters: counts (list[int]) – list of non-negative "
                    "integer group sizes. "
                    "Returns the multinomial coefficient as a structured "
                    "result."
                ),
            ),
            (
                "multinomial_from_total",
                multinomial_from_total,
                (
                    "Compute the multinomial coefficient given a total and a "
                    "list of group sizes, where the last group is determined "
                    "by the remainder. "
                    "Parameters: n (int) – total count; counts (list[int]) – "
                    "first k group sizes. "
                    "Returns the multinomial coefficient as a structured "
                    "result."
                ),
            ),
            (
                "occupancy_count",
                occupancy_count,
                (
                    "Count the number of ways to distribute distinguishable "
                    "balls into distinguishable bins. "
                    "Parameters: balls (int) – number of balls; bins (int) – "
                    "number of bins. "
                    "Returns the count as a structured result."
                ),
            ),
            (
                "stirling_first_kind",
                stirling_first_kind,
                (
                    "Compute the unsigned Stirling number of the first kind, "
                    "which counts permutations of n elements with exactly k "
                    "cycles. "
                    "Parameters: n (int) – total elements; k (int) – number "
                    "of cycles. "
                    "Returns the Stirling number as a structured result."
                ),
            ),
            (
                "stirling_second_kind",
                stirling_second_kind,
                (
                    "Compute the Stirling number of the second kind, which "
                    "counts ways to partition n elements into exactly k "
                    "non-empty subsets. "
                    "Parameters: n (int) – total elements; k (int) – number "
                    "of subsets. "
                    "Returns the Stirling number as a structured result."
                ),
            ),
            # ------------------------------------------------------------------
            # Geometry
            # ------------------------------------------------------------------
            (
                "distance",
                distance,
                (
                    "Compute the Euclidean distance between two points in any "
                    "dimension. "
                    "Parameters: p1 (list[float]) – first point coordinates; "
                    "p2 (list[float]) – second point coordinates. "
                    "Returns the distance as a structured result."
                ),
            ),
            (
                "triangle_area",
                triangle_area,
                (
                    "Compute the area of a triangle defined by three vertices. "
                    "Parameters: a (list[float]) – first vertex; "
                    "b (list[float]) – second vertex; "
                    "c (list[float]) – third vertex. "
                    "Returns the area as a structured result."
                ),
            ),
            (
                "circle_properties",
                circle,
                (
                    "Compute geometric properties of a circle (area, "
                    "circumference, diameter) given its radius. "
                    "Parameters: radius (float) – the circle radius. "
                    "Returns circle properties as a structured result."
                ),
            ),
            (
                "sphere_properties",
                sphere,
                (
                    "Compute geometric properties of a sphere (surface area, "
                    "volume, diameter) given its radius. "
                    "Parameters: radius (float) – the sphere radius. "
                    "Returns sphere properties as a structured result."
                ),
            ),
            # ------------------------------------------------------------------
            # Geometry (extended)
            # ------------------------------------------------------------------
            (
                "angle_between_vectors",
                angle,
                (
                    "Compute the angle between two vectors in any dimension "
                    "using the dot-product formula. "
                    "Parameters: v1 (list[float]) – first vector; "
                    "v2 (list[float]) – second vector. "
                    "Returns the angle in radians and degrees as a structured "
                    "result."
                ),
            ),
            (
                "cross_product",
                cross_product,
                (
                    "Compute the cross product of two 3D vectors. "
                    "Parameters: v1 (list[float]) – first 3D vector; "
                    "v2 (list[float]) – second 3D vector. "
                    "Returns the cross product vector as a structured result."
                ),
            ),
            (
                "dot_product",
                dot_product,
                (
                    "Compute the dot (scalar) product of two vectors of "
                    "equal length. "
                    "Parameters: v1 (list[float]) – first vector; "
                    "v2 (list[float]) – second vector. "
                    "Returns the dot product value as a structured result."
                ),
            ),
            (
                "line_intersection",
                line_intersection,
                (
                    "Find the intersection point of two lines defined by "
                    "point pairs in 2D. "
                    "Parameters: line1_start (list[float]) – start of first "
                    "line; line1_end (list[float]) – end of first line; "
                    "line2_start (list[float]) – start of second line; "
                    "line2_end (list[float]) – end of second line. "
                    "Returns the intersection point or indicates parallel/"
                    "coincident lines."
                ),
            ),
            (
                "midpoint",
                midpoint,
                (
                    "Compute the midpoint between two points in any "
                    "dimension. "
                    "Parameters: p1 (list[float]) – first point; "
                    "p2 (list[float]) – second point. "
                    "Returns the midpoint coordinates as a structured "
                    "result."
                ),
            ),
            (
                "vector_norm",
                norm,
                (
                    "Compute the norm (magnitude) of a vector. "
                    "Parameters: v (list[float]) – the vector; "
                    "ord (str|int, optional, default 2) – norm order "
                    "(1, 2, 'inf', 'fro'). "
                    "Returns the norm value as a structured result."
                ),
            ),
            (
                "polygon_area",
                polygon_area,
                (
                    "Compute the area of a polygon given its vertices in "
                    "order using the shoelace formula. "
                    "Parameters: vertices (list[list[float]]) – ordered "
                    "vertices as [x, y] pairs. "
                    "Returns the area as a structured result."
                ),
            ),
            (
                "polygon_centroid",
                polygon_centroid,
                (
                    "Compute the centroid (center of mass) of a polygon "
                    "given its vertices in order. "
                    "Parameters: vertices (list[list[float]]) – ordered "
                    "vertices as [x, y] pairs. "
                    "Returns the centroid coordinates as a structured "
                    "result."
                ),
            ),
            (
                "project_point_onto_line",
                project_point_onto_line,
                (
                    "Project a point onto a line segment defined by two "
                    "endpoints, returning the closest point on the line. "
                    "Parameters: point (list[float]) – the point to project; "
                    "line_start (list[float]) – start of line segment; "
                    "line_end (list[float]) – end of line segment. "
                    "Returns the projected point, parameter t, and distance."
                ),
            ),
            (
                "sphere_distance",
                sphere_distance,
                (
                    "Compute the great-circle distance between two points "
                    "on a sphere given their coordinates (lat/lon in degrees "
                    "or Cartesian coordinates). "
                    "Parameters: p1 (list[float]) – first point; "
                    "p2 (list[float]) – second point; "
                    "radius (float, optional, default 1.0) – sphere radius. "
                    "Returns the geodesic distance as a structured result."
                ),
            ),
            (
                "vector_create",
                vector,
                (
                    "Create a vector from components or generate a standard "
                    "vector (e.g. zeros, ones, unit). "
                    "Parameters: components (list[float], optional) – explicit "
                    "components; size (int, optional) – dimension; "
                    "kind (str, optional) – 'zeros', 'ones', 'unit', "
                    "'random'. "
                    "Returns the vector as a structured result."
                ),
            ),
            # ------------------------------------------------------------------
            # Geometry (MCP-compatible wrappers)
            # ------------------------------------------------------------------
            (
                "angle",
                mcp_angle,
                (
                    "Compute the angle between two vectors. "
                    "Parameters: vector_a (list[float]) – first vector; "
                    "vector_b (list[float]) – second vector; "
                    "unit (str, optional, default 'radians') – angle unit. "
                    "Returns the angle as a structured result."
                ),
            ),
            (
                "vector",
                mcp_vector,
                (
                    "Compute the vector from point_a to point_b. "
                    "Parameters: point_a (list[float]) – start point; "
                    "point_b (list[float]) – end point. "
                    "Returns the vector as a structured result."
                ),
            ),
            (
                "norm",
                mcp_norm,
                (
                    "Compute the norm (magnitude) of a vector. "
                    "Parameters: vector (list[float]) – the vector; "
                    "order (float, optional, default 2.0) – norm order. "
                    "Returns the norm value as a structured result."
                ),
            ),
            # ------------------------------------------------------------------
            # Simulation
            # ------------------------------------------------------------------
            (
                "monte_carlo_mean",
                mcp_monte_carlo_mean,
                (
                    "Estimate the mean of a function using Monte Carlo "
                    "sampling. "
                    "Parameters: expression (str) – function expression, "
                    "e.g. 'x**2'; variable (str) – random variable name; "
                    "n_samples (int) – number of Monte Carlo samples; "
                    "seed (int, optional) – random seed for reproducibility. "
                    "Returns the estimated mean, confidence interval, and "
                    "standard error as a structured result."
                ),
            ),
            (
                "monte_carlo_integral",
                mcp_monte_carlo_integral,
                (
                    "Estimate a definite integral using Monte Carlo sampling. "
                    "Parameters: expression (str) – integrand expression, e.g. "
                    "'x**2'; variable (str) – integration variable; "
                    "lower (float) – lower bound; upper (float) – upper bound; "
                    "n_samples (int, optional, default 10000) – number of "
                    "samples; seed (int, optional) – random seed for "
                    "reproducibility. "
                    "Returns the estimated integral and standard error as a "
                    "structured result."
                ),
            ),
            (
                "bootstrap_mean",
                bootstrap_mean,
                (
                    "Estimate the mean and confidence interval of a dataset "
                    "using bootstrap resampling. "
                    "Parameters: observations (list[float]) – the observed "
                    "data values; resamples (int) – number of bootstrap "
                    "resamples to draw; confidence (float, optional, default "
                    "0.95) – confidence level for the interval; seed (int, "
                    "optional, default 0) – random seed for reproducibility. "
                    "Returns the bootstrap mean estimate, standard error, and "
                    "confidence interval as a structured result."
                ),
            ),
            # ------------------------------------------------------------------
            # Simulation (extended)
            # ------------------------------------------------------------------
            (
                "branching_process",
                branching_process,
                (
                    "Simulate a Galton-Watson branching process where each "
                    "individual produces a random number of offspring. "
                    "Parameters: offspring_dist (str) – distribution name "
                    "('poisson', 'geometric', 'uniform'); "
                    "n_generations (int) – number of generations; "
                    "initial_population (int, optional, default 1); "
                    "seed (int, optional) – random seed. "
                    "Returns population trajectory, extinction probability "
                    "estimate, and generation statistics."
                ),
            ),
            (
                "estimate_probability",
                mcp_estimate_probability,
                (
                    "Estimate the probability that a predicate holds over "
                    "a domain using Monte Carlo sampling. "
                    "Parameters: predicate (str) – expression that should be "
                    "non-negative when true; variable (str) – variable name; "
                    "lower_bound (float) – domain lower bound; "
                    "upper_bound (float) – domain upper bound; "
                    "n_samples (int, optional, default 10000); "
                    "seed (int, optional). "
                    "Returns estimated probability, standard error, and "
                    "confidence interval."
                ),
            ),
            (
                "geometric_brownian_motion",
                geometric_brownian_motion,
                (
                    "Simulate a geometric Brownian motion (GBM) path, "
                    "commonly used in financial modeling. "
                    "Parameters: initial_value (float) – S(0); "
                    "mu (float) – drift rate; sigma (float) – volatility; "
                    "t_end (float) – final time; n_steps (int) – time steps; "
                    "seed (int, optional). "
                    "Returns the simulated path and parameters."
                ),
            ),
            (
                "markov_chain",
                markov_chain,
                (
                    "Simulate a discrete-time Markov chain given a "
                    "transition matrix and initial state. "
                    "Parameters: transition_matrix (list[list[float]]) – "
                    "row-stochastic transition matrix; "
                    "initial_state (int) – starting state index; "
                    "n_steps (int) – number of transitions; "
                    "seed (int, optional). "
                    "Returns the state sequence and visit counts."
                ),
            ),
            (
                "random_walk",
                random_walk,
                (
                    "Simulate a simple random walk on the integers. "
                    "Parameters: n_steps (int) – number of steps; "
                    "step_dist (str, optional, default 'uniform') – step "
                    "distribution ('uniform', 'normal'); "
                    "seed (int, optional). "
                    "Returns the position trajectory and final position."
                ),
            ),
            (
                "random_walk_ensemble",
                random_walk_ensemble,
                (
                    "Simulate multiple independent random walks and compute "
                    "ensemble statistics (mean, variance, envelope). "
                    "Parameters: n_walks (int) – number of walks; "
                    "n_steps (int) – steps per walk; "
                    "seed (int, optional). "
                    "Returns ensemble mean, variance, and envelope at each "
                    "step."
                ),
            ),
            (
                "simulate_ode_euler",
                mcp_simulate_ode_euler,
                (
                    "Simulate an ODE using the forward Euler method. "
                    "Parameters: expression (str) – RHS expression dy/dt = f; "
                    "independent_variable (str) – e.g. 't'; "
                    "dependent_variable (str) – e.g. 'y'; "
                    "t_span (list[float]) – [t_start, t_end]; "
                    "initial_state (list[float]) – initial values; "
                    "dt (float) – time step. "
                    "Returns the solution trajectory as a structured result."
                ),
            ),
            (
                "simulate_ode_rk4",
                mcp_simulate_ode_rk4,
                (
                    "Simulate an ODE using the classical 4th-order "
                    "Runge-Kutta method (RK4). "
                    "Parameters: expression (str) – RHS expression dy/dt = f; "
                    "independent_variable (str) – e.g. 't'; "
                    "dependent_variable (str) – e.g. 'y'; "
                    "t_span (list[float]) – [t_start, t_end]; "
                    "initial_state (list[float]) – initial values; "
                    "dt (float) – time step. "
                    "Returns the solution trajectory as a structured result."
                ),
            ),
            (
                "simulation_compare_ode_methods",
                mcp_simulation_compare_ode_methods,
                (
                    "Compare Euler, RK4, and scipy integrators on the same "
                    "ODE problem to assess numerical accuracy. "
                    "Parameters: expression (str) – RHS expression; "
                    "independent_variable (str) – e.g. 't'; "
                    "dependent_variable (str) – e.g. 'y'; "
                    "t_span (list[float]) – [t_start, t_end]; "
                    "initial_state (list[float]) – initial values; "
                    "dt (float) – time step for fixed-step methods. "
                    "Returns solutions from each method with discrepancy "
                    "analysis."
                ),
            ),
            # ------------------------------------------------------------------
            # Logic
            # ------------------------------------------------------------------
            (
                "check_sat",
                check_sat,
                (
                    "Check whether a Boolean logical expression is satisfiable "
                    "(i.e., whether there exists a variable assignment that "
                    "makes it true). "
                    "Parameters: expression (str) – the logical expression "
                    "using operators AND, OR, NOT, IMPLIES, IFF, and "
                    "propositional variables, e.g. 'p AND (q OR NOT p)'. "
                    "Returns satisfiability status as a structured result."
                ),
            ),
            # ------------------------------------------------------------------
            # Logic (extended)
            # ------------------------------------------------------------------
            (
                "entails",
                entails,
                (
                    "Check whether a set of premises logically entails a "
                    "conclusion using a SAT solver. "
                    "Parameters: premises (list[str]) – list of logical "
                    "premises; conclusion (str) – the conclusion to check. "
                    "Returns whether the entailment holds as a structured "
                    "result."
                ),
            ),
            (
                "equivalent",
                equivalent,
                (
                    "Check whether two Boolean expressions are logically "
                    "equivalent. "
                    "Parameters: expr1 (str) – first logical expression; "
                    "expr2 (str) – second logical expression. "
                    "Returns True if equivalent, False otherwise."
                ),
            ),
            (
                "evaluate",
                evaluate,
                (
                    "Evaluate a Boolean logical expression under a given "
                    "variable assignment. "
                    "Parameters: expression (str) – the logical expression; "
                    "assignment (dict[str, bool]) – variable values, e.g. "
                    "{'p': True, 'q': False}. "
                    "Returns the truth value as a structured result."
                ),
            ),
            (
                "find_model",
                find_model,
                (
                    "Find a satisfying assignment (model) for a Boolean "
                    "expression, or report unsatisfiability. "
                    "Parameters: expression (str) – the logical expression. "
                    "Returns a satisfying assignment dict or unsatisfiable "
                    "status."
                ),
            ),
            (
                "is_contradiction",
                is_contradiction,
                (
                    "Check whether a Boolean expression is a contradiction "
                    "(false under all assignments). "
                    "Parameters: expression (str) – the logical expression. "
                    "Returns True if it is a contradiction, False otherwise."
                ),
            ),
            (
                "is_tautology",
                is_tautology,
                (
                    "Check whether a Boolean expression is a tautology "
                    "(true under all assignments). "
                    "Parameters: expression (str) – the logical expression. "
                    "Returns True if it is a tautology, False otherwise."
                ),
            ),
            (
                "normalize_logic",
                normalize,
                (
                    "Convert a Boolean expression to a normalized form "
                    "(e.g. negation normal form or conjunctive normal "
                    "form). "
                    "Parameters: expression (str) – the logical expression; "
                    "form (str, optional, default 'nnf') – target normal "
                    "form ('nnf', 'cnf', 'dnf'). "
                    "Returns the normalized expression as a structured "
                    "result."
                ),
            ),
            (
                "satisfiable_with",
                satisfiable_with,
                (
                    "Check whether a Boolean expression is satisfiable "
                    "under given additional constraints or assumptions. "
                    "Parameters: expression (str) – the logical expression; "
                    "assumptions (list[str]) – additional assumptions to "
                    "constrain the search. "
                    "Returns satisfiability status and a model if "
                    "satisfiable."
                ),
            ),
            (
                "truth_table",
                truth_table,
                (
                    "Generate the complete truth table for a Boolean "
                    "expression listing all variable assignments and their "
                    "results. "
                    "Parameters: expression (str) – the logical expression. "
                    "Returns the truth table as a structured result."
                ),
            ),
            # ------------------------------------------------------------------
            # Logic (MCP-compatible wrappers)
            # ------------------------------------------------------------------
            (
                "normalize",
                mcp_normalize,
                (
                    "Normalize a logical expression to a standard form. "
                    "Parameters: expression (str) – the logical expression. "
                    "Returns the normalized expression as a structured result."
                ),
            ),
            # ------------------------------------------------------------------
            # Numerical Analysis
            # ------------------------------------------------------------------
            (
                "numerical_differentiate",
                mcp_numerical_differentiate,
                (
                    "Approximate the derivative of a function at a point using "
                    "finite differences. "
                    "Parameters: expression (str) – the function expression, "
                    "e.g. 'sin(x)'; variable (str) – differentiation variable; "
                    "point (float) – evaluation point; "
                    "order (int, optional, default 1) – derivative order; "
                    "step (float, optional) – finite difference step size. "
                    "Returns the numerical derivative with error estimate as a "
                    "structured result."
                ),
            ),
            (
                "numerical_integrate",
                mcp_numerical_integrate,
                (
                    "Approximate a definite integral numerically using "
                    "composite methods (e.g. trapezoidal rule). "
                    "Parameters: expression (str) – integrand expression, e.g. "
                    "'x**2'; variable (str) – integration variable; "
                    "lower (float) – lower bound; upper (float) – upper bound; "
                    "steps (int, optional, default 1000) – number of "
                    "subintervals. "
                    "Returns the numerical integral with error estimate as a "
                    "structured result."
                ),
            ),
            (
                "find_root",
                mcp_find_root,
                (
                    "Find a root of a function numerically near an initial "
                    "guess. "
                    "Parameters: expression (str) – function expression, e.g. "
                    "'x**2 - 4'; variable (str) – variable; "
                    "initial_guess (float) – starting point for root finding; "
                    "tolerance (float, optional, default 1e-10) – convergence "
                    "tolerance. "
                    "Returns the root and convergence info as a structured "
                    "result."
                ),
            ),
            (
                "interpolate",
                interpolate,
                (
                    "Interpolate a value from a set of known data points. "
                    "Supports linear, nearest, cubic, and polynomial "
                    "interpolation. "
                    "Parameters: x (list[float]) – known x values (must be "
                    "strictly increasing); y (list[float]) – known y values; "
                    "query (float or list[float]) – point(s) to interpolate "
                    "at; method (str, optional, default 'linear') – "
                    "interpolation method ('linear', 'nearest', 'cubic', "
                    "'polynomial'). "
                    "Returns the interpolated value(s) as a structured result."
                ),
            ),
            (
                "condition_number",
                condition_number,
                (
                    "Compute the condition number of a square matrix, which "
                    "measures sensitivity to input perturbations. A high "
                    "condition number indicates an ill-conditioned matrix. "
                    "Parameters: matrix (list[list[float]]) – a square matrix "
                    "given as a list of lists of numbers; norm (int or float, "
                    "optional, default 2) – the norm type used for "
                    "computation (e.g. 2 for spectral norm, 1 for 1-norm, "
                    "inf for infinity-norm, 'fro' for Frobenius norm). "
                    "Returns the condition number as a structured result with "
                    "diagnostics about ill-conditioning."
                ),
            ),
            (
                "stability_analysis",
                stability_analysis,
                (
                    "Analyze the numerical stability and sensitivity of a "
                    "square matrix by perturbing it with small random "
                    "relative perturbations and measuring the relative "
                    "change in its inverse. This is useful for diagnosing "
                    "how numerically stable matrix operations will be. "
                    "Parameters: matrix (list[list[float]]) – a square matrix "
                    "given as a list of lists of numbers; "
                    "perturbation (float, optional, default 1e-8) – the "
                    "scale of relative perturbations; "
                    "samples (int, optional, default 10) – number of random "
                    "perturbation samples to test; "
                    "seed (int, optional, default 0) – random seed for "
                    "reproducibility. "
                    "Returns stability diagnostics including condition number, "
                    "mean/maximum relative changes, and perturbation details "
                    "as a structured result."
                ),
            ),
            (
                "richardson_extrapolation",
                richardson_extrapolation,
                (
                    "Apply Richardson extrapolation to improve the accuracy "
                    "of a numerical approximation by combining results at "
                    "different step sizes. "
                    "Parameters: coarse_value (float) – the approximation at "
                    "the larger step size; fine_value (float) – the "
                    "approximation at the smaller step size; "
                    "refinement_ratio (float) – the ratio between the step "
                    "sizes (h_coarse / h_fine); "
                    "order (int) – the expected order of convergence of the "
                    "numerical method. "
                    "Returns the extrapolated (higher-order) result as a "
                    "structured result."
                ),
            ),
            (
                "derivative_convergence",
                mcp_derivative_convergence,
                (
                    "Analyze the convergence behavior of numerical derivatives "
                    "by computing finite-difference approximations at multiple "
                    "step sizes and estimating the convergence rate. "
                    "Parameters: expression (str) – function expression, "
                    "e.g. 'sin(x)'; variable (str) – differentiation variable; "
                    "point (float) – evaluation point; "
                    "order (int, optional, default 1) – derivative order; "
                    "step_sizes (list[float], optional) – step sizes to test "
                    "(default: geometrically decreasing from 0.5). "
                    "Returns convergence analysis with observed order, "
                    "extrapolated value, and error estimates."
                ),
            ),
            (
                "compare_integration_methods",
                mcp_compare_integration_methods,
                (
                    "Compare multiple numerical integration methods (trapezoidal, "
                    "Simpson's, adaptive quadrature, Gaussian quadrature) on "
                    "the same integrand to assess accuracy and consistency. "
                    "Parameters: expression (str) – integrand expression, "
                    "e.g. 'sin(x)'; variable (str) – integration variable; "
                    "lower (float) – lower bound; upper (float) – upper bound. "
                    "Returns results from each method with comparisons and "
                    "discrepancy analysis."
                ),
            ),
            # ------------------------------------------------------------------
            # Reasoning Tools
            # ------------------------------------------------------------------
            (
                "verify_numerical_result",
                verify_numerical_result,
                (
                    "Verify a numerical result using multiple independent methods "
                    "(symbolic substitution, numerical evaluation, high-precision "
                    "arithmetic). Reports agreement/disagreement as evidence. "
                    "Parameters: expression (str) – function expression; "
                    "variable (str) – variable name; "
                    "point (float) – evaluation point; "
                    "expected (float, optional) – expected value to compare against; "
                    "tolerance (float, optional, default 1e-6) – agreement tolerance; "
                    "methods (list[str], optional) – methods to use. "
                    "Returns verification verdict with evidence from each method."
                ),
            ),
            (
                "proof_evidence",
                proof_evidence,
                (
                    "Gather structured evidence for a mathematical claim using "
                    "independent verification stages (symbolic, numerical, "
                    "counterexample search). Clearly distinguishes evidence from "
                    "proof. "
                    "Parameters: claim (str) – the mathematical claim, e.g. "
                    "'x**2 + 2*x + 1 = (x + 1)**2'; "
                    "run_symbolic (bool, default True); "
                    "run_numerical (bool, default True); "
                    "run_counterexample (bool, default True). "
                    "Returns structured evidence report with verdict, evidence "
                    "stages, and limitations."
                ),
            ),
            (
                "compare_root_methods",
                compare_root_methods,
                (
                    "Compare multiple root-finding methods (Newton, secant, Brent, "
                    "bisection) on the same equation. Reports agreement as "
                    "evidence of correctness. "
                    "Parameters: expression (str) – function whose root is sought; "
                    "variable (str) – variable name; "
                    "initial_guess (float, default 1.0) – starting point; "
                    "methods (list[str], optional) – methods to compare. "
                    "Returns roots, residuals, and pairwise discrepancy."
                ),
            ),
            (
                "compare_optimizers",
                compare_optimizers,
                (
                    "Compare multiple optimization methods (Nelder-Mead, BFGS, "
                    "Powell, L-BFGS-B, etc.) on the same objective. Reports "
                    "agreement as evidence. "
                    "Parameters: expression (str) – objective expression; "
                    "variable (str) – variable name; "
                    "initial_guess (list[float], optional) – starting point; "
                    "bounds (list[list[float]], optional) – variable bounds; "
                    "methods (list[str], optional) – methods to compare. "
                    "Returns optimal values, points, and discrepancy analysis."
                ),
            ),
            (
                "compare_derivatives",
                compare_derivatives,
                (
                    "Compare symbolic, numerical, and high-precision derivatives "
                    "of the same expression at a given point. Reports agreement "
                    "as evidence. "
                    "Parameters: expression (str) – function expression; "
                    "variable (str) – variable name; "
                    "point (float, default 0) – evaluation point; "
                    "order (int, default 1) – derivative order. "
                    "Returns derivative values from each method with discrepancy."
                ),
            ),
            (
                "compare_numerical_methods",
                compare_numerical_methods,
                (
                    "Compare independent numerical methods on the same problem "
                    "and report agreement as verification evidence. Dispatches "
                    "by problem type to the specialized comparison workflow. "
                    "Parameters: problem_type (str) – one of 'derivative', "
                    "'integration', 'root_finding', or 'ode'; "
                    "expression (str) – problem expression (for 'ode' the "
                    "right-hand side f(t, y), otherwise a function of "
                    "variable); variable (str, default 'x'); "
                    "point (float, default 0) – evaluation point for "
                    "'derivative'; lower/upper (float) – integration interval "
                    "for 'integration'; initial_guess (float, default 1) – "
                    "start for 'root_finding'; t_span ([t_start, t_end]) and "
                    "initial_state ([y0]) for 'ode'; steps (int, default 100) "
                    "– ODE time steps. "
                    "Returns per-method results with discrepancy analysis."
                ),
            ),
            (
                "autodiff_gradient",
                autodiff_gradient,
                (
                    "Compute the exact gradient of a scalar expression via "
                    "forward-mode automatic differentiation (dual-number "
                    "arithmetic). Results are exact to machine precision, "
                    "unlike finite differences, providing independent evidence "
                    "against symbolic derivatives. "
                    "Parameters: expression (str) – scalar expression of the "
                    "declared variables, e.g. 'x**2*y + sin(x)'; "
                    "variables (list[str]) – variable names, e.g. ['x', 'y']; "
                    "point (list[float]) – evaluation coordinates, one per "
                    "variable. "
                    "Returns the function value and exact gradient vector."
                ),
            ),
            (
                "autodiff_hessian",
                autodiff_hessian,
                (
                    "Compute the value, gradient, and exact Hessian matrix of "
                    "a scalar expression via second-order forward-mode "
                    "automatic differentiation. No finite-difference truncation "
                    "error is introduced. "
                    "Parameters: expression (str) – scalar expression; "
                    "variables (list[str]) – variable names; "
                    "point (list[float]) – evaluation coordinates, one per "
                    "variable. "
                    "Returns the function value, gradient vector, and "
                    "symmetric Hessian matrix."
                ),
            ),
            (
                "autodiff_jacobian",
                autodiff_jacobian,
                (
                    "Compute the Jacobian matrix of a vector-valued function "
                    "via forward-mode automatic differentiation. Rows are "
                    "indexed by outputs, columns by inputs; entries are exact "
                    "to machine precision. "
                    "Parameters: expressions (list[str]) – output expressions, "
                    "e.g. ['x*exp(y)', 'x/y']; "
                    "variables (list[str]) – input variable names; "
                    "point (list[float]) – evaluation coordinates, one per "
                    "variable. "
                    "Returns output values and the Jacobian matrix."
                ),
            ),
            (
                "autodiff_jvp",
                autodiff_jvp,
                (
                    "Compute the Jacobian-vector product J @ v exactly via "
                    "forward-mode automatic differentiation with directional "
                    "seeding. One pass per output yields each directional "
                    "derivative without forming the full Jacobian. "
                    "Parameters: expressions (list[str]) – output expressions; "
                    "variables (list[str]) – input variable names; "
                    "point (list[float]) – evaluation coordinates, one per "
                    "variable; direction (list[float]) – direction vector v, "
                    "one component per variable. "
                    "Returns the directional derivative of each output."
                ),
            ),
            (
                "autodiff_vjp",
                autodiff_vjp,
                (
                    "Compute the vector-Jacobian product v^T @ J exactly via "
                    "automatic differentiation of the weighted-output "
                    "combination sum_k v_k * f_k. "
                    "Parameters: expressions (list[str]) – output expressions; "
                    "variables (list[str]) – input variable names; "
                    "point (list[float]) – evaluation coordinates, one per "
                    "variable; vector (list[float]) – weight vector v, one "
                    "component per output. "
                    "Returns the input-gradient combination v^T J."
                ),
            ),
            (
                "compare_ode_methods",
                mcp_compare_methods,
                (
                    "Compare multiple ODE numerical methods (e.g. RK45, DOP853, "
                    "RK23) on the same initial-value problem. Reports agreement "
                    "as evidence of numerical stability. "
                    "Parameters: expression (str) – ODE right-hand side, e.g. "
                    "'-y' for dy/dt = -y; "
                    "independent_variable (str) – e.g. 't'; "
                    "dependent_variable (str) – e.g. 'y'; "
                    "t_span (list[float]) – [t_start, t_end]; "
                    "initial_state (list[float]) – initial state vector; "
                    "methods (list[str], optional) – ODE methods to compare; "
                    "t_eval (list[float], optional) – output times; "
                    "relative_tolerance (float, default 1e-8); "
                    "absolute_tolerance (float, default 1e-10). "
                    "Returns solutions from each method and discrepancy analysis."
                ),
            ),
            (
                "find_counterexample",
                mcp_find_counterexample,
                (
                    "Search for a counterexample where a mathematical predicate "
                    "evaluates to false. Uses multiple independent strategies: "
                    "random sampling, grid/interval search, boundary evaluation, "
                    "and symbolic contradiction attempts. A single counterexample "
                    "suffices to refute a universal claim; absence of one never "
                    "constitutes proof. "
                    "Parameters: predicate (str) – expression that should be "
                    "non-negative; variable (str) – variable name; "
                    "lower_bound (float, default -10) – search lower bound; "
                    "upper_bound (float, default 10) – search upper bound; "
                    "n_samples (int, default 10000) – random samples per method; "
                    "seed (int, default 0) – random seed; "
                    "variables (list[str], optional) – multi-variable support; "
                    "bounds (list[list[float]], optional) – per-dimension bounds; "
                    "methods (list[str], optional) – strategies to run, one of "
                    "'random', 'grid', 'boundary', 'symbolic' (default: all); "
                    "shrink (bool, default True) – simplify counterexample; "
                    "boundary_points (int, default 50) – boundary resolution. "
                    "Returns counterexample if found, per-method results, "
                    "search domain, assumptions, and limitations."
                ),
            ),
            # ------------------------------------------------------------------
            # Visualization
            # ------------------------------------------------------------------
            (
                "plot_function",
                plot_function,
                (
                    "Plot a mathematical function over a specified range and "
                    "save the figure to a file. "
                    "Parameters: expression (str) – function expression; "
                    "variable (str) – plot variable; "
                    "x_min (float) – minimum x value; x_max (float) – maximum "
                    "x value; title (str, optional) – plot title; "
                    "output_path (str, optional) – file path for the saved "
                    "figure. "
                    "Returns file path and metadata as a structured result."
                ),
            ),
            (
                "plot_scatter",
                plot_scatter,
                (
                    "Create a scatter plot from two lists of values and save "
                    "the figure to a file. "
                    "Parameters: x (list[float]) – x values; "
                    "y (list[float]) – y values; title (str, optional); "
                    "output_path (str, optional) – file path for the saved "
                    "figure. "
                    "Returns file path and metadata as a structured result."
                ),
            ),
            (
                "plot_histogram",
                plot_histogram,
                (
                    "Create a histogram from a list of values and save the "
                    "figure to a file. "
                    "Parameters: values (list[float]) – data values; "
                    "bins (int, optional) – number of bins; title (str, optional); "
                    "output_path (str, optional) – file path for the saved "
                    "figure. "
                    "Returns file path and metadata as a structured result."
                ),
            ),
            (
                "plot_lines",
                plot_lines,
                (
                    "Plot multiple line series on a single figure. "
                    "Parameters: x (list[float]) – common x values; "
                    "series (list[list[float]]) – list of y-value series; "
                    "labels (list[str], optional) – series labels; "
                    "title (str, optional); "
                    "output_path (str, optional) – file path for the saved "
                    "figure. "
                    "Returns file path and metadata as a structured result."
                ),
            ),
            (
                "plot_heatmap",
                plot_heatmap,
                (
                    "Create a heatmap from a 2D matrix and save the figure. "
                    "Parameters: matrix (list[list[float]]) – 2D data matrix; "
                    "title (str, optional); "
                    "output_path (str, optional) – file path for the saved "
                    "figure. "
                    "Returns file path and metadata as a structured result."
                ),
            ),
            (
                "compare_series",
                compare_series,
                (
                    "Plot multiple series for visual comparison and save the "
                    "figure. "
                    "Parameters: x (list[float]) – common x values; "
                    "series (list[list[float]]) – series to compare; "
                    "labels (list[str], optional) – series labels; "
                    "title (str, optional); "
                    "output_path (str, optional). "
                    "Returns file path and metadata as a structured result."
                ),
            ),
            (
                "plot_error",
                plot_error,
                (
                    "Plot the error (difference between two series) and save "
                    "the figure. "
                    "Parameters: x (list[float]) – x values; "
                    "y_actual (list[float]) – actual values; "
                    "y_approx (list[float]) – approximate values; "
                    "title (str, optional); "
                    "output_path (str, optional). "
                    "Returns file path and metadata as a structured result."
                ),
            ),
            (
                "plot_convergence",
                plot_convergence,
                (
                    "Plot the convergence of a numerical method as a function "
                    "of a parameter (e.g. step count or resolution). "
                    "Parameters: parameter_values (list[float]) – x-axis values; "
                    "errors (list[float]) – corresponding errors; "
                    "title (str, optional); "
                    "output_path (str, optional). "
                    "Returns file path and metadata as a structured result."
                ),
            ),
            # ------------------------------------------------------------------
            # Verification
            # ------------------------------------------------------------------
            (
                "verify_claim",
                verify_claim,
                (
                    "Independently verify a mathematical claim using symbolic, "
                    "numerical, precision, and counterexample methods. "
                    "Parameters: claim (str) – the mathematical claim to "
                    "verify, e.g. 'x**2 + 2*x + 1 = (x + 1)**2'; "
                    "expression (str, optional) – expression to verify; "
                    "variables (list[str], optional) – variable names; "
                    "domain (str, optional) – domain specification, e.g. "
                    "'real numbers'; run_symbolic (bool, default True); "
                    "run_numerical (bool, default True); "
                    "run_counterexamples (bool, default True); "
                    "run_precision (bool, default False); "
                    "precision_values (list[int], optional). "
                    "When only a claim string with an equation is provided, "
                    "the tool automatically parses both sides, derives the "
                    "symbolic difference, and generates numerical tests. "
                    "Supports natural mathematical notation: ^ for exponentiation, "
                    "abs() for absolute value, e for Euler's number, "
                    "sin/cos/tan/log/sqrt and other standard functions. "
                    "Also supports calculus notation: Integral(f, (x, a, b)) "
                    "for definite integrals, Derivative(f, x) for derivatives, "
                    "diff(f, x) and integrate(f, x) are evaluated automatically. "
                    "Mathematical constants (pi, E, I) are recognized and "
                    "not treated as free variables. "
                    "Returns a structured verification result with verdict "
                    "(verified/refuted/inconclusive/numerically_verified) and "
                    "supporting evidence from each verification stage."
                ),
            ),
            # ------------------------------------------------------------------
            # Graph Theory
            # ------------------------------------------------------------------
            (
                "shortest_path",
                shortest_path,
                (
                    "Find the shortest path between two nodes in a graph "
                    "using BFS (unweighted) or Dijkstra (weighted). "
                    "Parameters: nodes (list) – node labels; "
                    "edges (list[list]) – [u, v] edge pairs; "
                    "source (str|int) – starting node; "
                    "target (str|int) – destination node; "
                    "directed (bool, optional, default False); "
                    "weighted (bool, optional, default False); "
                    "weights (dict, optional) – edge weight lookup. "
                    "Returns path, length, and existence status."
                ),
            ),
            (
                "all_pairs_shortest_paths",
                all_pairs_shortest_paths,
                (
                    "Compute shortest-path distances between all pairs of "
                    "nodes using BFS. "
                    "Parameters: nodes (list) – node labels; "
                    "edges (list[list]) – [u, v] edge pairs; "
                    "directed (bool, optional, default False). "
                    "Returns distance matrix and graph diameter."
                ),
            ),
            (
                "minimum_spanning_tree",
                minimum_spanning_tree,
                (
                    "Find the minimum spanning tree using Kruskal's algorithm "
                    "with union-find. "
                    "Parameters: nodes (list) – node labels; "
                    "edges (list[list]) – [u, v] edge pairs; "
                    "edge_weights (dict) – weight lookup {u: {v: w}}. "
                    "Returns MST edges, total weight, and edge count."
                ),
            ),
            (
                "maximum_flow",
                maximum_flow,
                (
                    "Compute maximum flow in a network using the Edmonds-Karp "
                    "(BFS-based Ford-Fulkerson) algorithm. "
                    "Parameters: nodes (list) – node labels; "
                    "edges (list[list]) – [u, v] edge pairs; "
                    "capacities (dict) – {u: {v: capacity}}; "
                    "source (str|int) – source node; "
                    "sink (str|int) – sink node. "
                    "Returns max flow value and flow edge details."
                ),
            ),
            (
                "connected_components",
                connected_components,
                (
                    "Find connected (or weakly connected for directed) "
                    "components of a graph. "
                    "Parameters: nodes (list) – node labels; "
                    "edges (list[list]) – [u, v] edge pairs; "
                    "directed (bool, optional, default False). "
                    "Returns component lists and count."
                ),
            ),
            (
                "strongly_connected_components",
                strongly_connected_components,
                (
                    "Find strongly connected components of a directed graph "
                    "using Tarjan's algorithm. "
                    "Parameters: nodes (list) – node labels; "
                    "edges (list[list]) – [u, v] directed edge pairs. "
                    "Returns SCC lists and count."
                ),
            ),
            (
                "topological_sort",
                topological_sort,
                (
                    "Return a topological ordering of a DAG using Kahn's "
                    "algorithm. Raises error if graph has a cycle. "
                    "Parameters: nodes (list) – node labels; "
                    "edges (list[list]) – [u, v] directed edge pairs. "
                    "Returns the topological ordering list."
                ),
            ),
            (
                "is_bipartite",
                is_bipartite,
                (
                    "Check whether a graph is bipartite using BFS 2-coloring. "
                    "Parameters: nodes (list) – node labels; "
                    "edges (list[list]) – [u, v] edge pairs. "
                    "Returns bipartiteness and partition if bipartite."
                ),
            ),
            (
                "graph_coloring",
                graph_coloring,
                (
                    "Find a greedy graph coloring (not necessarily optimal). "
                    "Parameters: nodes (list) – node labels; "
                    "edges (list[list]) – [u, v] edge pairs; "
                    "max_colors (int, optional, default 10). "
                    "Returns node-color mapping and number of colors."
                ),
            ),
            (
                "centrality_degree",
                centrality_degree,
                (
                    "Compute degree centrality for every node in a graph. "
                    "Parameters: nodes (list) – node labels; "
                    "edges (list[list]) – [u, v] edge pairs; "
                    "directed (bool, optional, default False). "
                    "Returns centrality mapping and most central node."
                ),
            ),
            (
                "is_tree",
                is_tree,
                (
                    "Check whether a graph is a tree (connected + n-1 edges). "
                    "Parameters: nodes (list) – node labels; "
                    "edges (list[list]) – [u, v] edge pairs; "
                    "directed (bool, optional, default False). "
                    "Returns boolean and reason."
                ),
            ),
            # ------------------------------------------------------------------
            # Sequences and Series
            # ------------------------------------------------------------------
            (
                "sequence_generate",
                sequence_generate,
                (
                    "Generate terms of a sequence defined by a formula. "
                    "Parameters: expression (str) – formula, e.g. 'n**2 + 1'; "
                    "variable (str) – index variable; "
                    "start (int) – first index (inclusive); "
                    "end (int) – last index (inclusive). "
                    "Returns terms, indices, and count."
                ),
            ),
            (
                "sequence_limit",
                sequence_limit,
                (
                    "Compute the limit of a sequence as its index goes to "
                    "infinity. "
                    "Parameters: expression (str) – closed-form expression; "
                    "variable (str) – the index variable. "
                    "Returns limit value and convergence status."
                ),
            ),
            (
                "sequence_convergence",
                sequence_convergence,
                (
                    "Analyze the convergence of a sequence including "
                    "limit, monotonicity, and boundedness. "
                    "Parameters: expression (str) – closed-form expression; "
                    "variable (str) – the index variable. "
                    "Returns convergence analysis."
                ),
            ),
            (
                "series_convergence",
                series_convergence,
                (
                    "Analyze the convergence of a series using the ratio "
                    "test. "
                    "Parameters: expression (str) – general term a_n; "
                    "variable (str) – the index variable; "
                    "lower (int, optional, default 1) – starting index. "
                    "Returns ratio limit and convergence verdict."
                ),
            ),
            (
                "series_sum",
                series_sum,
                (
                    "Compute the symbolic sum of a finite or infinite series. "
                    "Parameters: expression (str) – general term; "
                    "variable (str) – summation index; "
                    "lower (int, optional, default 0) – lower bound; "
                    "upper (int, optional) – upper bound (None for infinite). "
                    "Returns sum value and whether it is finite."
                ),
            ),
            (
                "recurrence_solve",
                recurrence_solve,
                (
                    "Solve a linear recurrence relation using SymPy's rsolve. "
                    "Parameters: recurrence_expr (str) – equation, e.g. "
                    "'f(n) - f(n-1) - f(n-2) = 0'; "
                    "variable (str) – the index variable; "
                    "initial_conditions (dict, optional) – e.g. "
                    "{'f(0)': '0', 'f(1)': '1'}. "
                    "Returns closed-form solution."
                ),
            ),
            (
                "recurrence_generate",
                recurrence_generate,
                (
                    "Generate terms of a sequence from a recurrence relation "
                    "and initial values. "
                    "Parameters: recurrence_terms (list[str]) – initial terms; "
                    "rule (str) – recurrence rule, e.g. '2*f(n-1) + f(n-2)'; "
                    "variable (str) – index variable; "
                    "start (int) – first index; end (int) – last index. "
                    "Returns generated terms and indices."
                ),
            ),
            (
                "asymptotic_behavior",
                asymptotic_behavior,
                (
                    "Analyze the asymptotic growth behavior of an expression "
                    "as its variable goes to infinity. "
                    "Parameters: expression (str) – closed-form expression; "
                    "variable (str) – the variable going to infinity. "
                    "Returns leading term and growth rate classification."
                ),
            ),
            (
                "compare_growth_rates",
                compare_growth_rates,
                (
                    "Compare the asymptotic growth rates of multiple expressions "
                    "using limit comparisons as the variable approaches infinity. "
                    "Parameters: expressions (list[str]) – list of closed-form "
                    "expressions to compare, e.g. ['log(n)', 'n', 'n**2', '2**n']; "
                    "variable (str) – the variable going to infinity, e.g. 'n'. "
                    "Returns ordering (slowest to fastest), pairwise comparisons "
                    "with limit values, and growth class classification for each expression."
                ),
            ),
            (
                "identify_sequence",
                identify_sequence,
                (
                    "Attempt exact identification of a sequence from its terms "
                    "using constant/arithmetic/geometric checks and finite-"
                    "difference polynomial fitting with exact rational "
                    "arithmetic. A candidate is accepted only when it "
                    "reproduces every provided term exactly. This is pattern "
                    "recognition based on evidence, not proof. "
                    "Parameters: values (list) – sequence terms, e.g. [2, 4, "
                    "8, 16] or ['1/3', '2/3', '1']; at least three terms. "
                    "Returns identified_type, candidate formula and "
                    "parameters, whether all terms were reproduced exactly, "
                    "and limitations."
                ),
            ),
            # ------------------------------------------------------------------
            # Complex Analysis
            # ------------------------------------------------------------------
            (
                "complex_simplify",
                complex_simplify,
                (
                    "Simplify a complex expression and extract real and "
                    "imaginary parts. "
                    "Parameters: expression (str) – complex expression, e.g. "
                    "'(1+2*I)*(3-I)'. "
                    "Returns simplified form, real part, and imaginary part."
                ),
            ),
            (
                "complex_conjugate",
                complex_conjugate,
                (
                    "Compute the complex conjugate and modulus of a complex "
                    "expression. "
                    "Parameters: expression (str) – e.g. '3 + 4*I'. "
                    "Returns conjugate and modulus."
                ),
            ),
            (
                "complex_polar_form",
                complex_polar_form,
                (
                    "Convert a complex number to polar form r*exp(i*theta). "
                    "Parameters: expression (str) – e.g. '1 + sqrt(3)*I'. "
                    "Returns modulus, argument, and polar representation."
                ),
            ),
            (
                "complex_roots",
                complex_roots,
                (
                    "Find all roots of a polynomial in the complex plane. "
                    "Parameters: expression (str) – e.g. 'z**3 - 1'; "
                    "variable (str) – e.g. 'z'. "
                    "Returns roots with exact, numeric, and modulus info."
                ),
            ),
            (
                "complex_residue",
                complex_residue,
                (
                    "Compute the residue of a complex function at a point. "
                    "Parameters: expression (str) – e.g. '1/(z**2 + 1)'; "
                    "variable (str) – e.g. 'z'; "
                    "point (str, optional, default '0'). "
                    "Returns residue value."
                ),
            ),
            (
                "find_singularities",
                find_singularities,
                (
                    "Find singularities (poles) of a complex function by "
                    "analyzing the denominator. "
                    "Parameters: expression (str) – function expression; "
                    "variable (str) – the complex variable. "
                    "Returns list of singularities."
                ),
            ),
            (
                "classify_singularity",
                classify_singularity,
                (
                    "Classify the type of singularity at a given point "
                    "(removable, pole, or essential) using Laurent series. "
                    "Parameters: expression (str) – function with singularity; "
                    "variable (str) – the complex variable; "
                    "point (str, optional, default '0'). "
                    "Returns classification, order, and residue."
                ),
            ),
            (
                "vertical_asymptotes",
                vertical_asymptotes,
                (
                    "Find vertical asymptotes of a real-valued function by "
                    "solving the denominator. "
                    "Parameters: expression (str) – function expression; "
                    "variable (str) – the variable. "
                    "Returns list of vertical asymptote locations."
                ),
            ),
            (
                "horizontal_asymptotes",
                horizontal_asymptotes,
                (
                    "Find horizontal asymptotes by computing limits at ±∞. "
                    "Parameters: expression (str) – function expression; "
                    "variable (str) – the variable. "
                    "Returns list of horizontal asymptote equations."
                ),
            ),
            (
                "oblique_asymptotes",
                oblique_asymptotes,
                (
                    "Find oblique (slant) asymptotes for rational functions "
                    "by computing lim f(x)/x and lim (f(x) - mx). "
                    "Parameters: expression (str) – function expression; "
                    "variable (str) – the variable. "
                    "Returns list of oblique asymptote equations."
                ),
            ),
            # ------------------------------------------------------------------
            # Tensor Operations
            # ------------------------------------------------------------------
            (
                "tensor_product",
                tensor_product,
                (
                    "Compute the outer (tensor) product of two vectors or "
                    "matrices: result_{ij} = a_i * b_j. "
                    "Parameters: left (list[list[float]]) – first tensor; "
                    "right (list[list[float]]) – second tensor. "
                    "Returns the outer product matrix and shape."
                ),
            ),
            (
                "tensor_contract",
                tensor_contract,
                (
                    "Compute the trace (contraction) of a matrix along "
                    "specified axes. "
                    "Parameters: data (list[list[float]]) – the tensor; "
                    "axes (list[int]) – pair of axes to contract. "
                    "Returns trace value and shape."
                ),
            ),
            (
                "tensor_transpose",
                tensor_transpose,
                (
                    "Transpose a tensor, optionally along specified axes. "
                    "Parameters: data (list[list[float]]) – the tensor; "
                    "axes (list[int], optional) – new axis order. "
                    "Returns transposed data and shape."
                ),
            ),
            (
                "kronecker_product",
                kronecker_product,
                (
                    "Compute the Kronecker (tensor) product of two matrices, "
                    "producing a block matrix A⊗B where each block is "
                    "A[i,j]*B. "
                    "Parameters: left (list[list[float]]) – first matrix; "
                    "right (list[list[float]]) – second matrix. "
                    "Returns the Kronecker product matrix and shape."
                ),
            ),
            (
                "einsum",
                einsum,
                (
                    "Perform Einstein summation for tensor operations. "
                    "Parameters: expression (str) – einsum string, e.g. "
                    "'ij,jk->ik' for matrix multiplication; "
                    "operands (list[list[list[float]]]) – list of tensors. "
                    "Returns the result tensor and shape."
                ),
            ),
            (
                "tensor_norm",
                tensor_norm,
                (
                    "Compute the norm of a tensor. "
                    "Parameters: data (list[list[float]]) – the tensor; "
                    "order (str|int, optional, default 'fro') – norm type "
                    "('fro', 1, 2, 'inf'). "
                    "Returns the norm value."
                ),
            ),
            (
                "tensor_dot",
                tensor_dot,
                (
                    "Compute the dot product (vectors) or matrix product "
                    "(matrices) of two tensors. "
                    "Parameters: left (list[list[float]]) – first operand; "
                    "right (list[list[float]]) – second operand. "
                    "Returns the result and shape."
                ),
            ),
            # ------------------------------------------------------------------
            # Algebraic / Exact Number Tools
            # ------------------------------------------------------------------
            (
                "rational_approximation",
                rational_approximation,
                (
                    "Find the best rational approximation to a real number "
                    "with bounded denominator. "
                    "Parameters: value (str) – numeric expression, e.g. "
                    "'3.14159' or 'sqrt(2)'; "
                    "max_denominator (int, optional, default 1000). "
                    "Returns fraction, numerator, denominator, and error."
                ),
            ),
            (
                "algebraic_continued_fraction",
                algebraic_continued_fraction,
                (
                    "Compute the continued-fraction representation of a "
                    "number, including partial quotients and convergents. "
                    "Parameters: value (str) – numeric expression, e.g. "
                    "'sqrt(2)' or 'pi'; "
                    "max_terms (int, optional, default 20). "
                    "Returns partial quotients, convergents, and period info."
                ),
            ),
            (
                "minimal_polynomial",
                minimal_polynomial,
                (
                    "Compute the minimal polynomial (lowest-degree monic "
                    "integer polynomial) of an algebraic number. "
                    "Parameters: expression (str) – e.g. 'sqrt(2) + 1'; "
                    "variable (str, optional, default 'x'). "
                    "Returns polynomial, degree, and coefficients."
                ),
            ),
            (
                "exact_compare",
                exact_compare,
                (
                    "Compare two mathematical expressions exactly using "
                    "symbolic methods. "
                    "Parameters: left (str) – first expression; "
                    "right (str) – second expression. "
                    "Returns comparison ('equal', 'less', 'greater', "
                    "'incomparable') and symbolic difference."
                ),
            ),
            (
                "algebraic_simplify",
                algebraic_simplify,
                (
                    "Simplify an expression involving algebraic numbers "
                    "(radicals, surds) to canonical form. "
                    "Parameters: expression (str) – e.g. 'sqrt(8) + sqrt(2)'. "
                    "Returns simplified and radical forms, plus algebraic/"
                    "rational classification."
                ),
            ),
            (
                "euler_totient",
                euler_totient,
                (
                    "Compute Euler's totient function φ(n), which counts "
                    "integers from 1 to n coprime to n. "
                    "Parameters: n (int) – positive integer. "
                    "Returns φ(n)."
                ),
            ),
            (
                "moebius_mu",
                moebius_mu,
                (
                    "Compute the Möbius function μ(n): 0 if n has a squared "
                    "prime factor, (-1)^k if n is a product of k distinct "
                    "primes. "
                    "Parameters: n (int) – positive integer. "
                    "Returns μ(n) and square-free status."
                ),
            ),
            # ------------------------------------------------------------------
            # High-Level Analysis Tools
            # ------------------------------------------------------------------
            (
                "analyze_expression",
                analyze_expression,
                (
                    "Produce a structured mathematical profile of an expression. "
                    "Parameters: expression (str) – the expression to analyze, "
                    "e.g. 'x**2 - 5*x + 6'; variable (str, optional) – primary "
                    "variable, inferred when the expression has one free symbol; "
                    "numeric (bool, optional, default False) – whether numerical "
                    "characteristics should be computed. "
                    "Returns classification, degree, domain restrictions, zeros, "
                    "singularities, derivative, series, limits, and optional "
                    "numerical characteristics."
                ),
            ),
            (
                "analyze_matrix",
                analyze_matrix,
                (
                    "Produce a structured mathematical profile of a matrix. "
                    "Parameters: matrix (list[list]) – the matrix as a list of "
                    "rows of numbers or expressions; variable (str, optional, "
                    "default 'lambda') – symbol used for the characteristic "
                    "polynomial. "
                    "Returns dimensions, rank, determinant, trace, symmetry, "
                    "invertibility, eigenvalues, eigenvectors, characteristic "
                    "polynomial, transpose, and numeric diagnostics for numeric "
                    "square matrices."
                ),
            ),
            (
                "analyze_function",
                analyze_function,
                (
                    "Produce a structured profile of a single-variable function. "
                    "Parameters: expression (str) – the function expression, e.g. "
                    "'x**3 - 3*x + 2'; variable (str) – the independent variable; "
                    "start (float, optional) – lower bound for numerical sampling; "
                    "end (float, optional) – upper bound for numerical sampling; "
                    "numeric (bool, optional, default False) – whether numerical "
                    "sampling and monotonicity analysis are performed. "
                    "Returns domain, parity, derivatives, critical points, "
                    "extrema, singularities, asymptotes, limits, series, and "
                    "optional numeric sampling."
                ),
            ),
            (
                "analyze_distribution",
                analyze_distribution,
                (
                    "Produce a structured profile of a probability distribution. "
                    "Parameters: distribution (str) – distribution name, e.g. "
                    "'normal', 'binomial', 'poisson', 'exponential', 'gamma', "
                    "'beta', 'chi_square', 'student_t', 'uniform', 'lognormal', "
                    "'weibull'; parameters (dict[str, float], optional) – "
                    "distribution parameters; observations (list[float], "
                    "optional) – observed data for descriptive statistics and "
                    "moment comparison. "
                    "Returns density formula, moments, entropy, and optional "
                    "observation diagnostics."
                ),
            ),
            (
                "analyze_dynamical_system",
                analyze_dynamical_system,
                (
                    "Analyze an autonomous system of ordinary differential "
                    "equations given as right-hand sides dx_i/dt = f_i. "
                    "Parameters: equations (list[str]) – one RHS expression per "
                    "state variable; variables (list[str]) – state variable "
                    "names; initial_state (list[float], optional) – initial "
                    "state vector for trajectory integration; t_span "
                    "(list[float], optional) – integration interval "
                    "(t_start, t_end). "
                    "Returns equilibria, symbolic Jacobian, local stability at "
                    "each equilibrium, and an optional numerical trajectory."
                ),
            ),
            # ------------------------------------------------------------------
            # Domain Analysis
            # ------------------------------------------------------------------
            (
                "domain_analysis",
                domain_analysis,
                (
                    "Analyze the real-valued domain of a symbolic mathematical "
                    "expression. Identifies restrictions introduced by "
                    "division by zero, square roots of negative numbers, "
                    "logarithms of non-positive values, inverse trigonometric "
                    "function domains, fractional powers, and nested "
                    "expressions. "
                    "Parameters: expression (str) – the expression to analyze, "
                    "e.g. 'sqrt(x) + log(x - 1)'; "
                    "variable (str, optional) – the primary variable "
                    "(inferred when there is one free symbol); "
                    "assumptions (dict, optional) – SymPy-style assumptions, "
                    "e.g. {'x': {'positive': True}}. "
                    "Returns a structured result with domain description, "
                    "restriction details, singularities, undefined points, "
                    "and simplified domain."
                ),
            ),
            # ------------------------------------------------------------------
            # Linear Algebra (new operations)
            # ------------------------------------------------------------------
            (
                "matrix_add",
                matrix_add,
                (
                    "Add two matrices element-wise. "
                    "Parameters: left (list[list[float]]) – first matrix; "
                    "right (list[list[float]]) – second matrix. "
                    "Returns the sum matrix."
                ),
            ),
            (
                "matrix_subtract",
                matrix_subtract,
                (
                    "Subtract the second matrix from the first element-wise. "
                    "Parameters: left (list[list[float]]) – first matrix; "
                    "right (list[list[float]]) – second matrix. "
                    "Returns the difference matrix."
                ),
            ),
            (
                "matrix_power",
                matrix_power,
                (
                    "Raise a square matrix to an integer power. "
                    "Parameters: matrix (list[list[float]]) – square matrix; "
                    "exponent (int) – integer exponent. "
                    "Returns the matrix power."
                ),
            ),
            (
                "lu_decomposition",
                lu_decomposition,
                (
                    "Compute the LU decomposition of a square matrix. "
                    "Parameters: matrix (list[list[float]]) – square matrix. "
                    "Returns L, U matrices and pivot information."
                ),
            ),
            (
                "qr_decomposition",
                qr_decomposition,
                (
                    "Compute the QR decomposition of a matrix. "
                    "Parameters: matrix (list[list[float]]) – input matrix. "
                    "Returns Q (orthogonal) and R (upper triangular) matrices."
                ),
            ),
            (
                "svd_decomposition",
                svd_decomposition,
                (
                    "Compute the Singular Value Decomposition (SVD) of a matrix. "
                    "Parameters: matrix (list[list[float]]) – input matrix. "
                    "Returns U, S (singular values), and Vh matrices."
                ),
            ),
            (
                "cholesky_decomposition",
                cholesky_decomposition,
                (
                    "Compute the Cholesky decomposition of a symmetric "
                    "positive-definite matrix. "
                    "Parameters: matrix (list[list[float]]) – symmetric "
                    "positive-definite matrix. "
                    "Returns the lower triangular Cholesky factor L such "
                    "that A = L * L^T."
                ),
            ),
            (
                "is_positive_definite",
                is_positive_definite,
                (
                    "Check if a matrix is positive definite. "
                    "Parameters: matrix (list[list[float]]) – square matrix. "
                    "Returns a boolean indicating positive definiteness."
                ),
            ),
            (
                "is_orthogonal",
                is_orthogonal,
                (
                    "Check if a matrix is orthogonal (Q^T Q = I). "
                    "Parameters: matrix (list[list[float]]) – square matrix. "
                    "Returns a boolean indicating orthogonality."
                ),
            ),
            (
                "is_unitary",
                is_unitary,
                (
                    "Check if a matrix is unitary (A^H A = I, the complex "
                    "generalization of orthogonality). "
                    "Parameters: matrix (list[list[float]]) – square matrix. "
                    "Returns a boolean indicating unitarity."
                ),
            ),
            (
                "is_positive_semidefinite",
                is_positive_semidefinite,
                (
                    "Check if a matrix is positive semidefinite (all "
                    "eigenvalues >= 0). "
                    "Parameters: matrix (list[list[float]]) – square matrix. "
                    "Returns a boolean indicating positive semidefiniteness; "
                    "returns 'indeterminate' when eigenvalue signs cannot "
                    "be determined symbolically."
                ),
            ),
            (
                "schur_decomposition",
                mcp_schur_decomposition,
                (
                    "Compute the Schur decomposition of a square matrix. "
                    "Decomposes A = Z * T * Z^H where Z is unitary and "
                    "T is quasi-upper-triangular with eigenvalues on "
                    "the diagonal. "
                    "Parameters: matrix (list[list[float]]) – square matrix. "
                    "Returns T (quasi-upper-triangular), Z (unitary), and "
                    "reconstruction error."
                ),
            ),
            # ------------------------------------------------------------------
            # Statistics (new operations)
            # ------------------------------------------------------------------
            (
                "paired_t_test",
                paired_t_test,
                (
                    "Perform a paired-sample t-test to determine if the mean "
                    "difference between paired observations is significantly "
                    "different from zero. "
                    "Parameters: before (list[float]) – first set of "
                    "observations; after (list[float]) – second set "
                    "(same length). "
                    "Returns t-statistic, p-value, degrees of freedom, "
                    "mean difference, and significance flag."
                ),
            ),
            (
                "anova",
                anova,
                (
                    "Perform one-way ANOVA to compare means across multiple "
                    "groups. Tests whether the means of two or more independent "
                    "groups are statistically equal. "
                    "Parameters: groups (list[list[float]]) – list of "
                    "groups, each a list of observations. "
                    "Returns F-statistic, p-value, degrees of freedom, "
                    "sums of squares, group means, and significance flag."
                ),
            ),
            (
                "chi_square_test",
                chi_square_test,
                (
                    "Perform a chi-squared goodness-of-fit test. Tests "
                    "whether observed frequencies differ from expected "
                    "frequencies. If expected is not provided, tests for "
                    "uniform distribution. "
                    "Parameters: observed (list[float]) – observed frequencies; "
                    "expected (list[float], optional) – expected frequencies. "
                    "Returns chi-squared statistic, p-value, degrees of "
                    "freedom, and residuals."
                ),
            ),
            (
                "correlation_test",
                correlation_test,
                (
                    "Perform a correlation hypothesis test to check if the "
                    "correlation between x and y is significantly different "
                    "from zero. "
                    "Parameters: x (list[float]) – first variable; "
                    "y (list[float]) – second variable; "
                    "method (str, optional) – 'pearson', 'spearman', or "
                    "'kendall' (default: 'pearson'). "
                    "Returns correlation coefficient, p-value, and "
                    "significance flag."
                ),
            ),
            # ------------------------------------------------------------------
            # Non-parametric statistics
            # ------------------------------------------------------------------
            (
                "mann_whitney",
                mann_whitney,
                (
                    "Perform a Mann-Whitney U test to compare two independent "
                    "samples without assuming normality. Tests whether the "
                    "samples come from the same distribution. "
                    "Parameters: first (list[float]) – first sample; "
                    "second (list[float]) – second sample; "
                    "alternative (str, optional) – 'two-sided', 'less', or "
                    "'greater' (default: 'two-sided'). "
                    "Returns U statistic, p-value, sample sizes, and "
                    "significance flags."
                ),
            ),
            (
                "wilcoxon",
                wilcoxon,
                (
                    "Perform a Wilcoxon signed-rank test to compare two "
                    "paired samples without assuming normality. Tests whether "
                    "the median difference is zero. "
                    "Parameters: first (list[float]) – first sample; "
                    "second (list[float]) – second sample (same length); "
                    "alternative (str, optional) – 'two-sided', 'less', or "
                    "'greater' (default: 'two-sided'). "
                    "Returns test statistic, p-value, and significance flags."
                ),
            ),
            (
                "fisher_exact_test",
                fisher_exact_test,
                (
                    "Perform Fisher's exact test on a 2x2 contingency table "
                    "to test independence between rows and columns. "
                    "Parameters: contingency_table (list[list[int]]) – a 2x2 "
                    "table of counts, e.g. [[a, b], [c, d]]. "
                    "Returns odds ratio, p-value, and significance flags."
                ),
            ),
            (
                "cohens_d",
                cohens_d,
                (
                    "Compute Cohen's d effect size for two independent samples. "
                    "Measures the standardized difference between two group "
                    "means. "
                    "Parameters: first (list[float]) – first sample; "
                    "second (list[float]) – second sample. "
                    "Returns Cohen's d value, magnitude interpretation "
                    "(negligible/small/medium/large), means, and pooled std."
                ),
            ),
            (
                "durbin_watson",
                durbin_watson,
                (
                    "Compute the Durbin-Watson statistic to test for "
                    "first-order autocorrelation in regression residuals. "
                    "Statistic ranges from 0 to 4; values near 2 indicate "
                    "no autocorrelation. "
                    "Parameters: residuals (list[float]) – regression "
                    "residuals. "
                    "Returns Durbin-Watson statistic and interpretation."
                ),
            ),
            (
                "regression_diagnostics",
                regression_diagnostics,
                (
                    "Compute comprehensive regression diagnostics including "
                    "coefficients, standard errors, p-values, confidence "
                    "intervals, R-squared, adjusted R-squared, F-statistic, "
                    "AIC, BIC, Durbin-Watson, condition number, and variance "
                    "inflation factors. "
                    "Parameters: x (list[float] or list[list[float]]) – "
                    "independent variable(s); y (list[float]) – dependent "
                    "variable; add_intercept (bool, optional, default True). "
                    "Returns full diagnostic summary."
                ),
            ),
            # ------------------------------------------------------------------
            # Statistics (extended)
            # ------------------------------------------------------------------
            (
                "statistics_median",
                median,
                (
                    "Compute the median (middle value) of a dataset. "
                    "Parameters: values (list[float]) – the data values. "
                    "Returns the median as a structured result."
                ),
            ),
            (
                "statistics_mode",
                mode,
                (
                    "Compute the mode (most frequent value) of a dataset. "
                    "Parameters: values (list) – the data values. "
                    "Returns the mode and its frequency as a structured "
                    "result."
                ),
            ),
            (
                "statistics_quantile",
                quantile,
                (
                    "Compute a specific quantile of a dataset. "
                    "Parameters: values (list[float]) – the data values; "
                    "q (float) – quantile level in (0, 1); "
                    "interpolation (str, optional, default 'linear') – "
                    "method. "
                    "Returns the quantile value as a structured result."
                ),
            ),
            (
                "statistics_percentile",
                percentile,
                (
                    "Compute a specific percentile of a dataset. "
                    "Parameters: values (list[float]) – the data values; "
                    "p (float) – percentile level in [0, 100]; "
                    "interpolation (str, optional, default 'linear') – "
                    "method. "
                    "Returns the percentile value as a structured result."
                ),
            ),
            (
                "statistics_covariance",
                statistics_covariance,
                (
                    "Compute the sample covariance between two datasets. "
                    "Parameters: x (list[float]) – first data set; "
                    "y (list[float]) – second data set; "
                    "ddof (int, optional, default 1) – degrees of freedom "
                    "adjustment. "
                    "Returns the covariance as a structured result."
                ),
            ),
            # ------------------------------------------------------------------
            # Statistics (MCP-compatible wrappers)
            # ------------------------------------------------------------------
            (
                "median",
                mcp_median,
                (
                    "Compute the median of a dataset. "
                    "Parameters: values (list[float]) – the data values. "
                    "Returns the median as a structured result."
                ),
            ),
            (
                "mode",
                mcp_mode,
                (
                    "Compute the mode(s) of a dataset. "
                    "Parameters: values (list[float]) – the data values. "
                    "Returns the mode and its frequency as a structured "
                    "result."
                ),
            ),
            (
                "percentile",
                mcp_percentile,
                (
                    "Compute a specific percentile of a dataset. "
                    "Parameters: values (list[float]) – the data values; "
                    "percentile (float) – percentile level in [0, 100]. "
                    "Returns the percentile value as a structured result."
                ),
            ),
            (
                "quantile",
                mcp_quantile,
                (
                    "Compute a quantile of a dataset. "
                    "Parameters: values (list[float]) – the data values; "
                    "probability (float) – quantile level in (0, 1). "
                    "Returns the quantile value as a structured result."
                ),
            ),
            # ------------------------------------------------------------------
            # Probability Distribution API
            # ------------------------------------------------------------------
            (
                "distribution_pdf",
                distribution_pdf,
                (
                    "Evaluate the probability density function (PDF) or "
                    "probability mass function (PMF) of a named distribution "
                    "at a given point. "
                    "Parameters: distribution (str) – distribution name, e.g. "
                    "'normal', 'uniform', 'exponential', 'beta', 'gamma', "
                    "'chi_squared', 'student_t', 'f', 'geometric', "
                    "'negative_binomial', 'lognormal', 'weibull'; "
                    "x (float) – the point to evaluate; "
                    "**parameters – distribution-specific parameters, e.g. "
                    "loc, scale for normal. "
                    "Returns the PDF/PMF value."
                ),
            ),
            (
                "distribution_pmf",
                distribution_pmf,
                (
                    "Evaluate the probability mass function (PMF) of a named "
                    "discrete distribution at an integer support point k. "
                    "Intended for discrete distributions such as 'binomial', "
                    "'poisson', 'geometric', and 'negative_binomial'. "
                    "Parameters: distribution (str) – discrete distribution "
                    "name; k (int) – integer support point; "
                    "**parameters – distribution-specific parameters, e.g. n "
                    "and p for binomial. "
                    "Returns the PMF value P(X = k)."
                ),
            ),
            (
                "distribution_cdf",
                distribution_cdf,
                (
                    "Evaluate the cumulative distribution function (CDF) of a "
                    "named distribution at a given point. "
                    "Parameters: distribution (str) – distribution name; "
                    "x (float) – the point; **parameters – distribution params. "
                    "Returns the CDF value P(X <= x)."
                ),
            ),
            (
                "distribution_quantile",
                distribution_quantile,
                (
                    "Evaluate the quantile function (inverse CDF / PPF) of a "
                    "named distribution. "
                    "Parameters: distribution (str) – distribution name; "
                    "q (float) – probability in [0,1]; "
                    "**parameters – distribution params. "
                    "Returns the quantile value x such that P(X <= x) = q."
                ),
            ),
            (
                "distribution_mean",
                distribution_mean,
                (
                    "Compute the mean (expected value) of a named distribution. "
                    "Parameters: distribution (str) – distribution name; "
                    "**parameters – distribution params. "
                    "Returns the mean."
                ),
            ),
            (
                "distribution_variance",
                distribution_variance,
                (
                    "Compute the variance of a named distribution. "
                    "Parameters: distribution (str) – distribution name; "
                    "**parameters – distribution params. "
                    "Returns the variance."
                ),
            ),
            (
                "distribution_entropy",
                distribution_entropy,
                (
                    "Compute the differential entropy of a named distribution. "
                    "Parameters: distribution (str) – distribution name; "
                    "**parameters – distribution params. "
                    "Returns the entropy."
                ),
            ),
            (
                "distribution_sample",
                distribution_sample,
                (
                    "Draw reproducible random samples from a named distribution. "
                    "Parameters: distribution (str) – distribution name; "
                    "size (int, optional) – number of samples (default 100); "
                    "seed (int, optional) – random seed for reproducibility; "
                    "**parameters – distribution params. "
                    "Returns a list of sampled values."
                ),
            ),
            # ------------------------------------------------------------------
            # Numerical Analysis (new operations)
            # ------------------------------------------------------------------
            (
                "find_all_roots",
                mcp_find_all_roots,
                (
                    "Find all roots of a function in a bracketed interval by "
                    "scanning for sign changes and refining with Brent's method. "
                    "Parameters: expression (str) – function expression, e.g. "
                    "'x**2 - 4'; variable (str) – variable name; "
                    "lower (float) – left endpoint; "
                    "upper (float) – right endpoint; "
                    "n_points (int, optional, default 200) – grid resolution; "
                    "tolerance (float, optional, default 1e-12) – root precision. "
                    "Returns a list of found roots with residuals."
                ),
            ),
            (
                "bracket_root",
                mcp_bracket_root,
                (
                    "Find intervals that bracket sign changes (potential roots) "
                    "of a function over an interval. Useful for initializing "
                    "root-finding algorithms. "
                    "Parameters: expression (str) – function expression; "
                    "variable (str) – variable name; "
                    "lower (float) – left endpoint; "
                    "upper (float) – right endpoint; "
                    "n_points (int, optional, default 100) – grid resolution. "
                    "Returns a list of brackets with function values."
                ),
            ),
            (
                "verify_root",
                mcp_verify_root,
                (
                    "Verify a candidate root by evaluating residuals, absolute "
                    "and relative residuals, derivative-based conditioning, and "
                    "precision. Reports whether the candidate is a valid root. "
                    "Parameters: expression (str) – function expression; "
                    "variable (str) – variable name; "
                    "candidate_root (float) – the proposed root; "
                    "tolerance (float, optional, default 1e-12) – acceptable "
                    "residual threshold. "
                    "Returns residual, derivative, precision, and verification "
                    "status."
                ),
            ),
            (
                "convergence_analysis",
                convergence_analysis,
                (
                    "Analyze convergence behavior from a sequence of mesh "
                    "resolutions and corresponding errors. Estimates the "
                    "observed order of convergence. "
                    "Parameters: resolutions (list[float]) – mesh sizes or "
                    "step sizes; errors (list[float]) – corresponding errors; "
                    "expected_order (int, optional) – expected convergence "
                    "order for comparison. "
                    "Returns observed convergence order, fitted rate, and "
                    "diagnostics."
                ),
            ),
            # ------------------------------------------------------------------
            # Root Sensitivity (Section 7)
            # ------------------------------------------------------------------
            (
                "root_sensitivity",
                mcp_root_sensitivity,
                (
                    "Analyze how a root shifts under small function "
                    "perturbations. For a root x* of f(x), estimates "
                    "the sensitivity dx*/d(epsilon) ≈ -1/f'(x*). "
                    "Parameters: expression (str) – function expression; "
                    "variable (str) – variable name; "
                    "root (float) – the candidate root to analyze; "
                    "perturbations (list[float], optional) – list of "
                    "perturbation magnitudes to test. "
                    "Returns perturbation analysis, analytical and "
                    "observed sensitivity, and derivative at root."
                ),
            ),
            # ------------------------------------------------------------------
            # Numerical Analysis (extended)
            # ------------------------------------------------------------------
            (
                "numerical_residual",
                mcp_numerical_residual,
                (
                    "Compute the residual |f(x*) - 0| of a candidate root x* "
                    "for a function f, measuring how close it is to being a "
                    "true root. "
                    "Parameters: expression (str) – function expression; "
                    "variable (str) – variable name; "
                    "candidate_root (float) – the proposed root value. "
                    "Returns the residual, absolute residual, and "
                    "verification status as a structured result."
                ),
            ),
            (
                "numerical_derivative_convergence",
                mcp_numerical_derivative_convergence,
                (
                    "Analyze the convergence of numerical derivative "
                    "approximations by computing finite differences at "
                    "multiple step sizes and estimating the observed "
                    "convergence rate. "
                    "Parameters: expression (str) – function expression; "
                    "variable (str) – differentiation variable; "
                    "point (float) – evaluation point; "
                    "order (int, optional, default 1) – derivative order; "
                    "step_sizes (list[float], optional) – step sizes to "
                    "test. "
                    "Returns convergence analysis with observed order, "
                    "extrapolated value, and error estimates."
                ),
            ),
            (
                "numerical_compare_integration_methods",
                mcp_numerical_compare_integration_methods,
                (
                    "Compare multiple numerical integration methods "
                    "(trapezoidal, Simpson's, adaptive quadrature, Gaussian "
                    "quadrature) on the same integrand to assess accuracy "
                    "and consistency. "
                    "Parameters: expression (str) – integrand expression; "
                    "variable (str) – integration variable; "
                    "lower (float) – lower bound; "
                    "upper (float) – upper bound. "
                    "Returns results from each method with comparisons and "
                    "discrepancy analysis."
                ),
            ),
            # ------------------------------------------------------------------
            # Optimization (diagnostics)
            # ------------------------------------------------------------------
            (
                "optimization_diagnostics",
                optimization_diagnostics,
                (
                    "Extract and format diagnostics from an optimization result. "
                    "Parameters: result (dict) – the result dict returned by "
                    "any optimization tool. "
                    "Returns convergence state, objective value, function "
                    "evaluations, iterations, gradient norm, and status."
                ),
            ),
            # ------------------------------------------------------------------
            # Complex Analysis (new operations)
            # ------------------------------------------------------------------
            (
                "contour_integral",
                contour_integral,
                (
                    "Compute a contour integral around a circular contour using "
                    "the residue theorem. "
                    "Parameters: expression (str) – the integrand; "
                    "variable (str) – the complex variable; "
                    "center (str, optional) – contour center (default '0'); "
                    "radius (str, optional) – contour radius (default '1'). "
                    "Returns the integral value, poles inside, and residues."
                ),
            ),
            (
                "analyticity_check",
                analyticity_check,
                (
                    "Check whether a function is analytic (holomorphic) in a "
                    "region by analyzing singularities and their classification. "
                    "Parameters: expression (str) – the function; "
                    "variable (str) – the complex variable; "
                    "region (str, optional) – description of region. "
                    "Returns whether the function is analytic, list of "
                    "singularities, and their classification."
                ),
            ),
            # ------------------------------------------------------------------
            # Tensor (new operations)
            # ------------------------------------------------------------------
            (
                "tensor_trace",
                tensor_trace,
                (
                    "Compute the trace (sum of diagonal elements) of a "
                    "square matrix/tensor. "
                    "Parameters: matrix (list[list[float]]) – square matrix. "
                    "Returns the trace value and shape."
                ),
            ),
            # ------------------------------------------------------------------
            # Optimization (linear programming)
            # ------------------------------------------------------------------
            (
                "linear_program",
                mcp_linear_program,
                (
                    "Solve a linear programming problem: minimize c^T x "
                    "subject to linear inequality and equality constraints "
                    "and variable bounds. "
                    "Parameters: objective (list[float]) – coefficients of "
                    "the linear objective to minimize; "
                    "inequality_matrix (list[list[float]], optional) – left-hand "
                    "side of inequality constraints A_ub @ x <= b_ub; "
                    "inequality_bounds (list[list[float]], optional) – right-hand "
                    "side b_ub; "
                    "equality_matrix (list[list[float]], optional) – left-hand "
                    "side of equality constraints A_eq @ x = b_eq; "
                    "equality_bounds (list[list[float]], optional) – right-hand "
                    "side b_eq; "
                    "bounds (list[list[float]], optional) – [lower, upper] for "
                    "each variable. "
                    "Returns the optimal value, solution vector, status, and "
                    "solver diagnostics."
                ),
            ),
            # ------------------------------------------------------------------
            # Optimization (integer programming)
            # ------------------------------------------------------------------
            (
                "integer_programming",
                mcp_integer_programming,
                (
                    "Solve an all-integer linear program: minimize c^T x "
                    "subject to linear constraints with all variables "
                    "constrained to be integers. "
                    "Parameters: objective (list[float]) – coefficients of "
                    "the linear objective to minimize; "
                    "inequality_matrix (list[list[float]], optional) – "
                    "left-hand side of inequality constraints; "
                    "inequality_bounds (list[list[float]], optional) – "
                    "right-hand side of inequality constraints; "
                    "equality_matrix (list[list[float]], optional) – "
                    "left-hand side of equality constraints; "
                    "equality_bounds (list[list[float]], optional) – "
                    "right-hand side of equality constraints; "
                    "bounds (list[list[float]], optional) – [lower, upper] "
                    "for each variable. "
                    "Returns the optimal value, integer solution vector, "
                    "status, and solver diagnostics."
                ),
            ),
            (
                "mixed_integer_programming",
                mcp_mixed_integer_programming,
                (
                    "Solve a mixed-integer linear program: minimize c^T x "
                    "with selected variables constrained to be integers. "
                    "Parameters: objective (list[float]) – coefficients of "
                    "the linear objective to minimize; "
                    "integer_variables (list[int], optional) – indices of "
                    "variables that must be integers (default: all); "
                    "inequality_matrix (list[list[float]], optional) – "
                    "left-hand side of inequality constraints; "
                    "inequality_bounds (list[list[float]], optional) – "
                    "right-hand side of inequality constraints; "
                    "equality_matrix (list[list[float]], optional) – "
                    "left-hand side of equality constraints; "
                    "equality_bounds (list[list[float]], optional) – "
                    "right-hand side of equality constraints; "
                    "bounds (list[list[float]], optional) – [lower, upper] "
                    "for each variable. "
                    "Returns the optimal value, solution vector, status, "
                    "and solver diagnostics."
                ),
            ),
            (
                "constraint_optimization",
                mcp_constraint_optimization,
                (
                    "Minimize a mathematical expression subject to "
                    "expression-based equality and inequality constraints. "
                    "Gradients are derived symbolically and constraint "
                    "residuals at the solution are reported as verification "
                    "evidence. Inequalities are treated as non-strict. "
                    "Parameters: objective (str) – expression to minimize, "
                    "e.g. '(x-1)**2 + (y-2)**2'; variables (list[str]) – "
                    "declared variable names, e.g. ['x', 'y']; equalities "
                    "(list[str], optional) – expressions that must equal "
                    "zero, or 'lhs = rhs' forms; inequalities (list[str], "
                    "optional) – expressions that must be >= 0, or 'lhs >= "
                    "rhs' forms; bounds (list, optional) – [lower, upper] "
                    "per variable; initial_guess (list[float], optional); "
                    "method (str, optional) – SLSQP (default with "
                    "constraints), BFGS (default unconstrained), trust-constr. "
                    "Returns the solution point, objective value, constraint "
                    "residuals, active constraints, and convergence status."
                ),
            ),
            # ------------------------------------------------------------------
            # Dynamical Systems
            # ------------------------------------------------------------------
            (
                "find_equilibria",
                find_equilibria,
                (
                    "Find equilibrium points of an autonomous ODE system "
                    "dx/dt = f(x) by solving f(x) = 0 symbolically. "
                    "Parameters: equations (list[str]) – right-hand side "
                    "expressions f_i, one per state variable; "
                    "variables (list[str]) – state variable names. "
                    "Returns all equilibria found as dictionaries of "
                    "variable values."
                ),
            ),
            (
                "jacobian_at_equilibrium",
                jacobian_at_equilibrium,
                (
                    "Compute the Jacobian matrix of partial derivatives at "
                    "a specific equilibrium point of an ODE system. "
                    "Parameters: equations (list[str]) – RHS expressions; "
                    "variables (list[str]) – variable names; "
                    "equilibrium (dict[str,float|str]) – the equilibrium "
                    "point, e.g. {'x': 0, 'y': 0}. "
                    "Returns the symbolic and evaluated Jacobian, and "
                    "eigenvalues."
                ),
            ),
            (
                "linearize_system",
                linearize_system,
                (
                    "Linearize an autonomous ODE system around an "
                    "equilibrium point. Returns the Jacobian, eigenvalues, "
                    "linearized equations, and local stability classification. "
                    "Parameters: equations (list[str]) – RHS expressions; "
                    "variables (list[str]) – variable names; "
                    "equilibrium (dict[str,float|str]) – the equilibrium. "
                    "Returns linearized system and stability verdict."
                ),
            ),
            (
                "stability_of_equilibrium",
                stability_of_equilibrium,
                (
                    "Determine the local stability of an equilibrium point "
                    "by classifying the eigenvalues of the Jacobian. "
                    "Parameters: equations (list[str]) – RHS expressions; "
                    "variables (list[str]) – variable names; "
                    "equilibrium (dict[str,float|str]) – the equilibrium. "
                    "Returns stability classification (asymptotically stable, "
                    "unstable, or inconclusive) with eigenvalue details."
                ),
            ),
            (
                "nullclines",
                nullclines,
                (
                    "Compute nullclines of an autonomous ODE system. "
                    "Nullclines are the sets where dx_i/dt = 0 for each "
                    "variable. Their intersections are equilibria. "
                    "Parameters: equations (list[str]) – RHS expressions; "
                    "variables (list[str]) – variable names. "
                    "Returns nullcline conditions and solutions."
                ),
            ),
            (
                "phase_portrait",
                phase_portrait,
                (
                    "Compute numerical trajectories for multiple initial "
                    "conditions to visualize the phase portrait. "
                    "Parameters: equations (list[str]) – RHS expressions; "
                    "variables (list[str]) – variable names; "
                    "initial_states (list[list[float]]) – list of initial "
                    "state vectors; t_span (list[float]) – [t_start, t_end]; "
                    "method (str, optional, default 'RK45') – integrator; "
                    "t_eval (list[float], optional) – output times. "
                    "Returns trajectory data for each initial condition."
                ),
            ),
            (
                "lyapunov_exponent",
                lyapunov_exponent,
                (
                    "Estimate the maximal Lyapunov exponent of an ODE "
                    "system using discrete re-normalization. Positive → "
                    "chaotic/unstable; negative → stable; zero → marginal. "
                    "Parameters: equations (list[str]) – RHS expressions; "
                    "variables (list[str]) – variable names; "
                    "initial_state (list[float]) – starting point; "
                    "t_span (list[float], optional) – integration time; "
                    "dt (float, optional, default 0.01) – time step; "
                    "n_steps (int, optional, default 10000) – iterations. "
                    "Returns the maximal Lyapunov exponent and interpretation."
                ),
            ),
            (
                "bifurcation_analysis",
                bifurcation_analysis,
                (
                    "Perform a parameter-sweep bifurcation analysis of an "
                    "ODE system. Sweeps a parameter over a range, finds "
                    "equilibria at each value, classifies stability, and "
                    "reports bifurcation points where stability changes. "
                    "Parameters: equations (list[str]) – RHS expressions; "
                    "variables (list[str]) – variable names; "
                    "parameter (str) – parameter name to vary; "
                    "parameter_range (list[float]) – [min, max]; "
                    "n_points (int, optional, default 200) – sweep resolution. "
                    "Returns equilibria trace, bifurcation points, and "
                    "stability classification."
                ),
            ),
            # ------------------------------------------------------------------
            # Transforms
            # ------------------------------------------------------------------
            (
                "fourier_transform",
                fourier_transform,
                (
                    "Compute the continuous Fourier transform of a function. "
                    "F(ω) = ∫ f(t) e^{-iωt} dt. "
                    "Parameters: expression (str) – function f(t); "
                    "variable (str) – time variable t; "
                    "frequency (str, optional, default 'w') – frequency "
                    "variable. "
                    "Returns the Fourier transform expression."
                ),
            ),
            (
                "inverse_fourier_transform",
                inverse_fourier_transform,
                (
                    "Compute the inverse Fourier transform. "
                    "f(t) = (1/2π) ∫ F(ω) e^{iωt} dω. "
                    "Parameters: expression (str) – F(ω); "
                    "frequency (str) – frequency variable; "
                    "variable (str, optional, default 't') – time variable. "
                    "Returns the inverse transform expression."
                ),
            ),
            (
                "laplace_transform",
                laplace_transform,
                (
                    "Compute the unilateral Laplace transform. "
                    "F(s) = ∫_0^∞ f(t) e^{-st} dt. "
                    "Parameters: expression (str) – function f(t); "
                    "variable (str) – time variable t; "
                    "s_variable (str, optional, default 's') – Laplace "
                    "variable. "
                    "Returns the Laplace transform expression."
                ),
            ),
            (
                "inverse_laplace_transform",
                inverse_laplace_transform,
                (
                    "Compute the inverse Laplace transform via Bromwich "
                    "contour integration. "
                    "Parameters: expression (str) – F(s); "
                    "s_variable (str) – Laplace variable; "
                    "variable (str, optional, default 't') – time variable. "
                    "Returns the inverse transform expression."
                ),
            ),
            (
                "z_transform",
                z_transform,
                (
                    "Compute the Z-transform of a discrete-time sequence. "
                    "F(z) = Σ_{n=0}^{∞} f(n) z^{-n}. "
                    "Parameters: expression (str) – sequence f(n); "
                    "variable (str) – discrete variable n; "
                    "z_variable (str, optional, default 'z') – Z variable. "
                    "Returns the Z-transform expression."
                ),
            ),
            (
                "inverse_z_transform",
                inverse_z_transform,
                (
                    "Compute the inverse Z-transform. "
                    "Parameters: expression (str) – F(z); "
                    "z_variable (str) – Z variable; "
                    "variable (str, optional, default 'n') – discrete "
                    "variable. "
                    "Returns the inverse transform expression."
                ),
            ),
            # ------------------------------------------------------------------
            # PDE Solvers
            # ------------------------------------------------------------------
            (
                "solve_heat_equation",
                solve_heat_equation,
                (
                    "Solve the 1D heat equation u_t = α u_xx on [0, length] "
                    "using finite-difference methods. "
                    "Parameters: length (float) – domain length L; "
                    "alpha (float) – thermal diffusivity α > 0; "
                    "nx (int) – number of spatial grid points (≥ 3); "
                    "t_end (float) – final time T > 0; "
                    "dt (float, optional) – time step (auto if None); "
                    "initial_condition (str, optional, default 'sin(pi*x/L)') "
                    "– initial temperature expression (vars: x, L); "
                    "left_boundary (dict, optional) – {type: 'dirichlet'|"
                    "'neumann', value: float, gradient: float}; "
                    "right_boundary (dict, optional) – same format; "
                    "n_save (int, optional, default 100) – snapshots; "
                    "method (str, optional, default 'explicit') – "
                    "'explicit' (FTCS) or 'crank_nicolson'. "
                    "Returns solution snapshots, grid, CFL/Fourier number, "
                    "and convergence diagnostics."
                ),
            ),
            (
                "solve_wave_equation",
                solve_wave_equation,
                (
                    "Solve the 1D wave equation u_tt = c² u_xx on "
                    "[0, length] using central finite differences. "
                    "Parameters: length (float) – domain length L; "
                    "wave_speed (float) – wave speed c > 0; "
                    "nx (int) – number of spatial grid points (≥ 3); "
                    "t_end (float) – final time T > 0; "
                    "dt (float, optional) – time step (auto for CFL ≤ 1); "
                    "initial_displacement (str, optional, default "
                    "'sin(pi*x/L)') – u(x,0) expression (vars: x, L); "
                    "initial_velocity (str, optional, default '0') – "
                    "u_t(x,0) expression; "
                    "left_boundary (dict, optional) – boundary condition; "
                    "right_boundary (dict, optional) – boundary condition; "
                    "n_save (int, optional, default 100) – snapshots. "
                    "Returns solution snapshots, grid, and CFL number."
                ),
            ),
            (
                "solve_laplace_equation",
                solve_laplace_equation,
                (
                    "Solve the 2D Laplace equation ∇²u = 0 on a "
                    "rectangular domain using iterative relaxation. "
                    "Parameters: nx (int) – x grid points (≥ 3); "
                    "ny (int) – y grid points (≥ 3); "
                    "length_x (float, optional, default 1.0) – domain x-length; "
                    "length_y (float, optional, default 1.0) – domain y-length; "
                    "max_iterations (int, optional, default 10000) – solver limit; "
                    "tolerance (float, optional, default 1e-6) – convergence tol; "
                    "method (str, optional, default 'jacobi') – 'jacobi', "
                    "'gauss_seidel', or 'sor'; "
                    "boundary_left/right/bottom/top (dict, optional) – "
                    "boundary conditions {type, value, gradient}; "
                    "initial_guess (str, optional) – initial guess expression. "
                    "Returns solution grid, convergence history, and residual."
                ),
            ),
            (
                "solve_poisson_equation",
                solve_poisson_equation,
                (
                    "Solve the 2D Poisson equation ∇²u = f(x,y) on a "
                    "rectangular domain using iterative relaxation. "
                    "Parameters: nx (int) – x grid points (≥ 3); "
                    "ny (int) – y grid points (≥ 3); "
                    "source_function (str, optional, default '0') – f(x,y) "
                    "expression (vars: x, y, Lx, Ly); "
                    "length_x (float, optional, default 1.0) – domain x-length; "
                    "length_y (float, optional, default 1.0) – domain y-length; "
                    "max_iterations (int, optional, default 10000) – solver limit; "
                    "tolerance (float, optional, default 1e-6) – convergence tol; "
                    "method (str, optional, default 'jacobi') – 'jacobi', "
                    "'gauss_seidel', or 'sor'; "
                    "boundary_left/right/bottom/top (dict, optional) – "
                    "boundary conditions; "
                    "initial_guess (str, optional) – initial guess expression. "
                    "Returns solution grid, source grid, convergence, and residual."
                ),
            ),
        )

        for name, tool, description in builtin_tools:
            try:
                self.register_tool(
                    name,
                    tool,
                    description=description,
                )
            except ToolRegistrationError:
                # Some tools have parameter types (e.g. Callable, ndarray)
                # that cannot be converted to JSON Schema for MCP.
                # These tools remain available through the Python API
                # but are not exposed as MCP tools.
                pass

    def run(
        self,
        *,
        transport: str | None = None,
    ) -> None:
        """Run the MCP server."""
        selected_transport = (
            transport
            if transport is not None
            else self.config.transport
        )

        if selected_transport == "http":
            selected_transport = "streamable-http"

        if selected_transport not in {
            "stdio",
            "streamable-http",
        }:
            raise ServerInitializationError(
                f"Unsupported MCP transport "
                f"{selected_transport!r}.",
                code="unsupported_transport",
            )

        if selected_transport == "stdio":
            self.mcp.run(
                transport="stdio"
            )
            return

        self.mcp.run(
            transport="streamable-http",
            host=self.config.host,
            port=self.config.port,
        )

    def streamable_http_app(self) -> Any:
        """Return the MCP Streamable HTTP ASGI application."""
        return self.mcp.streamable_http_app()

    def list_tools(self) -> list[dict[str, Any]]:
        """Return public Numerawis tool definitions."""
        return [
            {
                "name": registered.name,
                "description": registered.description,
            }
            for registered in self.registry.values()
        ]

    def health(self) -> dict[str, Any]:
        """Return basic server health information."""
        return {
            "status": "ok",
            "server": self.config.name,
            "version": self.config.version,
            "transport": self.config.transport,
            "tool_count": len(
                self.registry
            ),
        }


def create_server(
    config: ServerConfig | None = None,
    registry: ToolRegistry | None = None,
) -> NumerawisServer:
    """Create a configured Numerawis server."""
    return NumerawisServer(
        config=config,
        registry=registry,
    )


_default_server: NumerawisServer | None = None


def get_server() -> NumerawisServer:
    """Return the lazily constructed default server."""
    global _default_server

    if _default_server is None:
        _default_server = create_server()

    return _default_server


server = get_server()
mcp = server.mcp
app = server.streamable_http_app()


def main() -> None:
    """Start Numerawis using the configured transport."""
    get_server().run()


if __name__ == "__main__":
    main()


__all__ = [
    "NumerawisServer",
    "app",
    "create_server",
    "get_server",
    "main",
    "mcp",
    "server",
]