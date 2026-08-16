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
    bayes_theorem,
    binomial_distribution,
    binomial_mean,
    binomial_probability,
    binomial_variance,
    bootstrap_mean,
    calculate,
    calculus_differentiate,
    calculus_integrate,
    calculus_limit,
    calculus_series,
    characteristic_polynomial,
    check_sat,
    circle,
    combinations,
    compare_expressions,
    condition_number,
    conditional_probability,
    correlation,
    covariance,
    determinant,
    discrete_variance,
    directional_derivative,
    divide,
    eigenvalues,
    eigenvectors,
    expectation,
    expand,
    expression_symbols,
    expression_to_latex,
    factorial,
    factor,
    gcd,
    distance,
    gradient,
    hessian,
    interpolate,
    inverse_matrix,
    is_invertible,
    is_prime,
    is_symmetric,
    lcm,
    matrix_multiply,
    matrix_rank,
    mean,
    modular_power,
    monte_carlo_mean,
    multiply,
    permutations,
    plot_convergence,
    plot_error,
    plot_function,
    plot_heatmap,
    plot_histogram,
    plot_lines,
    compare_series,
    plot_scatter,
    prime_factors,
    probability_mass_check,
    richardson_extrapolation,
    sample_distribution,
    simplify,
    solve_equation,
    solve_linear_system,
    sphere,
    stability_analysis,
    stationary_points,
    statistics_variance,
    subtract,
    substitute,
    summary,
    symbolic_apart,
    symbolic_cancel,
    symbolic_together,
    taylor_polynomial,
    trace,
    transpose,
    triangle_area,
    verify_claim,
)
from numerawis.tools.mcp_wrappers import (
    find_root as mcp_find_root,
    global_optimize as mcp_global_optimize,
    grid_search as mcp_grid_search,
    least_squares as mcp_least_squares,
    minimize_scalar as mcp_minimize_scalar,
    monte_carlo_integral as mcp_monte_carlo_integral,
    monte_carlo_mean as mcp_monte_carlo_mean,
    numerical_differentiate as mcp_numerical_differentiate,
    numerical_integrate as mcp_numerical_integrate,
    optimize as mcp_optimize,
    solve_ode as mcp_solve_ode,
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