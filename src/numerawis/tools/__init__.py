"""Public mathematical operations exposed by Numerawis.

The tools package exposes reasoning-oriented operations rather than raw
third-party library functions.

Verification is exposed through ``verify_claim`` as the canonical
high-level operation. Internal callers may additionally use
``VerificationTool`` when dependency injection is required.
"""

from __future__ import annotations

from numerawis.tools.analysis import (
    AnalysisTool,
    analyze_distribution,
    analyze_dynamical_system,
    analyze_expression,
    analyze_function,
    analyze_matrix,
    get_analysis_tool,
)
from numerawis.tools.domain import (
    DomainAnalysisTool,
    domain_analysis,
    get_domain_analysis_tool,
)
from numerawis.tools.reasoning import (
    ReasoningTool,
    compare_derivatives,
    compare_optimizers,
    compare_root_methods,
    get_reasoning_tool,
    proof_evidence,
    verify_numerical_result,
)
from numerawis.tools.arithmetic import (
    add,
    calculate,
    divide,
    get_arithmetic_tool,
    multiply,
    subtract,
)
from numerawis.tools.calculus import (
    differentiate as calculus_differentiate,
    directional_derivative,
    get_calculus_tool,
    gradient,
    hessian,
    integrate as calculus_integrate,
    limit as calculus_limit,
    series as calculus_series,
    stationary_points,
    taylor_polynomial,
)
from numerawis.tools.combinatorics import (
    combinations,
    factorial,
    get_combinatorics_tool,
    permutations,
)
from numerawis.tools.differential_equations import (
    get_differential_equations_tool,
    solve_ode,
)
from numerawis.tools.equations import (
    get_equation_tool,
    solve_equation,
)
from numerawis.tools.geometry import (
    circle,
    distance,
    get_geometry_tool,
    sphere,
    triangle_area,
)
from numerawis.tools.linear_algebra import (
    characteristic_polynomial,
    determinant,
    eigenvalues,
    eigenvectors,
    get_linear_algebra_tool,
    inverse_matrix,
    is_invertible,
    is_symmetric,
    matrix_condition,
    matrix_multiply,
    matrix_norm,
    matrix_rank,
    solve_linear_system,
    trace,
    transpose,
)
from numerawis.tools.logic import (
    check_sat,
    get_logic_tool,
)
from numerawis.tools.number_theory import (
    gcd,
    get_number_theory_tool,
    is_prime,
    lcm,
    modular_power,
    prime_factors,
)
from numerawis.tools.numerical_analysis import (
    condition_number,
    differentiate as numerical_differentiate,
    find_root,
    get_numerical_analysis_tool,
    integrate as numerical_integrate,
    interpolate,
    richardson_extrapolation,
    stability_analysis,
)
from numerawis.tools.optimization import (
    get_optimization_tool,
    optimize,
)
from numerawis.tools.probability import (
    bayes_theorem,
    binomial_distribution,
    binomial_mean,
    binomial_probability,
    binomial_variance,
    conditional_probability,
    covariance,
    discrete_variance,
    expectation,
    get_probability_tool,
    probability_mass_check,
    sample_distribution,
)
from numerawis.tools.simulation import (
    bootstrap_mean,
    get_simulation_tool,
    monte_carlo_integral,
    monte_carlo_mean,
)
from numerawis.tools.statistics import (
    confidence_interval_mean,
    correlation,
    entropy as statistics_entropy,
    fit_distribution,
    get_statistics_tool,
    independent_t_test,
    kurtosis,
    linear_regression,
    mean,
    normality_test,
    one_sample_t_test,
    polynomial_regression,
    skewness,
    spearman_correlation,
    standard_deviation,
    summary,
    variance as statistics_variance,
    z_scores,
)
from numerawis.tools.symbolic import (
    apart as symbolic_apart,
    cancel as symbolic_cancel,
    compare_expressions,
    expand,
    expression_symbols,
    expression_to_latex,
    factor,
    get_symbolic_tool,
    simplify,
    solve as symbolic_solve,
    substitute,
    together as symbolic_together,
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
from numerawis.tools.algebraic import (
    algebraic_simplify,
    continued_fraction as algebraic_continued_fraction,
    euler_totient,
    exact_compare,
    get_algebraic_tool,
    minimal_polynomial,
    moebius_mu,
    rational_approximation,
)
from numerawis.tools.complex_analysis import (
    classify_singularity,
    complex_conjugate,
    complex_polar_form,
    complex_roots,
    complex_simplify,
    find_singularities,
    get_complex_analysis_tool,
    horizontal_asymptotes,
    oblique_asymptotes,
    residue as complex_residue,
    vertical_asymptotes,
)
from numerawis.tools.graph_theory import (
    all_pairs_shortest_paths,
    centrality_degree,
    connected_components,
    get_graph_theory_tool,
    graph_coloring,
    is_bipartite,
    is_tree,
    maximum_flow,
    minimum_spanning_tree,
    shortest_path,
    strongly_connected_components,
    topological_sort,
)
from numerawis.tools.sequences_series import (
    asymptotic_behavior,
    get_sequences_series_tool,
    recurrence_generate,
    recurrence_solve,
    sequence_convergence,
    sequence_generate,
    sequence_limit,
    series_convergence,
    series_sum,
)
from numerawis.tools.tensor import (
    einsum,
    get_tensor_tool,
    kronecker_product,
    tensor_contract,
    tensor_dot,
    tensor_norm,
    tensor_product,
    tensor_transpose,
)
from numerawis.tools.verification import (
    VerificationTool,
    get_verification_tool,
    verify_claim,
)
from numerawis.tools.visualization import (
    compare_series,
    get_visualization_tool,
    plot_convergence,
    plot_error,
    plot_function,
    plot_heatmap,
    plot_histogram,
    plot_lines,
    plot_scatter,
)

__all__ = [
    # Analysis
    "AnalysisTool",
    "analyze_distribution",
    "analyze_dynamical_system",
    "analyze_expression",
    "analyze_function",
    "analyze_matrix",
    "get_analysis_tool",
    # Domain Analysis
    "DomainAnalysisTool",
    "domain_analysis",
    "get_domain_analysis_tool",
    # Arithmetic
    "ArithmeticTool",
    "add",
    "calculate",
    "divide",
    "get_arithmetic_tool",
    "multiply",
    "subtract",
    # Symbolic
    "SymbolicTool",
    "expand",
    "factor",
    "get_symbolic_tool",
    "simplify",
    "substitute",
    # Calculus
    "CalculusTool",
    "calculus_differentiate",
    "calculus_integrate",
    "calculus_limit",
    "calculus_series",
    "directional_derivative",
    "get_calculus_tool",
    "gradient",
    "hessian",
    "stationary_points",
    "taylor_polynomial",
    # Equations
    "EquationTool",
    "get_equation_tool",
    "solve_equation",
    # Linear Algebra
    "LinearAlgebraTool",
    "characteristic_polynomial",
    "determinant",
    "eigenvalues",
    "eigenvectors",
    "get_linear_algebra_tool",
    "inverse_matrix",
    "is_invertible",
    "is_symmetric",
    "matrix_condition",
    "matrix_multiply",
    "matrix_norm",
    "matrix_rank",
    "solve_linear_system",
    "trace",
    "transpose",
    # Probability
    "ProbabilityTool",
    "bayes_theorem",
    "binomial_distribution",
    "binomial_mean",
    "binomial_probability",
    "binomial_variance",
    "conditional_probability",
    "covariance",
    "discrete_variance",
    "expectation",
    "get_probability_tool",
    "probability_mass_check",
    "sample_distribution",
    # Statistics
    "StatisticsTool",
    "confidence_interval_mean",
    "correlation",
    "statistics_entropy",
    "fit_distribution",
    "get_statistics_tool",
    "independent_t_test",
    "kurtosis",
    "linear_regression",
    "mean",
    "normality_test",
    "one_sample_t_test",
    "polynomial_regression",
    "skewness",
    "spearman_correlation",
    "standard_deviation",
    "statistics_variance",
    "summary",
    "z_scores",
    # Optimization
    "OptimizationTool",
    "get_optimization_tool",
    "optimize",
    # Differential Equations
    "DifferentialEquationsTool",
    "get_differential_equations_tool",
    "solve_ode",
    # Number Theory
    "NumberTheoryTool",
    "gcd",
    "get_number_theory_tool",
    "is_prime",
    "lcm",
    "modular_power",
    "prime_factors",
    # Combinatorics
    "CombinatoricsTool",
    "combinations",
    "factorial",
    "get_combinatorics_tool",
    "permutations",
    # Geometry
    "GeometryTool",
    "circle",
    "distance",
    "get_geometry_tool",
    "sphere",
    "triangle_area",
    # Simulation
    "SimulationTool",
    "bootstrap_mean",
    "get_simulation_tool",
    "monte_carlo_integral",
    "monte_carlo_mean",
    # Logic
    "LogicTool",
    "check_sat",
    "get_logic_tool",
    # Visualization
    "VisualizationTools",
    "compare_series",
    "get_visualization_tool",
    "plot_convergence",
    "plot_error",
    "plot_function",
    "plot_heatmap",
    "plot_histogram",
    "plot_lines",
    "plot_scatter",
    # Numerical Analysis
    "NumericalAnalysisTools",
    "condition_number",
    "find_root",
    "get_numerical_analysis_tool",
    "interpolate",
    "numerical_differentiate",
    "numerical_integrate",
    "richardson_extrapolation",
    "stability_analysis",
    # Reasoning / Verification
    "ReasoningTool",
    "compare_derivatives",
    "compare_optimizers",
    "compare_root_methods",
    "get_reasoning_tool",
    "proof_evidence",
    "verify_numerical_result",
    # Verification
    "VerificationTool",
    "get_verification_tool",
    "verify_claim",
    # Symbolic (extended)
    "symbolic_apart",
    "symbolic_cancel",
    "compare_expressions",
    "expression_symbols",
    "expression_to_latex",
    "symbolic_together",
    # MCP Wrappers
    "mcp_find_root",
    "mcp_global_optimize",
    "mcp_grid_search",
    "mcp_least_squares",
    "mcp_minimize_scalar",
    "mcp_monte_carlo_integral",
    "mcp_numerical_differentiate",
    "mcp_numerical_integrate",
    "mcp_optimize",
    "mcp_solve_ode",
]