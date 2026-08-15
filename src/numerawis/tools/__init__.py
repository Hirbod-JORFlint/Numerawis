"""Public mathematical operations exposed by Numerawis.

The tools package exposes reasoning-oriented operations rather than raw
third-party library functions.

Verification is exposed through ``verify_claim`` as the canonical
high-level operation. Internal callers may additionally use
``VerificationTool`` when dependency injection is required.
"""

from __future__ import annotations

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
    get_calculus_tool,
    integrate as calculus_integrate,
    limit as calculus_limit,
    series as calculus_series,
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
    eigenvalues,
    get_linear_algebra_tool,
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
    get_probability_tool,
    sample_distribution,
)
from numerawis.tools.simulation import (
    bootstrap_mean,
    get_simulation_tool,
    monte_carlo_integral,
    monte_carlo_mean,
)
from numerawis.tools.statistics import (
    correlation,
    get_statistics_tool,
    mean,
    summary,
    variance as statistics_variance,
)
from numerawis.tools.symbolic import (
    expand,
    factor,
    get_symbolic_tool,
    simplify,
    solve as symbolic_solve,
    substitute,
)
from numerawis.tools.mcp_wrappers import (
    find_root as mcp_find_root,
    monte_carlo_integral as mcp_monte_carlo_integral,
    numerical_differentiate as mcp_numerical_differentiate,
    numerical_integrate as mcp_numerical_integrate,
    optimize as mcp_optimize,
    solve_ode as mcp_solve_ode,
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
    "get_calculus_tool",
    # Equations
    "EquationTool",
    "get_equation_tool",
    "solve_equation",
    # Linear Algebra
    "LinearAlgebraTool",
    "eigenvalues",
    "get_linear_algebra_tool",
    # Probability
    "ProbabilityTool",
    "bayes_theorem",
    "get_probability_tool",
    "sample_distribution",
    # Statistics
    "StatisticsTool",
    "correlation",
    "get_statistics_tool",
    "mean",
    "statistics_variance",
    "summary",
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
    # Verification
    "VerificationTool",
    "get_verification_tool",
    "verify_claim",
]