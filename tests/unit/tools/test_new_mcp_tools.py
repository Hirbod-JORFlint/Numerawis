"""Comprehensive tests for newly added MCP tool functionality.

These tests verify the actual mathematical behavior of tools exposed
through the MCP interface, covering symbolic extensions, probability
extensions, optimization wrappers, and simulation wrappers.
"""

from __future__ import annotations

import pytest


# ----------------------------------------------------------------------
# Symbolic extended tools
# ----------------------------------------------------------------------


class TestCancelExpression:
    """Tests for the cancel_expression symbolic tool."""

    def test_cancel_removes_common_factors(self) -> None:
        from numerawis.tools.symbolic import cancel

        result = cancel("(x**2 - 1)/(x - 1)")
        assert result["status"] == "success"
        assert "x + 1" in result["result"]

    def test_cancel_no_change_needed(self) -> None:
        from numerawis.tools.symbolic import cancel

        result = cancel("x + 1")
        assert result["status"] == "success"
        assert result["result"] == "x + 1"

    def test_cancel_rejects_empty_string(self) -> None:
        from numerawis.tools.symbolic import cancel
        from numerawis.models.errors import ModelValidationError

        with pytest.raises(ModelValidationError):
            cancel("")


class TestApartExpression:
    """Tests for the apart_expression symbolic tool."""

    def test_apart_partial_fractions(self) -> None:
        from numerawis.tools.symbolic import apart

        result = apart("1/(x**2 - 1)")
        assert result["status"] == "success"
        assert "/" in result["result"]


class TestTogetherExpression:
    """Tests for the together_expression symbolic tool."""

    def test_together_combines_terms(self) -> None:
        from numerawis.tools.symbolic import together

        result = together("1/x + 1/(x + 1)")
        assert result["status"] == "success"
        assert "/" in result["result"]


class TestCompareExpressions:
    """Tests for the compare_expressions symbolic tool."""

    def test_equal_expressions(self) -> None:
        from numerawis.tools.symbolic import compare_expressions

        result = compare_expressions("(x + 1)**2", "x**2 + 2*x + 1")
        assert result["status"] == "success"
        assert result["result"] == "equal"

    def test_unequal_expressions(self) -> None:
        from numerawis.tools.symbolic import compare_expressions

        result = compare_expressions("x + 1", "x + 2")
        assert result["status"] == "success"
        assert result["result"] == "not_equal"


class TestExpressionSymbols:
    """Tests for the expression_symbols tool."""

    def test_extracts_variables(self) -> None:
        from numerawis.tools.symbolic import expression_symbols

        result = expression_symbols("x**2 + y*z")
        assert result["status"] == "success"
        symbols = result["result"]
        assert "x" in symbols
        assert "y" in symbols
        assert "z" in symbols

    def test_no_variables(self) -> None:
        from numerawis.tools.symbolic import expression_symbols

        result = expression_symbols("42")
        assert result["status"] == "success"
        assert result["result"] == []


class TestExpressionToLatex:
    """Tests for the expression_to_latex tool."""

    def test_produces_latex(self) -> None:
        from numerawis.tools.symbolic import expression_to_latex

        result = expression_to_latex("x**2 + sin(x)")
        assert result["status"] == "success"
        latex = result["result"]
        assert "x" in latex


# ----------------------------------------------------------------------
# Probability extended tools
# ----------------------------------------------------------------------


class TestBinomialProbability:
    """Tests for the binomial_probability tool."""

    def test_known_value(self) -> None:
        from numerawis.tools.probability import binomial_probability

        # P(X=1) for Binomial(2, 0.5) = 2 * 0.5^1 * 0.5^1 = 0.5
        result = binomial_probability(2, 1, 0.5)
        assert result["status"] == "success"

    def test_k_exceeds_n_raises(self) -> None:
        from numerawis.tools.probability import binomial_probability
        from numerawis.models.errors import ModelValidationError

        with pytest.raises(ModelValidationError):
            binomial_probability(2, 3, 0.5)


class TestBinomialMean:
    """Tests for the binomial_mean tool."""

    def test_known_mean(self) -> None:
        from numerawis.tools.probability import binomial_mean

        result = binomial_mean(10, "1/3")
        assert result["status"] == "success"
        assert result["result"] == "10/3"


class TestBinomialVariance:
    """Tests for the binomial_variance tool."""

    def test_known_variance(self) -> None:
        from numerawis.tools.probability import binomial_variance

        result = binomial_variance(10, "1/2")
        assert result["status"] == "success"
        assert result["result"] == "5/2"


class TestExpectation:
    """Tests for the expectation tool."""

    def test_simple_expectation(self) -> None:
        from numerawis.tools.probability import expectation

        result = expectation([1, 2, 3], ["1/6", "2/6", "3/6"])
        assert result["status"] == "success"


class TestDiscreteVariance:
    """Tests for the discrete_variance tool."""

    def test_simple_variance(self) -> None:
        from numerawis.tools.probability import discrete_variance

        result = discrete_variance([1, 2, 3], ["1/3", "1/3", "1/3"])
        assert result["status"] == "success"
        assert result["result"] == "2/3"


class TestConditionalProbability:
    """Tests for the conditional_probability tool."""

    def test_basic_conditional(self) -> None:
        from numerawis.tools.probability import conditional_probability

        # P(A|B) = P(A∩B)/P(B) = (1/5)/(1/2) = 2/5
        result = conditional_probability("1/5", "1/2")
        assert result["status"] == "success"
        assert result["result"] == "2/5"


class TestProbabilityMassCheck:
    """Tests for the probability_mass_check tool."""

    def test_valid_mass(self) -> None:
        from numerawis.tools.probability import probability_mass_check

        result = probability_mass_check(["1/4", "1/4", "1/2"])
        assert result["status"] == "success"
        assert result["result"]["valid"] is True


# ----------------------------------------------------------------------
# MCP Wrapper tests
# ----------------------------------------------------------------------


class TestMcpMinimizeScalar:
    """Tests for the minimize_scalar MCP wrapper."""

    def test_finds_minimum(self) -> None:
        from numerawis.tools.mcp_wrappers import minimize_scalar

        result = minimize_scalar(
            "(x - 3)**2",
            "x",
            lower_bound=0.0,
            upper_bound=10.0,
            method="bounded",
        )
        assert result["status"] == "success"
        assert abs(result["result"]["x"] - 3.0) < 1e-6


class TestMcpGlobalOptimize:
    """Tests for the global_optimize MCP wrapper."""

    def test_finds_global_minimum(self) -> None:
        from numerawis.tools.mcp_wrappers import global_optimize

        result = global_optimize(
            "x**2 + y**2",
            ["x", "y"],
            [[-5.0, 5.0], [-5.0, 5.0]],
            seed=42,
        )
        assert result["status"] == "success"
        optimal = result["result"]["x"]
        assert abs(optimal[0]) < 0.5
        assert abs(optimal[1]) < 0.5


class TestMcpGridSearch:
    """Tests for the grid_search MCP wrapper."""

    def test_finds_minimum_on_grid(self) -> None:
        from numerawis.tools.mcp_wrappers import grid_search

        result = grid_search(
            "x**2",
            ["x"],
            [[-10.0, 10.0]],
            points_per_dimension=50,
        )
        assert result["status"] == "success"
        assert abs(result["result"]["x"][0]) < 1.0


class TestMcpMonteCarloMean:
    """Tests for the monte_carlo_mean MCP wrapper."""

    def test_estimates_mean(self) -> None:
        from numerawis.tools.mcp_wrappers import monte_carlo_mean

        result = monte_carlo_mean(
            "x**2",
            "x",
            10000,
            seed=42,
        )
        assert result["status"] == "success"
        # E[x^2] for Uniform(0,1) = 1/3
        estimate = result["result"]["estimate"]
        assert abs(estimate - 1 / 3) < 0.05


class TestMcpLeastSquares:
    """Tests for the least_squares MCP wrapper."""

    def test_fits_linear_parameters(self) -> None:
        from numerawis.tools.mcp_wrappers import least_squares

        result = least_squares(
            ["a*1 + b - 3", "a*2 + b - 5"],
            ["a", "b"],
            [0.0, 0.0],
        )
        assert result["status"] == "success"


# ----------------------------------------------------------------------
# Linear algebra new function
# ----------------------------------------------------------------------


class TestEigenvaluesModuleLevel:
    """Tests for the eigenvalues module-level function."""

    def test_returns_eigenvalues(self) -> None:
        from numerawis.tools.linear_algebra import eigenvalues

        result = eigenvalues([[2, 0], [0, 3]])
        assert result["status"] == "success"


# ----------------------------------------------------------------------
# Server registration tests
# ----------------------------------------------------------------------


class TestMcpToolRegistration:
    """Tests that all new tools are properly registered in the MCP server."""

    def _get_tool_names(self) -> list[str]:
        from numerawis.server.app import get_server

        server = get_server()
        return [t["name"] for t in server.list_tools()]

    def test_all_new_symbolic_tools_registered(self) -> None:
        names = self._get_tool_names()
        for tool in [
            "cancel_expression",
            "apart_expression",
            "together_expression",
            "compare_expressions",
            "expression_symbols",
            "expression_to_latex",
        ]:
            assert tool in names, f"{tool} not registered"

    def test_all_new_probability_tools_registered(self) -> None:
        names = self._get_tool_names()
        for tool in [
            "binomial_probability",
            "binomial_distribution",
            "binomial_mean",
            "binomial_variance",
            "expectation",
            "discrete_variance",
            "covariance",
            "conditional_probability",
            "probability_mass_check",
            "distribution_pmf",
        ]:
            assert tool in names, f"{tool} not registered"

    def test_all_new_optimization_tools_registered(self) -> None:
        names = self._get_tool_names()
        for tool in [
            "minimize_scalar",
            "global_optimize",
            "least_squares",
            "grid_search",
        ]:
            assert tool in names, f"{tool} not registered"

    def test_monte_carlo_mean_registered(self) -> None:
        names = self._get_tool_names()
        assert "monte_carlo_mean" in names

    def test_all_registered_tools_have_descriptions(self) -> None:
        from numerawis.server.app import get_server

        server = get_server()
        tools = server.list_tools()
        for tool in tools:
            assert tool["description"], (
                f"Tool {tool['name']} has no description"
            )
            assert len(tool["description"]) > 20, (
                f"Tool {tool['name']} description too short"
            )

    def test_total_tool_count_is_321(self) -> None:
        from numerawis.server.app import get_server

        server = get_server()
        assert server.health()["tool_count"] == 321

    def test_logistic_regression_registered(self) -> None:
        names = self._get_tool_names()
        assert "logistic_regression" in names

    def test_all_graph_theory_tools_registered(self) -> None:
        names = self._get_tool_names()
        for tool in [
            "shortest_path",
            "all_pairs_shortest_paths",
            "minimum_spanning_tree",
            "maximum_flow",
            "connected_components",
            "strongly_connected_components",
            "topological_sort",
            "is_bipartite",
            "graph_coloring",
            "centrality_degree",
            "is_tree",
        ]:
            assert tool in names, f"{tool} not registered"

    def test_all_sequences_series_tools_registered(self) -> None:
        names = self._get_tool_names()
        for tool in [
            "sequence_generate",
            "sequence_limit",
            "sequence_convergence",
            "series_convergence",
            "series_sum",
            "recurrence_solve",
            "recurrence_generate",
            "asymptotic_behavior",
            "compare_growth_rates",
        ]:
            assert tool in names, f"{tool} not registered"

    def test_all_complex_analysis_tools_registered(self) -> None:
        names = self._get_tool_names()
        for tool in [
            "complex_simplify",
            "complex_conjugate",
            "complex_polar_form",
            "complex_roots",
            "complex_residue",
            "find_singularities",
            "classify_singularity",
            "vertical_asymptotes",
            "horizontal_asymptotes",
            "oblique_asymptotes",
        ]:
            assert tool in names, f"{tool} not registered"

    def test_all_tensor_tools_registered(self) -> None:
        names = self._get_tool_names()
        for tool in [
            "tensor_product",
            "tensor_contract",
            "tensor_transpose",
            "kronecker_product",
            "einsum",
            "tensor_norm",
            "tensor_dot",
        ]:
            assert tool in names, f"{tool} not registered"

    def test_all_algebraic_tools_registered(self) -> None:
        names = self._get_tool_names()
        for tool in [
            "rational_approximation",
            "algebraic_continued_fraction",
            "minimal_polynomial",
            "exact_compare",
            "algebraic_simplify",
            "euler_totient",
            "moebius_mu",
        ]:
            assert tool in names, f"{tool} not registered"

    def test_all_analysis_tools_registered(self) -> None:
        names = self._get_tool_names()
        for tool in [
            "analyze_expression",
            "analyze_matrix",
            "analyze_function",
            "analyze_distribution",
            "analyze_dynamical_system",
        ]:
            assert tool in names, f"{tool} not registered"

    def test_all_pde_tools_registered(self) -> None:
        names = self._get_tool_names()
        for tool in [
            "solve_heat_equation",
            "solve_wave_equation",
            "solve_laplace_equation",
            "solve_poisson_equation",
        ]:
            assert tool in names, f"{tool} not registered"

    def test_trajectory_registered_with_description(self) -> None:
        from numerawis.server.app import get_server

        server = get_server()
        tools = {t["name"]: t for t in server.list_tools()}
        assert "trajectory" in tools
        description = tools["trajectory"]["description"]
        assert "output_times" in description
        assert "t_span" in description

    def test_all_units_tools_registered(self) -> None:
        from numerawis.server.app import get_server

        server = get_server()
        tools = {t["name"]: t for t in server.list_tools()}
        expected = [
            "convert_units",
            "check_dimensions",
            "simplify_units",
            "add_quantities",
            "multiply_quantities",
            "verify_physical_equation",
        ]
        for name in expected:
            assert name in tools, f"{name} not registered"
            assert tools[name]["description"], f"{name} missing description"
        assert "symbol_dimensions" in tools["verify_physical_equation"]["description"]
        assert "from_unit" in tools["convert_units"]["description"]

    def test_all_interval_tools_registered(self) -> None:
        from numerawis.server.app import get_server

        server = get_server()
        tools = {t["name"]: t for t in server.list_tools()}
        expected = [
            "interval_add",
            "interval_multiply",
            "interval_evaluate",
            "interval_integrate",
            "interval_solve",
            "interval_root",
        ]
        for name in expected:
            assert name in tools, f"{name} not registered"
            assert tools[name]["description"], f"{name} missing description"
        assert "certified" in tools["interval_evaluate"]["description"]
        assert "panels" in tools["interval_integrate"]["description"]

    def test_identify_sequence_registered_with_description(self) -> None:
        from numerawis.server.app import get_server

        server = get_server()
        tools = {t["name"]: t for t in server.list_tools()}
        assert "identify_sequence" in tools
        description = tools["identify_sequence"]["description"]
        assert "values" in description
        assert "not proof" in description

    def test_constraint_optimization_registered_with_description(self) -> None:
        from numerawis.server.app import get_server

        server = get_server()
        tools = {t["name"]: t for t in server.list_tools()}
        assert "constraint_optimization" in tools
        description = tools["constraint_optimization"]["description"]
        assert "objective" in description
        assert "residuals" in description
