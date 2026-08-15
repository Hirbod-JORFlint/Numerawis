v 0.1.0
initial release

## Expose existing mathematical functionality as MCP tools

- Fix missing `eigenvalues` module-level function in `linear_algebra.py` that
  prevented the entire tools package from importing.
- Add module-level wrapper functions for symbolic operations: `cancel_expression`,
  `apart_expression`, `together_expression`, `compare_expressions`,
  `expression_symbols`, `expression_to_latex`.
- Add module-level wrapper functions for probability operations:
  `binomial_probability`, `binomial_distribution`, `binomial_mean`,
  `binomial_variance`, `expectation`, `discrete_variance`, `covariance`,
  `conditional_probability`, `probability_mass_check`.
- Add MCP-compatible wrappers for optimization tools that require callable
  parameters: `minimize_scalar`, `global_optimize`, `least_squares`,
  `grid_search`.
- Register all new tools with the MCP server with comprehensive parameter
  descriptions so LLMs understand the mathematical operations and their inputs.
- Total MCP tools exposed: 54 → 89.

## v0.2.0

- Add comprehensive behavioral tests for all newly exposed MCP tools (30 tests).
- Add missing methods to SympyEngine: cancel, apart, together, symbols,
  to_latex, matrix operations (determinant, inverse, eigenvalues, etc.),
  coerce_symbol, coerce_value, binomial_pmf.
- Fix SympyEngine.simplify to accept numeric inputs (int/float).
- Add monte_carlo_mean MCP wrapper.
- Total MCP tools: 90.
- Total tests: 711 (all passing).
