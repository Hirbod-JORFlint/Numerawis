## Fix analyze_function timeout for transcendental expressions

- Add threading-based timeout mechanism (`_run_with_timeout`) for expensive
  SymPy operations in `analyze_function`. Expressions like `sin(x**2)`,
  `atan(x)`, and `exp(-x**2) * sin(x)` previously caused MCP request
  timeouts because `sp.solve`, `sp.limit`, and `sp.series` could hang
  indefinitely on transcendental equations.
- Seven operations are now individually timeout-protected: parity check,
  critical points, singularities, asymptotes, limit at ±∞, and series
  expansion. On timeout, the operation is skipped and a descriptive warning
  is returned instead of blocking the entire request.
- Default per-operation timeout is 5 seconds, configurable via the `timeout`
  parameter on `analyze_function` (exposed to LLMs through the MCP tool
  schema) or via `AnalysisTool(symbolic_timeout=N)` at the instance level.
- All 32 analysis tool tests pass; previously timing-out expressions now
  complete within acceptable time.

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
- Total MCP tools exposed: 54 â†’ 89.

## v0.2.0

- Add comprehensive behavioral tests for all newly exposed MCP tools (30 tests).
- Add missing methods to SympyEngine: cancel, apart, together, symbols,
  to_latex, matrix operations (determinant, inverse, eigenvalues, etc.),
  coerce_symbol, coerce_value, binomial_pmf.
- Fix SympyEngine.simplify to accept numeric inputs (int/float).
- Add monte_carlo_mean MCP wrapper.
- Total MCP tools: 90.
- Total tests: 711 (all passing).

## Fix verify_claim and tool descriptions

- Fix `verify_claim` to auto-parse equation claims containing `=` (e.g.
  `'x^2 + 2*x + 1 = (x + 1)^2'`) and derive symbolic difference expression,
  free variables, and numerical verification function automatically.
- Fix orchestrator to call correct verifier methods (`verify_identity`,
  `verify_equality`, `verify_residual`) instead of non-existent
  `verify`/`verify_claim`/`check` methods.
- Fix `SymbolicVerifier._parse_expression` to use `.symbolic` attribute of
  `ParsedExpression` (previously used non-existent `.expression` attribute).
- Fix numerical callable to accept positional arguments from
  `NumericalVerifier` and return numeric residual values instead of booleans.
- Add default sampling bounds for numerical verification when no explicit
  points are supplied.
- Update MCP `verify_claim` description to document all parameters including
  `domain`, `variables`, and auto-parsing behavior.
- All 711 tests pass.

## Phase 4 â€” Discrete and Advanced Mathematics

- Add graph-theory tool module (`tools/graph_theory.py`) with BFS/Dijkstra
  shortest path, all-pairs shortest paths, Kruskal MST, Edmonds-Karp maximum
  flow, connected components, Tarjan strongly connected components, Kahn
  topological sort, bipartite checking, greedy graph coloring, degree
  centrality, and tree checking. Pure Python implementation, no external
  graph library required.
- Add sequences/series tool module (`tools/sequences_series.py`) with
  sequence generation, sequence limit/convergence analysis, series sum
  (finite and infinite), ratio test convergence analysis, recurrence
  solving via SymPy rsolve, recurrence generation, and asymptotic behavior
  analysis.
- Add complex analysis tool module (`tools/complex_analysis.py`) with
  complex simplification, conjugate/modulus, polar form conversion, complex
  root finding, residue computation, singularity detection and
  classification (removable/pole/essential), and vertical/horizontal/oblique
  asymptote finding.
- Add tensor operations tool module (`tools/tensor.py`) with outer (tensor)
  product, tensor contraction (trace), tensor transpose, Kronecker product,
  Einstein summation (einsum), tensor norm, and tensor dot product. NumPy
  backend for numerical computation.
- Add algebraic/exact-number tool module (`tools/algebraic.py`) with rational
  approximation, continued-fraction expansion, minimal polynomial
  computation, exact symbolic comparison, algebraic simplification, Euler's
  totient function, and MÃ¶bius function.
- Register all 43 new Phase 4 tools with the MCP server, each with
  comprehensive parameter descriptions so LLMs understand the mathematical
  operations and their inputs.
- Total MCP tools exposed: 90 â†’ 133.
- Add registration tests for all new Phase 4 tool categories.
- All 716 tests pass.

## Fix verify_claim integral/derivative support, edge cases, and counterexample tolerance

- Add `_evaluate_calculus_expressions` helper in `tools/verification.py` to
  automatically evaluate unevaluated `Integral`, `Derivative`, and `Limit`
  expressions using SymPy's `.doit()` method. Claims like
  `Integral(x**2, (x, 0, 1)) = 1/3` now correctly evaluate the integral
  before comparison.
- Fix verdict logic in `VerificationOrchestrator._determine_verdict` for
  edge cases where only one verification method can run (e.g. constant-only
  claims where numerical sampling is impossible). Previously such claims
  received "inconclusive" even when the symbolic stage definitively verified
  or refuted them. Now the verdict correctly falls back to the explicit
  stage result under `limited_support` and `insufficient_evidence`
  consistency outcomes.
- Fix counterexample search false positives by setting a default
  `violation_tolerance=1e-10` in the orchestrator's counterexample stage,
  accounting for floating-point noise in the predicate evaluation.
- Improve counterexample search domain by using [-10, 10] default bounds
  (matching the numerical stage) instead of the previous [-1, 1] unit cube
  when no explicit sampler is provided.
- Update `verify_claim` MCP tool description to document calculus notation
  support (`Integral(...)`, `Derivative(...)`, `diff(...)`, `integrate(...)`).
- All 711 tests pass.

## Fix counterexample search in verify_claim

- Add `_build_counterexample_predicate` to auto-generate a counterexample
  search predicate from parsed equation claims. Previously the counterexample
  stage always reported "No counterexample predicate was supplied" because
  no predicate was ever created from the claim string.
- The predicate evaluates the absolute difference between LHS and RHS at
  random sample points, returning a numeric violation score that the
  `CounterexampleSearcher` interprets correctly.
- Update `verify_claim` MCP function to pass the auto-generated counterexample
  predicate to the verification orchestrator.
- Counterexample search now actively refutes false claims (e.g.
  `(a + b)^2 = a^2 + b^2` found counterexample on first sample) and
  correctly reports no counterexample for true claims (e.g.
  `a*(b + c) = a*b + a*c` evaluated 1000 samples with no violations).
- All 711 tests pass.

## Fix verify_claim edge cases and improve LLM notation support

- Add `_preprocess_mathematical_notation` helper in `tools/verification.py` to
  convert common LLM mathematical notation into SymPy-compatible syntax:
  - `^` â†’ `**` for exponentiation
  - `abs()` â†’ `Abs()` for absolute value
  - `log()` â†’ `ln()` for SymPy natural logarithm
  - `e` â†’ `E` (Euler's number) in mathematical exponent contexts (e.g.
    `e^(i*pi)`)
  - `i` â†’ `I` (imaginary unit) in contexts like `i*pi` and `pi*i`
- Add `_SYMPY_CONSTANTS` set and update `_collect_free_symbols` to exclude
  mathematical constants (`pi`, `E`, `I`, `GoldenRatio`, etc.) from free
  variables used during numerical verification. Previously these constants
  were treated as free variables, causing numerical verification to fail
  or produce incorrect results.
- Add `_is_sympy_constant_name` helper to recognize constant symbol names.
- Fix Euler's identity (`e^(i*pi) + 1 = 0`) verification: previously refuted
  because `i` was treated as a variable; now correctly verified symbolically.
- Fix `verify_claim` MCP tool description to document supported notation
  (^, abs(), e, sin/cos/tan/log/sqrt, mathematical constants) so LLMs
  understand what notation is accepted.
- All 711 tests pass.

## Add high-level analysis tools

- Add a new tool module (`tools/analysis.py`) implementing the core
  reasoning layer:
  - `analyze_expression` – structured expression profile: classification,
    degree, domain restrictions, zeros, singularities, derivative, series,
    limits, and optional numerical characteristics.
  - `analyze_matrix` – structured matrix profile: dimensions, rank,
    determinant, trace, symmetry, invertibility, eigenvalues/eigenvectors,
    characteristic polynomial, transpose, and numeric diagnostics
    (condition number, Frobenius norm, definiteness).
  - `analyze_function` – structured function profile: domain, parity,
    derivatives, critical points, extrema classification, singularities,
    asymptotes, limits, Taylor series, monotonicity intervals, and
    numerical sampling.
  - `analyze_distribution` – structured distribution profile supporting
    normal, uniform, exponential, gamma, beta, chi_square, student_t,
    lognormal, weibull, binomial, and poisson: density formula, moments,
    entropy, and optional descriptive statistics plus moment comparison
    for observed data.
  - `analyze_dynamical_system` – equilibria, symbolic Jacobian, local
    stability classification at each equilibrium, and optional numerical
    trajectory integration.
- Fix missing `SympyEngine.remove_series_order` method that previously
  caused `taylor_polynomial` and series-based analysis to fail with an
  `AttributeError`.
- Fix `_integrate_system` to use the instance `ScipyEngine` (the method was
  erroneously a classmethod) and to extract the final trajectory state from
  the list-returned solution.
- Register all five analysis tools with the MCP server with comprehensive
  parameter descriptions.
- Total MCP tools exposed: 133 + 5 = 138.
- Add 32 unit tests for the analysis tools and extend the tool-module and
  registration tests.
- All 754 tests pass.
