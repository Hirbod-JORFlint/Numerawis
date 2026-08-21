## Version 0.6.2 — Fix continued_fraction, bifurcation_analysis, and add comprehensive tests

- Fixed `continued_fraction` tool: corrected API call from `sp.continued_fraction_periodic` to `sp.continued_fraction`, added numerical fallback for transcendental numbers (π, e), fixed convergent computation
- Fixed `bifurcation_analysis` tool: handle complex-valued equilibrium solutions during parameter sweep by safely converting eigenvalues
- Added 10 new test modules covering 131 tests for tool modules that previously lacked test coverage:
  - `test_algebraic_tools.py` — rational approximation, continued fraction, minimal polynomial, exact comparison, algebraic simplification, Euler's totient, Möbius function
  - `test_interval_tools.py` — interval addition, multiplication, evaluation, integration, root solving
  - `test_domain_tools.py` — domain analysis for real-valued expressions
  - `test_dynamical_systems_tools.py` — equilibria, Jacobian, linearization, stability, nullclines, phase portrait, Lyapunov exponent, bifurcation analysis
  - `test_graph_theory_tools.py` — shortest path, all-pairs shortest paths, MST, max flow, connected components, SCC, topological sort, bipartite, coloring, centrality, tree
  - `test_sequences_series_tools.py` — sequence generation, limits, convergence, series sums, recurrence relations, asymptotic behavior, growth rate comparison, sequence identification
  - `test_tensor_tools.py` — outer product, contraction, transpose, trace, Kronecker product, einsum, norm, dot
  - `test_transforms_tools.py` — Fourier, inverse Fourier, Laplace, inverse Laplace, Z-transform, inverse Z-transform
  - `test_units_tools.py` — unit conversion, dimensional analysis, quantity arithmetic, physical equation verification
  - `test_complex_analysis_tools.py` — complex simplification, conjugate, polar form, roots, singularities, classification, asymptotes, contour integrals, analyticity
- All 1280 tests pass (was 1149)

---

## Version 0.6.1 — Fix proof_evidence verdict extraction (Section 27)

- Fixed critical bug in `proof_evidence` where tuple key access `s["result", {}]` caused `KeyError` / `TypeError`
- Fixed type-checking in `proof_evidence` verdict extraction: `verify_claim` returns `result` as a string, not a dict, so `.get("verdict")` would fail with `AttributeError`
- Added comprehensive verdict extraction logic that handles all `verify_claim` return formats: string status values (`"verified"`, `"verified_numerically"`, `"inconclusive"`), nested `verification.verdict` dicts, and top-level `status` fields
- Added input validation for empty claims in `proof_evidence`
- Added 21 new tests in `tests/unit/tools/test_proof_evidence.py` covering:
  - Structured envelope verification for both `verify_numerical_result` and `proof_evidence`
  - Correct identity yielding `evidence_supports` verdict
  - False claims not getting `evidence_supports`
  - Selective evidence stages (symbolic-only, numerical-only, counterexample-only)
  - JSON serializability of all results
  - Assumptions and warnings documentation
  - Input validation (empty claims)
  - Polynomial and trigonometric identities
- All 1149 tests pass

---

## Version 0.6.0 — Enhanced Counterexample Search (Section 28)

- Version bumped to 0.6.0
- Enhanced find_counterexample with multi-strategy search

### Enhanced MCP tools

**find_counterexample (major enhancement, Section 28)**
- Upgraded from single-method random sampling to multi-strategy counterexample search
- 4 independent search strategies: random sampling, grid/interval search, boundary evaluation, symbolic contradiction attempts
- Multi-variable support via `variables` and `bounds` parameters
- Counterexample shrinking toward simpler values
- Structured results including per-method outcomes, search domain, assumptions, and limitations
- Explicitly states that absence of counterexample does not constitute proof
- Updated MCP registration with comprehensive parameter documentation

### New tests

- 26 new tests in `tests/unit/tools/test_find_counterexample.py`
- Covers random, grid, boundary, and symbolic strategies
- Multivariate support, shrinking, structured output, edge cases
- All 1069 tests pass

### Design notes

- All 4 strategies are independent — each operates on the same predicate but with different search patterns
- Symbolic strategy uses SymPy's solve to find zeros and test sign changes analytically
- Shrinking tries progressively simpler points (0, fractions) near a found counterexample
- Grid resolution adapts to dimension count and sample budget
- Boundary strategy evaluates along domain edges and interior neighbors
- Results explicitly distinguish evidence from proof per verification philosophy

---

## Version 0.5.7 — Automatic Differentiation and Method-Comparison Verification (Sections 8, 22)

- Version bumped to 0.5.7 (aligning __init__.py, pyproject.toml with CHANGELOG)
- 6 new MCP tools (320 total)

### New MCP tools

**Automatic Differentiation (5 new)**
- **autodiff_gradient** — Exact gradient via dependency-free forward-mode AD over SymPy expression trees (truncated Taylor arithmetic); machine-precision results with no finite-difference truncation error
- **autodiff_hessian** — Value, gradient, and symmetric Hessian via second-order forward-mode AD
- **autodiff_jacobian** — Jacobian matrix of vector-valued outputs, rows indexed by outputs and columns by inputs
- **autodiff_jvp** — Exact Jacobian-vector product J @ v via directional seeding without forming the full Jacobian
- **autodiff_vjp** — Exact vector-Jacobian product v^T @ J via weighted-output gradient combination

**Numerical Verification (1 new)**
- **compare_numerical_methods** — Dispatch harness comparing independent numerical methods on the same problem: derivative (symbolic vs finite differences vs AD vs high precision), integration (trapezoidal refinement vs adaptive quadrature), root_finding (Newton/secant/Brent/bisect), and ODE (Euler vs RK4); reports per-method results, discrepancy, and agreement as evidence (Section 8)

### Design notes

- No new dependencies: the AD engine walks SymPy trees propagating value/gradient/Hessian carriers, honoring Section 36 dependency discipline (JAX deliberately not introduced)
- Domain violations (log of negative numbers, negative bases with fractional powers) raise typed NumericalError; functions without known derivatives (e.g. Max) raise UnsupportedOperationError naming the offending function
- Non-finite intermediate or final values are rejected rather than silently returned
- compare_derivatives now includes automatic differentiation as a fourth independent evidence source; AD is reported as skipped (with reason) for derivative orders above one

### Bug fixes
- Fixed compare_derivatives high-precision method: it called nonexistent mpmath.ldiff and therefore ALWAYS failed; now uses mpmath.diff on a lambdified callable under mpmath.workdps(50)
- Fixed numpy scalar leakage (np.float64/np.bool_) into JSON-facing result envelopes in verify_numerical_result, compare_root_methods, compare_optimizers, and compare_derivatives; discrepancies and agreement flags are now plain Python floats/bools

---

## Version 0.5.6 — compare_distributions MCP Tool (Section 11)

- Version bumped to 0.5.6 (aligning __init__.py, pyproject.toml with CHANGELOG)
- 1 new MCP tool (314 total)

### New MCP tools

**Statistics (1 new)**
- **compare_distributions** — Fit and compare candidate probability distributions to observed data via maximum likelihood; ranks by AIC, BIC, log-likelihood, and Kolmogorov-Smirnov goodness-of-fit without declaring a single winner without context (Section 11)

### Bug fixes
- Repaired broken `statistics.py` where an in-progress edit had destroyed the `StatisticsTool.paired_t_test` method header with a misplaced duplicate `compare_distributions` definition
- Updated stale total tool count assertion in tests from 294 to 314

---

## Version 0.5.5 — Sections 7, 9, 26 Completion

- Version bumped to 0.5.5 (aligning __init__.py, pyproject.toml with CHANGELOG)
- 4 new MCP tools (294 total)

### New MCP tools

**Linear Algebra (1 new)**
- **schur_decomposition** — Schur decomposition A = Z T Z^H for square matrices (Section 9)

**Numerical Analysis (1 new)**
- **root_sensitivity** — Analyze how roots shift under small function perturbations, reports analytical sensitivity ≈ -1/f'(x*) (Section 7)

**Optimization (2 new)**
- **integer_programming** — Solve all-integer linear programs via scipy.optimize.milp (Section 26)
- **mixed_integer_programming** — Solve mixed-integer linear programs with selective integrality constraints (Section 26)

### Bug fixes
- Fixed version mismatch between __init__.py (0.5.3) and CHANGELOG (0.5.4)
- Updated tool count assertion in tests from 290 to 294

---

## Version 0.5.4 — Phase 1 Complete: Full Existing Capability Exposure

- Version bumped to 0.5.4

### New MCP tools (72 new tools, 290 total)

**Combinatorics (11 new)**
- **bell** — Bell numbers (total partitions of a set)
- **catalan** — Catalan numbers
- **compositions** — compositions of an integer
- **combinations_with_replacement** — combinations allowing repeated elements
- **derangements** — permutations with no fixed points (subfactorials)
- **integer_partition_number** — number of ways to partition an integer
- **multinomial** — multinomial coefficient
- **multinomial_from_total** — multinomial coefficient from total count
- **occupancy_count** — count of ways to distribute objects into boxes
- **stirling_first_kind** — (unsigned) Stirling numbers of the first kind
- **stirling_second_kind** — Stirling numbers of the second kind

**Geometry (11 new)**
- **angle** — angle between two vectors (MCP-compatible, uses list[float])
- **vector** — compute vector from point_a to point_b
- **norm** — vector norm/magnitude
- **midpoint** — midpoint between two points
- **dot_product** — dot product of two vectors
- **cross_product** — cross product of two 3D vectors
- **polygon_area** — area of a polygon from vertices
- **polygon_centroid** — centroid of a polygon
- **sphere_distance** — great-circle distance on a sphere
- **line_intersection** — intersection of two lines in n-D
- **project_point_onto_line** — orthogonal projection of a point onto a line

**Equations (5 new)**
- **check_solution** — verify if a value satisfies an equation
- **solve_numeric** — numeric root finding for an equation with initial guess
- **solve_polynomial** — find all roots of a polynomial
- **solve_system** — solve a system of equations
- **solve_inequality** — solve a symbolic inequality

**Logic (9 new)**
- **entails** — check if premises entail a conclusion
- **equivalent** — check if two expressions are logically equivalent
- **evaluate** — evaluate a logical expression with a variable assignment
- **find_model** — find a satisfying assignment (model) for an expression
- **is_contradiction** — check if an expression is always false
- **is_tautology** — check if an expression is always true
- **normalize** — normalize a logical expression (MCP-compatible, str only)
- **satisfiable_with** — check satisfiability under constraints
- **truth_table** — generate a full truth table for an expression

**Number Theory (11 new)**
- **binomial_coefficient** — binomial coefficient C(n,k)
- **divisors** — all divisors of an integer
- **extended_gcd** — extended Euclidean algorithm (returns gcd, x, y)
- **integer_roots** — find integer roots of a polynomial
- **jacobi_symbol** — Jacobi symbol (a|n)
- **legendre_symbol** — Legendre symbol (a|p)
- **mobius** — Möbius function μ(n)
- **modular_inverse** — modular multiplicative inverse
- **next_prime** — smallest prime greater than n
- **previous_prime** — largest prime less than n
- **totient** — Euler's totient function φ(n)

**Simulation (9 new)**
- **branching_process** — simulate a Galton-Watson branching process
- **estimate_probability** — estimate event probability via Monte Carlo
- **geometric_brownian_motion** — simulate a GBM path
- **markov_chain** — simulate a discrete-time Markov chain
- **random_walk** — simulate a single random walk
- **random_walk_ensemble** — simulate ensemble of random walks
- **simulate_ode_euler** — simulate ODE using Euler's method (MCP-compatible)
- **simulate_ode_rk4** — simulate ODE using RK4 method (MCP-compatible)
- **simulation_compare_ode_methods** — compare Euler vs RK4 on same ODE (MCP-compatible)

**Statistics (5 new)**
- **median** — median of a dataset (MCP-compatible)
- **mode** — mode(s) of a dataset (MCP-compatible)
- **percentile** — compute a specific percentile (MCP-compatible)
- **quantile** — compute a quantile (MCP-compatible)
- **statistics_covariance** — sample covariance of two datasets

**Numerical Analysis (3 new)**
- **numerical_residual** — compute residual f(x) - expected at a point (MCP-compatible)
- **numerical_derivative_convergence** — analyze convergence of finite-difference derivatives at multiple step sizes (MCP-compatible)
- **numerical_compare_integration_methods** — compare trapezoidal, Simpson's, adaptive, and Gaussian quadrature on same integrand (MCP-compatible)

### Additional changes
- Added standalone wrapper functions to combinatorics, geometry, equations, logic, number_theory, simulation, statistics, and numerical_analysis modules
- Created MCP-compatible wrappers in `mcp_wrappers.py` for 8 tools that use `Sequence[float]` (converted to `list[float]` for JSON Schema compatibility)
- Updated `tools/__init__.py` imports and `__all__` for all new functions
- Updated `server/app.py` imports and MCP registrations for all 72 new tools
- Updated tool count assertion from 218 to 290
- All 920 tests pass

---

## Version 0.5.3 — Discrete Mathematics: Growth Rate Comparison

- Version bumped to 0.5.3

### New MCP tools (1 new tool, 218 total)

**Sequences & Series (1 new)**
- **compare_growth_rates** — compare asymptotic growth rates of multiple expressions using limit comparisons. Returns ordering (slowest to fastest), pairwise limit comparisons, and growth class classification for each expression (O(1), O(log n), O(sqrt(n)), O(n), O(n log n), O(n^2), O(n^3), O(2^n), O(n!)).

### Additional changes
- Registered `compare_growth_rates` in `server/app.py` with LLM-oriented parameter descriptions
- Updated tool count assertion from 217 to 218
- Added `compare_growth_rates` to sequences_series tool registration test
- All 920 tests pass

---

## Version 0.5.2 — Phase 15 PDE Support

- Version bumped to 0.5.2

### New MCP tools (4 new tools, 217 total)

**PDE Solver (4 new)**
- **solve_heat_equation** — 1D heat equation solver with FTCS explicit and Crank-Nicolson methods, Fourier number stability analysis, and convergence diagnostics
- **solve_wave_equation** — 1D wave equation solver with central difference (Verlet) method, CFL number analysis
- **solve_laplace_equation** — 2D Laplace equation solver with Jacobi, Gauss-Seidel, and SOR methods, convergence history
- **solve_poisson_equation** — 2D Poisson equation solver with Jacobi, Gauss-Seidel, and SOR methods, arbitrary source term support

### Additional changes
- Dirichlet and Neumann boundary condition support for all PDE solvers
- Stability analysis (Fourier number, CFL) with warnings for unstable configurations
- Convergence diagnostics (iteration count, residual L2 norm, convergence history)
- Fixed infinite recursion bug in heat convergence check
- Added 33 PDE unit tests (all passing)
- Updated tool count assertion from 213 to 217
- All 920 tests pass

---

## Version 0.5.1 — Bug Fixes & Missing Registrations

- Version bumped to 0.5.1

### Bug fixes
- **symbolic_solve** registered as MCP tool (was exported in `__init__.py` but never registered in app.py)
- **mcp_monte_carlo_mean** added to `__all__` in `__init__.py` (was imported but missing from public exports)
- Updated tool count assertion test from 212 to 213

### Summary
- 213 MCP tools total (was 212)

---

## Version 0.5.0 — Phase 14 Dynamical Systems & Phase 16 Transforms

- Version bumped to 0.5.0 in `pyproject.toml` and `__init__.py`

### New MCP tools (20 new tools, 212 total)

**Dynamical Systems (8 new)**
- **find_equilibria** — find equilibrium points of autonomous ODE systems
- **jacobian_at_equilibrium** — compute Jacobian matrix at an equilibrium point
- **linearize_system** — linearize an ODE system around an equilibrium
- **stability_of_equilibrium** — classify local stability via eigenvalue analysis
- **nullclines** — compute nullclines of a 2D ODE system
- **phase_portrait** — compute numerical trajectories for multiple initial conditions
- **lyapunov_exponent** — estimate maximal Lyapunov exponent (chaos detection)
- **bifurcation_analysis** — parameter-sweep bifurcation analysis with stability classification

**Transforms (6 new)**
- **fourier_transform** — continuous Fourier transform F(ω) = ∫ f(t) e^{-iωt} dt
- **inverse_fourier_transform** — inverse Fourier transform
- **laplace_transform** — unilateral Laplace transform F(s) = ∫₀^∞ f(t) e^{-st} dt
- **inverse_laplace_transform** — inverse Laplace transform via Bromwich contour
- **z_transform** — Z-transform of discrete-time sequences
- **inverse_z_transform** — inverse Z-transform

### Additional changes
- Fixed broken MCP registrations for find_all_roots, bracket_root, verify_root (Callable params silently failed)
- Added linear_program, convergence_analysis to MCP tool registry
- Added non-parametric statistics: mann_whitney, wilcoxon, fisher_exact_test, cohens_d, durbin_watson
- Added regression_diagnostics with full OLS diagnostics (coefficients, SEs, p-values, R², VIF, etc.)
- Fixed stray duplicate import block in app.py
- Cleaned up __all__ in tools/__init__.py (removed unimportable Tool class names)
- All 886 tests pass

## Version 0.4.0 — Comprehensive correctness tests and bug fixes

### Correctness tests
- Added 132 comprehensive correctness tests for all 24 new MCP tools across 24 test classes
- Tests verify mathematical correctness, not just absence of errors
- Covers: linear algebra (40 tests), statistics (25 tests), probability distributions (36 tests), numerical analysis (17 tests), complex analysis (9 tests), optimization (5 tests), tensor (7 tests)

### Bug fixes
- Fixed `contour_integral` and `analyticity_check` using wrong key `"location"` instead of `"point"` when reading singularities from `find_singularities`
- Fixed `analyticity_check` looking up `"type"` instead of `"classification"` from `classify_singularity` results
- Fixed `optimization_diagnostics` not passing warnings list to result envelope
- Version bumped to 0.4.0 in `pyproject.toml` and `__init__.py`
- All 886 tests pass (754 existing + 132 new correctness tests)

## Add 24 MCP tools: linear algebra, statistics, probability distributions, numerical analysis, complex analysis, optimization, and tensor operations

### New tools

**Linear Algebra (9 new)**
- **matrix_add** — element-wise matrix addition
- **matrix_subtract** — element-wise matrix subtraction
- **matrix_power** — raise a square matrix to an integer power
- **lu_decomposition** — LU decomposition of a square matrix
- **qr_decomposition** — QR decomposition of a matrix
- **svd_decomposition** — Singular Value Decomposition of a matrix
- **cholesky_decomposition** — Cholesky decomposition of a symmetric positive-definite matrix
- **is_positive_definite** — check if a matrix is positive definite
- **is_orthogonal** — check if a matrix is orthogonal

**Statistics (4 new)**
- **paired_t_test** — paired-sample t-test for dependent observations
- **anova** — one-way ANOVA for comparing group means
- **chi_square_test** — chi-squared goodness-of-fit test
- **correlation_test** — correlation hypothesis test (Pearson, Spearman, Kendall)

**Probability Distribution API (7 new)**
- **distribution_pdf** — evaluate PDF/PMF of a named distribution
- **distribution_cdf** — evaluate CDF of a named distribution
- **distribution_quantile** — evaluate quantile (inverse CDF) of a named distribution
- **distribution_mean** — compute mean of a named distribution
- **distribution_variance** — compute variance of a named distribution
- **distribution_entropy** — compute differential entropy of a named distribution
- **distribution_sample** — draw reproducible random samples from a named distribution

**Numerical Analysis (3 new)**
- **find_all_roots** — find all roots of a scalar function in an interval via sign-change scanning
- **bracket_root** — find intervals that bracket sign changes
- **verify_root** — verify a candidate root by evaluating residuals and conditioning

**Complex Analysis (2 new)**
- **contour_integral** — compute contour integral using residue theorem
- **analyticity_check** — check if a function is analytic in a region

**Optimization (1 new)**
- **optimization_diagnostics** — extract convergence diagnostics from optimization results

**Tensor (1 new)**
- **tensor_trace** — compute trace of a square matrix/tensor

### Implementation details
- All new functions added to their respective tool classes with full structured results
- All exported via `tools/__init__.py`
- All registered in `server/app.py` with LLM-oriented parameter descriptions
- Extended distribution support: chi_squared, student_t, f, geometric, negative_binomial, lognormal, weibull
- Tool count: 163 → 187. All 754 tests pass.

## Update documentation to reflect 163 MCP tools

### Changes
- Updated `docs/tools.md` to document all 163 registered MCP tools across all domains
- Added sections for new tool categories: Graph Theory, Sequences & Series, Complex Analysis, Tensors, Algebraic Numbers, Domain Analysis, Reasoning & Verification
- Updated MCP Wrappers section with all 15 wrapper functions (was 6)
- Updated module-level tool API listing with all new exports
- Fixed `mcp_wrappers/` directory reference to `mcp_wrappers.py` file
- Tool count: 138 documented → 163 documented (matches actual registration)

## Add regression, polynomial regression, and distribution fitting tools

### New tools
- **linear_regression** — OLS linear regression with full diagnostics (coefficients, standard errors, p-values, R-squared, AIC, BIC, F-statistic)
- **polynomial_regression** — polynomial regression of arbitrary degree with diagnostics
- **fit_distribution** — fit candidate probability distributions (normal, exponential, gamma, lognormal, beta, uniform) via MLE, ranked by AIC/BIC

### Implementation details
- `linear_regression` and `polynomial_regression` wrap `StatisticsEngine.linear_regression`
- `fit_distribution` uses `scipy.stats.<dist>.fit()` for MLE
- All registered in `server/app.py` with descriptions
- Tool count: 160 → 163. All 754 tests pass.

## Add 7 reasoning and verification MCP tools

### New tools
- **verify_numerical_result** — verify a numerical result using symbolic, numerical, and high-precision methods
- **proof_evidence** — gather structured evidence for a mathematical claim using independent verification stages
- **compare_root_methods** — compare Newton, secant, Brent, and bisection on the same equation
- **compare_optimizers** — compare Nelder-Mead, BFGS, Powell, L-BFGS-B on the same objective
- **compare_derivatives** — compare symbolic, numerical, and high-precision derivatives
- **compare_ode_methods** — compare ODE numerical methods (RK45, DOP853, etc.) on the same IVP
- **find_counterexample** — search for a counterexample where a predicate is false

### Implementation details
- New `ReasoningTool` class in `src/numerawis/tools/reasoning.py`
- MCP wrappers for ODE method comparison and counterexample search
- All tools registered in `server/app.py` with LLM-oriented descriptions
- Tool count: 153 → 160. All 754 tests pass.

## Add 15 new MCP tools: domain analysis, statistics, linear algebra, and numerical verification

### New tools
- **domain_analysis** — analyze real-valued domain restrictions (division by zero, square roots of negatives, logarithm domains, inverse trig domains, fractional powers, singularities)
- **matrix_norm** — compute matrix norms (Frobenius, 1, 2, infinity, nuclear)
- **matrix_condition** — compute condition number with ill-conditioning diagnostics
- **confidence_interval_mean** — Student-t confidence interval for population mean
- **statistics_entropy** — Shannon entropy of a discrete probability distribution
- **independent_t_test** — two-sample independent t-test (Welch or Student)
- **kurtosis** — Fisher/Pearson kurtosis of a dataset
- **normality_test** — Shapiro-Wilk normality test
- **one_sample_t_test** — one-sample t-test against a population mean
- **skewness** — skewness of a dataset
- **spearman_correlation** — Spearman rank-order correlation
- **standard_deviation** — sample or population standard deviation
- **z_scores** — standardize observations into z-scores
- **derivative_convergence** — convergence analysis of numerical derivatives via step-size refinement
- **compare_integration_methods** — compare trapezoidal, Simpson's, adaptive quadrature, and Gaussian quadrature on the same integrand

### Implementation details
- New `DomainAnalysisTool` in `src/numerawis/tools/domain.py` with recursive expression-tree walking
- New `matrix_norm` and `matrix_condition` methods on `LinearAlgebraTool`
- New statistics methods on `StatisticsTool` (skewness, kurtosis, entropy, z-scores, confidence intervals, t-tests, normality, Spearman)
- MCP wrappers in `mcp_wrappers.py` for `derivative_convergence` and `compare_integration_methods`
- All tools registered in `server/app.py` with LLM-oriented descriptions
- All 754 existing tests pass; tool count increased from 138 to 153

## Ignore local agent configuration directories

- Ignore project-local Claude, Codex, and Cursor directories generated by agent tooling.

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

## Phase 4 — Discrete and Advanced Mathematics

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
  totient function, and Möbius function.
- Register all 43 new Phase 4 tools with the MCP server, each with
  comprehensive parameter descriptions so LLMs understand the mathematical
  operations and their inputs.
- Total MCP tools exposed: 90 → 133.
- Add registration tests for all new Phase 4 tool categories.
- All 716 tests pass.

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
  - `^` → `**` for exponentiation
  - `abs()` → `Abs()` for absolute value
  - `log()` → `ln()` for SymPy natural logarithm
  - `e` → `E` (Euler's number) in mathematical exponent contexts (e.g.
    `e^(i*pi)`)
  - `i` → `I` (imaginary unit) in contexts like `i*pi` and `pi*i`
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

## Version 0.2.0

- Add comprehensive behavioral tests for all newly exposed MCP tools (30 tests).
- Add missing methods to SympyEngine: cancel, apart, together, symbols,
  to_latex, matrix operations (determinant, inverse, eigenvalues, etc.),
  coerce_symbol, coerce_value, binomial_pmf.
- Fix SympyEngine.simplify to accept numeric inputs (int/float).
- Add monte_carlo_mean MCP wrapper.
- Total MCP tools: 90.
- Total tests: 711 (all passing).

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

## Version 0.1.0 — Initial release

- Initial release of the Numerawis mathematical MCP server.
