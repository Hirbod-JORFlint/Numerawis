# Graph Report - Numerawis  (2026-08-15)

## Corpus Check
- 111 files · ~114,158 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 3672 nodes · 6857 edges · 119 communities (108 shown, 11 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 319 edges (avg confidence: 0.55)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Validation Utilities
- SymPy Symbolic Engine
- Mpmath Precision Engine
- Counterexample Searcher
- SciPy Numerical Engine
- Numerical Analysis Tools
- Statistics Engine Internals
- Symbolic Verification
- Precision Verification
- Symbolic Tool Module
- Expression Parser
- SymPy Engine Tests
- Geometry Tools
- Numerical Verification
- Example Programs
- Arithmetic Tool Module
- Consistency Analysis
- Matplotlib Engine Tests
- Statistics Engine Tests
- Z3 Engine Tests
- Parsed Expression Model
- Z3 Constraint Engine
- Computation Result Model
- Probability Tools
- Verification Orchestrator
- Visualization Tools
- Mpmath Engine Tests
- MCP Server Application
- Tool Registry
- Logging Utilities
- Equation Models
- Matplotlib Engine
- Calculus Tools
- Verification Result Models
- Combinatorics Tools
- Number Theory Tools
- Statistics Tools
- Optimization Tools
- Linear Algebra Tools
- Random Utilities
- Verification Models
- Logic Tools
- NumPy Engine Tests
- SciPy Engine Tests
- Verification Tool Tests
- Changelog
- Equation Tool Tests
- Probability Tool Tests
- Tool Call Integration
- Combinatorics Tool Tests
- Differential Equation Tool Tests
- Geometry Tool Tests
- Logic Tool Tests
- Number Theory Tool Tests
- Numerical Analysis Tool Tests
- Optimization Tool Tests
- Simulation Tool Tests
- Statistics Tool Tests
- Visualization Tool Tests
- Error Model
- NumPy Engine
- Arithmetic Tool Tests
- Logic Expression Parser
- Tool Module Structure Tests
- Computation Errors
- Server Errors
- Verification Component Tests
- Verification Pipeline Tests
- Calculus Tool Tests
- CLI Entry Point
- Equation Tool Module
- Development Design Principles
- Symbolic Tool Tests
- LaTeX Parsing
- Execution Runner
- Example Tests
- LaTeX Parser Tests
- Architecture Documentation
- MCP Server Tests
- Subprocess Sandbox
- Expression Models
- Verification Tool Module
- Serialization Tests
- Serialization Utilities
- Tool Design Documentation
- Expression Substitution Helpers
- Normalization Tests
- Error Handling Documentation
- Execution Limits
- Logic Tokenizer
- Counterexample Evidence
- Deserialization Tests
- Limit Validation
- Verification Documentation
- Logic Module API
- Logic Assignment Evaluation
- Serialization Error Tests
- Counterexample Example
- Execution Subsystem
- Numerical Check Evidence
- Validation Number Tests
- Utility Layer Docs
- Reproducibility Docs
- Verification Report Model
- Server Test Doubles
- Serialization Dataclass Tests
- Configuration Docs
- Registry Attachment
- Testing Philosophy Docs
- Package Root
- Date Serialization Tests
- Datetime Serialization Tests
- NumPy Scalar Tests
- NumPy Array Tests
- Set Serialization Tests
- Changelog Entry
- Anti-Pattern Docs
- Numerical Stability Docs

## God Nodes (most connected - your core abstractions)
1. `ModelValidationError` - 286 edges
2. `SympyEngine` - 92 edges
3. `ValidationError` - 69 edges
4. `ToolRegistry` - 42 edges
5. `StatisticsEngine` - 39 edges
6. `parse_expression()` - 37 edges
7. `NumericalAnalysisTools` - 36 edges
8. `ParsedExpression` - 35 edges
9. `SymbolicVerifier` - 31 edges
10. `CounterexampleSearcher` - 30 edges

## Surprising Connections (you probably didn't know these)
- `Verification Pipeline` --semantically_similar_to--> `Multi-Engine Operations`  [INFERRED] [semantically similar]
  README.md → docs/tools.md
- `Mathematical Operations over Backend APIs (Design Principle 1)` --semantically_similar_to--> `Tool/Engine Abstraction`  [INFERRED] [semantically similar]
  README.md → docs/tools.md
- `Independent Verification Principle` --semantically_similar_to--> `Independent Verification for Claims`  [INFERRED] [semantically similar]
  README.md → docs/tools.md
- `Reproducibility Principle` --semantically_similar_to--> `Tool Reproducibility`  [INFERRED] [semantically similar]
  README.md → docs/tools.md
- `main()` --uses--> `SympyEngine`  [INFERRED]
  examples/numerical_verification.py → src/numerawis/engines/sympy.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Numerawis Layered Architecture** — docs_architecture_server, docs_architecture_tool_layer, docs_architecture_engine_layer, docs_architecture_verification_layer, docs_architecture_execution_layer, docs_architecture_models, docs_architecture_parsing, docs_architecture_utils [EXTRACTED 1.00]
- **Independent Verification Pipeline** — docs_verification_orchestrator, docs_verification_symbolic_check, docs_verification_numerical_check, docs_verification_precision_check, docs_verification_counterexample_search, docs_verification_consistency_check [EXTRACTED 1.00]
- **Verification Pipeline Flow** — docs_tools_verify_claim, readme_verification_pipeline, readme_counterexample_search, readme_precision_sweep, readme_verification_outcomes [EXTRACTED 1.00]
- **Tool-to-Engine-to-Result Pipeline** — docs_tools_tool_layer, docs_tools_engine_layer, docs_tools_structured_results, docs_tools_tool_engine_abstraction [INFERRED 0.85]
- **Stochastic Tool Reproducibility Cluster** — docs_tools_reproducibility, docs_tools_probability, docs_tools_simulation, readme_centralized_random_state_utils [INFERRED 0.85]

## Communities (119 total, 11 thin omitted)

### Community 0 - "Validation Utilities"
Cohesion: 0.03
Nodes (122): Collection, Real, Raised when parsed or structured input fails validation., ValidationError, General-purpose utility functions for Numerawis. The utilities package provides…, Any, Reusable validation utilities for Numerawis. The validation layer centralizes…, Validate a non-empty string after whitespace normalization. (+114 more)

### Community 1 - "SymPy Symbolic Engine"
Cohesion: 0.04
Nodes (74): Any, Basic, Symbol, Factor a symbolic expression. Parameters ---------- expression: Textual or…, Differentiate an expression. Parameters ---------- expression: Expression to…, Integrate an expression. Parameters ---------- expression: Expression to…, Substitute values into a symbolic expression. Parameters ---------- expression:…, Backend adapter for SymPy symbolic computation. The engine exposes mathematical… (+66 more)

### Community 2 - "Mpmath Precision Engine"
Cohesion: 0.06
Nodes (46): mpc, MpmathEngine, Any, mpf, Convert a value to an arbitrary-precision real. Parameters ---------- value:…, Compute the exponential at arbitrary precision., Backend adapter for arbitrary-precision numerical computation., Compute the natural logarithm at arbitrary precision. (+38 more)

### Community 3 - "Counterexample Searcher"
Cohesion: 0.05
Nodes (54): Point, Predicate, Sampler, Shrinker, _cartesian_product(), _complexity(), Counterexample, CounterexampleSearcher (+46 more)

### Community 4 - "SciPy Numerical Engine"
Cohesion: 0.05
Nodes (44): ArrayLike, EventFunction, Any, ndarray, Objective, ODEFunction, Perform global optimization using differential evolution., Solve a nonlinear least-squares problem. (+36 more)

### Community 5 - "Numerical Analysis Tools"
Cohesion: 0.06
Nodes (46): ScalarFunction, condition_number(), convergence_analysis(), differentiate(), find_root(), integrate(), interpolate(), NumericalAnalysisTools (+38 more)

### Community 6 - "Statistics Engine Internals"
Cohesion: 0.06
Nodes (36): Any, ndarray, Compute the Durbin-Watson statistic. The statistic is $$DW =…, Compute the Jarque-Bera normality diagnostic., Convert input to a validated one-dimensional float array., Convert input to a validated two-dimensional array., Convert predictor data into a two-dimensional design matrix., Convert mapping data into a pandas DataFrame. Pandas is imported lazily because… (+28 more)

### Community 7 - "Symbolic Verification"
Cohesion: 0.08
Nodes (43): Equality, Initialize the verification orchestrator., compare_expressions(), normalize(), Any, Basic, Symbol, Convert a symbolic result into the common Numerawis schema. (+35 more)

### Community 8 - "Precision Verification"
Cohesion: 0.07
Nodes (38): PrecisionCallable, compare_values(), PrecisionLevelResult, PrecisionVerificationResult, PrecisionVerifier, Any, mpf, Arbitrary-precision verification utilities for Numerawis. This module provides… (+30 more)

### Community 9 - "Symbolic Tool Module"
Cohesion: 0.06
Nodes (42): differentiate(), expand(), factor(), get_symbolic_tool(), integrate(), limit(), Any, Combine rational terms into a common denominator. (+34 more)

### Community 10 - "Expression Parser"
Cohesion: 0.05
Nodes (55): Parse a mathematical expression. Parameters ---------- expression: Mathematical…, _build_symbol_table(), extract_symbols(), parse_expression(), parse_symbol(), Any, Symbol, Safe textual mathematical expression parser. This module converts mathematical… (+47 more)

### Community 11 - "SymPy Engine Tests"
Cohesion: 0.04
Nodes (56): engine(), fixture, Behavioral tests for the Numerawis SymPy engine. These tests target the public…, Derivative order must be positive., Indefinite integration should return an antiderivative., Definite integration should evaluate between both supplied bounds., Exactly one integration bound should be rejected., Substitution should replace symbolic variables with supplied values. (+48 more)

### Community 12 - "Geometry Tools"
Cohesion: 0.08
Nodes (33): ModelValidationError, Raised when a Numerawis model fails validation. This error is used by parsing,…, GeometryTool, _isfinite(), Any, radians(), High-level Euclidean geometry operations for Numerawis., Convert degrees to radians without importing an additional package. (+25 more)

### Community 13 - "Numerical Verification"
Cohesion: 0.08
Nodes (36): NumericExpression, compare(), find_counterexample(), NumericalVerificationResult, NumericalVerifier, Any, ndarray, Numerical verification utilities for Numerawis. This module provides… (+28 more)

### Community 14 - "Example Programs"
Cohesion: 0.05
Nodes (34): main(), Demonstrate independent numerical verification with Numerawis. The example…, Run a numerical verification demonstration., main(), Solve a mathematical equation and independently verify its solutions. This…, Solve and verify a quadratic equation., main(), Demonstrate symbolic reasoning with Numerawis. This example shows a small… (+26 more)

### Community 15 - "Arithmetic Tool Module"
Cohesion: 0.07
Nodes (35): main(), Basic Numerawis calculation example. This example demonstrates the intended…, Run a small collection of basic arithmetic calculations., Register the currently implemented public mathematical tools., add(), ArithmeticTool, calculate(), divide() (+27 more)

### Community 16 - "Consistency Analysis"
Cohesion: 0.06
Nodes (34): analyze_consistency(), compare_verification_results(), ConsistencyAnalyzer, ConsistencyResult, _normalize_state(), Any, Consistency analysis for independent mathematical verification methods. This…, Return whether the evidence refutes the claim. (+26 more)

### Community 17 - "Matplotlib Engine Tests"
Cohesion: 0.06
Nodes (50): _engine_classes(), _module(), _public_methods(), _public_module_callables(), ModuleType, Unit tests for the Numerawis Matplotlib engine adapter. The completed…, Public Matplotlib engine classes should be documented., Public methods exposed by engine classes should be callable. (+42 more)

### Community 18 - "Statistics Engine Tests"
Cohesion: 0.06
Nodes (50): _engine_classes(), _module(), _public_methods(), _public_module_callables(), ModuleType, Unit tests for the Numerawis statistics engine adapter. The completed…, Public statistics engine classes should be documented., Public methods exposed by engine classes should be callable. (+42 more)

### Community 19 - "Z3 Engine Tests"
Cohesion: 0.06
Nodes (50): _engine_classes(), _module(), _public_methods(), _public_module_callables(), ModuleType, Unit tests for the Numerawis Z3 engine adapter. The completed Z3 engine is…, Public Z3 engine classes should be documented., Public methods exposed by engine classes should be callable. (+42 more)

### Community 20 - "Parsed Expression Model"
Cohesion: 0.07
Nodes (41): NormalizationLevel, ParsedExpression, Return the original source expression., Return the canonical textual representation., Return whether the expression is Boolean-valued., Return the normalized expression., Canonical parsed mathematical expression. Parameters ---------- source:…, Validate the expression model. (+33 more)

### Community 21 - "Z3 Constraint Engine"
Cohesion: 0.07
Nodes (29): ArithRef, BitVecRef, BoolRef, ExprRef, IntNumRef, ModelRef, Any, Determine whether a set of constraints is unsatisfiable. (+21 more)

### Community 22 - "Computation Result Model"
Cohesion: 0.06
Nodes (32): ComputationResult, _identity(), _normalize_string(), _normalize_strings(), Precision, Any, Enum, str (+24 more)

### Community 23 - "Probability Tools"
Cohesion: 0.09
Nodes (27): get_probability_tool(), ProbabilityTool, Any, Compute the mean of a binomial random variable. $$E[X]=np.$$, Compute binomial variance. $$\\operatorname{Var}(X)=np(1-p).$$, Compute the expectation of a discrete variable., Compute the variance of a discrete variable., Reasoning-oriented interface for symbolic probability. (+19 more)

### Community 24 - "Verification Orchestrator"
Cohesion: 0.08
Nodes (30): Any, High-level orchestration of Numerawis mathematical verification. This module…, Validate the verification request., Verify a mathematical claim using the configured pipeline., Check whether a stage explicitly reports verification., Check whether a stage explicitly reports refutation., Deduplicate strings while preserving order., Coordinate independent mathematical verification methods. Parameters ----------… (+22 more)

### Community 25 - "Visualization Tools"
Cohesion: 0.10
Nodes (33): compare_series(), plot_convergence(), plot_error(), plot_function(), plot_heatmap(), plot_histogram(), plot_lines(), plot_scatter() (+25 more)

### Community 26 - "Mpmath Engine Tests"
Cohesion: 0.07
Nodes (44): _engine_classes(), _module(), _public_methods(), _public_module_callables(), ModuleType, Unit tests for the Numerawis mpmath engine adapter. The concrete mpmath engine…, Public methods defined by engine classes should be callable., Public engine methods should expose inspectable signatures. (+36 more)

### Community 27 - "MCP Server Application"
Cohesion: 0.07
Nodes (30): create_server(), get_server(), main(), NumerawisServer, Any, MCP application entry point for Numerawis. This module composes the Numerawis…, Register all currently registered tools with MCP., Register one internal registration with MCP. (+22 more)

### Community 28 - "Tool Registry"
Cohesion: 0.08
Nodes (39): Return registered tool names in registration order., Support ``name in registry`` syntax., Return the number of registered tools., Central registry for high-level Numerawis tools. Tools are registered under…, ToolRegistry, add_numbers(), multiply_numbers(), Unit tests for the Numerawis MCP tool registry. (+31 more)

### Community 29 - "Logging Utilities"
Cohesion: 0.07
Nodes (40): LogCaptureFixture, Logger, _coerce_level(), configure_logging(), get_logger(), Centralized logging utilities for Numerawis. The logging layer provides…, Change the Numerawis logger level., Convert a logging level name or integer into a level. (+32 more)

### Community 30 - "Equation Models"
Cohesion: 0.07
Nodes (30): Relational, Equation, equation_from_latex_parts(), equation_from_string(), EquationDomain, _find_relation(), Basic, Enum (+22 more)

### Community 31 - "Matplotlib Engine"
Cohesion: 0.10
Nodes (23): MatplotlibEngine, Any, ndarray, Path, Create or update a line plot., Plot multiple line series on shared axes. Each series must contain ``x`` and…, Create or update a scatter plot., Backend adapter for deterministic server-side plotting. The engine provides a… (+15 more)

### Community 32 - "Calculus Tools"
Cohesion: 0.10
Nodes (27): CalculusTool, differentiate(), get_calculus_tool(), integrate(), limit(), Any, High-level calculus operations for Numerawis., Compute the symbolic Hessian matrix. (+19 more)

### Community 33 - "Verification Result Models"
Cohesion: 0.06
Nodes (27): inconclusive_result(), numerically_verified_result(), Any, Return a model-dump-compatible representation., Construct a verified result. Parameters ---------- claim: Mathematical claim…, Construct a refuted result., Construct an inconclusive result., Construct a numerically verified result. This verdict indicates that the… (+19 more)

### Community 34 - "Combinatorics Tools"
Cohesion: 0.11
Nodes (22): CombinatoricsTool, Any, High-level combinatorial operations for Numerawis., Count unordered selections from $n$ distinct objects. The binomial coefficient…, Reasoning-oriented interface for exact combinatorial computation. All counting…, Count multisets of size $r$ chosen from $n$ types. The count is…, Compute a multinomial coefficient. For non-negative counts $n_1,\\ldots,n_k$,…, Count derangements of $n$ distinct objects. The recurrence is $$!n =… (+14 more)

### Community 35 - "Number Theory Tools"
Cohesion: 0.11
Nodes (22): NumberTheoryTool, Any, Compute the least common multiple., Determine whether an integer is prime. A prime number is an integer $p > 1$…, Reasoning-oriented interface for elementary number theory. The tool provides…, Return the smallest prime strictly greater than ``n``., Return the largest prime strictly smaller than ``n``., Return the prime factorization of an integer. For nonzero $n$, $$|n| = \\prod_i… (+14 more)

### Community 36 - "Statistics Tools"
Cohesion: 0.10
Nodes (20): Any, Compute a percentile., Reasoning-oriented interface for descriptive and inferential statistics., Compute covariance between two variables., Compute Pearson correlation., Compute Spearman rank correlation., Standardize observations into z-scores., Compute a Student-t confidence interval for a mean. (+12 more)

### Community 37 - "Optimization Tools"
Cohesion: 0.09
Nodes (25): Residual, get_optimization_tool(), OptimizationTool, optimize(), Any, ndarray, Objective, High-level numerical optimization operations for Numerawis. (+17 more)

### Community 38 - "Linear Algebra Tools"
Cohesion: 0.09
Nodes (23): eigenvalues(), get_linear_algebra_tool(), LinearAlgebraTool, Any, Compute exact eigenvalues and eigenvector bases., Reasoning-oriented interface for exact linear algebra., Compute the exact rank of a matrix., Compute the trace of a square matrix. (+15 more)

### Community 39 - "Random Utilities"
Cohesion: 0.07
Nodes (37): _count_consumed_draws(), create_rng(), normalize_seed(), Any, random_seed_sequence(), Reproducible random-number utilities for Numerawis. The utilities use NumPy's…, Temporarily seed NumPy's global random state. The previous global random state…, Count random draws consumed since ``start_state``. The temporary stream is… (+29 more)

### Community 40 - "Verification Models"
Cohesion: 0.08
Nodes (29): CheckStatus, _coerce_enum(), Counterexample, _normalize_optional_string(), _normalize_strings(), PrecisionCheck, Enum, str (+21 more)

### Community 41 - "Logic Tools"
Cohesion: 0.12
Nodes (21): check_sat(), LogicTool, Any, Determine whether premises logically entail a conclusion. For premises…, Find an assignment satisfying every supplied constraint. This provides a…, Parse and return a canonical parenthesized representation. This operation…, Convert supported input into a parsed expression., Generate every Boolean assignment for the supplied atoms. (+13 more)

### Community 42 - "NumPy Engine Tests"
Cohesion: 0.08
Nodes (36): _engine_classes(), _module(), _public_callables(), ModuleType, Unit tests for the Numerawis NumPy engine adapter. The concrete NumPy engine…, Public engine methods should expose valid Python signatures., Engine classes should be constructible with their declared defaults. Classes…, The NumPy engine must not depend upward on the server layer. (+28 more)

### Community 43 - "SciPy Engine Tests"
Cohesion: 0.08
Nodes (36): _engine_classes(), _module(), _public_callables(), ModuleType, Unit tests for the Numerawis SciPy engine adapter. The concrete SciPy engine…, Public engine methods should expose valid Python signatures., Engine classes should instantiate when no arguments are required. Classes with…, The SciPy engine must not depend upward on the server layer. (+28 more)

### Community 44 - "Verification Tool Tests"
Cohesion: 0.08
Nodes (36): _module(), _public_callables(), ModuleType, Unit tests for the Numerawis verification tool layer. The verification tool is…, The public verification namespace should contain unique names., Verification tools should not depend upward on the server layer., Verification tools should not directly depend on MCP transport., Production verification tools should not depend on test modules. (+28 more)

### Community 45 - "Changelog"
Cohesion: 0.08
Nodes (35): v0.1.0 - Initial Release, Arithmetic Tool (arithmetic.py), calculate(), Calculus Tool (calculus.py), Combinatorics Tool (combinatorics.py), Differential Equations Tool (differential_equations.py), differentiate(), eigenvalues() (+27 more)

### Community 46 - "Equation Tool Tests"
Cohesion: 0.08
Nodes (34): mapping_type(), _module(), _public_callables(), ModuleType, Unit tests for the Numerawis equations tool layer. The equations implementation…, The equations namespace should not contain duplicate names., Equation tools should remain below the server layer., Equation tools should not directly depend on MCP transport. (+26 more)

### Community 47 - "Probability Tool Tests"
Cohesion: 0.08
Nodes (34): _module(), _public_callables(), ModuleType, Unit tests for the Numerawis probability tool layer. The probability…, The public probability namespace should contain unique names., Probability tools should not depend upward on the server layer., Probability tools should not directly depend on MCP transport., Probability tools should not own the verification pipeline. (+26 more)

### Community 48 - "Tool Call Integration"
Cohesion: 0.10
Nodes (29): add(), multiply(), Any, Integration tests for Numerawis tool registration and invocation. These tests…, A registered function should remain directly invocable., Multiple registered tools should retain independent behavior., Structured mathematical results should pass through unchanged., Tool descriptions should survive registration. (+21 more)

### Community 49 - "Combinatorics Tool Tests"
Cohesion: 0.09
Nodes (32): _module(), _public_callables(), ModuleType, Unit tests for the Numerawis combinatorics tool layer. The combinatorics…, Combinatorics tools should not depend upward on the server layer., Combinatorics tools should not directly depend on MCP transport., Combinatorics tools should not own verification orchestration., Production combinatorics tools should not depend on test code. (+24 more)

### Community 50 - "Differential Equation Tool Tests"
Cohesion: 0.09
Nodes (32): _module(), _public_callables(), ModuleType, Unit tests for the Numerawis differential-equations tool layer. The…, Differential-equations tools should not depend on the server layer., The tool module should not directly depend on MCP transport., The tool should not own verification orchestration., Production code should not depend on the test suite. (+24 more)

### Community 51 - "Geometry Tool Tests"
Cohesion: 0.09
Nodes (32): _module(), _public_callables(), ModuleType, Unit tests for the Numerawis geometry tool layer. The geometry implementation…, Geometry tools should not depend upward on the server layer., Geometry tools should not directly depend on MCP transport., Geometry tools should not own verification orchestration., Production geometry tools should not depend on test modules. (+24 more)

### Community 52 - "Logic Tool Tests"
Cohesion: 0.09
Nodes (32): _module(), _public_callables(), ModuleType, Unit tests for the Numerawis logic tool layer. The logic implementation is…, Logic tools should not depend upward on the server layer., Logic tools should not directly depend on MCP transport., Logic tools should not own verification orchestration., Production logic tools should not depend on test modules. (+24 more)

### Community 53 - "Number Theory Tool Tests"
Cohesion: 0.09
Nodes (32): _module(), _public_callables(), ModuleType, Unit tests for the Numerawis number-theory tool layer. The number-theory…, Number-theory tools should not depend upward on the server layer., Number-theory tools should not directly depend on MCP transport., Number-theory tools should not own verification orchestration., Production number-theory tools should not depend on test code. (+24 more)

### Community 54 - "Numerical Analysis Tool Tests"
Cohesion: 0.09
Nodes (32): _module(), _public_callables(), ModuleType, Unit tests for the Numerawis numerical-analysis tool layer. The numerical-…, Numerical-analysis tools should not depend on the server layer., The tool should not directly depend on MCP transport., Numerical-analysis tools should not own verification orchestration., Production numerical-analysis tools should not depend on tests. (+24 more)

### Community 55 - "Optimization Tool Tests"
Cohesion: 0.09
Nodes (32): _module(), _public_callables(), ModuleType, Unit tests for the Numerawis optimization tool layer. The optimization…, Optimization tools should not depend upward on the server layer., Optimization tools should not directly depend on MCP transport., Optimization tools should not own verification orchestration., Production optimization tools should not depend on test modules. (+24 more)

### Community 56 - "Simulation Tool Tests"
Cohesion: 0.09
Nodes (32): _module(), _public_callables(), ModuleType, Unit tests for the Numerawis simulation tool layer. The simulation…, Simulation tools should not depend upward on the server layer., Simulation tools should not directly depend on MCP transport., Simulation tools should not own verification orchestration., Production simulation tools should not depend on test modules. (+24 more)

### Community 57 - "Statistics Tool Tests"
Cohesion: 0.09
Nodes (32): _module(), _public_callables(), ModuleType, Unit tests for the Numerawis statistics tool layer. The statistics…, The public statistics namespace should contain unique names., Statistics tools should not depend upward on the server layer., Statistics tools should not directly depend on MCP transport., Statistics tools should not own verification orchestration. (+24 more)

### Community 58 - "Visualization Tool Tests"
Cohesion: 0.09
Nodes (32): _module(), _public_callables(), ModuleType, Unit tests for the Numerawis visualization tool layer. The visualization…, Visualization tools should not depend upward on the server layer., Visualization tools should not directly depend on MCP transport., Visualization tools should not own verification orchestration., Production visualization tools should not depend on test modules. (+24 more)

### Community 59 - "Error Model"
Cohesion: 0.08
Nodes (25): BaseException, _coerce_enum(), error_info_from_exception(), ErrorCode, ErrorInfo, ErrorSeverity, _normalize_optional_string(), _normalize_required_string() (+17 more)

### Community 60 - "NumPy Engine"
Cohesion: 0.11
Nodes (19): dtype, floating, NumpyEngine, Any, ndarray, Compute a vector or matrix norm. Parameters ---------- values: Input array.…, Backend adapter for NumPy numerical operations., Solve a linear system ``Ax = b``. Parameters ---------- matrix: Square… (+11 more)

### Community 61 - "Arithmetic Tool Tests"
Cohesion: 0.10
Nodes (30): _module(), _public_callables(), ModuleType, Unit tests for the Numerawis arithmetic tool layer. The arithmetic…, Arithmetic tools should remain below the server layer., Arithmetic tools should not directly depend on MCP transport., Individual arithmetic tools should not own verification orchestration., The arithmetic namespace should contain unique public names. (+22 more)

### Community 62 - "Logic Expression Parser"
Cohesion: 0.12
Nodes (17): LogicalExpression, LogicSyntaxError, _Parser, Return sorted unique atom names appearing in the expression., Return a canonical human-readable representation., Raised when a logical expression cannot be parsed., Recursive-descent parser for propositional logic., Parse the complete token stream. (+9 more)

### Community 63 - "Tool Module Structure Tests"
Cohesion: 0.10
Nodes (29): _load_tool_module(), _public_callables(), ModuleType, parametrize, Structural unit tests for the Numerawis mathematical tool layer. These tests…, Each tool module should provide module-level documentation., Each tool module should expose at least one public callable., Public tool symbols should have inspectable callable signatures. (+21 more)

### Community 64 - "Computation Errors"
Cohesion: 0.09
Nodes (26): BackendError, ComputationError, DomainError, InternalError, NumerawisError, NumericalError, Exception, Base exception for all expected Numerawis failures. Parameters ----------… (+18 more)

### Community 65 - "Server Errors"
Cohesion: 0.10
Nodes (25): error_to_dict(), NumerawisServerError, Any, Exception, Server-layer exceptions for Numerawis. The server package uses these exceptions…, Raised when a registered tool fails during invocation., Raised when a tool schema is invalid., Base exception for transport-level failures. (+17 more)

### Community 66 - "Verification Component Tests"
Cohesion: 0.07
Nodes (28): _import_component(), parametrize, Unit tests for Numerawis verification components. The tests intentionally use…, The deterministic reference case should have an exact expectation., A high-precision reference identity should remain numerically stable., The test fixture contains an explicit counterexample., Equivalent representations should produce the same value., The verification orchestrator must be available. (+20 more)

### Community 67 - "Verification Pipeline Tests"
Cohesion: 0.12
Nodes (25): CheckResult, counterexample_found(), numerical_pass(), precision_pass(), Any, Integration tests for the Numerawis verification pipeline. The tests model the…, Return a deterministic successful symbolic check., Return a deterministic successful numerical check. (+17 more)

### Community 68 - "Calculus Tool Tests"
Cohesion: 0.10
Nodes (27): _module(), _public_callables(), ModuleType, parametrize, Unit tests for the Numerawis calculus tool layer. The calculus tools are…, Calculus tools should remain below the MCP server layer., Calculus tools should not directly depend on MCP transport., The calculus module should not expose duplicate operation names. (+19 more)

### Community 69 - "CLI Entry Point"
Cohesion: 0.11
Nodes (21): ArgumentParser, build_parser(), main(), Command-line entry point for Numerawis., Build the Numerawis command-line argument parser. Returns -------…, Run the Numerawis command-line interface. Parameters ---------- argv: Optional…, Initialize the Numerawis server., load_config() (+13 more)

### Community 70 - "Equation Tool Module"
Cohesion: 0.15
Nodes (17): EquationTool, get_equation_tool(), Any, Solve a symbolic inequality., Reasoning-oriented interface for symbolic equation solving., Solve a polynomial equation for a specified variable. Parameters ----------…, Find a numerical root near an initial guess. Parameters ---------- equation:…, Initialize the equation tool. (+9 more)

### Community 71 - "Development Design Principles"
Cohesion: 0.11
Nodes (24): Engines Are Adapters, Engine Layer (Adapters), SympyEngine, Numerical Precision as Part of Computation, Dependency Philosophy, Public Exports Discipline, Assumptions and Warnings in Results, Engine Layer (+16 more)

### Community 72 - "Symbolic Tool Tests"
Cohesion: 0.12
Nodes (23): _module(), _public_callables(), ModuleType, parametrize, Unit tests for the Numerawis symbolic tool layer. The symbolic tools are…, Symbolic tools should remain below the server layer., Symbolic tools should not directly depend on MCP transport., Public symbolic operations should not expose duplicate signatures. (+15 more)

### Community 73 - "LaTeX Parsing"
Cohesion: 0.13
Nodes (22): latex_normalized_text(), latex_to_sympy(), latex_variables(), _normalize_latex_surface(), parse_latex_equation(), parse_latex_expression(), Basic, LaTeX mathematical expression parsing for Numerawis. This module converts LaTeX… (+14 more)

### Community 74 - "Execution Runner"
Cohesion: 0.12
Nodes (13): ExecutionResult, ExecutionRunner, Any, Execute Python source under the configured policy. Parameters ----------…, Execute a small Python expression and capture its representation. The…, Structured result of a Python execution., Validate source before passing it to the sandbox., Convert a sandbox result into a structured execution result. (+5 more)

### Community 75 - "Example Tests"
Cohesion: 0.12
Nodes (20): parametrize, Tests for the Numerawis example programs. The examples are intentionally…, Examples may use normal script-style ``main`` functions. The test deliberately…, The test suite should cover every required project example., The example registry should not contain duplicate modules., Each example should define its own entry point., Importing an example should not run its demonstration automatically., Every documented example should be importable. (+12 more)

### Community 76 - "LaTeX Parser Tests"
Cohesion: 0.14
Nodes (19): _find_parser(), _public_callables(), Any, parametrize, Unit tests for the Numerawis LaTeX parsing subsystem., Empty LaTeX input should not produce a mathematical expression., Return public callables exported by the LaTeX module., Locate the conventional public LaTeX parsing callable. (+11 more)

### Community 77 - "Architecture Documentation"
Cohesion: 0.11
Nodes (19): Contributing to Numerawis, Architectural Rules, Execution and Security Honesty, Numerawis Architecture, Dependency Direction Rule, Execution Layer, Layered Architecture, Execution Limits (+11 more)

### Community 78 - "MCP Server Tests"
Cohesion: 0.16
Nodes (15): calculate(), FakeMCPServer, Any, Integration tests for the Numerawis server composition layer., MCP registration must not alter the original callable., Minimal MCP-compatible server double for composition testing., The registry should retain deterministic registration order., Register a callable in the fake MCP server. (+7 more)

### Community 79 - "Subprocess Sandbox"
Cohesion: 0.17
Nodes (10): Popen, Execute Python source in an isolated subprocess. Parameters ---------- source:…, Communicate with a running process and enforce the timeout., Construct a minimal sanitized subprocess environment., Build a POSIX resource-limit callback when supported., Terminate a process and its descendants., Decode subprocess output robustly., Truncate combined output to the configured byte limit. (+2 more)

### Community 80 - "Expression Models"
Cohesion: 0.13
Nodes (12): expression_from_symbolic(), ExpressionMetadata, Any, Basic, Symbol, Canonical mathematical expression models used throughout Numerawis. The models…, Return free symbolic variables., Create a new expression after symbolic substitution. Parameters ----------… (+4 more)

### Community 81 - "Verification Tool Module"
Cohesion: 0.16
Nodes (12): get_verification_tool(), Any, High-level mathematical verification tools for Numerawis. This module provides…, Alias for :meth:`execute`., Return the internal/public tool schema., Verify a mathematical claim through a serializable interface. This is the…, Expose mathematical claim verification. Parameters ---------- orchestrator:…, Return the lazily initialized default verification tool. (+4 more)

### Community 82 - "Serialization Tests"
Cohesion: 0.12
Nodes (16): ExampleStatus, Enum, Unit tests for Numerawis JSON serialization utilities., Enum values should serialize through their underlying value., Path objects should become strings., Enumeration used to test enum serialization., The dumps helper should produce a JSON string., JSON-compatible primitive values should remain unchanged. (+8 more)

### Community 83 - "Serialization Utilities"
Cohesion: 0.23
Nodes (14): dumps(), Any, Serialization utilities for Numerawis. Numerawis tools may produce values…, Serialize a value into deterministic JSON. Parameters ---------- value: Value…, Serialize a floating-point value., Serialize a mapping using JSON-compatible string keys., Convert a Python value into a JSON-compatible representation. Parameters…, Try optional backend conversion without importing backends eagerly. (+6 more)

### Community 84 - "Tool Design Documentation"
Cohesion: 0.20
Nodes (14): check_sat(), Independent Verification for Claims, Logic Tool (logic.py), Multi-Engine Operations, Numerical Analysis Tool (numerical_analysis.py), verify_claim(), Z3 Engine, Counterexample Search (+6 more)

### Community 85 - "Expression Substitution Helpers"
Cohesion: 0.16
Nodes (9): _normalize_substitutions(), Any, Symbol, Return all free SymPy symbols occurring in the relation., Return whether a variable occurs in the relation. Parameters ----------…, Substitute values into both sides of the relation. Parameters ----------…, Return a serializable equation representation., Normalize substitution keys and values. (+1 more)

### Community 86 - "Normalization Tests"
Cohesion: 0.16
Nodes (13): _find_callable(), Unit tests for Numerawis expression normalization., Return the first public normalization callable that exists., The normalization module should be available., The normalization module should document its public purpose., Normalization should expose at least one public callable., Whitespace normalization should be deterministic when supported., Repeated normalization should produce the same representation. (+5 more)

### Community 87 - "Error Handling Documentation"
Cohesion: 0.17
Nodes (13): Error Classification, Verification Remains Independent, Error Handling Model, Models Layer, Parsing Layer, Server Layer (MCP Application), Structured Results, Mathematical Tool Layer (+5 more)

### Community 88 - "Execution Limits"
Cohesion: 0.17
Nodes (8): ExecutionLimits, Return limits suitable for trusted local execution. This does not disable the…, Return a copy with a different wall-clock timeout., Resource limits for one execution request. Parameters ----------…, Return conservative defaults for LLM-generated code., Path, Initialize a sandbox. Parameters ---------- limits: Resource policy for…, Return the configured resource policy.

### Community 89 - "Logic Tokenizer"
Cohesion: 0.15
Nodes (8): _Lexer, Internal lexical token., Lexer for propositional logical expressions., Convert an expression into lexical tokens., Initialize the error with a message., Return the current token., Parse a propositional logical expression. Supported operators include: -…, _Token

### Community 90 - "Counterexample Evidence"
Cohesion: 0.15
Nodes (8): CounterexampleCheck, Return whether the symbolic check passed., Return a serializable representation., Evidence produced by a counterexample-search procedure. Parameters ----------…, Evidence produced by symbolic verification. Parameters ---------- status:…, Return whether at least one counterexample was found., Return a serializable representation., SymbolicCheck

### Community 91 - "Deserialization Tests"
Cohesion: 0.17
Nodes (12): loads(), Deserialize a JSON document. Parameters ---------- payload: JSON text. Returns…, Serializable mappings should survive a dumps/loads round trip., Nested JSON-compatible data should round-trip without alteration., NumPy values should be accepted through JSON normalization., loads should decode a JSON object into a Python mapping., loads should decode JSON arrays into Python lists., test_dumps_accepts_numpy_values() (+4 more)

### Community 92 - "Limit Validation"
Cohesion: 0.24
Nodes (9): LimitValidationError, ValueError, Execution resource limits for Numerawis. This module defines immutable…, Validate a positive finite floating-point limit., Validate a positive integer limit., Raised when an execution limit is invalid., Validate all configured limits., _validate_positive_float() (+1 more)

### Community 93 - "Verification Documentation"
Cohesion: 0.31
Nodes (10): Evidence Levels, Consistency Checks (consistency.py), Counterexample Search (counterexamples.py), Formal Constraint Verification (Z3), Numerical Verification (numerical.py), Verification Orchestrator (orchestrator.py), Verification Outcomes (verified, refuted, inconclusive, numerically_verified), Precision Verification (precision.py) (+2 more)

### Community 94 - "Logic Module API"
Cohesion: 0.22
Nodes (9): get_logic_tool(), LogicOperator, Enum, str, Logical reasoning tools for Numerawis. This module provides high-level…, Return the lazily initialized default logic tool., Internal token-kind constants., Supported propositional logical operators. (+1 more)

### Community 95 - "Logic Assignment Evaluation"
Cohesion: 0.22
Nodes (6): LogicError, ValueError, Evaluate the expression under a Boolean assignment. Parameters ----------…, Validate and copy a Boolean assignment., Base exception for logical expression errors., Validate the expression node.

### Community 96 - "Serialization Error Tests"
Cohesion: 0.22
Nodes (9): Raised when an object cannot be serialized safely., SerializationError, Malformed JSON should produce the serialization error type., Unsupported objects should produce a useful serialization failure., Unsupported objects should not silently become arbitrary strings., test_dumps_rejects_unserializable_object(), test_loads_rejects_invalid_json(), test_to_jsonable_rejects_unsupported_object() (+1 more)

### Community 97 - "Counterexample Example"
Cohesion: 0.32
Nodes (7): CounterexampleResult, main(), Demonstrate counterexample-oriented verification with Numerawis. A…, Result of a finite counterexample search. Parameters ---------- found: Whether…, Search a finite candidate set for a failing input. Parameters ---------- claim:…, Run a finite counterexample-search demonstration., search_counterexample()

### Community 98 - "Execution Subsystem"
Cohesion: 0.36
Nodes (5): Execution subsystem for Numerawis. The execution package provides controlled…, High-level execution runner for Numerawis. The runner coordinates source…, Subprocess isolation and resource-control primitives. The sandbox layer creates…, Raw result produced by the subprocess layer. Parameters ---------- return_code:…, SandboxResult

### Community 99 - "Numerical Check Evidence"
Cohesion: 0.25
Nodes (5): NumericalCheck, Evidence produced by randomized or deterministic numerical testing. Parameters…, Return whether every executed numerical sample passed., Return the numerical pass rate., Return a serializable representation.

### Community 100 - "Validation Number Tests"
Cohesion: 0.29
Nodes (7): parametrize, Real numeric values should be accepted., Infinite and NaN values should be rejected., Zero and negative integers should be rejected., test_require_finite_number_rejects_non_finite_values(), test_require_number_accepts_real_numbers(), test_require_positive_integer_rejects_non_positive()

### Community 101 - "Utility Layer Docs"
Cohesion: 0.33
Nodes (6): Logging Utility, Random RNG Utility, Serialization Utility, Utility Layer, Validation Utility, Reproducible Research

### Community 102 - "Reproducibility Docs"
Cohesion: 0.40
Nodes (6): Probability Tool (probability.py), Tool Reproducibility, sample_distribution(), Simulation Tool (simulation.py), Centralized Random-State Utilities, Reproducibility Principle

### Community 103 - "Verification Report Model"
Cohesion: 0.40
Nodes (4): Structured report returned by the verification orchestrator. Parameters…, Convert the report to the public Numerawis result format., Determine the precision label represented by the report., VerificationReport

### Community 104 - "Server Test Doubles"
Cohesion: 0.33
Nodes (4): FakeMCPServer, Any, Minimal server double implementing the registry's required API., Record a tool registration.

### Community 105 - "Serialization Dataclass Tests"
Cohesion: 0.33
Nodes (6): ExampleRecord, Dataclass instances should become JSON-compatible mappings., Dataclass used to test structured serialization., Dataclass results should be serializable., test_dumps_accepts_dataclasses(), test_to_jsonable_converts_dataclass()

### Community 106 - "Configuration Docs"
Cohesion: 0.67
Nodes (3): Configuration Philosophy, Configuration Precedence, Security-Sensitive Configuration

## Knowledge Gaps
- **26 isolated node(s):** `Numerawis Changelog`, `v0.1.0 - Initial Release`, `Error Classification`, `Server Layer (MCP Application)`, `Serialization Utility` (+21 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **11 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `ModelValidationError` connect `Geometry Tools` to `Validation Utilities`, `Mpmath Precision Engine`, `Counterexample Searcher`, `SciPy Numerical Engine`, `Numerical Analysis Tools`, `Statistics Engine Internals`, `Symbolic Verification`, `Precision Verification`, `Symbolic Tool Module`, `Expression Parser`, `Numerical Verification`, `Example Programs`, `Arithmetic Tool Module`, `Consistency Analysis`, `Parsed Expression Model`, `Z3 Constraint Engine`, `Probability Tools`, `Verification Orchestrator`, `Visualization Tools`, `Equation Models`, `Matplotlib Engine`, `Calculus Tools`, `Combinatorics Tools`, `Number Theory Tools`, `Statistics Tools`, `Optimization Tools`, `Linear Algebra Tools`, `NumPy Engine`, `Equation Tool Module`, `LaTeX Parsing`, `Verification Tool Module`, `Expression Substitution Helpers`?**
  _High betweenness centrality (0.291) - this node is a cross-community bridge._
- **Why does `verify_claim()` connect `Verification Tool Module` to `MCP Server Application`, `Geometry Tools`, `Arithmetic Tool Module`?**
  _High betweenness centrality (0.060) - this node is a cross-community bridge._
- **Why does `ValidationError` connect `Validation Utilities` to `Computation Errors`, `SymPy Symbolic Engine`, `Validation Number Tests`, `Expression Parser`, `SymPy Engine Tests`, `Geometry Tools`, `Example Programs`?**
  _High betweenness centrality (0.053) - this node is a cross-community bridge._
- **Are the 44 inferred relationships involving `ModelValidationError` (e.g. with `MatplotlibEngine` and `MpmathEngine`) actually correct?**
  _`ModelValidationError` has 44 INFERRED edges - model-reasoned connections that need verification._
- **Are the 60 inferred relationships involving `SympyEngine` (e.g. with `main()` and `main()`) actually correct?**
  _`SympyEngine` has 60 INFERRED edges - model-reasoned connections that need verification._
- **Are the 55 inferred relationships involving `ValidationError` (e.g. with `SympyEngine` and `require()`) actually correct?**
  _`ValidationError` has 55 INFERRED edges - model-reasoned connections that need verification._
- **Are the 26 inferred relationships involving `ToolRegistry` (e.g. with `create_server()` and `NumerawisServer`) actually correct?**
  _`ToolRegistry` has 26 INFERRED edges - model-reasoned connections that need verification._