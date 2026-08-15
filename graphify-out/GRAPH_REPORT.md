# Graph Report - Numerawis  (2026-08-15)

## Corpus Check
- 111 files · ~112,694 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 3587 nodes · 6393 edges · 131 communities (118 shown, 13 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 274 edges (avg confidence: 0.56)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Arbitrary Precision Engine
- Counterexample Search
- Statistics Validation Helpers
- Symbolic Verification
- Precision Verification
- Validation Utilities
- Expression Parsing
- SymPy Operation Tests
- SymPy Engine Tests
- Validation Unit Tests
- Numerical Verification
- Geometry Tools
- Consistency Analysis
- Matplotlib Engine Tests
- Statistics Engine Tests
- Z3 Engine Tests
- Z3 Engine Adapter
- Expression Normalization
- Computation Result Model
- Tool Registry
- Verification Orchestrator
- MCP Application Entry
- Server Tool Registry
- Visualization Tools
- Mpmath Engine Tests
- Verification Models
- Number Theory Tools
- Logging Utilities
- Equation Models
- Verdict Result Constructors
- Combinatorics Tools
- Probability Tools
- Statistics Tools
- Matplotlib Engine
- SciPy Engine Adapter
- NumPy Engine Tests
- SciPy Engine Tests
- Verification Tool Tests
- Linear Algebra Tools
- Logic Tools
- Equation Tool Tests
- Probability Tool Tests
- Engine Adapters Package
- Random RNG Utilities
- Tool Registration Integration
- Combinatorics Tool Tests
- Diff Equations Tool Tests
- Geometry Tool Tests
- Logic Tool Tests
- Number Theory Tool Tests
- Numerical Analysis Tool Tests
- Optimization Tool Tests
- Simulation Tool Tests
- Statistics Tool Tests
- Visualization Tool Tests
- NumPy Engine Adapter
- Calculus Tools
- Symbolic Tools
- Arithmetic Tool Tests
- Optimization Tools
- Tool Layer Structural Tests
- Command-Line Entry Point
- SymPy Engine Adapter
- Server Error Handling
- Verification Component Tests
- Verification Pipeline Tests
- Calculus Tool Tests
- Differential Equations Tools
- Symbolic Tool Tests
- Numerical Analysis Engine
- LaTeX Parsing
- Equation Solving Tools
- Boolean Parser
- Numerical Analysis Tools
- Error Info Model
- Domain Error Hierarchy
- Execution Runner
- MCP Server Composition
- Numerical Analysis Public Tools
- Example Program Tests
- LaTeX Parsing Tests
- High-Level Tool Docs
- Logic Parser
- MCP Server Integration Tests
- Subprocess Sandbox
- Base Error Hierarchy
- Expression Model
- Serialization Unit Tests
- Architecture Docs Concepts
- JSON Serialization
- Choice Validation
- Engine Docs Concepts
- Example Programs
- Equation Symbol Helpers
- Normalization Tests
- Verification Docs Concepts
- Execution Limits
- Verification Tool
- Changelog and Docs
- Serialization Roundtrip Tests
- Execution Docs Concepts
- Limits Validation
- Logical Expression Model
- Serialization Error Tests
- Documentation Corpus
- Verification Principles
- Counterexample Search Example
- Execution Package
- Numerical Check Model
- Logical Expression AST
- Utility Layer Docs
- SciPy Engine Docs
- Counterexample Check Model
- Verification Report Model
- Fake MCP Server Double
- Dataclass Serialization Tests
- Distribution Stats Helpers
- Step Defaults Helpers
- Step Validation Helpers
- Configuration Philosophy Docs
- Testing Philosophy Docs
- Package Initializer
- Optimization Tool Init
- Orchestrator Init
- Date Serialization Tests
- Datetime Serialization Tests
- NumPy Scalar Serialization Tests
- NumPy Array Serialization Tests
- Dumps Helper Tests
- Development Anti-Patterns

## God Nodes (most connected - your core abstractions)
1. `SympyEngine` - 92 edges
2. `ValidationError` - 68 edges
3. `ToolRegistry` - 48 edges
4. `StatisticsEngine` - 38 edges
5. `parse_expression()` - 36 edges
6. `NumericalAnalysisTools` - 35 edges
7. `ParsedExpression` - 34 edges
8. `SymbolicVerifier` - 30 edges
9. `CounterexampleSearcher` - 29 edges
10. `LogicalExpression` - 28 edges

## Surprising Connections (you probably didn't know these)
- `Principle: Explicit Uncertainty` --semantically_similar_to--> `Numerical Precision as Part of Computation`  [INFERRED] [semantically similar]
  README.md → docs/configuration.md
- `Principle: Explicit Uncertainty` --rationale_for--> `Verification Outcomes (verified, refuted, inconclusive, numerically_verified)`  [INFERRED]
  README.md → docs/verification.md
- `main()` --uses--> `SympyEngine`  [INFERRED]
  examples/numerical_verification.py → src/numerawis/engines/sympy.py
- `main()` --uses--> `SympyEngine`  [INFERRED]
  examples/solve_and_verify.py → src/numerawis/engines/sympy.py
- `main()` --uses--> `SympyEngine`  [INFERRED]
  examples/symbolic_reasoning.py → src/numerawis/engines/sympy.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Mathematical Backend Ecosystem** — readme_numpy, readme_scipy, readme_sympy, readme_mpmath, readme_z3, readme_statsmodels, readme_matplotlib [EXTRACTED 1.00]
- **Independent Verification Pipeline** — readme_verify_claim, docs_verification_orchestrator, docs_verification_symbolic_check, docs_verification_numerical_check, docs_verification_precision_check, docs_verification_counterexample_search, docs_verification_consistency_check [EXTRACTED 1.00]
- **Numerawis Layered Architecture** — docs_architecture_server, docs_architecture_tool_layer, docs_architecture_engine_layer, docs_architecture_verification_layer, docs_architecture_execution_layer, docs_architecture_models, docs_architecture_parsing, docs_architecture_utils [EXTRACTED 1.00]

## Communities (131 total, 13 thin omitted)

### Community 0 - "Arbitrary Precision Engine"
Cohesion: 0.06
Nodes (47): mpc, MpmathEngine, Any, mpf, Convert a value to an arbitrary-precision real. Parameters ---------- value:…, Compute the exponential at arbitrary precision., Backend adapter for arbitrary-precision numerical computation., Compute the natural logarithm at arbitrary precision. (+39 more)

### Community 1 - "Counterexample Search"
Cohesion: 0.05
Nodes (54): Point, Predicate, Sampler, Shrinker, _cartesian_product(), _complexity(), Counterexample, CounterexampleSearcher (+46 more)

### Community 2 - "Statistics Validation Helpers"
Cohesion: 0.06
Nodes (36): Any, ndarray, Compute the Durbin-Watson statistic. The statistic is $$DW =…, Compute the Jarque-Bera normality diagnostic., Convert input to a validated one-dimensional float array., Convert input to a validated two-dimensional array., Convert predictor data into a two-dimensional design matrix., Convert mapping data into a pandas DataFrame. Pandas is imported lazily because… (+28 more)

### Community 3 - "Symbolic Verification"
Cohesion: 0.08
Nodes (43): Equality, compare_expressions(), normalize(), Any, Basic, Symbol, Symbolic verification utilities for Numerawis. This module provides independent…, Convert a symbolic result into the common Numerawis schema. (+35 more)

### Community 4 - "Precision Verification"
Cohesion: 0.07
Nodes (38): PrecisionCallable, compare_values(), PrecisionLevelResult, PrecisionVerificationResult, PrecisionVerifier, Any, mpf, Arbitrary-precision verification utilities for Numerawis. This module provides… (+30 more)

### Community 5 - "Validation Utilities"
Cohesion: 0.07
Nodes (59): Real, Raised when parsed or structured input fails validation., ValidationError, General-purpose utility functions for Numerawis. The utilities package provides…, Any, Reusable validation utilities for Numerawis. The validation layer centralizes…, Validate a non-empty string after whitespace normalization., Validate a real numeric value. Boolean values are deliberately rejected even… (+51 more)

### Community 6 - "Expression Parsing"
Cohesion: 0.05
Nodes (55): Parse a mathematical expression. Parameters ---------- expression: Mathematical…, _build_symbol_table(), extract_symbols(), parse_expression(), parse_symbol(), Any, Symbol, Safe textual mathematical expression parser. This module converts mathematical… (+47 more)

### Community 7 - "SymPy Operation Tests"
Cohesion: 0.03
Nodes (57): engine(), fixture, parametrize, Behavioral tests for the Numerawis SymPy backend. These tests exercise the…, First-order differentiation should be exact., Higher-order differentiation should honor the requested order., Differentiation should accept a SymPy Symbol., Derivative order must be positive. (+49 more)

### Community 8 - "SymPy Engine Tests"
Cohesion: 0.04
Nodes (56): engine(), fixture, Behavioral tests for the Numerawis SymPy engine. These tests target the public…, Derivative order must be positive., Indefinite integration should return an antiderivative., Definite integration should evaluate between both supplied bounds., Exactly one integration bound should be rejected., Substitution should replace symbolic variables with supplied values. (+48 more)

### Community 9 - "Validation Unit Tests"
Cohesion: 0.04
Nodes (56): parametrize, Unit tests for the Numerawis validation utilities., Non-empty strings should be normalized., An empty string should be rejected., Real numeric values should be accepted., Infinite and NaN values should be rejected., Integer values should be returned as ints., Boolean values must not pass integer validation. (+48 more)

### Community 10 - "Numerical Verification"
Cohesion: 0.08
Nodes (36): NumericExpression, compare(), find_counterexample(), NumericalVerificationResult, NumericalVerifier, Any, ndarray, Numerical verification utilities for Numerawis. This module provides… (+28 more)

### Community 11 - "Geometry Tools"
Cohesion: 0.08
Nodes (31): GeometryTool, _isfinite(), Any, radians(), High-level Euclidean geometry operations for Numerawis., Convert degrees to radians without importing an additional package., Return whether a scalar is finite., Compute the Euclidean inner product. (+23 more)

### Community 12 - "Consistency Analysis"
Cohesion: 0.06
Nodes (34): analyze_consistency(), compare_verification_results(), ConsistencyAnalyzer, ConsistencyResult, _normalize_state(), Any, Consistency analysis for independent mathematical verification methods. This…, Return whether the evidence refutes the claim. (+26 more)

### Community 13 - "Matplotlib Engine Tests"
Cohesion: 0.06
Nodes (50): _engine_classes(), _module(), _public_methods(), _public_module_callables(), ModuleType, Unit tests for the Numerawis Matplotlib engine adapter. The completed…, Public Matplotlib engine classes should be documented., Public methods exposed by engine classes should be callable. (+42 more)

### Community 14 - "Statistics Engine Tests"
Cohesion: 0.06
Nodes (50): _engine_classes(), _module(), _public_methods(), _public_module_callables(), ModuleType, Unit tests for the Numerawis statistics engine adapter. The completed…, Public statistics engine classes should be documented., Public methods exposed by engine classes should be callable. (+42 more)

### Community 15 - "Z3 Engine Tests"
Cohesion: 0.06
Nodes (50): _engine_classes(), _module(), _public_methods(), _public_module_callables(), ModuleType, Unit tests for the Numerawis Z3 engine adapter. The completed Z3 engine is…, Public Z3 engine classes should be documented., Public methods exposed by engine classes should be callable. (+42 more)

### Community 16 - "Z3 Engine Adapter"
Cohesion: 0.07
Nodes (29): ArithRef, BitVecRef, BoolRef, ExprRef, IntNumRef, ModelRef, Any, Determine whether a set of constraints is unsatisfiable. (+21 more)

### Community 17 - "Expression Normalization"
Cohesion: 0.08
Nodes (40): NormalizationLevel, ParsedExpression, Return the canonical textual representation., Return whether the expression is Boolean-valued., Return the normalized expression., Canonical parsed mathematical expression. Parameters ---------- source:…, Validate the expression model., _aggressive_normalize() (+32 more)

### Community 18 - "Computation Result Model"
Cohesion: 0.06
Nodes (32): ComputationResult, _identity(), _normalize_string(), _normalize_strings(), Precision, Any, Enum, str (+24 more)

### Community 19 - "Tool Registry"
Cohesion: 0.07
Nodes (41): Initialize an empty tool registry., Return registered tool names in registration order., Return the number of registered tools., Validate all registered definitions. Returns ------- list[str] Validation…, Remove all registered tools., Registry of public Numerawis mathematical tools. The registry owns tool…, ToolRegistry, add_numbers() (+33 more)

### Community 20 - "Verification Orchestrator"
Cohesion: 0.08
Nodes (30): Any, High-level orchestration of Numerawis mathematical verification. This module…, Validate the verification request., Verify a mathematical claim using the configured pipeline., Check whether a stage explicitly reports verification., Check whether a stage explicitly reports refutation., Deduplicate strings while preserving order., Coordinate independent mathematical verification methods. Parameters ----------… (+22 more)

### Community 21 - "MCP Application Entry"
Cohesion: 0.09
Nodes (27): main(), Basic Numerawis calculation example. This example demonstrates the intended…, Run a small collection of basic arithmetic calculations., MCP application entry point for Numerawis. This module composes the Numerawis…, Register the currently implemented public mathematical tools., ArithmeticTool, Any, High-level arithmetic operations for Numerawis. (+19 more)

### Community 22 - "Server Tool Registry"
Cohesion: 0.06
Nodes (30): _annotation_to_json_type(), Any, Exception, Tool registry for the Numerawis MCP server. The registry provides the server…, Register a callable tool. Parameters ---------- name: Unique public name. tool:…, Register a tool object exposing its own metadata. Parameters ---------- tool:…, Base exception for tool-registry failures., Remove and return a registered tool. Parameters ---------- name: Public tool… (+22 more)

### Community 23 - "Visualization Tools"
Cohesion: 0.10
Nodes (33): compare_series(), plot_convergence(), plot_error(), plot_function(), plot_heatmap(), plot_histogram(), plot_lines(), plot_scatter() (+25 more)

### Community 24 - "Mpmath Engine Tests"
Cohesion: 0.07
Nodes (44): _engine_classes(), _module(), _public_methods(), _public_module_callables(), ModuleType, Unit tests for the Numerawis mpmath engine adapter. The concrete mpmath engine…, Public methods defined by engine classes should be callable., Public engine methods should expose inspectable signatures. (+36 more)

### Community 25 - "Verification Models"
Cohesion: 0.06
Nodes (33): CheckStatus, _coerce_enum(), Counterexample, _normalize_optional_string(), _normalize_strings(), PrecisionCheck, Enum, str (+25 more)

### Community 26 - "Number Theory Tools"
Cohesion: 0.10
Nodes (23): NumberTheoryTool, Any, High-level number-theory operations for Numerawis., Compute the least common multiple., Determine whether an integer is prime. A prime number is an integer $p > 1$…, Reasoning-oriented interface for elementary number theory. The tool provides…, Return the smallest prime strictly greater than ``n``., Return the largest prime strictly smaller than ``n``. (+15 more)

### Community 27 - "Logging Utilities"
Cohesion: 0.07
Nodes (40): LogCaptureFixture, Logger, _coerce_level(), configure_logging(), get_logger(), Centralized logging utilities for Numerawis. The logging layer provides…, Change the Numerawis logger level., Convert a logging level name or integer into a level. (+32 more)

### Community 28 - "Equation Models"
Cohesion: 0.07
Nodes (30): Relational, Equation, equation_from_latex_parts(), equation_from_string(), EquationDomain, _find_relation(), Basic, Enum (+22 more)

### Community 29 - "Verdict Result Constructors"
Cohesion: 0.06
Nodes (27): inconclusive_result(), numerically_verified_result(), Any, Return a model-dump-compatible representation., Construct a verified result. Parameters ---------- claim: Mathematical claim…, Construct a refuted result., Construct an inconclusive result., Construct a numerically verified result. This verdict indicates that the… (+19 more)

### Community 30 - "Combinatorics Tools"
Cohesion: 0.11
Nodes (22): CombinatoricsTool, Any, High-level combinatorial operations for Numerawis., Count unordered selections from $n$ distinct objects. The binomial coefficient…, Reasoning-oriented interface for exact combinatorial computation. All counting…, Count multisets of size $r$ chosen from $n$ types. The count is…, Compute a multinomial coefficient. For non-negative counts $n_1,\ldots,n_k$,…, Count derangements of $n$ distinct objects. The recurrence is $$!n =… (+14 more)

### Community 31 - "Probability Tools"
Cohesion: 0.11
Nodes (22): ProbabilityTool, Any, Compute the mean of a binomial random variable. $$E[X]=np.$$, Reasoning-oriented interface for symbolic probability., Compute binomial variance. $$\operatorname{Var}(X)=np(1-p).$$, Compute the expectation of a discrete variable., Compute the variance of a discrete variable., Initialize the probability tool. (+14 more)

### Community 32 - "Statistics Tools"
Cohesion: 0.10
Nodes (20): Any, Compute a percentile., Reasoning-oriented interface for descriptive and inferential statistics., Compute covariance between two variables., Compute Pearson correlation., Compute Spearman rank correlation., Standardize observations into z-scores., Compute a Student-t confidence interval for a mean. (+12 more)

### Community 33 - "Matplotlib Engine"
Cohesion: 0.10
Nodes (22): MatplotlibEngine, Any, ndarray, Path, Create or update a line plot., Plot multiple line series on shared axes. Each series must contain ``x`` and…, Create or update a scatter plot., Backend adapter for deterministic server-side plotting. The engine provides a… (+14 more)

### Community 34 - "SciPy Engine Adapter"
Cohesion: 0.10
Nodes (22): ArrayLike, Any, ndarray, Objective, ODEFunction, Perform global optimization using differential evolution., Solve a nonlinear least-squares problem., Solve a linear programming problem. The optimization problem is $$\min_x c^T… (+14 more)

### Community 35 - "NumPy Engine Tests"
Cohesion: 0.08
Nodes (36): _engine_classes(), _module(), _public_callables(), ModuleType, Unit tests for the Numerawis NumPy engine adapter. The concrete NumPy engine…, Public engine methods should expose valid Python signatures., Engine classes should be constructible with their declared defaults. Classes…, The NumPy engine must not depend upward on the server layer. (+28 more)

### Community 36 - "SciPy Engine Tests"
Cohesion: 0.08
Nodes (36): _engine_classes(), _module(), _public_callables(), ModuleType, Unit tests for the Numerawis SciPy engine adapter. The concrete SciPy engine…, Public engine methods should expose valid Python signatures., Engine classes should instantiate when no arguments are required. Classes with…, The SciPy engine must not depend upward on the server layer. (+28 more)

### Community 37 - "Verification Tool Tests"
Cohesion: 0.08
Nodes (36): _module(), _public_callables(), ModuleType, Unit tests for the Numerawis verification tool layer. The verification tool is…, The public verification namespace should contain unique names., Verification tools should not depend upward on the server layer., Verification tools should not directly depend on MCP transport., Production verification tools should not depend on test modules. (+28 more)

### Community 38 - "Linear Algebra Tools"
Cohesion: 0.11
Nodes (19): LinearAlgebraTool, Any, Compute exact eigenvalues and eigenvector bases., Reasoning-oriented interface for exact linear algebra., Compute the exact rank of a matrix., Compute the trace of a square matrix., Multiply two compatible matrices., Determine whether a matrix is symmetric. (+11 more)

### Community 39 - "Logic Tools"
Cohesion: 0.13
Nodes (19): LogicTool, Any, Find an assignment satisfying every supplied constraint. This provides a…, Parse and return a canonical parenthesized representation. This operation…, Convert supported input into a parsed expression., Generate every Boolean assignment for the supplied atoms., Find the first satisfying assignment., Find an assignment producing the requested truth value. (+11 more)

### Community 40 - "Equation Tool Tests"
Cohesion: 0.08
Nodes (34): mapping_type(), _module(), _public_callables(), ModuleType, Unit tests for the Numerawis equations tool layer. The equations implementation…, The equations namespace should not contain duplicate names., Equation tools should remain below the server layer., Equation tools should not directly depend on MCP transport. (+26 more)

### Community 41 - "Probability Tool Tests"
Cohesion: 0.08
Nodes (34): _module(), _public_callables(), ModuleType, Unit tests for the Numerawis probability tool layer. The probability…, The imported module should have the expected package path., The public probability namespace should contain unique names., Probability tools should not depend upward on the server layer., Probability tools should not directly depend on MCP transport. (+26 more)

### Community 42 - "Engine Adapters Package"
Cohesion: 0.09
Nodes (21): Mathematical backend adapters used by Numerawis., Matplotlib backend adapter for Numerawis visualization tools. This module…, mpmath backend adapter for arbitrary-precision computation., NumPy backend adapter for numerical computation., Statistical backend adapter for Numerawis. This module provides a stable…, Z3 backend adapter for formal constraint solving., _coerce_enum(), ErrorCode (+13 more)

### Community 43 - "Random RNG Utilities"
Cohesion: 0.08
Nodes (32): create_rng(), normalize_seed(), random_seed_sequence(), Reproducible random-number utilities for Numerawis. The utilities use NumPy's…, Create a deterministic temporary generator. This context manager does not…, Validate a random seed., Create a reproducible NumPy random generator. Parameters ---------- seed:…, Normalize an optional seed into a concrete integer. Parameters ---------- seed:… (+24 more)

### Community 44 - "Tool Registration Integration"
Cohesion: 0.10
Nodes (29): add(), multiply(), Any, Integration tests for Numerawis tool registration and invocation. These tests…, A registered function should remain directly invocable., Multiple registered tools should retain independent behavior., Structured mathematical results should pass through unchanged., Tool descriptions should survive registration. (+21 more)

### Community 45 - "Combinatorics Tool Tests"
Cohesion: 0.09
Nodes (32): _module(), _public_callables(), ModuleType, Unit tests for the Numerawis combinatorics tool layer. The combinatorics…, Combinatorics tools should not depend upward on the server layer., Combinatorics tools should not directly depend on MCP transport., Combinatorics tools should not own verification orchestration., Production combinatorics tools should not depend on test code. (+24 more)

### Community 46 - "Diff Equations Tool Tests"
Cohesion: 0.09
Nodes (32): _module(), _public_callables(), ModuleType, Unit tests for the Numerawis differential-equations tool layer. The…, Differential-equations tools should not depend on the server layer., The tool module should not directly depend on MCP transport., The tool should not own verification orchestration., Production code should not depend on the test suite. (+24 more)

### Community 47 - "Geometry Tool Tests"
Cohesion: 0.09
Nodes (32): _module(), _public_callables(), ModuleType, Unit tests for the Numerawis geometry tool layer. The geometry implementation…, Geometry tools should not depend upward on the server layer., Geometry tools should not directly depend on MCP transport., Geometry tools should not own verification orchestration., Production geometry tools should not depend on test modules. (+24 more)

### Community 48 - "Logic Tool Tests"
Cohesion: 0.09
Nodes (32): _module(), _public_callables(), ModuleType, Unit tests for the Numerawis logic tool layer. The logic implementation is…, Logic tools should not depend upward on the server layer., Logic tools should not directly depend on MCP transport., Logic tools should not own verification orchestration., Production logic tools should not depend on test modules. (+24 more)

### Community 49 - "Number Theory Tool Tests"
Cohesion: 0.09
Nodes (32): _module(), _public_callables(), ModuleType, Unit tests for the Numerawis number-theory tool layer. The number-theory…, Number-theory tools should not depend upward on the server layer., Number-theory tools should not directly depend on MCP transport., Number-theory tools should not own verification orchestration., Production number-theory tools should not depend on test code. (+24 more)

### Community 50 - "Numerical Analysis Tool Tests"
Cohesion: 0.09
Nodes (32): _module(), _public_callables(), ModuleType, Unit tests for the Numerawis numerical-analysis tool layer. The numerical-…, Numerical-analysis tools should not depend on the server layer., The tool should not directly depend on MCP transport., Numerical-analysis tools should not own verification orchestration., Production numerical-analysis tools should not depend on tests. (+24 more)

### Community 51 - "Optimization Tool Tests"
Cohesion: 0.09
Nodes (32): _module(), _public_callables(), ModuleType, Unit tests for the Numerawis optimization tool layer. The optimization…, Optimization tools should not depend upward on the server layer., Optimization tools should not directly depend on MCP transport., Optimization tools should not own verification orchestration., Production optimization tools should not depend on test modules. (+24 more)

### Community 52 - "Simulation Tool Tests"
Cohesion: 0.09
Nodes (32): _module(), _public_callables(), ModuleType, Unit tests for the Numerawis simulation tool layer. The simulation…, Simulation tools should not depend upward on the server layer., Simulation tools should not directly depend on MCP transport., Simulation tools should not own verification orchestration., Production simulation tools should not depend on test modules. (+24 more)

### Community 53 - "Statistics Tool Tests"
Cohesion: 0.09
Nodes (32): _module(), _public_callables(), ModuleType, Unit tests for the Numerawis statistics tool layer. The statistics…, The imported module should have the expected package path., The public statistics namespace should contain unique names., Statistics tools should not depend upward on the server layer., Statistics tools should not directly depend on MCP transport. (+24 more)

### Community 54 - "Visualization Tool Tests"
Cohesion: 0.09
Nodes (32): _module(), _public_callables(), ModuleType, Unit tests for the Numerawis visualization tool layer. The visualization…, Visualization tools should not depend upward on the server layer., Visualization tools should not directly depend on MCP transport., Visualization tools should not own verification orchestration., Production visualization tools should not depend on test modules. (+24 more)

### Community 55 - "NumPy Engine Adapter"
Cohesion: 0.11
Nodes (19): dtype, floating, NumpyEngine, Any, ndarray, Compute a vector or matrix norm. Parameters ---------- values: Input array.…, Backend adapter for NumPy numerical operations., Solve a linear system ``Ax = b``. Parameters ---------- matrix: Square… (+11 more)

### Community 56 - "Calculus Tools"
Cohesion: 0.15
Nodes (17): CalculusTool, Any, Compute the symbolic Hessian matrix., Reasoning-oriented interface for symbolic calculus., Compute an indefinite or definite integral., Compute a symbolic limit., Initialize the calculus tool., Compute a Taylor or Laurent series. (+9 more)

### Community 57 - "Symbolic Tools"
Cohesion: 0.14
Nodes (17): Any, Combine rational terms into a common denominator., Reasoning-oriented symbolic mathematics interface., Perform symbolic substitution. Parameters ---------- expression: Input…, Determine whether two expressions are symbolically equivalent. Parameters…, Extract free symbolic variables from an expression., Initialize the symbolic tool., Convert a symbolic expression to LaTeX. (+9 more)

### Community 58 - "Arithmetic Tool Tests"
Cohesion: 0.10
Nodes (30): _module(), _public_callables(), ModuleType, Unit tests for the Numerawis arithmetic tool layer. The arithmetic…, Arithmetic tools should remain below the server layer., Arithmetic tools should not directly depend on MCP transport., Individual arithmetic tools should not own verification orchestration., The arithmetic namespace should contain unique public names. (+22 more)

### Community 59 - "Optimization Tools"
Cohesion: 0.12
Nodes (18): Residual, OptimizationTool, Any, ndarray, Objective, Minimize a one-dimensional scalar objective., Perform bounded global optimization. Differential evolution is used because it…, Reasoning-oriented interface for numerical optimization. The tool deliberately… (+10 more)

### Community 60 - "Tool Layer Structural Tests"
Cohesion: 0.10
Nodes (29): _load_tool_module(), _public_callables(), ModuleType, parametrize, Structural unit tests for the Numerawis mathematical tool layer. These tests…, Each tool module should provide module-level documentation., Each tool module should expose at least one public callable., Public tool symbols should have inspectable callable signatures. (+21 more)

### Community 61 - "Command-Line Entry Point"
Cohesion: 0.10
Nodes (23): ArgumentParser, build_parser(), main(), Command-line entry point for Numerawis., Build the Numerawis command-line argument parser. Returns -------…, Run the Numerawis command-line interface. Parameters ---------- argv: Optional…, create_server(), Create a configured Numerawis server. (+15 more)

### Community 62 - "SymPy Engine Adapter"
Cohesion: 0.17
Nodes (17): Any, Basic, Symbol, Factor a symbolic expression. Parameters ---------- expression: Textual or…, Differentiate an expression. Parameters ---------- expression: Expression to…, Integrate an expression. Parameters ---------- expression: Expression to…, Substitute values into a symbolic expression. Parameters ---------- expression:…, Backend adapter for SymPy symbolic computation. The engine exposes mathematical… (+9 more)

### Community 63 - "Server Error Handling"
Cohesion: 0.10
Nodes (25): error_to_dict(), NumerawisServerError, Any, Exception, Server-layer exceptions for Numerawis. The server package uses these exceptions…, Raised when a registered tool fails during invocation., Raised when a tool schema is invalid., Base exception for transport-level failures. (+17 more)

### Community 64 - "Verification Component Tests"
Cohesion: 0.07
Nodes (28): _import_component(), parametrize, Unit tests for Numerawis verification components. The tests intentionally use…, The deterministic reference case should have an exact expectation., A high-precision reference identity should remain numerically stable., The test fixture contains an explicit counterexample., Equivalent representations should produce the same value., The verification orchestrator must be available. (+20 more)

### Community 65 - "Verification Pipeline Tests"
Cohesion: 0.12
Nodes (25): CheckResult, counterexample_found(), numerical_pass(), precision_pass(), Any, Integration tests for the Numerawis verification pipeline. The tests model the…, Return a deterministic successful symbolic check., Return a deterministic successful numerical check. (+17 more)

### Community 66 - "Calculus Tool Tests"
Cohesion: 0.10
Nodes (27): _module(), _public_callables(), ModuleType, parametrize, Unit tests for the Numerawis calculus tool layer. The calculus tools are…, Calculus tools should remain below the MCP server layer., Calculus tools should not directly depend on MCP transport., The calculus module should not expose duplicate operation names. (+19 more)

### Community 67 - "Differential Equations Tools"
Cohesion: 0.14
Nodes (15): EventFunction, DifferentialEquationsTool, Any, ndarray, ODEFunction, Reasoning-oriented interface for numerical differential equations. The tool…, Evaluate an ODE solution on an explicitly specified time grid. This is a…, Solve the same IVP with multiple numerical methods. The comparison is useful as… (+7 more)

### Community 68 - "Symbolic Tool Tests"
Cohesion: 0.12
Nodes (23): _module(), _public_callables(), ModuleType, parametrize, Unit tests for the Numerawis symbolic tool layer. The symbolic tools are…, Symbolic tools should remain below the server layer., Symbolic tools should not directly depend on MCP transport., Public symbolic operations should not expose duplicate signatures. (+15 more)

### Community 69 - "Numerical Analysis Engine"
Cohesion: 0.16
Nodes (13): ScalarFunction, Plot sampled function values., differentiate(), Evaluate a scalar function and report its residual., Validate a callable scalar function., Validate and normalize a finite scalar., Compute a first derivative with a finite-difference stencil., Validate a numerical result. (+5 more)

### Community 70 - "LaTeX Parsing"
Cohesion: 0.13
Nodes (22): latex_normalized_text(), latex_to_sympy(), latex_variables(), _normalize_latex_surface(), parse_latex_equation(), parse_latex_expression(), Basic, LaTeX mathematical expression parsing for Numerawis. This module converts LaTeX… (+14 more)

### Community 71 - "Equation Solving Tools"
Cohesion: 0.18
Nodes (13): EquationTool, Any, Solve a symbolic inequality., Reasoning-oriented interface for symbolic equation solving., Solve a polynomial equation for a specified variable. Parameters ----------…, Find a numerical root near an initial guess. Parameters ---------- equation:…, Initialize the equation tool., Check whether a candidate satisfies an equation. Parameters ----------… (+5 more)

### Community 72 - "Boolean Parser"
Cohesion: 0.17
Nodes (12): _Parser, Internal lexical token., Recursive-descent parser for propositional logic., Return the current token., Consume and return the current token., Consume a token if it has the requested kind., Consume a token of the requested kind., Parse biconditional expressions. (+4 more)

### Community 73 - "Numerical Analysis Tools"
Cohesion: 0.14
Nodes (13): NumericalAnalysisTools, ndarray, Estimate empirical convergence order from resolution/error pairs. For a power-…, Perform Richardson extrapolation. Assuming ``A(h) = A + C h^p`` and ``h_fine =…, Validate paired one-dimensional numerical arrays., Validate a finite two-dimensional numeric array., Validate a finite strictly positive one-dimensional array., Estimate convergence order from successive error ratios. (+5 more)

### Community 74 - "Error Info Model"
Cohesion: 0.11
Nodes (16): BaseException, error_info_from_exception(), ErrorInfo, _normalize_optional_string(), _normalize_required_string(), Any, Return a serialization-friendly dictionary., Return a model-dump-compatible representation. (+8 more)

### Community 75 - "Domain Error Hierarchy"
Cohesion: 0.13
Nodes (21): BackendError, ComputationError, InputError, MissingParameterError, NumericalError, ParseError, Base exception for invalid user-provided input., Raised when mathematical input cannot be parsed. (+13 more)

### Community 76 - "Execution Runner"
Cohesion: 0.12
Nodes (13): ExecutionResult, ExecutionRunner, Any, Execute Python source under the configured policy. Parameters ----------…, Execute a small Python expression and capture its representation. The…, Structured result of a Python execution., Validate source before passing it to the sandbox., Convert a sandbox result into a structured execution result. (+5 more)

### Community 77 - "MCP Server Composition"
Cohesion: 0.12
Nodes (15): get_server(), main(), NumerawisServer, Any, Register all currently registered tools with MCP., Register one internal definition with MCP., Return the MCP Streamable HTTP ASGI application., Return public Numerawis tool definitions. (+7 more)

### Community 78 - "Numerical Analysis Public Tools"
Cohesion: 0.13
Nodes (18): condition_number(), convergence_analysis(), find_root(), integrate(), interpolate(), Any, High-level numerical analysis tools for Numerawis. This module provides…, Validate a sequence of positive integer values. (+10 more)

### Community 79 - "Example Program Tests"
Cohesion: 0.12
Nodes (20): parametrize, Tests for the Numerawis example programs. The examples are intentionally…, Examples may use normal script-style ``main`` functions. The test deliberately…, The test suite should cover every required project example., The example registry should not contain duplicate modules., Each example should define its own entry point., Importing an example should not run its demonstration automatically., Every documented example should be importable. (+12 more)

### Community 80 - "LaTeX Parsing Tests"
Cohesion: 0.14
Nodes (19): _find_parser(), _public_callables(), Any, parametrize, Unit tests for the Numerawis LaTeX parsing subsystem., Empty LaTeX input should not produce a mathematical expression., Return public callables exported by the LaTeX module., Locate the conventional public LaTeX parsing callable. (+11 more)

### Community 81 - "High-Level Tool Docs"
Cohesion: 0.15
Nodes (18): SympyEngine, Calculus Tool Module (calculus.py), Differential Equations Tool Module (differential_equations.py), Equation Solving Tool Module (equations.py), Linear Algebra Tool Module (linear_algebra.py), Optimization Tool Module (optimization.py), Symbolic Mathematics Tool Module (symbolic.py), differentiate() (+10 more)

### Community 82 - "Logic Parser"
Cohesion: 0.12
Nodes (14): _Lexer, LogicOperator, LogicSyntaxError, Enum, str, Logical reasoning tools for Numerawis. This module provides high-level…, Internal token-kind constants., Lexer for propositional logical expressions. (+6 more)

### Community 83 - "MCP Server Integration Tests"
Cohesion: 0.16
Nodes (15): calculate(), FakeMCPServer, Any, Integration tests for the Numerawis server composition layer., MCP registration must not alter the original callable., Minimal MCP-compatible server double for composition testing., The registry should retain deterministic registration order., Register a callable in the fake MCP server. (+7 more)

### Community 84 - "Subprocess Sandbox"
Cohesion: 0.17
Nodes (10): Popen, Execute Python source in an isolated subprocess. Parameters ---------- source:…, Communicate with a running process and enforce the timeout., Construct a minimal sanitized subprocess environment., Build a POSIX resource-limit callback when supported., Terminate a process and its descendants., Decode subprocess output robustly., Truncate combined output to the configured byte limit. (+2 more)

### Community 85 - "Base Error Hierarchy"
Cohesion: 0.12
Nodes (14): DomainError, InternalError, NumerawisError, Exception, Base exception for all expected Numerawis failures. Parameters ----------…, Return the canonical error code., Return the associated operation., Return the associated parameter. (+6 more)

### Community 86 - "Expression Model"
Cohesion: 0.13
Nodes (12): expression_from_symbolic(), ExpressionMetadata, Any, Basic, Symbol, Canonical mathematical expression models used throughout Numerawis. The models…, Return free symbolic variables., Create a new expression after symbolic substitution. Parameters ----------… (+4 more)

### Community 87 - "Serialization Unit Tests"
Cohesion: 0.12
Nodes (16): ExampleStatus, Enum, Unit tests for Numerawis JSON serialization utilities., Enum values should serialize through their underlying value., Path objects should become strings., Enumeration used to test enum serialization., JSON-compatible primitive values should remain unchanged., Tuples should become JSON-compatible lists. (+8 more)

### Community 88 - "Architecture Docs Concepts"
Cohesion: 0.13
Nodes (16): Error Classification, Error Handling Model, Models Layer, Parsing Layer, Structured Results, Mathematical Tool Layer, Numerical Stability, Arithmetic Tool Module (arithmetic.py) (+8 more)

### Community 89 - "JSON Serialization"
Cohesion: 0.23
Nodes (14): dumps(), Any, Serialization utilities for Numerawis. Numerawis tools may produce values…, Serialize a value into deterministic JSON. Parameters ---------- value: Value…, Serialize a floating-point value., Serialize a mapping using JSON-compatible string keys., Convert a Python value into a JSON-compatible representation. Parameters…, Try optional backend conversion without importing backends eagerly. (+6 more)

### Community 90 - "Choice Validation"
Cohesion: 0.14
Nodes (14): Collection, Require that a value belongs to a finite set of choices. Parameters ----------…, Require a value to be non-``None``. Parameters ---------- value: Value to…, require_choice(), require_not_none(), T, Values contained in the choice set should pass., Values outside the choice set should fail. (+6 more)

### Community 91 - "Engine Docs Concepts"
Cohesion: 0.14
Nodes (14): Engines Are Adapters, Engine Layer (Adapters), Numerical Precision as Part of Computation, Dependency Philosophy, Public Exports Discipline, Probability Tool Module (probability.py), Visualization Tool Module (visualization.py), Matplotlib (+6 more)

### Community 92 - "Example Programs"
Cohesion: 0.14
Nodes (10): main(), Demonstrate independent numerical verification with Numerawis. The example…, Run a numerical verification demonstration., main(), Solve a mathematical equation and independently verify its solutions. This…, Solve and verify a quadratic equation., main(), Demonstrate symbolic reasoning with Numerawis. This example shows a small… (+2 more)

### Community 93 - "Equation Symbol Helpers"
Cohesion: 0.16
Nodes (9): _normalize_substitutions(), Any, Symbol, Return all free SymPy symbols occurring in the relation., Return whether a variable occurs in the relation. Parameters ----------…, Substitute values into both sides of the relation. Parameters ----------…, Return a serializable equation representation., Normalize substitution keys and values. (+1 more)

### Community 94 - "Normalization Tests"
Cohesion: 0.16
Nodes (13): _find_callable(), Unit tests for Numerawis expression normalization., Return the first public normalization callable that exists., The normalization module should be available., The normalization module should document its public purpose., Normalization should expose at least one public callable., Whitespace normalization should be deterministic when supported., Repeated normalization should produce the same representation. (+5 more)

### Community 95 - "Verification Docs Concepts"
Cohesion: 0.23
Nodes (13): Evidence Levels, Logic Tool Module (logic.py), Consistency Checks (consistency.py), Counterexample Search (counterexamples.py), Formal Constraint Verification (Z3), Numerical Verification (numerical.py), Verification Orchestrator (orchestrator.py), Verification Outcomes (verified, refuted, inconclusive, numerically_verified) (+5 more)

### Community 96 - "Execution Limits"
Cohesion: 0.17
Nodes (8): ExecutionLimits, Return limits suitable for trusted local execution. This does not disable the…, Return a copy with a different wall-clock timeout., Resource limits for one execution request. Parameters ----------…, Return conservative defaults for LLM-generated code., Path, Initialize a sandbox. Parameters ---------- limits: Resource policy for…, Return the configured resource policy.

### Community 97 - "Verification Tool"
Cohesion: 0.19
Nodes (8): Any, High-level mathematical verification tools for Numerawis. This module provides…, Alias for :meth:`execute`., Return the internal/public tool schema., Expose mathematical claim verification. Parameters ---------- orchestrator:…, Initialize the verification tool., Verify a mathematical claim using the internal API. Parameters ----------…, VerificationTool

### Community 98 - "Changelog and Docs"
Cohesion: 0.17
Nodes (12): v0.1.0 - Initial Release, Architectural Rules, Dependency Direction Rule, Layered Architecture, Server Layer (MCP Application), Avoiding Circular Dependencies, GNU AGPL-3.0 License, Controlled Execution Subsystem (+4 more)

### Community 99 - "Serialization Roundtrip Tests"
Cohesion: 0.17
Nodes (12): loads(), Deserialize a JSON document. Parameters ---------- payload: JSON text. Returns…, Serializable mappings should survive a dumps/loads round trip., Nested JSON-compatible data should round-trip without alteration., NumPy values should be accepted through JSON normalization., loads should decode a JSON object into a Python mapping., loads should decode JSON arrays into Python lists., test_dumps_accepts_numpy_values() (+4 more)

### Community 100 - "Execution Docs Concepts"
Cohesion: 0.18
Nodes (11): Execution and Security Honesty, Execution Layer, Execution Limits, ExecutionRunner, Sandbox (Subprocess Isolation), Conservative Execution Policy, ExecutionLimits, Python Isolated Mode (-I -B) (+3 more)

### Community 101 - "Limits Validation"
Cohesion: 0.24
Nodes (9): LimitValidationError, ValueError, Execution resource limits for Numerawis. This module defines immutable…, Validate a positive finite floating-point limit., Validate a positive integer limit., Raised when an execution limit is invalid., Validate all configured limits., _validate_positive_float() (+1 more)

### Community 102 - "Logical Expression Model"
Cohesion: 0.22
Nodes (6): LogicError, ValueError, Evaluate the expression under a Boolean assignment. Parameters ----------…, Validate and copy a Boolean assignment., Base exception for logical expression errors., Validate the expression node.

### Community 103 - "Serialization Error Tests"
Cohesion: 0.22
Nodes (9): Raised when an object cannot be serialized safely., SerializationError, Malformed JSON should produce the serialization error type., Unsupported objects should produce a useful serialization failure., Unsupported objects should not silently become arbitrary strings., test_dumps_rejects_unserializable_object(), test_loads_rejects_invalid_json(), test_to_jsonable_rejects_unsupported_object() (+1 more)

### Community 104 - "Documentation Corpus"
Cohesion: 0.43
Nodes (8): Numerawis Changelog, Contributing to Numerawis, Numerawis Architecture, Numerawis Configuration, Numerawis Development Guide, Numerawis Mathematical Tools, Numerawis Verification, Numerawis README

### Community 105 - "Verification Principles"
Cohesion: 0.25
Nodes (8): Verification Remains Independent, Verification Layer, Verification Is Not Calculation, Verification-First Development, Verification Tool Module (verification.py), Numerical Testing Is Not Universal Proof, Principle: Independent Verification, verify_claim()

### Community 106 - "Counterexample Search Example"
Cohesion: 0.32
Nodes (7): CounterexampleResult, main(), Demonstrate counterexample-oriented verification with Numerawis. A…, Result of a finite counterexample search. Parameters ---------- found: Whether…, Search a finite candidate set for a failing input. Parameters ---------- claim:…, Run a finite counterexample-search demonstration., search_counterexample()

### Community 107 - "Execution Package"
Cohesion: 0.36
Nodes (5): Execution subsystem for Numerawis. The execution package provides controlled…, High-level execution runner for Numerawis. The runner coordinates source…, Subprocess isolation and resource-control primitives. The sandbox layer creates…, Raw result produced by the subprocess layer. Parameters ---------- return_code:…, SandboxResult

### Community 108 - "Numerical Check Model"
Cohesion: 0.25
Nodes (5): NumericalCheck, Evidence produced by randomized or deterministic numerical testing. Parameters…, Return whether every executed numerical sample passed., Return the numerical pass rate., Return a serializable representation.

### Community 109 - "Logical Expression AST"
Cohesion: 0.25
Nodes (5): LogicalExpression, Return a canonical human-readable representation., Parsed propositional logical expression. Parameters ---------- operator:…, Return whether this node is an atomic proposition., Return sorted unique atom names appearing in the expression.

### Community 110 - "Utility Layer Docs"
Cohesion: 0.29
Nodes (7): Logging Utility, Random RNG Utility, Serialization Utility, Utility Layer, Validation Utility, Reproducible Research, Principle: Reproducibility

### Community 111 - "SciPy Engine Docs"
Cohesion: 0.33
Nodes (3): SciPy backend adapter for numerical scientific computation., High-level differential-equation operations for Numerawis., High-level numerical optimization operations for Numerawis.

### Community 112 - "Counterexample Check Model"
Cohesion: 0.33
Nodes (4): CounterexampleCheck, Evidence produced by a counterexample-search procedure. Parameters ----------…, Return whether at least one counterexample was found., Return a serializable representation.

### Community 113 - "Verification Report Model"
Cohesion: 0.40
Nodes (4): Structured report returned by the verification orchestrator. Parameters…, Convert the report to the public Numerawis result format., Determine the precision label represented by the report., VerificationReport

### Community 114 - "Fake MCP Server Double"
Cohesion: 0.33
Nodes (4): FakeMCPServer, Any, Minimal server double implementing the registry's required API., Record a tool registration.

### Community 115 - "Dataclass Serialization Tests"
Cohesion: 0.33
Nodes (6): ExampleRecord, Dataclass instances should become JSON-compatible mappings., Dataclass used to test structured serialization., Dataclass results should be serializable., test_dumps_accepts_dataclasses(), test_to_jsonable_converts_dataclass()

### Community 119 - "Configuration Philosophy Docs"
Cohesion: 0.67
Nodes (3): Configuration Philosophy, Configuration Precedence, Security-Sensitive Configuration

## Knowledge Gaps
- **22 isolated node(s):** `Numerawis Changelog`, `v0.1.0 - Initial Release`, `Error Classification`, `GNU AGPL-3.0 License`, `Controlled Execution Subsystem` (+17 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **13 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `SympyEngine` connect `SymPy Engine Adapter` to `Arbitrary Precision Engine`, `Symbolic Verification`, `Validation Utilities`, `Expression Parsing`, `Equation Solving Tools`, `Linear Algebra Tools`, `SymPy Engine Tests`, `Engine Adapters Package`, `SymPy Operation Tests`, `Expression Normalization`, `MCP Application Entry`, `Calculus Tools`, `Symbolic Tools`, `Number Theory Tools`, `Example Programs`, `Probability Tools`?**
  _High betweenness centrality (0.046) - this node is a cross-community bridge._
- **Why does `MpmathEngine` connect `Arbitrary Precision Engine` to `Engine Adapters Package`, `MCP Application Entry`?**
  _High betweenness centrality (0.038) - this node is a cross-community bridge._
- **Why does `ToolRegistry` connect `Tool Registry` to `Tool Registration Integration`, `MCP Server Composition`, `MCP Server Integration Tests`, `MCP Application Entry`, `Server Tool Registry`, `Command-Line Entry Point`?**
  _High betweenness centrality (0.037) - this node is a cross-community bridge._
- **Are the 60 inferred relationships involving `SympyEngine` (e.g. with `main()` and `main()`) actually correct?**
  _`SympyEngine` has 60 INFERRED edges - model-reasoned connections that need verification._
- **Are the 55 inferred relationships involving `ValidationError` (e.g. with `SympyEngine` and `require()`) actually correct?**
  _`ValidationError` has 55 INFERRED edges - model-reasoned connections that need verification._
- **Are the 26 inferred relationships involving `ToolRegistry` (e.g. with `create_server()` and `NumerawisServer`) actually correct?**
  _`ToolRegistry` has 26 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Numerawis Changelog`, `v0.1.0 - Initial Release`, `Error Classification` to the rest of the system?**
  _22 weakly-connected nodes found - possible documentation gaps or missing edges._