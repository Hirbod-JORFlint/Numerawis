# Numerawis Mathematical Tools

## 1. Purpose

The `tools/` package is the primary mathematical interface exposed by
Numerawis.

Its purpose is to provide the LLM with meaningful mathematical operations
rather than exposing low-level functions from individual Python libraries.

The intended abstraction is:

```text
LLM request
    │
    ▼
mathematical tool
    │
    ▼
backend engine(s)
    │
    ▼
structured result
```

For example, the LLM should be able to request:

solve_equation()
differentiate()
integrate()
eigenvalues()
sample_distribution()
optimize()
solve_ode()
check_sat()

without needing to know whether the underlying computation is performed by
SymPy, NumPy, SciPy, mpmath, Z3, or another backend.

This abstraction is one of the central design principles of Numerawis.

## 2. Tool Layer vs Engine Layer

The distinction between tools and engines is fundamental.

### Tools

Tools answer questions such as:

"Solve this equation."

"Differentiate this expression."

"Find the eigenvalues of this matrix."

"Verify this mathematical claim."

### Engines

Engines answer questions such as:

"How do I perform this operation using SymPy?"

"How do I perform this numerical calculation using NumPy?"

"How do I solve this constraint system using Z3?"

The conceptual relationship is:

                    Mathematical intent
                           │
                           ▼
                    ┌──────────────┐
                    │     tool     │
                    └──────┬───────┘
                           │
                ┌──────────┼──────────┐
                ▼          ▼          ▼
             SymPy       NumPy       Z3
             engine      engine     engine

The LLM interacts with the first layer.

The engine layer remains an implementation detail whenever possible.

## 3. Tool Categories

The intended tool layer contains the following mathematical categories:

tools/
├── arithmetic.py
├── symbolic.py
├── equations.py
├── calculus.py
├── linear_algebra.py
├── probability.py
├── statistics.py
├── optimization.py
├── differential_equations.py
├── dynamical_systems.py
├── pde.py
├── number_theory.py
├── combinatorics.py
├── geometry.py
├── simulation.py
├── logic.py
├── visualization.py
├── numerical_analysis.py
├── verification.py
├── analysis.py
├── domain.py
├── reasoning.py
├── graph_theory.py
├── sequences_series.py
├── complex_analysis.py
├── tensor.py
├── algebraic.py
├── units.py
├── intervals.py
├── transforms.py
└── autodiff.py

Each module groups operations according to mathematical purpose rather than
backend library.

## 4. Arithmetic

arithmetic.py provides basic mathematical computation.

Typical responsibilities include:

arithmetic evaluation;
integer and floating-point operations;
powers;
roots;
ratios;
basic numerical transformations;
expression evaluation where appropriate.

The arithmetic layer should provide predictable results for simple
calculations without requiring the caller to understand a particular
numerical backend.

Conceptually:

calculate("2 + 3 * 4")
        │
        ▼
       14

For numerical operations, the returned result should retain enough metadata
to communicate whether the result is exact or approximate.

## 5. Symbolic Mathematics

symbolic.py provides symbolic mathematical manipulation.

Typical responsibilities include:

symbolic simplification;
expansion;
factorization;
symbolic substitution;
symbolic differentiation;
symbolic integration;
symbolic transformations;
expression manipulation.

For example:

x**2 + 2*x + 1
        │
        ▼
     factor
        │
        ▼
   (x + 1)**2

The symbolic tool should preserve exact symbolic structure whenever the
operation permits it.

Symbolic results should not automatically be converted into floating-point
values.

## 6. Equation Solving

equations.py provides equation and system solving.

Typical responsibilities include:

solving scalar equations;
solving polynomial equations;
solving systems;
handling symbolic unknowns;
identifying candidate solutions;
reporting conditions or assumptions when relevant.

A typical conceptual request is:

solve_equation(
    "x**2 - 5*x + 6 = 0",
    variable="x"
)

which should produce candidate solutions corresponding to:

x = 2
x = 3

Equation solving and solution verification should remain conceptually
separate.

A solver produces candidates.

Verification checks whether those candidates satisfy the original problem.

## 7. Calculus

calculus.py provides symbolic and numerical calculus operations.

Typical responsibilities include:

differentiation;
integration;
limits;
series expansions;
gradients;
Jacobians;
Hessians;
related calculus transformations.

A symbolic derivative can be represented conceptually as:

d/dx (x**3 + x)
       │
       ▼
3*x**2 + 1

Where an operation requires numerical approximation, the result should make
the numerical nature of the computation explicit.

## 8. Linear Algebra

linear_algebra.py provides operations on vectors and matrices.

Typical responsibilities include:

matrix multiplication;
matrix addition;
determinants;
inverses;
rank;
eigenvalues;
eigenvectors;
singular-value decomposition;
decompositions;
norms;
solving linear systems;
matrix conditioning.

For example:

matrix
   │
   ├──► determinant
   ├──► rank
   ├──► eigenvalues
   ├──► eigenvectors
   └──► decomposition

Numerical linear algebra should preserve relevant diagnostic information such
as conditioning or convergence where the underlying operation provides it.

## 9. Probability

probability.py provides probability and distribution operations.

Typical responsibilities include:

probability distributions;
probability mass/density functions;
cumulative distribution functions;
sampling;
expectation;
variance;
quantiles;
random-variable transformations;
probabilistic calculations.

For stochastic operations, reproducibility should be supported where
appropriate.

A stochastic result should distinguish:

exact analytical result

from:

Monte Carlo estimate

The latter is an estimate and should not be represented as though it were an
exact symbolic value.

## 10. Statistics

statistics.py provides statistical computation and inference.

Typical responsibilities include:

descriptive statistics;
means and variances;
covariance and correlation;
statistical tests;
confidence intervals;
regression;
statistical inference;
distribution fitting.

Where applicable, results should communicate:

estimated quantities;
uncertainty;
sample size;
assumptions;
relevant diagnostics.

A statistical estimate should not be represented as an exact mathematical
identity.

## 11. Optimization

optimization.py provides numerical and mathematical optimization.

Typical responsibilities include:

minimization;
maximization;
constrained optimization;
unconstrained optimization;
root-finding where appropriate;
objective evaluation;
optimization diagnostics.

A typical conceptual flow is:

objective
    │
    ▼
constraints
    │
    ▼
optimization
    │
    ├──► solution
    ├──► objective value
    ├──► convergence
    └──► diagnostics

Numerical optimization results should preserve convergence information when
available.

A returned candidate should not automatically be described as a global
optimum unless the underlying method and mathematical conditions justify that
claim.

## 12. Differential Equations

differential_equations.py provides operations for differential equations.

Typical responsibilities include:

ordinary differential equations;
initial-value problems;
boundary-value problems;
symbolic differential-equation solving;
numerical integration;
system dynamics;
solution evaluation.

A numerical ODE result is inherently dependent on numerical settings such as:

solver;
tolerances;
step-size policy;
integration interval;
initial conditions.

Those settings should remain available as diagnostics when they materially
affect interpretation.

## 13. Number Theory

number_theory.py provides computational number-theoretic operations.

Typical responsibilities include:

divisibility;
primality;
factorization;
greatest common divisors;
least common multiples;
modular arithmetic;
integer equations;
congruences.

Number-theoretic results should preserve exact integer semantics whenever
possible.

For example:

factor(360)
    │
    ▼
2^3 * 3^2 * 5

Exact integer arithmetic should not unnecessarily pass through floating-point
representations.

## 14. Combinatorics

combinatorics.py provides discrete mathematical operations.

Typical responsibilities include:

permutations;
combinations;
factorials;
arrangements;
counting problems;
recurrence-related calculations;
combinatorial identities.

For large integer results, exact integer arithmetic should be preferred over
floating-point approximations.

## 15. Geometry

geometry.py provides computational geometry operations.

Typical responsibilities include:

distances;
angles;
intersections;
geometric transformations;
areas;
volumes;
coordinate geometry;
geometric relationships.

Where a geometric quantity can be represented exactly, exact symbolic or
rational representations should be preferred where practical.

## 16. Simulation

simulation.py provides scientific and stochastic simulation capabilities.

Typical responsibilities include:

Monte Carlo experiments;
random-process simulation;
numerical experiments;
repeated sampling;
parameter sweeps;
stochastic model evaluation.

Simulation results should clearly distinguish:

simulation parameters
random seed
sample count
estimated quantity
uncertainty

from deterministic analytical results.

Reproducibility is particularly important for simulation.

When randomness is involved, an explicit seed should be supported where the
operation permits it.

## 17. Logic

logic.py provides formal logical and constraint-solving operations.

Typical responsibilities include:

Boolean expressions;
satisfiability;
logical constraints;
symbolic predicates;
satisfiability checking;
model extraction where supported.

The conceptual operation:

check_sat(constraints)

may be implemented through a formal solver such as Z3.

The important architectural distinction is that the LLM requests a logical
operation while the underlying solver remains an engine implementation detail.

## 18. Visualization

visualization.py provides mathematical visualization capabilities.

Typical responsibilities include:

plotting functions;
plotting numerical data;
mathematical diagrams;
visualizing distributions;
visualizing simulation results;
generating figures.

Visualization is primarily an output-producing operation rather than a
replacement for numerical or symbolic computation.

A plotting operation should therefore remain separate from the underlying
mathematical calculation.

For example:

calculate data
      │
      ▼
visualize data
      │
      ▼
figure

The visualization engine may use Matplotlib while the higher-level tool
remains backend-independent.

## 19. Numerical Analysis

numerical_analysis.py provides diagnostics and methods for understanding
numerical computation.

Typical responsibilities include:

numerical stability;
convergence analysis;
error estimation;
conditioning;
precision comparisons;
approximation diagnostics;
numerical method comparison.

This layer is particularly important when a numerical result could be
misleading despite appearing plausible.

A numerical result should ideally communicate not only:

result = 1.2345

but also relevant information such as:

method
precision
error estimate
convergence status
conditioning

when those quantities are available.

## 20. Verification Tool

verification.py provides the high-level interface to Numerawis'
independent verification subsystem.

This is conceptually different from simply calculating an expression.

The intended architecture is:

                     verify_claim()
                           │
                ┌──────────┼──────────┐
                ▼          ▼          ▼
             symbolic   numerical    formal
               check      testing     checking
                │          │          │
                └──────────┼──────────┘
                           ▼
                    counterexample
                       search
                           │
                           ▼
                    precision checks
                           │
                           ▼
                     final verdict

A verification request can therefore combine several complementary
computational methods.

Possible outcomes include:

verified
refuted
inconclusive
numerically_verified

The exact verdict depends on the evidence available and the verification
strategy.

## 21. High-Level Analysis Tools

analysis.py provides structured, evidence-oriented analysis workflows that
compose lower-level primitives into coherent mathematical profiles.

Unlike primitive tools that perform a single operation, analysis tools
orchestrate existing symbolic and numerical engines and return a complete
profile with explicit assumptions, warnings, and verification notes.

The available analysis tools are:

```text
analyze_expression
    Classification, degree, domain restrictions, zeros, singularities,
    derivative, series, limits, and optional numerical characteristics of
    an expression.
    Parameters: expression (str); variable (str, optional); numeric
    (bool, optional, default False).

analyze_matrix
    Dimensions, rank, determinant, trace, symmetry, invertibility,
    eigenvalues, eigenvectors, characteristic polynomial, transpose, and
    numeric diagnostics (condition number, norms, definiteness) for
    numeric square matrices.
    Parameters: matrix (list[list]); variable (str, optional, default
    'lambda').

analyze_function
    Domain, parity, first/second derivatives, critical points, extrema
    classification, singularities, asymptotes, limits, Taylor series, and
    optional numerical sampling and monotonicity intervals.
    Parameters: expression (str); variable (str); start (float,
    optional); end (float, optional); numeric (bool, optional, default
    False).

analyze_distribution
    Density/PMF formula, moments (mean, variance, skewness, kurtosis),
    entropy, and optional descriptive statistics plus moment comparison
    for observed data.
    Parameters: distribution (str); parameters (dict[str, float],
    optional); observations (list[float], optional).
    Supported distributions: normal, uniform, exponential, gamma, beta,
    chi_square, student_t, lognormal, weibull, binomial, poisson.

analyze_dynamical_system
    Equilibria, symbolic Jacobian, local stability at each equilibrium,
    and an optional numerical trajectory for an autonomous ODE system.
    Parameters: equations (list[str]); variables (list[str]);
    initial_state (list[float], optional); t_span (list[float],
    optional).
```

Analysis results use the standard Numerawis result envelope and clearly
distinguish symbolic (exact) properties from numerical diagnostics. Local
stability conclusions are statements about the linearization, not global
stability proofs.

## 22. Domain Analysis

domain.py provides structured analysis of real-domain restrictions for
symbolic expressions.

The primary tool is `domain_analysis`, which reasons about:

division by zero;
square roots of negative numbers;
logarithms of non-positive values;
inverse trigonometric function domains;
fractional powers;
nested expressions;
user-specified assumptions.

Domain restrictions propagate into symbolic solving, verification,
calculus, and analysis tools when appropriate.

The result distinguishes:

the domain description;
restriction details;
singularities;
undefined points;
simplified domain;
assumptions and warnings.

## 23. Reasoning and Verification Tools

reasoning.py provides high-level reasoning and verification workflows
that compose existing deterministic primitives into structured
mathematical evidence.

These tools do not invent mathematical answers; they orchestrate
independent evidence and report limitations.

Available reasoning tools:

verify_numerical_result
    Verify a numerical result using multiple independent methods
    (symbolic, numerical, high-precision). Reports agreement as evidence.

proof_evidence
    Gather structured evidence for a mathematical claim using independent
    stages (symbolic, numerical, counterexample search). Clearly
    distinguishes evidence from proof.

compare_root_methods
    Compare multiple root-finding methods (Newton, secant, Brent,
    bisection) on the same equation. Reports agreement as evidence.

compare_optimizers
    Compare multiple optimization methods (Nelder-Mead, BFGS, Powell,
    etc.) on the same objective. Reports agreement as evidence.

compare_derivatives
    Compare symbolic, numerical, automatic-differentiation, and
    high-precision derivatives of the same expression at a given point.
    Reports agreement as evidence. Automatic differentiation is exact up
    to floating-point rounding and serves as an independent check on both
    symbolic and finite-difference results; it is reported as skipped,
    with a reason, for derivative orders above one.

compare_numerical_methods
    Dispatch harness that compares independent numerical methods on the
    same problem and reports agreement as verification evidence.
    problem_type selects the specialized workflow: 'derivative'
    (symbolic vs finite differences vs AD vs high precision),
    'integration' (trapezoidal refinement vs adaptive quadrature),
    'root_finding' (Newton, secant, Brent, bisection), or 'ode'
    (explicit Euler vs RK4). Returns per-method results with discrepancy
    analysis.

compare_ode_methods
    Compare multiple ODE numerical methods on the same initial-value
    problem. Reports agreement as evidence of numerical stability.

find_counterexample
    Search for a counterexample where a mathematical predicate evaluates
    to false. Uses random sampling within bounds.

These results explicitly distinguish evidence from proof and report
limitations, assumptions, and warnings.

## 24. Graph Theory

graph_theory.py provides computational graph-theory operations.

Typical responsibilities include:

graph construction and representation;
shortest path (BFS/Dijkstra);
all-pairs shortest paths;
minimum spanning tree (Kruskal);
maximum flow (Edmonds-Karp);
connected components;
strongly connected components (Tarjan);
topological sort (Kahn);
bipartite checking;
graph coloring (greedy);
degree centrality;
tree checking.

Graph operations use clear node/edge representations and support both
directed and undirected graphs with optional edge weights.

## 25. Sequences and Series

sequences.py provides operations on mathematical sequences and series.

Typical responsibilities include:

sequence generation from closed-form formulas;
sequence limit computation;
sequence convergence analysis (monotonicity, boundedness);
series convergence analysis (ratio test);
symbolic finite and infinite series summation;
linear recurrence relation solving (rsolve);
recurrence-based sequence generation;
asymptotic growth analysis.

Results distinguish exact symbolic quantities from numerical
approximations and clearly state convergence status.

## 26. Complex Analysis

complex_analysis.py provides operations on complex-valued functions.

Typical responsibilities include:

complex expression simplification;
real and imaginary part extraction;
complex conjugate and modulus;
polar form conversion;
complex polynomial root finding;
residue computation;
singularity finding and classification;
vertical, horizontal, and oblique asymptote detection.

Results clearly distinguish real-domain assumptions from complex-domain
assumptions.

## 27. Tensor Mathematics

tensors.py provides operations on multi-dimensional arrays and tensors.

Typical responsibilities include:

outer (tensor) product;
tensor contraction (trace along axes);
tensor transpose along specified axes;
Kronecker product of matrices;
Einstein summation notation;
tensor norms;
tensor dot product (matmul).

Tensor operations validate shapes rigorously and reuse NumPy semantics
where appropriate.

## 28. Algebraic Numbers

algebraic_numbers.py provides operations on exact algebraic quantities.

Typical responsibilities include:

rational approximation with bounded denominator;
continued-fraction representation and convergents;
minimal polynomial of algebraic numbers;
exact symbolic comparison of expressions;
algebraic number simplification and radical reduction.

These tools preserve exact arithmetic when available and report
approximation error when floating-point conversion is necessary.

## 29. Units and Dimensional Analysis

units.py provides quantity arithmetic and dimensional consistency
checking on top of SymPy's unit system.

Typical responsibilities include:

unit conversion between compatible units;
dimensional consistency checking of expressions;
simplification of compound units;
addition and multiplication of physical quantities;
verification of physical equations combining symbolic and
dimensional evidence.

Dimensional consistency is necessary but not sufficient for an
equation to be physically correct; results distinguish these levels
of evidence.

## 30. Interval Arithmetic

intervals.py provides certified bounds using interval arithmetic via
mpmath's interval context.

Typical responsibilities include:

rigorous evaluation enclosures over an input interval;
interval addition and multiplication with guaranteed enclosures;
certified integral bounds via interval partitioning;
certified root search combining interval screening with bisection;
certified enclosures of n-th roots.

Interval results are rigorous enclosures: the true value is contained
in the reported bounds. This is distinct from a point estimate or an
asymptotic error estimate, and unbounded ranges are reported
explicitly rather than silently truncated.

## 31. Partial Differential Equations

pde.py provides finite-difference solvers for standard PDEs on
structured grids.

Typical responsibilities include:

heat equation (explicit FTCS and Crank-Nicolson schemes) with CFL
stability diagnostics;
wave equation with CFL condition reporting;
Laplace equation solved by Jacobi, Gauss-Seidel, or SOR relaxation;
Poisson equation with configurable source terms;
explicit boundary-condition support (Dirichlet and Neumann);
convergence histories and residuals.

Solvers report stability numbers (CFL/Fourier) so that unreliable
configurations are visible instead of silently producing inaccurate
results.

## 32. Dynamical Systems

dynamical_systems.py builds on the ODE subsystem to analyze autonomous
systems.

Typical responsibilities include:

equilibrium finding for autonomous ODE systems;
symbolic Jacobian computation and evaluation at equilibria;
local stability classification from eigenvalues;
phase-portrait construction;
nullcline computation;
Lyapunov exponent estimation;
bifurcation analysis over a parameter range.

Local linearization provides local evidence only; global stability is
not implied and results state this limitation explicitly.

## 33. Integral Transforms

transforms.py provides symbolic integral transforms where the
symbolic backend supports closed forms.

Typical responsibilities include:

Fourier transform and inverse Fourier transform;
Laplace transform and inverse Laplace transform;
Z-transform and inverse Z-transform.

Exact symbolic forms are preserved when available; expressions
without closed-form transforms are reported as such rather than
returning misleading numerical approximations.

## 34. Automatic Differentiation

autodiff.py exposes exact derivative computation via forward-mode
automatic differentiation. The backend is a dependency-free engine
that propagates truncated Taylor arithmetic through expression trees,
honoring the project's dependency discipline (no JAX requirement).

Typical responsibilities include:

exact gradients at evaluation points;
value, gradient, and symmetric Hessian via second-order carriers;
Jacobian matrices of vector-valued outputs;
Jacobian-vector products (J @ v) via directional seeding;
vector-Jacobian products (v^T @ J) via weighted-output gradients.

Results are exact up to floating-point rounding: unlike finite
differences there is no truncation error, which makes AD an
independent evidence source in verification workflows such as
compare_derivatives. Domain violations raise typed errors, functions
without known derivatives are rejected explicitly, and non-finite
results are never returned silently.

## 35. Structured Results

Numerawis tools should return structured results rather than exposing raw
backend return values whenever the operation crosses the MCP/tool boundary.

A conceptual result has the form:

{
  "status": "success",
  "result": "...",
  "method": "sympy",
  "precision": "exact",
  "error_estimate": null,
  "assumptions": [],
  "warnings": [],
  "verification": {
    "symbolic": true,
    "numerical": true
  }
}

This is a conceptual schema rather than a requirement that every operation
contain every field.

Different operations may require different result structures.

The important properties are:

predictable structure;
explicit status;
computational provenance;
precision information;
diagnostics;
assumptions;
warnings;
verification evidence when applicable.

## 36. Exact vs Approximate Results

Tools should distinguish exact mathematical results from numerical
approximations.

For example:

exact:
1 / 3

is different from:

approximate:
0.3333333333333333

Similarly:

symbolic:
sqrt(2)

is different from:

numerical:
1.4142135623730951

The result metadata should preserve this distinction whenever the operation
supports it.

## 37. Numerical Uncertainty

Numerical operations may produce errors arising from:

floating-point representation;
truncation;
discretization;
iterative convergence;
stochastic sampling;
approximation;
ill-conditioning.

Tools should expose useful diagnostics when the underlying engine provides
them.

For example:

{
  "status": "success",
  "result": 1.4142135623730951,
  "method": "double_precision",
  "precision": "float64",
  "error_estimate": "..."
}

The exact representation depends on the operation.

The tool should not manufacture a false error estimate merely to fill a
schema field.

## 38. Assumptions

Symbolic operations may depend on assumptions.

For example, an expression involving a square root, logarithm, or denominator
may have different behavior depending on the domain.

When assumptions materially affect the result, they should be communicated
through the structured result.

Conceptually:

{
  "status": "success",
  "result": "...",
  "assumptions": [
    "x > 0"
  ]
}

The purpose is to prevent the LLM from interpreting a conditional symbolic
result as an unconditional mathematical statement.

## 39. Warnings

Warnings should communicate meaningful computational limitations.

Examples include:

ill-conditioned matrix
numerical convergence not reached
precision may be insufficient
solution depends on assumptions
finite numerical testing only
Monte Carlo uncertainty is non-negligible

Warnings should not be used as a substitute for exceptions.

An operation that cannot produce a valid result should return an appropriate
failure rather than hiding the problem in a warning.

## 40. Tool Independence

Tools should remain as independent as practical.

A tool should not assume that a particular backend library is always
available unless that backend is a mandatory project dependency.

For example:

symbolic tool
     │
     ▼
SympyEngine

should not imply that:

probability tool
     │
     ▼
SymPy

must also be used.

Different mathematical tasks may use different engines or combine multiple
engines.

## 41. Multi-Engine Operations

Some operations benefit from multiple computational approaches.

For example, a verification operation may use:

SymPy
  +
NumPy
  +
mpmath
  +
Z3

The high-level tool should coordinate those methods without exposing their
internal APIs to the caller.

This is especially important for verification.

A conceptual workflow is:

claim
 │
 ├──► symbolic engine
 │
 ├──► numerical engine
 │
 ├──► high-precision engine
 │
 └──► formal engine
          │
          ▼
       evidence
          │
          ▼
       verdict

## 42. Tool Registration

The MCP server is responsible for exposing the appropriate high-level
operations.

The server should register mathematical tools rather than raw engine
methods.

Prefer:

calculate
solve_equation
differentiate
integrate
verify_claim

over exposing:

sympy.solve
numpy.linalg.eig
scipy.optimize.minimize

directly.

This keeps the MCP interface aligned with mathematical intent.

## 43. Input Validation

Tool inputs should be validated before reaching a backend.

Validation should identify:

missing required arguments;
invalid types;
malformed expressions;
invalid numerical ranges;
incompatible dimensions;
invalid solver parameters;
unsupported combinations of options.

Invalid input should produce a structured Numerawis error rather than an
unhandled backend exception.

Parsing and model validation should be reused where appropriate rather than
duplicated independently in every tool.

## 44. Error Boundaries

Backend exceptions should not normally leak directly through the MCP
interface.

The conceptual flow is:

backend exception
       │
       ▼
engine boundary
       │
       ▼
Numerawis error/result
       │
       ▼
tool
       │
       ▼
MCP response

This allows the caller to receive consistent errors even when different
mathematical engines use different exception hierarchies.

## 45. Reproducibility

Tools involving randomness should support reproducible execution when
appropriate.

This includes:

probability sampling;
Monte Carlo simulation;
randomized numerical testing;
stochastic optimization.

A reproducible computation should record or expose its random seed where
appropriate.

Conceptually:

seed
 │
 ▼
random generator
 │
 ▼
simulation
 │
 ▼
result

A stochastic result without its relevant experimental configuration can be
difficult to reproduce or audit.

## 46. Verification Should Challenge Results

The verification tool should not merely call the same calculation pathway
again.

For example, if a symbolic calculation produces:

x = 2

a useful verification path may instead substitute the candidate back into the
original equation.

For a numerical claim, verification may use:

independent numerical samples;
higher precision;
an alternative formulation;
symbolic simplification;
formal constraints;
counterexample search.

The purpose is to provide independent evidence rather than superficial
repetition.

## 47. Tool Development Workflow

When adding a new mathematical capability, use the following sequence:

1. Define the mathematical operation
              │
              ▼
2. Identify required models
              │
              ▼
3. Determine parsing requirements
              │
              ▼
4. Identify suitable backend engine(s)
              │
              ▼
5. Implement the high-level tool
              │
              ▼
6. Add validation and structured errors
              │
              ▼
7. Add verification where appropriate
              │
              ▼
8. Add unit tests
              │
              ▼
9. Add integration tests
              │
              ▼
10. Add an example
              │
              ▼
11. Document the operation

This workflow preserves the separation between mathematical intent,
implementation, and verification.

## 48. Testing Tools

Each tool should have tests at the appropriate level.

### Unit tests

Test:

valid inputs;
invalid inputs;
boundary conditions;
deterministic results;
error handling;
result structure.

### Integration tests

Test:

MCP request
    │
    ▼
server
    │
    ▼
tool
    │
    ▼
engine
    │
    ▼
structured result

### Verification tests

For operations that produce mathematical claims, test whether independent
verification correctly distinguishes:

verified
refuted
inconclusive

### Example tests

Examples should remain executable documentation and should expose a clear
entry point.

## 49. Performance Considerations

The tool layer should avoid unnecessary conversions between representations.

For example:

text
  ▼
parser
  ▼
symbolic object
  ▼
engine

is preferable to repeatedly converting:

text
  ▼
symbolic
  ▼
text
  ▼
symbolic

when those conversions provide no value.

For numerical operations, avoid unnecessary copies of large arrays or
matrices.

For expensive operations, the tool should expose useful diagnostics such as
iteration count, convergence status, or timing where appropriate.

## 50. Safety Considerations

Mathematical tools are not automatically safe merely because they perform
mathematics.

Potential resource-intensive operations include:

very large matrix operations;
expensive symbolic simplification;
difficult integer factorization;
nonlinear optimization;
high-precision calculations with very large precision;
enormous simulations;
combinatorial enumeration.

Resource limits should therefore be enforced at appropriate application or
execution boundaries.

A tool should not silently accept parameters that can cause unbounded
resource consumption.

## 51. Tool Layer Contract

The high-level tool layer should satisfy these general properties:

              ┌──────────────────────┐
              │     Mathematical     │
              │        intent        │
              └──────────┬───────────┘
                         │
                         ▼
              ┌──────────────────────┐
              │        Tool          │
              ├──────────────────────┤
              │ validate input       │
              │ normalize request    │
              │ select backend       │
              │ execute operation    │
              │ structure result     │
              │ expose diagnostics   │
              └──────────┬───────────┘
                         │
                         ▼
              ┌──────────────────────┐
              │     Engine(s)        │
              └──────────────────────┘

The tool is therefore more than a thin alias around a library function.

It is the boundary at which mathematical intent becomes a controlled,
structured computational operation.

## 52. Relationship to the Verification Layer

The tools layer performs mathematical operations.

The verification layer evaluates evidence about claims.

This can be represented as:

tools
  │
  ├──► calculate
  ├──► solve
  ├──► differentiate
  ├──► integrate
  └──► optimize
          │
          ▼
      mathematical
        result
          │
          ▼
verification
          │
          ├──► symbolic evidence
          ├──► numerical evidence
          ├──► precision evidence
          ├──► counterexample evidence
          └──► consistency evidence

This separation should remain intact as the project grows.

## 53. Module-Level Tool API

Each tool module exposes a small, predictable public surface in addition to
its tool class:

a lazy singleton accessor named `get_*_tool()` that returns the module's
default tool instance;

module-level function wrappers that delegate to that instance;

an explicit `__all__` so wildcard imports stay predictable.

For example:

```text
from numerawis.tools.arithmetic import calculate
from numerawis.tools.equations import solve_equation
from numerawis.tools.linear_algebra import eigenvalues
from numerawis.tools.probability import sample_distribution
from numerawis.tools.differential_equations import solve_ode
from numerawis.tools.logic import check_sat
```

The accessors are:

```text
arithmetic              get_arithmetic_tool()
symbolic                get_symbolic_tool()
calculus                get_calculus_tool()
equations               get_equation_tool()
linear_algebra          get_linear_algebra_tool()
probability             get_probability_tool()
optimization            get_optimization_tool()
differential_equations  get_differential_equations_tool()
logic                   get_logic_tool()
verification            get_verification_tool()
analysis                get_analysis_tool()
```

The module-level wrappers are thin facades over the corresponding tool
methods:

```text
arithmetic              calculate, add, subtract, multiply, divide
symbolic                simplify, expand, factor, substitute,
                        cancel_expression, apart_expression,
                        together_expression, compare_expressions,
                        expression_symbols, expression_to_latex
calculus                differentiate, integrate, limit, series,
                        gradient, hessian, taylor_polynomial,
                        directional_derivative, stationary_points
equations               solve_equation
linear_algebra          eigenvalues, eigenvectors, determinant,
                        inverse_matrix, solve_linear_system,
                        matrix_rank, trace, transpose, matrix_multiply,
                        is_symmetric, is_invertible,
                        characteristic_polynomial, matrix_norm,
                        matrix_condition
probability             sample_distribution, bayes_theorem,
                        binomial_probability, binomial_distribution,
                        binomial_mean, binomial_variance, expectation,
                        discrete_variance, covariance,
                        conditional_probability, probability_mass_check
statistics              statistics_mean, statistics_variance,
                        statistics_correlation, statistics_summary,
                        confidence_interval_mean, entropy,
                        independent_t_test, kurtosis, normality_test,
                        one_sample_t_test, skewness,
                        spearman_correlation, standard_deviation,
                        z_scores, linear_regression,
                        polynomial_regression, fit_distribution
optimization            optimize, minimize_scalar, global_optimize,
                        least_squares, grid_search
differential_equations  solve_ode
number_theory           gcd, lcm, is_prime, prime_factors,
                        modular_power, euler_totient, moebius_mu
combinatorics           factorial, permutations, combinations
geometry                distance, triangle_area, circle_properties,
                        sphere_properties
simulation              monte_carlo_mean, monte_carlo_integral,
                        bootstrap_mean
logic                   check_sat
numerical_analysis      numerical_differentiate, numerical_integrate,
                        find_root, interpolate, condition_number,
                        stability_analysis, richardson_extrapolation,
                        derivative_convergence,
                        compare_integration_methods
visualization           plot_function, plot_scatter, plot_histogram,
                        plot_lines, plot_heatmap, compare_series,
                        plot_error, plot_convergence
verification            verify_claim
analysis                analyze_expression, analyze_matrix,
                        analyze_function, analyze_distribution,
                        analyze_dynamical_system, domain_analysis
reasoning               verify_numerical_result, proof_evidence,
                        compare_root_methods, compare_optimizers,
                        compare_derivatives
```

The top-level `numerawis.tools` package re-exports all module-level
wrappers for convenience:

```text
from numerawis.tools import (
    add, subtract, multiply, divide, calculate,
    simplify, expand, factor, substitute,
    cancel_expression, apart_expression, together_expression,
    compare_expressions, expression_symbols, expression_to_latex,
    calculus_differentiate, calculus_integrate, calculus_limit,
    calculus_series, gradient, hessian, taylor_polynomial,
    directional_derivative, stationary_points,
    solve_equation, eigenvalues, eigenvectors, determinant,
    inverse_matrix, solve_linear_system, matrix_rank, trace,
    transpose, matrix_multiply, is_symmetric, is_invertible,
    characteristic_polynomial, matrix_norm, matrix_condition,
    sample_distribution, bayes_theorem, binomial_probability,
    binomial_distribution, binomial_mean, binomial_variance,
    expectation, discrete_variance, covariance,
    conditional_probability, probability_mass_check,
    statistics_mean, statistics_variance, statistics_correlation,
    statistics_summary, confidence_interval_mean, entropy,
    independent_t_test, kurtosis, normality_test,
    one_sample_t_test, skewness, spearman_correlation,
    standard_deviation, z_scores, linear_regression,
    polynomial_regression, fit_distribution,
    optimize, minimize_scalar, global_optimize, least_squares,
    grid_search, gcd, lcm, is_prime, prime_factors, modular_power,
    euler_totient, moebius_mu,
    factorial, permutations, combinations,
    distance, triangle_area, circle_properties, sphere_properties,
    monte_carlo_mean, monte_carlo_integral, bootstrap_mean,
    check_sat,
    numerical_differentiate, numerical_integrate, find_root,
    interpolate, condition_number, stability_analysis,
    richardson_extrapolation, derivative_convergence,
    compare_integration_methods,
    verify_claim, verify_numerical_result, proof_evidence,
    compare_root_methods, compare_optimizers, compare_derivatives,
    compare_ode_methods, find_counterexample,
    analyze_expression, analyze_matrix, analyze_function,
    analyze_distribution, analyze_dynamical_system, domain_analysis,
)
```

## 54. MCP Wrappers

The `mcp_wrappers.py` module provides MCP-compatible wrapper functions for
tools whose underlying implementations accept `Callable` parameters.

The MCP protocol requires JSON-serializable parameter types. Tools such as
`solve_ode`, `optimize`, `monte_carlo_integral`, `find_root`,
`numerical_differentiate`, `numerical_integrate`, `compare_ode_methods`,
and `find_counterexample` accept Python `Callable` objects that cannot be
serialized to JSON Schema.

The `mcp_wrappers` module bridges this gap by accepting string expressions
instead of callables:

```text
LLM request (string expression)
        │
        ▼
mcp_wrappers function
        │
        ▼
SymPy expression parser
        │
        ▼
callable function
        │
        ▼
underlying tool (e.g. DifferentialEquationsTool)
        │
        ▼
structured result
```

For example, instead of requiring a callable `f(t, y)`, the
`solve_ode` MCP wrapper accepts:

```text
solve_ode(
    expression="-y",
    independent_variable="t",
    dependent_variable="y",
    t_span=[0, 10],
    initial_state=[1.0],
)
```

The wrapper internally converts the expression string into a callable
function and delegates to the underlying tool.

The available MCP wrappers are:

```text
solve_ode                 ODE right-hand side as expression string
optimize                  objective function as expression string
minimize_scalar           1-D scalar objective as expression string
global_optimize           multivariable objective as expression string
least_squares             residual expressions as strings
grid_search               objective expression as string
monte_carlo_integral      integrand as expression string
monte_carlo_mean          function as expression string
find_root                 function as expression string
numerical_differentiate    function as expression string
numerical_integrate       integrand as expression string
derivative_convergence    function as expression string
compare_integration_methods integrand as expression string
compare_methods           ODE right-hand side as expression string
find_counterexample       predicate as expression string
```

## 55. MCP Tool Registration

The server layer registers all mathematical tools as MCP tools with
descriptive parameter documentation.

The registration happens in `server/app.py` inside
`_register_builtin_tools()`. Each tool is registered with:

* a unique MCP tool name;
* the corresponding function callable;
* a comprehensive description explaining the mathematical operation,
  its parameters, and return value.

Tools that accept only JSON-serializable types (strings, numbers, lists,
booleans) are registered directly. Tools that require `Callable` or
`ndarray` parameters are wrapped through `mcp_wrappers` to provide
MCP-compatible interfaces.

The current MCP tool set covers 187 tools across all mathematical
domains:

```text
Arithmetic:            calculate, add, subtract, multiply, divide

Symbolic:              simplify, expand, factor, substitute,
                       cancel_expression, apart_expression,
                       together_expression, compare_expressions,
                       expression_symbols, expression_to_latex

Calculus:              differentiate, integrate, limit, series,
                       gradient, hessian, taylor_polynomial,
                       directional_derivative, stationary_points

Equations:             solve_equation, solve_ode

Linear Algebra:        eigenvalues, eigenvectors, determinant,
                       inverse_matrix, solve_linear_system,
                       matrix_rank, trace, transpose, matrix_multiply,
                       is_symmetric, is_invertible,
                       characteristic_polynomial, matrix_norm,
                       matrix_condition, matrix_add, matrix_subtract,
                       matrix_power, lu_decomposition,
                       qr_decomposition, svd_decomposition,
                       cholesky_decomposition, is_positive_definite,
                       is_orthogonal

Probability:           sample_distribution, bayes_theorem,
                       binomial_probability, binomial_distribution,
                       binomial_mean, binomial_variance, expectation,
                       discrete_variance, covariance,
                       conditional_probability, probability_mass_check,
                       distribution_pdf, distribution_cdf,
                       distribution_quantile, distribution_mean,
                       distribution_variance, distribution_entropy,
                       distribution_sample

Statistics:            statistics_mean, statistics_variance,
                       statistics_correlation, statistics_summary,
                       confidence_interval_mean, entropy,
                       independent_t_test, kurtosis, normality_test,
                       one_sample_t_test, skewness,
                       spearman_correlation, standard_deviation,
                       z_scores, linear_regression,
                       polynomial_regression, fit_distribution,
                       paired_t_test, anova, chi_square_test,
                       correlation_test

Optimization:          optimize, minimize_scalar, global_optimize,
                       least_squares, grid_search,
                       optimization_diagnostics

Number Theory:         gcd, lcm, is_prime, prime_factors,
                       modular_power, euler_totient, moebius_mu

Combinatorics:         factorial, permutations, combinations

Geometry:              distance, triangle_area, circle_properties,
                       sphere_properties

Simulation:            monte_carlo_mean, monte_carlo_integral,
                       bootstrap_mean

Logic:                 check_sat

Numerical Analysis:    numerical_differentiate, numerical_integrate,
                       find_root, interpolate, condition_number,
                       stability_analysis, richardson_extrapolation,
                       derivative_convergence,
                       compare_integration_methods,
                       find_all_roots, bracket_root, verify_root

Verification:          verify_claim, verify_numerical_result,
                       proof_evidence, compare_root_methods,
                       compare_optimizers, compare_derivatives,
                       compare_ode_methods, find_counterexample

Analysis:              analyze_expression, analyze_matrix,
                       analyze_function, analyze_distribution,
                       analyze_dynamical_system, domain_analysis

Graph Theory:          shortest_path, all_pairs_shortest_paths,
                       minimum_spanning_tree, maximum_flow,
                       connected_components,
                       strongly_connected_components,
                       topological_sort, is_bipartite,
                       graph_coloring, centrality_degree, is_tree

Sequences & Series:    sequence_generate, sequence_limit,
                       sequence_convergence, series_convergence,
                       series_sum, recurrence_solve,
                       recurrence_generate, asymptotic_behavior

Complex Analysis:      complex_simplify, complex_conjugate,
                       complex_polar_form, complex_roots,
                       complex_residue, find_singularities,
                       classify_singularity, vertical_asymptotes,
                       horizontal_asymptotes, oblique_asymptotes,
                       contour_integral, analyticity_check

Tensors:               tensor_product, tensor_contract,
                       tensor_transpose, kronecker_product, einsum,
                       tensor_norm, tensor_dot, tensor_trace

Algebraic Numbers:     rational_approximation,
                       algebraic_continued_fraction,
                       minimal_polynomial, exact_compare,
                       algebraic_simplify

Visualization:         plot_function, plot_scatter, plot_histogram,
                       plot_lines, plot_heatmap, compare_series,
                       plot_error, plot_convergence
```

## 56. Summary

The Numerawis tool layer provides the mathematical interface through which an
LLM interacts with the computational environment.

Its central principles are:

expose mathematical operations rather than backend libraries;
keep engines behind an abstraction boundary;
return structured results;
preserve exactness and approximation distinctions;
communicate assumptions and warnings;
support reproducibility;
validate inputs;
translate backend failures into consistent errors;
use independent verification for important claims;
keep MCP protocol concerns in the server layer.

The resulting architecture is:

                    LLM
                     │
                     ▼
                MCP Server
                     │
                     ▼
             Mathematical Tools
                     │
          ┌──────────┼──────────┐
          ▼          ▼          ▼
       Symbolic   Numerical   Formal
       Engines     Engines    Engines
          │          │          │
          └──────────┼──────────┘
                     ▼
              Structured Results
                     │
                     ▼
               Verification
                     │
                     ▼
                 Evidence

The objective is not merely to make mathematical calculations available to
the LLM. It is to provide a structured computational reasoning interface in
which mathematical operations can be executed, inspected, challenged, and
verified.