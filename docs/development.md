# Numerawis Development Guide

## 1. Overview

This document describes the development workflow for Numerawis.

Numerawis is a Python-based Model Context Protocol (MCP) server that exposes
high-level mathematical and computational reasoning operations to LLMs.

The project is intentionally organized into layers:

```text
                    MCP Client / LLM
                           │
                           ▼
                    server / MCP API
                           │
                           ▼
                         tools
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
           parsing     verification   execution
              │            │            │
              └────────────┼────────────┘
                           ▼
                         engines
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
            NumPy        SciPy        SymPy
            mpmath         Z3       Matplotlib
````

The central architectural principle is that the LLM should interact primarily
with meaningful mathematical operations rather than low-level numerical
library adapters.

Examples of intended high-level operations include:

```text
solve_equation()
differentiate()
integrate()
eigenvalues()
sample_distribution()
optimize()
solve_ode()
check_sat()
verify_claim()
```

The project specification explicitly establishes this separation between
higher-level tools and low-level engines. 

---

# 2. Source Layout

The main source tree is:

```text
src/
└── numerawis/
    ├── __init__.py
    ├── __main__.py
    │
    ├── server/
    │   ├── __init__.py
    │   ├── app.py
    │   ├── config.py
    │   ├── registry.py
    │   └── errors.py
    │
    ├── tools/
    │   ├── arithmetic.py
    │   ├── symbolic.py
    │   ├── equations.py
    │   ├── calculus.py
    │   ├── linear_algebra.py
    │   ├── probability.py
    │   ├── statistics.py
    │   ├── optimization.py
    │   ├── differential_equations.py
    │   ├── number_theory.py
    │   ├── combinatorics.py
    │   ├── geometry.py
    │   ├── simulation.py
    │   ├── logic.py
    │   ├── visualization.py
    │   ├── numerical_analysis.py
    │   └── verification.py
    │
    ├── engines/
    │   ├── numpy.py
    │   ├── scipy.py
    │   ├── sympy.py
    │   ├── mpmath.py
    │   ├── z3.py
    │   ├── statistics.py
    │   └── matplotlib.py
    │
    ├── verification/
    │   ├── symbolic.py
    │   ├── numerical.py
    │   ├── precision.py
    │   ├── counterexamples.py
    │   ├── consistency.py
    │   └── orchestrator.py
    │
    ├── models/
    │   ├── expressions.py
    │   ├── equations.py
    │   ├── results.py
    │   ├── verification.py
    │   └── errors.py
    │
    ├── parsing/
    │   ├── expressions.py
    │   ├── latex.py
    │   └── normalization.py
    │
    ├── execution/
    │   ├── sandbox.py
    │   ├── limits.py
    │   └── runner.py
    │
    └── utils/
        ├── serialization.py
        ├── random.py
        ├── logging.py
        └── validation.py
```

The corresponding test tree is:

```text
tests/
├── unit/
│   ├── tools/
│   ├── engines/
│   ├── verification/
│   └── parsing/
│
├── integration/
│   ├── test_mcp_server.py
│   ├── test_tool_calls.py
│   └── test_verification_pipeline.py
│
└── examples/
```

The project specification defines this structure explicitly. 

---

# 3. Development Principles

Numerawis development follows several principles.

## 3.1 Layered architecture

A lower layer should not depend on a higher layer merely because doing so is
convenient.

For example:

```text
tools
  │
  ▼
engines
```

is appropriate.

The reverse:

```text
engines
  │
  ▼
tools
```

is not.

Similarly, an engine should not depend on the MCP server.

---

## 3.2 High-level APIs over backend leakage

The purpose of `tools/` is to provide mathematical operations rather than
merely expose functions from NumPy, SciPy, SymPy, or other libraries.

For example, a caller should conceptually request:

```python
solve_equation(
    equation="x**2 - 4 = 0",
)
```

rather than being forced to understand which SymPy solver function is used
internally.

This allows the backend implementation to change without unnecessarily
changing the LLM-facing interface.

---

## 3.3 Structured results

Numerawis results should provide enough metadata for an LLM to understand not
only the answer but also how it was obtained.

The project specification describes fields such as:

```text
status
result
method
precision
error_estimate
assumptions
warnings
verification
```

A conceptual result is:

```json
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
```

This structured representation is a core part of the Numerawis design. 

---

# 4. Development Environment

Numerawis is a Python project.

Development should use a supported modern Python version consistent with the
package metadata.

A virtual environment is recommended:

```bash
python -m venv .venv
```

Activate it according to the operating system.

On POSIX shells:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Keeping project dependencies inside a virtual environment prevents unrelated
system packages from affecting development.

---

# 5. Installing the Project

Once packaging metadata is present, an editable installation should be used
during development:

```bash
python -m pip install -e .
```

If development dependencies are defined separately, install the corresponding
development extra according to `pyproject.toml`.

The package metadata is the authoritative source for dependency declarations.

Do not manually maintain a second incompatible dependency list in this
document.

---

# 6. Dependency Philosophy

Numerawis uses established mathematical libraries behind its engine layer.

The project specification identifies libraries including:

```text
NumPy
SciPy
SymPy
mpmath
Z3
statsmodels
Matplotlib
```

The exact dependency declarations belong in package metadata.

The architectural rule is:

```text
LLM
 │
 ▼
tools
 │
 ▼
engine adapters
 │
 ▼
third-party mathematical libraries
```

The LLM-facing layer should not normally depend directly on third-party
library APIs.

---

# 7. Implementing a New Engine

A new backend adapter belongs under:

```text
src/numerawis/engines/
```

For example:

```text
engines/
└── scipy.py
```

An engine should:

1. isolate the third-party dependency;
2. expose a small, predictable interface;
3. normalize backend-specific errors;
4. avoid leaking unnecessary backend implementation details;
5. preserve useful numerical metadata;
6. remain independent of the MCP server.

The intended architecture is:

```text
tool
 │
 ▼
engine adapter
 │
 ▼
third-party backend
```

---

# 8. Implementing a New Mathematical Tool

A high-level mathematical operation belongs under:

```text
src/numerawis/tools/
```

A tool should represent a mathematical task rather than simply forwarding an
arbitrary library function.

For example:

```text
tools/equations.py
```

may provide equation-solving operations, while the implementation delegates
the actual symbolic or numerical computation to an appropriate engine.

Conceptually:

```text
solve_equation()
       │
       ▼
input normalization
       │
       ▼
engine selection
       │
       ▼
backend computation
       │
       ▼
structured result
```

---

# 9. Parsing Layer

The parsing layer converts external mathematical representations into
structured internal representations.

Its responsibilities include:

```text
text
 │
 ▼
expression parser
 │
 ▼
normalized expression
 │
 ▼
symbolic representation
```

Parsing belongs below the tool API and above the mathematical backend where
appropriate.

A parser should not silently alter the mathematical meaning of an expression
just to make backend processing easier.

Normalization should be explicit and testable.

---

# 10. Models Layer

The `models/` package defines shared data structures and errors.

Models should be used when a data structure crosses architectural boundaries.

For example:

```text
parser
   │
   ▼
ParsedExpression
   │
   ▼
tool
   │
   ▼
computation result
   │
   ▼
structured result model
```

A new model should not be introduced merely to wrap a local variable.

The goal is to keep the public interfaces explicit while avoiding unnecessary
abstraction.

---

# 11. Verification Architecture

Verification is intentionally above ordinary computation.

The project defines independent approaches including:

```text
symbolic checking
numerical testing
high-precision evaluation
counterexample search
formal constraint checking
consistency comparisons
```

The conceptual pipeline is:

```text
                    verify_claim()
                           │
                ┌──────────┼──────────┐
                ▼          ▼          ▼
             symbolic    numerical   formal
              check       testing    checking
                │          │          │
                └──────────┼──────────┘
                           ▼
                    counterexample
                       search
                           │
                           ▼
                    precision sweep
                           │
                           ▼
                     final verdict
```

The project explicitly identifies this independent-verification architecture
as a central goal. 

---

# 12. Verification Semantics

Verification should distinguish at least:

```text
verified
refuted
inconclusive
numerically_verified
```

A numerical test passing a finite number of points is not automatically a
formal proof.

Likewise, failure of one checker is not automatically evidence that a claim is
false.

For a universal claim

$$
\forall x\in D,;P(x),
$$

a concrete point

$$
x_0\in D
$$

satisfying

$$
\neg P(x_0)
$$

can decisively refute the claim.

The distinction between evidence and proof must remain visible in both the
implementation and documentation.

---

# 13. Execution Layer

Numerawis contains an execution subsystem:

```text
execution/
├── sandbox.py
├── limits.py
└── runner.py
```

The execution layer is intentionally separate from the mathematical tools.

It provides controlled subprocess execution for computational workloads.

Conceptually:

```text
tool / verification
        │
        ▼
ExecutionRunner
        │
        ▼
Sandbox
        │
        ▼
subprocess
```

Execution limits include controls such as:

```text
timeout
CPU time
memory
input size
output size
process count
open-file count
```

These limits are deployment controls and should not be confused with
mathematical parameters.

---

# 14. Security Considerations

The local subprocess execution layer should not be treated as a complete
hostile-code sandbox.

If Numerawis is exposed to arbitrary untrusted Python submitted by an LLM,
production deployment should provide a stronger isolation boundary such as a
container or virtual machine.

A hardened deployment should consider:

```text
network isolation
filesystem isolation
non-root execution
CPU quotas
memory quotas
PID/process limits
read-only base filesystem
ephemeral writable workspace
```

The security boundary belongs to deployment infrastructure, not merely to
Python code.

---

# 15. Utilities

Shared functionality belongs under:

```text
src/numerawis/utils/
```

The project specifies:

```text
serialization.py
random.py
logging.py
validation.py
```

Utilities should remain generic.

For example:

```text
utils.validation
```

may provide reusable validation primitives, but it should not import the
MCP server merely to format an error.

Similarly, logging utilities should not depend on individual mathematical
tools.

---

# 16. Error Handling

Errors should be meaningful at the layer where they originate.

Conceptually:

```text
invalid user input
       │
       ▼
validation error

backend failure
       │
       ▼
engine/tool error

verification failure
       │
       ▼
verification result or verification error

execution timeout
       │
       ▼
execution result with timeout state
```

A mathematical counterexample is not an execution error.

An unsupported symbolic transformation is not necessarily evidence that the
mathematical claim is false.

Error semantics must therefore remain distinct from mathematical verdicts.

---

# 17. Logging

Use the centralized Numerawis logging utilities rather than configuring
logging independently in every module.

The intended direction is:

```text
module
  │
  ▼
numerawis.utils.logging
  │
  ▼
Python logging
```

Logging should support diagnostics without making normal mathematical results
dependent on log output.

Sensitive information should not be written to logs unnecessarily.

---

# 18. Randomness

Randomized algorithms and numerical experiments should use reproducible random
number generation where practical.

A reproducible experiment should specify:

```text
algorithm
parameters
random seed
sampling strategy
software environment
```

For example:

```python
rng = create_rng(
    seed=12345,
)
```

The centralized random utility should be preferred over creating unrelated
global random state.

---

# 19. Testing Philosophy

Testing is divided into:

```text
unit tests
integration tests
example tests
```

The test structure is:

```text
tests/
├── unit/
│   ├── tools/
│   ├── engines/
│   ├── verification/
│   └── parsing/
│
├── integration/
│   ├── test_mcp_server.py
│   ├── test_tool_calls.py
│   └── test_verification_pipeline.py
│
└── examples/
```

This structure is explicitly required by the project specification. 

---

# 20. Unit Tests

Unit tests should isolate a single component whenever practical.

Examples:

```text
tests/unit/tools/
tests/unit/engines/
tests/unit/verification/
tests/unit/parsing/
```

A unit test should test the public contract of the component rather than its
private implementation details.

For example, an engine test should establish that:

```text
input
  │
  ▼
engine
  │
  ▼
expected normalized result
```

rather than asserting incidental internal library calls.

---

# 21. Integration Tests

Integration tests verify architectural boundaries.

The project specifies:

```text
tests/integration/test_mcp_server.py
tests/integration/test_tool_calls.py
tests/integration/test_verification_pipeline.py
```

These tests should verify interactions such as:

```text
MCP server
    │
    ▼
tool registry
    │
    ▼
tool
    │
    ▼
engine
```

and:

```text
verification request
    │
    ▼
verification orchestrator
    │
    ├── symbolic
    ├── numerical
    ├── precision
    └── counterexample
    │
    ▼
structured verdict
```

---

# 22. Test Determinism

Tests should be deterministic whenever possible.

Avoid relying on:

```text
current wall-clock time
unseeded random state
network availability
machine-specific filesystem paths
optional external services
```

When randomized testing is necessary, use an explicit seed.

When numerical comparisons are involved, use mathematically appropriate
tolerances rather than exact floating-point equality unless exact equality is
actually expected.

---

# 23. Floating-Point Testing

For floating-point computations, avoid assertions such as:

```python
assert result == 0.3
```

when the operation is subject to floating-point rounding.

Prefer a tolerance-based comparison where appropriate:

$$
|x-y|\leq\varepsilon.
$$

For relative comparisons, a normalized criterion can be used:

$$
\frac{|x-y|}
{\max(1,|x|,|y|)}
\leq
\varepsilon.
$$

The correct criterion depends on the numerical problem.

---

# 24. Symbolic Testing

Symbolic expressions should generally be compared according to mathematical
equivalence rather than textual representation.

For example, the expressions

$$
(x+1)^2
$$

and

$$
x^2+2x+1
$$

may have different textual representations while representing the same
mathematical expression.

A symbolic test should therefore use an appropriate symbolic simplification
or equivalence operation.

---

# 25. Verification Tests

Verification tests should test both:

```text
verdict
```

and:

```text
supporting evidence
```

For example, a successful counterexample search should preserve:

```text
status = refuted
counterexample = x₀
```

rather than reducing the result to only:

```text
False
```

Likewise, a numerical verification should retain useful information such as:

```text
sample count
passed count
tolerance
maximum residual
seed
```

where those fields are supported by the implementation.

---

# 26. Example Programs

The project includes:

```text
examples/
├── basic_calculation.py
├── symbolic_reasoning.py
├── numerical_verification.py
├── counterexample_search.py
└── solve_and_verify.py
```

These examples serve two purposes:

1. demonstrate the public API;
2. provide realistic executable usage scenarios.

Examples should use public interfaces rather than private implementation
details.

They should remain small enough for developers and users to understand.

---

# 27. Example Testing

Example programs may be tested through:

```text
tests/examples/
```

The preferred approach is to make examples deterministic and inexpensive.

An example that depends on an optional backend should either:

* use an explicitly documented optional dependency; or
* gracefully indicate that the backend is unavailable.

Examples should not silently substitute an unrelated algorithm merely to avoid
an optional dependency.

---

# 28. Documentation Development

Documentation should evolve with the architecture.

The required documentation set is:

```text
docs/
├── architecture.md
├── tools.md
├── verification.md
├── configuration.md
└── development.md
```

Documentation should describe public behavior rather than private incidental
implementation details.

When an API changes, its documentation should be reviewed in the same change.

---

# 29. Adding a New Feature

A new mathematical feature should normally follow this sequence:

```text
1. Define mathematical behavior
2. Identify required model changes
3. Identify parsing requirements
4. Identify backend capability
5. Implement/update engine adapter
6. Implement high-level tool
7. Add verification support if appropriate
8. Add unit tests
9. Add integration tests
10. Add example
11. Update documentation
```

The exact sequence may change when a feature does not require every layer.

The important requirement is to maintain dependency direction and public API
consistency.

---

# 30. Modifying an Existing API

When changing an existing public API:

1. identify all callers;
2. identify all tests;
3. identify documentation references;
4. update dependent modules;
5. preserve backward compatibility where practical;
6. update examples;
7. add regression tests.

Never silently change an established public signature.

If a breaking change is unavoidable, document it explicitly.

---

# 31. Dependency Changes

Before adding a dependency, determine whether it belongs to:

```text
core dependency
optional backend dependency
development dependency
```

Do not add a third-party library merely because a small utility function could
be implemented with it.

A dependency should justify its maintenance and deployment cost.

When adding a dependency:

1. update package metadata;
2. update the appropriate engine or subsystem;
3. add tests;
4. document optionality where relevant;
5. review import behavior;
6. check whether package initialization now eagerly imports it.

---

# 32. Avoiding Circular Dependencies

The preferred dependency direction is:

```text
models
  ▲
  │
parsing ──► engines
  │          ▲
  ▼          │
tools ───────┘
  │
  ▼
verification
  │
  ▼
server
```

Infrastructure such as utilities and execution should remain sufficiently
generic to avoid circular imports.

A new dependency should always be checked against this graph.

If:

```text
A → B
```

already exists, adding:

```text
B → A
```

should be treated as an architectural warning.

---

# 33. Public Exports

Package `__init__.py` files should expose intentional public APIs.

Avoid importing every internal implementation merely for convenience.

In particular, optional mathematical engines should not necessarily be eagerly
loaded by the top-level package.

This prevents:

```python
import numerawis
```

from failing solely because an unrelated optional backend is unavailable.

---

# 34. Performance Development

Numerawis is intended to perform computational work externally rather than
forcing the LLM to perform large calculations internally.

Performance work should therefore consider:

```text
backend computation
data conversion
serialization
MCP transport
verification overhead
process startup
```

Optimization should preserve correctness.

A faster incorrect numerical result is not an improvement.

---

# 35. Numerical Stability

Numerical implementations should consider:

* floating-point error;
* conditioning;
* cancellation;
* overflow;
* underflow;
* convergence;
* sensitivity to input perturbations;
* precision requirements.

Where appropriate, the numerical-analysis and verification layers should
provide diagnostics rather than hiding these issues.

A result that is numerically unstable should carry appropriate warnings or
diagnostics when supported by the implementation.

---

# 36. Reproducible Research

Numerawis can be used as a computational reasoning environment.

For reproducible computational experiments, record:

```text
problem definition
input data
algorithm
parameters
random seed
precision
tolerance
software version
backend
verification method
```

This is especially important for:

* Monte Carlo simulation;
* randomized optimization;
* numerical experiments;
* counterexample search;
* statistical inference;
* numerical stability experiments.

---

# 37. Code Quality

Production code should include:

* type annotations where useful;
* clear docstrings;
* validation;
* meaningful error handling;
* focused functions;
* appropriate comments;
* deterministic behavior where possible;
* tests for public behavior.

Comments should explain **why** non-obvious code exists rather than merely
restating the code.

Avoid unnecessary abstractions.

---

# 38. Type Hints

Type hints should describe public interfaces accurately.

Prefer concrete types when they improve clarity.

For example:

```python
def normalize_expression(
    expression: str,
) -> str:
    ...
```

rather than an unnecessarily broad:

```python
def normalize_expression(
    expression: object,
) -> object:
    ...
```

Use unions only when multiple values are genuinely supported.

Type hints should agree with runtime validation.

---

# 39. Docstrings

Public functions and classes should document:

* purpose;
* parameters;
* return value;
* raised exceptions where useful;
* important numerical assumptions.

The project's mathematical components benefit from documenting the shape and
meaning of arrays, matrices, expressions, and structured results.

For numerical functions, explicitly distinguish:

```text
scalar
vector
matrix
sequence
mapping
```

where that distinction matters.

---

# 40. Error Messages

Error messages should help identify:

```text
what failed
why it failed
which input caused the failure
```

when that information is safe to expose.

For example, a validation error should identify the invalid parameter rather
than returning only:

```text
Invalid input.
```

However, errors should not expose secrets, credentials, or unnecessary host
information.

---

# 41. Development Workflow

A typical feature workflow is:

```text
                    issue / feature
                          │
                          ▼
                    design change
                          │
                          ▼
                  dependency review
                          │
                          ▼
                     implementation
                          │
                          ▼
                       tests
                          │
                          ▼
                    documentation
                          │
                          ▼
                   integration review
                          │
                          ▼
                      package
```

Before changing an existing file, inspect the files that depend on it.

If a new dependency changes an existing interface, update all affected
modules in the same implementation step.

---

# 42. Review Checklist

Before considering a change complete, review:

### Architecture

* [ ] Dependency direction remains valid.
* [ ] No unnecessary circular dependency was introduced.
* [ ] Backend details remain behind the engine/tool boundary.

### API

* [ ] Public signatures are consistent.
* [ ] Structured result semantics remain intact.
* [ ] Errors use the appropriate layer.

### Numerical behavior

* [ ] Tolerances are appropriate.
* [ ] Precision requirements are explicit.
* [ ] Randomized behavior is reproducible where practical.
* [ ] Numerical instability is not silently ignored.

### Tests

* [ ] Unit tests cover the changed behavior.
* [ ] Integration tests cover affected boundaries.
* [ ] Existing tests remain conceptually valid.

### Documentation

* [ ] Public API documentation is updated.
* [ ] Examples remain consistent.
* [ ] Configuration documentation is updated if necessary.

---

# 43. Release Preparation

Before creating a release:

```text
1. Review package metadata
2. Review dependencies
3. Review public exports
4. Review documentation
5. Review tests
6. Review examples
7. Review server configuration
8. Review execution policy
9. Review version information
10. Perform final syntax validation
```

The release should not depend on undocumented local development state.

---

# 44. Final Integration Review

The final integration review should verify the complete dependency chain:

```text
MCP client
    │
    ▼
server
    │
    ▼
tool registry
    │
    ▼
high-level mathematical tools
    │
    ├──────────► parsing
    │
    ├──────────► verification
    │
    └──────────► execution
                    │
                    ▼
                subprocess
    │
    ▼
engine adapters
    │
    ▼
mathematical libraries
```

Every boundary should have a clear responsibility.

The final review should also verify that structured results can travel through
the entire stack without losing:

```text
status
result
method
precision
error information
assumptions
warnings
verification evidence
```

---

# 45. Development Anti-Patterns

Avoid the following.

## Direct backend exposure

Bad:

```text
MCP
 │
 ▼
SymPy API
```

Preferred:

```text
MCP
 │
 ▼
Numerawis tool
 │
 ▼
SymPy engine
```

---

## Silent numerical assumptions

Bad:

```text
"answer = 0"
```

when the actual result is merely numerically close to zero.

Preferred:

```text
residual = ...
tolerance = ...
precision = ...
```

where applicable.

---

## Treating tests as proofs

Passing finite numerical tests does not automatically establish a universal
mathematical theorem.

---

## Catching every exception

Do not write broad exception handlers that turn all failures into generic
success-like results.

Different failures have different meanings.

---

## Hidden global state

Avoid global mutable numerical state when explicit configuration is practical.

Randomness, precision, and tolerances should be controllable.

---

## Unbounded execution

Do not expose arbitrary code execution without resource controls and an
appropriate deployment security boundary.

---

# 46. Contributing New Mathematical Methods

A contribution adding a new mathematical method should provide:

```text
implementation
+
tests
+
documentation
+
example where appropriate
```

The contribution should explain:

* mathematical purpose;
* expected input;
* expected output;
* backend used;
* numerical assumptions;
* limitations;
* verification strategy where applicable.

A new method should integrate into the existing architecture rather than
creating a parallel abstraction.

---

# 47. Verification-First Development

Because independent verification is a central Numerawis feature, development
of numerical algorithms should consider verification from the beginning.

For a new algorithm:

```text
algorithm
    │
    ├──► reference implementation
    ├──► analytical test cases
    ├──► numerical test cases
    ├──► precision comparison
    └──► edge-case/counterexample search
```

This makes verification a normal part of implementation rather than an
afterthought.

---

# 48. Documentation of Limitations

Numerical and symbolic tools should document important limitations.

Examples:

```text
symbolic solver:
    may not resolve every expression

numerical solver:
    results depend on tolerance and conditioning

Monte Carlo:
    finite samples introduce statistical uncertainty

formal solver:
    depends on the mathematical fragment supported by the encoding

execution subsystem:
    subprocess isolation is not equivalent to a hardened VM
```

Honest limitations are preferable to overstating guarantees.

---

# 49. Development Philosophy

Numerawis is intended to provide an external computational reasoning layer for
LLMs.

The key development principle is therefore:

```text
LLM intuition
     │
     ▼
mathematical formulation
     │
     ▼
computational tool
     │
     ▼
independent evidence
     │
     ▼
structured result
     │
     ▼
better-informed reasoning
```

The implementation should preserve this loop.

Numerawis should not attempt to replace mathematical reasoning with opaque
backend calls. Instead, it should make computational evidence available in a
form that can be inspected, compared, and used by an LLM.

---

# 50. Summary

The development architecture can be summarized as:

```text
                         Numerawis
                            │
              ┌─────────────┼─────────────┐
              │             │             │
           server         tools       verification
              │             │             │
              │             ▼             │
              │          engines ◄────────┘
              │             │
              │             ▼
              │       math libraries
              │
              └──────── execution
                            │
                            ▼
                        sandbox
```

Development should preserve:

1. layered architecture;
2. high-level mathematical APIs;
3. backend abstraction;
4. structured results;
5. independent verification;
6. explicit numerical assumptions;
7. reproducibility;
8. controlled execution;
9. deterministic tests;
10. documentation synchronized with public behavior.

These principles allow Numerawis to function as a computational mathematics
and reasoning environment rather than merely as an MCP wrapper around a
collection of Python libraries.
