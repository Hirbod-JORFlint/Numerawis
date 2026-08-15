# Contributing to Numerawis

Thank you for contributing to Numerawis.

Numerawis is designed as a layered computational mathematics and reasoning
system. Contributions should preserve that architecture while improving
mathematical capability, reliability, verification, usability, or performance.

---

# 1. Development Setup

Numerawis targets Python 3.10 and newer.

Create a virtual environment:

```bash
python -m venv .venv
````

Activate it.

POSIX:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the package and development dependencies:

```bash
python -m pip install -e ".[dev]"
```

---

# 2. Repository Structure

The project is intentionally layered:

```text
src/numerawis/
├── server/
├── tools/
├── engines/
├── verification/
├── models/
├── parsing/
├── execution/
└── utils/
```

The dependency direction should generally follow:

```text
server
  |
  v
tools
  |
  +------> parsing
  |
  +------> verification
  |
  +------> execution
  |
  v
engines
  |
  v
third-party mathematical libraries
```

Shared models and utilities should remain sufficiently independent to avoid
circular dependencies.

---

# 3. Architectural Rules

## High-level tools first

The LLM-facing API should expose mathematical operations rather than raw
third-party APIs.

Prefer:

```python
solve_equation(...)
```

over exposing an arbitrary SymPy function directly.

---

## Engines are adapters

Third-party libraries belong behind the engine layer.

For example:

```text
tools/equations.py
        |
        v
engines/sympy.py
        |
        v
SymPy
```

A tool should not import a backend library merely because doing so is
convenient if an existing engine adapter can provide the required operation.

---

## Verification remains independent

Verification should not simply repeat the exact same computation through another
function name.

When practical, use genuinely complementary evidence:

```text
symbolic
numerical
high precision
formal constraints
counterexample search
consistency checks
```

A numerical pass should not automatically be described as a formal proof.

---

# 4. Adding a New Mathematical Tool

When adding a tool:

1. define the mathematical behavior;
2. identify its input/output model;
3. determine whether a new engine capability is required;
4. implement the engine adapter if necessary;
5. implement the high-level tool;
6. validate inputs;
7. return a structured result;
8. add unit tests;
9. add integration coverage where appropriate;
10. add an example;
11. update documentation.

The implementation should not bypass the architecture merely to reduce the number
of files changed.

---

# 5. Adding a New Engine

Engine adapters belong in:

```text
src/numerawis/engines/
```

An engine should:

* isolate third-party dependencies;
* expose a small stable interface;
* normalize backend-specific failures;
* validate backend inputs where necessary;
* preserve useful numerical metadata;
* avoid importing higher-level tools;
* avoid importing the MCP server.

For example:

```text
engines/scipy.py
```

should not depend on:

```text
tools/optimization.py
```

The dependency direction is the reverse:

```text
tools/optimization.py
        |
        v
engines/scipy.py
        |
        v
SciPy
```

---

# 6. Models

Shared data models belong under:

```text
src/numerawis/models/
```

A new model should be introduced when a structured value crosses an architectural
boundary.

Avoid creating a model for every local variable or temporary result.

Public models should have:

* explicit fields;
* clear validation;
* useful type annotations;
* stable semantics;
* documentation.

---

# 7. Parsing

Parsing code belongs under:

```text
src/numerawis/parsing/
```

Parsers should preserve mathematical meaning.

Normalization should be deterministic whenever possible.

A parser should not silently change the semantics of an expression merely to
make a particular backend accept it.

Malformed input should result in the canonical Numerawis validation/error
mechanism rather than arbitrary backend exceptions leaking through the public
API.

---

# 8. Verification

Verification is a core Numerawis capability.

When implementing verification behavior, distinguish between:

```text
proof
evidence
heuristic evidence
numerical evidence
counterexample
failure to establish
```

For a universal statement

$$
\forall x\in D,;P(x),
$$

a valid counterexample

$$
x_0\in D,\qquad \neg P(x_0)
$$

is decisive evidence that the statement is false.

By contrast, testing a finite collection of points cannot by itself establish
a universal theorem.

Verification results should preserve supporting evidence rather than collapsing
everything to `True` or `False`.

---

# 9. Numerical Code

Numerical implementations should consider:

* floating-point precision;
* conditioning;
* convergence;
* overflow;
* underflow;
* cancellation;
* tolerance selection;
* reproducibility.

Do not use exact floating-point equality unless exact equality is genuinely
expected.

Prefer a mathematically appropriate absolute or relative tolerance.

For example:

$$
|x-y|\leq\varepsilon
$$

or:

$$
\frac{|x-y|}
{\max(1,|x|,|y|)}
\leq\varepsilon.
$$

The tolerance must reflect the numerical problem rather than being selected
arbitrarily.

---

# 10. Randomized Algorithms

Randomized computations should use explicit random-number generators.

Prefer:

```python
rng = create_rng(
    seed=12345,
)
```

over hidden global random state.

Tests involving randomized algorithms should normally use fixed seeds so that
failures are reproducible.

If a randomized algorithm intentionally requires nondeterministic execution,
that behavior should be documented explicitly.

---

# 11. Execution and Security

The `execution/` package provides controlled subprocess execution.

It is not, by itself, a hardened security boundary for arbitrary hostile code.

Do not introduce an implementation that claims to provide complete sandboxing
using only Python-level restrictions.

For production deployments involving untrusted LLM-generated code, stronger
isolation should be supplied by the deployment environment.

Recommended controls include:

* container or VM isolation;
* network restrictions;
* filesystem isolation;
* non-root execution;
* resource quotas;
* process limits;
* ephemeral workspaces.

---

# 12. Structured Results

New tools should use the project's existing structured result models.

Where applicable, preserve information such as:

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

A result should communicate computational context, not merely a raw scalar.

For example, a numerical computation that encountered poor conditioning should
not silently return an apparently exact result if the implementation can
detect the issue.

---

# 13. Error Handling

Errors should be classified according to their meaning.

Examples:

```text
invalid input
unsupported operation
backend failure
verification inconclusive
execution timeout
resource limit exceeded
```

Do not convert every exception into the same generic error.

Do not treat a mathematical refutation as an execution failure.

Do not treat inability to prove a claim as proof that the claim is false.

---

# 14. Tests

Run the test suite with:

```bash
pytest
```

The test tree is organized as:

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

Unit tests should focus on one component.

Integration tests should verify architectural boundaries.

Example tests should verify documented workflows.

---

# 15. Test Requirements

A meaningful feature should normally include tests for:

### Normal behavior

```text
valid input
expected result
expected metadata
```

### Invalid behavior

```text
empty input
malformed input
invalid parameter
unsupported operation
```

### Edge cases

Examples include:

```text
zero
negative values
empty collections
singular matrices
near-singular matrices
large values
small values
boundary conditions
```

### Numerical behavior

Test tolerances and numerical stability where relevant.

### Reproducibility

Randomized behavior should be tested with deterministic seeds when possible.

---

# 16. Integration Testing

Integration tests should exercise boundaries such as:

```text
MCP server
    |
    v
tool registry
    |
    v
high-level tool
    |
    v
engine
    |
    v
backend
```

Verification integration should test that independent evidence is aggregated
correctly.

Execution integration should test resource and timeout semantics without
requiring dangerous workloads.

---

# 17. Examples

Examples are part of the public documentation surface.

Current examples include:

```text
examples/
├── basic_calculation.py
├── symbolic_reasoning.py
├── numerical_verification.py
├── counterexample_search.py
└── solve_and_verify.py
```

New examples should:

* use public APIs;
* be deterministic where practical;
* avoid unnecessary dependencies;
* remain concise;
* demonstrate one meaningful workflow.

Do not use private implementation functions merely because they are shorter.

---

# 18. Documentation

When changing public behavior, update the relevant documentation.

Documentation is organized as:

```text
docs/
├── architecture.md
├── tools.md
├── verification.md
├── configuration.md
└── development.md
```

At minimum, a new public capability should have:

* API behavior documented;
* relevant assumptions documented;
* numerical limitations documented;
* verification semantics documented where relevant.

---

# 19. Dependency Changes

Before adding a dependency, determine whether it is:

```text
runtime dependency
optional backend
development dependency
```

Ask:

1. Can the functionality reasonably be implemented without the dependency?
2. Does an existing engine already provide the required capability?
3. Does the dependency introduce import-time side effects?
4. Does it create a circular dependency?
5. Does it materially increase installation cost?
6. Does it require changes to packaging metadata?
7. Does it require changes to documentation or deployment?

After adding a dependency:

```text
pyproject.toml
      |
      +--> implementation
      |
      +--> tests
      |
      +--> documentation
```

should remain consistent.

---

# 20. Avoiding Circular Imports

Before introducing an import, consider the dependency graph.

For example, if:

```text
tools -> engines
```

already exists, adding:

```text
engines -> tools
```

is generally an architectural error.

Similarly, engines should not import:

```text
server
```

and utilities should not import the MCP server simply to access configuration.

If a dependency appears to require a reverse import, reconsider the abstraction
boundary first.

---

# 21. Code Style

Production code should generally contain:

* type annotations;
* clear docstrings;
* validation;
* appropriate error handling;
* meaningful comments;
* focused functions;
* deterministic behavior where practical.

Comments should explain non-obvious reasoning.

Avoid comments that merely repeat the code.

Prefer maintainable implementations over clever but opaque implementations.

---

# 22. Formatting and Static Analysis

The project uses Ruff for linting and formatting.

Run:

```bash
ruff check .
```

and:

```bash
ruff format --check .
```

When appropriate, run:

```bash
mypy src
```

Static-analysis configuration is maintained in `pyproject.toml`.

---

# 23. Pull Request Checklist

Before submitting a contribution, verify:

### Architecture

* [ ] Dependency direction remains correct.
* [ ] No unnecessary circular imports were introduced.
* [ ] Backend-specific code remains behind engine adapters.
* [ ] High-level tools expose mathematical operations rather than raw backend APIs.

### Correctness

* [ ] Valid inputs work.
* [ ] Invalid inputs fail appropriately.
* [ ] Edge cases are considered.
* [ ] Numerical tolerances are appropriate.
* [ ] Verification semantics are not overstated.

### Tests

* [ ] Unit tests were added or updated.
* [ ] Integration tests were added where necessary.
* [ ] Randomized tests are reproducible where appropriate.
* [ ] Existing tests remain compatible.

### Documentation

* [ ] Public behavior is documented.
* [ ] Examples are updated if necessary.
* [ ] Numerical limitations are documented.
* [ ] Configuration is updated if necessary.

### Packaging

* [ ] New dependencies are declared.
* [ ] Optional dependencies are correctly classified.
* [ ] Imports do not require undeclared packages.
* [ ] Package exports remain consistent.

---

# 24. Commit Scope

Keep changes logically focused.

Prefer:

```text
Add arbitrary-precision engine support
```

over a single change that simultaneously modifies unrelated engines, tools,
documentation, and server configuration.

If one architectural change necessarily affects multiple layers, keep the
relationship explicit in the commit description.

---

# 25. Backward Compatibility

Avoid silently changing established public interfaces.

If a breaking change is required:

1. identify affected callers;
2. update tests;
3. update examples;
4. update documentation;
5. explain the change clearly.

When possible, preserve compatibility through additive APIs rather than
replacing existing behavior.

---

# 26. Review Philosophy

Numerawis is intended to provide computational evidence to reasoning systems.

Code review should therefore prioritize:

```text
correctness
    >
verification quality
    >
numerical reliability
    >
architectural clarity
    >
performance
    >
convenience
```

A faster computation that produces unreliable results is not an improvement.

A verification feature that gives a false impression of mathematical certainty
is worse than one that reports `inconclusive`.

---

# 27. Security Reports

Do not disclose suspected security vulnerabilities publicly before they have
been evaluated and addressed.

Security-sensitive issues involving:

* arbitrary code execution;
* sandbox escape;
* filesystem access;
* network access;
* resource exhaustion;
* dependency vulnerabilities;

should be treated separately from ordinary mathematical bugs.

The execution subsystem is particularly security-sensitive because computational
workloads may originate from an LLM.

---

# 28. Final Contributor Checklist

Before considering a change complete:

```text
[ ] Requirements understood
[ ] Architecture reviewed
[ ] Existing dependencies reviewed
[ ] Existing APIs reviewed
[ ] Implementation completed
[ ] Validation added
[ ] Error handling added
[ ] Unit tests added
[ ] Integration tests added where appropriate
[ ] Numerical behavior checked
[ ] Reproducibility considered
[ ] Documentation updated
[ ] Examples updated
[ ] pyproject.toml updated if necessary
[ ] Circular imports checked
[ ] Public exports checked
[ ] Ruff checks considered
[ ] Mypy checks considered
```

The goal is not merely to add functionality, but to preserve Numerawis as a
coherent computational mathematics and verification system.

````