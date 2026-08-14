# Numerawis Verification

## 1. Purpose

Verification is the central reliability mechanism of Numerawis.

Numerawis is designed not only to calculate mathematical results, but also to
allow an LLM to submit a derivation, conjecture, equation, algorithm, or
mathematical claim for independent computational examination.

The fundamental distinction is:

```text
LLM mathematical reasoning
          │
          ▼
     mathematical claim
          │
          ▼
      verification
          │
          ▼
 independent computational evidence
````

The verification system therefore acts as a bridge between mathematical
intuition and externally generated computational evidence.

The objective is not to claim that every computational check constitutes a
formal mathematical proof. Instead, Numerawis should report precisely what
evidence was obtained and what conclusion that evidence supports.

---

## 2. Verification Architecture

The verification subsystem is located in:

```text
src/numerawis/verification/
```

Its intended components are:

```text
verification/
├── __init__.py
├── symbolic.py
├── numerical.py
├── precision.py
├── counterexamples.py
├── consistency.py
└── orchestrator.py
```

The architecture is:

```text
                       verify_claim()
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
          symbolic        numerical        formal
           check            testing        checking
              │               │               │
              └───────────────┼───────────────┘
                              ▼
                       counterexample
                           search
                              │
                              ▼
                       precision sweep
                              │
                              ▼
                         consistency
                            checks
                              │
                              ▼
                         final verdict
```

The exact checks used depend on the claim and the available computational
methods.

---

# 3. Why Independent Verification Matters

A calculation and a verification are not equivalent.

For example:

```text
solve equation
      │
      ▼
candidate solution
```

answers:

> What solution did the solver obtain?

Verification asks a different question:

> Does the proposed solution withstand independent examination?

For a solution `x*` to an equation

$$
f(x)=0,
$$

a basic verification step may evaluate

$$
r = f(x^*).
$$

For an exact symbolic solution, the desired condition is

$$
f(x^*) = 0.
$$

For a numerical solution, a residual criterion may instead be appropriate:

$$
|f(x^*)| \leq \varepsilon.
$$

The distinction between these two cases is important.

---

# 4. Evidence, Not Blind Repetition

A verification procedure should provide evidence that is meaningfully
different from the computation being checked.

For example:

```text
primary computation
        │
        ▼
candidate result
        │
        ├──► symbolic simplification
        │
        ├──► independent numerical evaluation
        │
        ├──► higher-precision evaluation
        │
        ├──► counterexample search
        │
        └──► formal constraint check
                │
                ▼
             evidence
```

Running the exact same computation twice does not provide the same degree of
independence as using a different formulation or computational method.

---

# 5. Verification Outcomes

The verification subsystem distinguishes several possible outcomes.

## `verified`

The available verification evidence supports the claim under the stated
conditions.

This should not automatically be interpreted as a universal formal proof
unless the verification method establishes one.

---

## `refuted`

At least one verification method has produced evidence contradicting the
claim.

The strongest example is a valid counterexample.

If a universal claim is

$$
\forall x \in D,; P(x),
$$

and verification finds

$$
x_0 \in D
$$

such that

$$
\neg P(x_0),
$$

then the universal claim is refuted.

---

## `inconclusive`

The available checks did not establish sufficient evidence either for or
against the claim.

This is an important outcome.

Failure to verify is not necessarily evidence that the claim is false.

---

## `numerically_verified`

Numerical experiments provide strong supporting evidence, but the available
procedure does not establish a symbolic or formal proof.

For example, testing

$$
f(x)=g(x)
$$

at many randomly selected points can provide useful evidence, but finite
sampling alone does not establish

$$
\forall x,;f(x)=g(x).
$$

---

# 6. Symbolic Verification

`symbolic.py` provides symbolic checks.

The preferred approach for an algebraic identity is often to transform the
difference between both sides.

Given the claim

$$
f(x)=g(x),
$$

define

$$
h(x)=f(x)-g(x).
$$

If symbolic simplification establishes

$$
h(x)=0,
$$

then the identity has been established within the assumptions and symbolic
domain represented by the symbolic system.

For example:

$$
x^2+2x+1=(x+1)^2.
$$

The verification transformation is:

$$
x^2+2x+1-(x+1)^2.
$$

Symbolic simplification yields

$$
0.
$$

This is stronger evidence than merely evaluating both sides at a finite
collection of numerical points.

---

# 7. Symbolic Verification Limitations

Symbolic verification is powerful but not universally applicable.

Potential limitations include:

* unsupported mathematical functions;
* unresolved assumptions;
* domain restrictions;
* branch cuts;
* piecewise expressions;
* undecidable or computationally difficult transformations;
* inability of the backend to establish equivalence.

For example, simplification may depend on assumptions about a variable.

Therefore a symbolic check that does not complete should generally produce
an inconclusive result rather than a false refutation.

---

# 8. Numerical Verification

`numerical.py` provides numerical testing.

For a claim

$$
f(x)=g(x),
$$

define the residual

$$
r(x)=f(x)-g(x).
$$

A numerical test samples points

$$
x_1,x_2,\ldots,x_N
$$

and evaluates

$$
r(x_i).
$$

A tolerance-based test may require

$$
|r(x_i)| \leq \varepsilon
$$

for every tested point.

The verification report should preserve useful information such as:

```text
number of samples
number of passed samples
number of failed samples
sampling strategy
tolerance
maximum observed residual
```

when available.

---

# 9. Numerical Testing Is Not Universal Proof

Suppose a claim is:

$$
\forall x\in D,; f(x)=g(x).
$$

Testing

$$
x_1,\ldots,x_N
$$

only establishes that the claim passed those sampled points.

It does not logically establish that

$$
f(x)=g(x)
$$

for every

$$
x\in D.
$$

Therefore:

```text
no numerical counterexample
```

is not equivalent to:

```text
formal proof
```

Numerical testing is nevertheless valuable because it can:

* identify obvious errors;
* detect implementation mistakes;
* expose counterexamples;
* validate numerical implementations;
* provide empirical evidence for complicated models.

---

# 10. Randomized Numerical Testing

Randomized sampling can explore regions of a domain that deterministic
hand-selected tests might miss.

A typical strategy is:

```text
claim
 │
 ▼
domain
 │
 ▼
random sampler
 │
 ├──► x₁
 ├──► x₂
 ├──► x₃
 ├──► ...
 └──► xₙ
       │
       ▼
    residuals
       │
       ▼
    diagnostics
```

For reproducibility, randomized verification should support an explicit random
seed where appropriate.

The seed and sampling configuration are part of the computational evidence.

---

# 11. Counterexample Search

`counterexamples.py` is responsible for attempting to discover concrete
violations of claims.

For a universal proposition

$$
\forall x\in D,;P(x),
$$

the objective is to find

$$
x_0\in D
$$

such that

$$
\neg P(x_0).
$$

A successful counterexample search can therefore produce a decisive
refutation.

Conceptually:

```text
universal claim
      │
      ▼
counterexample search
      │
      ├──► none found
      │
      └──► counterexample
                  │
                  ▼
               refuted
```

---

# 12. Counterexample Search Strategies

Counterexample discovery may combine multiple strategies.

Potential approaches include:

* random sampling;
* deterministic boundary testing;
* numerical optimization of a violation function;
* symbolic solving;
* formal constraint solving;
* targeted search around singularities or discontinuities;
* alternative parameterizations.

The appropriate strategy depends on the mathematical claim.

A search that finds no counterexample should be reported as:

```text
no counterexample found
```

rather than automatically as:

```text
proof
```

unless another verification method establishes the stronger conclusion.

---

# 13. Precision Verification

`precision.py` provides higher-precision numerical checks.

A numerical result may appear stable at ordinary precision while changing
significantly under higher precision.

For a computed quantity

$$
y_p
$$

at precision `p`, Numerawis can compare it with a result computed at a higher
precision:

$$
y_q,\qquad q>p.
$$

A simple stability diagnostic can examine

$$
\Delta = |y_q-y_p|.
$$

If

$$
\Delta
$$

is sufficiently small relative to the requested tolerance, the result
provides evidence of numerical stability across those precision levels.

---

# 14. Precision Sweeps

A precision sweep evaluates a computation at several precision levels.

Conceptually:

```text
precision = 30 digits
        │
        ▼
      result
        │
        ▼
precision = 60 digits
        │
        ▼
      result
        │
        ▼
precision = 100 digits
        │
        ▼
      result
        │
        ▼
stability comparison
```

For a sequence

$$
y_{p_1},y_{p_2},\ldots,y_{p_k},
$$

the system can examine whether the reported quantity stabilizes as precision
increases.

This is particularly useful for:

* cancellation;
* ill-conditioned problems;
* near-zero residuals;
* numerical root finding;
* high-dynamic-range computations;
* transcendental calculations.

---

# 15. Consistency Checks

`consistency.py` provides checks that compare independent computational
representations or results.

For example, if two formulations represent the same quantity,

$$
f(x)
$$

and

$$
g(x),
$$

their results can be compared through:

$$
|f(x)-g(x)|.
$$

Consistency checking is useful when different computational pathways should
agree.

Examples include:

```text
symbolic vs numerical
double precision vs high precision
direct formulation vs transformed formulation
independent numerical methods
analytical result vs simulation
```

---

# 16. Formal Constraint Verification

Some claims can be represented as logical constraints.

For example, a claim may be transformed into a satisfiability problem.

For a universal assertion

$$
\forall x\in D,;P(x),
$$

one possible verification strategy is to ask whether the negation is
satisfiable:

$$
\exists x\in D:\neg P(x).
$$

If a formal solver establishes that this negated condition is unsatisfiable,
then the original assertion is supported within the solver's formalization.

Conversely, if the solver finds a model satisfying the negation, that model
can serve as a counterexample.

This is the role of formal engines such as Z3 in the Numerawis architecture.

---

# 17. Orchestration

`orchestrator.py` coordinates the independent verification methods.

The conceptual pipeline is:

```text
claim
 │
 ▼
verification orchestrator
 │
 ├──► symbolic check
 │
 ├──► numerical check
 │
 ├──► precision check
 │
 ├──► counterexample search
 │
 └──► consistency check
        │
        ▼
    aggregate evidence
        │
        ▼
      verdict
```

The orchestrator should preserve the result of each check rather than
reducing all evidence to a single Boolean value.

---

# 18. Evidence Preservation

A verification result should retain evidence from each method.

A conceptual response is:

```json
{
  "status": "verified",
  "checks": {
    "symbolic": {
      "status": "passed",
      "passed": true
    },
    "numerical": {
      "status": "passed",
      "passed": true,
      "evidence": {
        "samples": 10000,
        "passed_samples": 10000
      }
    },
    "precision": {
      "status": "passed",
      "passed": true,
      "evidence": {
        "digits": 100,
        "stable": true
      }
    }
  },
  "methods": [
    "symbolic",
    "numerical",
    "precision"
  ]
}
```

The exact fields depend on the implemented models.

The important principle is that the final verdict must remain auditable.

---

# 19. Example: Algebraic Identity

Consider:

$$
x^2+2x+1=(x+1)^2.
$$

A verification request may conceptually contain:

```json
{
  "claim": "x^2 + 2*x + 1 = (x + 1)^2",
  "domain": "real numbers"
}
```

A possible verification process is:

```text
claim
 │
 ├──► symbolic simplification
 │       │
 │       └──► 0
 │
 ├──► numerical testing
 │       │
 │       └──► all sampled points pass
 │
 ├──► high precision
 │       │
 │       └──► stable
 │
 └──► counterexample search
         │
         └──► none found
                │
                ▼
             verified
```

A conceptual result is:

```json
{
  "status": "verified",
  "symbolic_check": "passed",
  "numerical_check": {
    "samples": 10000,
    "passed": 10000
  },
  "precision_check": {
    "digits": 100,
    "passed": true
  },
  "counterexample_search": "none found",
  "methods": [
    "symbolic_simplification",
    "randomized_numerical_testing",
    "high_precision_evaluation"
  ]
}
```

This structure follows the project's intended verification model.

---

# 20. Example: Refuted Claim

Consider the universal claim

$$
x^2\geq x
$$

for all real numbers.

A counterexample is:

$$
x=\frac12.
$$

Then:

$$
x^2=\frac14
$$

while

$$
x=\frac12,
$$

so

$$
\frac14 < \frac12.
$$

Therefore the claim is false.

The verification flow is:

```text
claim
 │
 ▼
counterexample search
 │
 ▼
x = 1/2
 │
 ▼
claim violated
 │
 ▼
refuted
```

Once a valid counterexample has been established, additional numerical
evidence is not required to establish that particular refutation.

---

# 21. Example: Inconclusive Verification

Consider a difficult numerical claim for which:

* symbolic simplification cannot resolve the expression;
* numerical sampling finds no counterexample;
* high-precision evaluation is inconclusive;
* formal encoding is unavailable.

The correct outcome is:

```text
inconclusive
```

rather than:

```text
false
```

and also rather than:

```text
proven
```

This distinction is essential for a computational reasoning system.

---

# 22. Verification of Numerical Algorithms

Verification is not restricted to mathematical identities.

An LLM may propose an algorithm and ask Numerawis to evaluate it.

Possible evidence includes:

```text
algorithm
 │
 ├──► analytical properties
 │
 ├──► numerical experiments
 │
 ├──► reference implementation comparison
 │
 ├──► edge-case testing
 │
 ├──► precision analysis
 │
 └──► counterexample search
```

For example, an algorithm claiming to compute a quantity correctly can be
tested against an independent reference method.

The verification system should report the experimental conditions rather than
claiming universal correctness from a finite test suite.

---

# 23. Verification of Numerical Stability

Numerical stability analysis can compare an implementation under perturbations.

Given an input

$$
x,
$$

one can evaluate nearby inputs

$$
x+\delta
$$

and compare the corresponding outputs.

A simple relative sensitivity measure is:

$$
\kappa(x)
\approx
\frac{|f(x+\delta)-f(x)|}{|f(x)|}
\frac{|x|}{|\delta|}.
$$

This is only a diagnostic approximation and should not automatically be
interpreted as a formal condition number.

The numerical-analysis tooling can provide more appropriate diagnostics for
specific problems.

---

# 24. Verification of Derivations

An LLM may provide a multi-step derivation.

The system can verify individual transformations where possible.

For example:

```text
Step 1
   │
   ▼
Step 2
   │
   ▼
Step 3
   │
   ▼
Step 4
```

Each transformation can be represented as a local claim:

$$
E_i = E_{i+1}.
$$

The verifier can then test each transition independently.

This allows a derivation to be diagnosed more precisely:

```text
Step 1: verified
Step 2: verified
Step 3: refuted
Step 4: not evaluated
```

Rather than merely reporting that the entire derivation failed.

---

# 25. Domain and Assumption Awareness

Verification must respect the domain of a claim.

For example:

$$
\sqrt{x^2}=x
$$

is true for

$$
x\geq0,
$$

but not for all real `x`.

Over the real numbers:

$$
\sqrt{x^2}=|x|.
$$

Therefore a verifier should distinguish:

```text
claim
+
domain
+
assumptions
```

from the expression alone.

The project specification explicitly identifies assumptions as part of the
structured computational result.

---

# 26. Tolerances

Numerical verification requires explicit tolerances.

For an absolute residual criterion:

$$
|r(x)|\leq\varepsilon_{\mathrm{abs}}.
$$

For a relative criterion, a common form is:

$$
\frac{|a-b|}
{\max(1,|a|,|b|)}
\leq
\varepsilon_{\mathrm{rel}}.
$$

The appropriate criterion depends on the numerical problem.

Verification results should retain the relevant tolerance information when it
affects interpretation.

A tolerance should never be silently treated as exact equality.

---

# 27. Random Seeds and Reproducibility

Randomized verification should be reproducible when possible.

A verification configuration can therefore include:

```text
seed
sample count
domain bounds
sampling distribution
tolerance
precision
```

For example:

```text
seed = 12345
samples = 10000
```

makes a randomized experiment reproducible provided the underlying numerical
environment and algorithm remain compatible.

---

# 28. Verification Ordering

Verification methods should be selected and ordered according to the claim.

A lightweight identity may be handled efficiently by:

```text
1. symbolic check
2. numerical sanity check
```

A numerically sensitive claim may benefit from:

```text
1. numerical check
2. precision sweep
3. consistency comparison
4. counterexample search
```

A logical statement may benefit from:

```text
1. symbolic normalization
2. formal constraint check
3. counterexample extraction
```

There is no requirement that every claim execute every possible verifier.

The orchestrator should use the methods appropriate to the requested
verification strategy.

---

# 29. Early Termination

Some verification outcomes can justify early termination.

For example, a valid counterexample establishes refutation of a universal
claim.

Conceptually:

```text
check A
 │
 ▼
passed
 │
 ▼
check B
 │
 ▼
counterexample
 │
 ▼
refuted
```

Once a decisive counterexample is found, additional expensive verification
may provide little value unless explicitly requested.

Conversely, the absence of a counterexample generally does not justify early
termination with a proof.

---

# 30. Failure of a Verification Method

A verification method can fail independently of the claim.

For example:

```text
symbolic check
      │
      ▼
unsupported expression
      │
      ▼
method unavailable
```

This should not automatically mean:

```text
claim refuted
```

Instead, the verifier should distinguish:

```text
claim is false
```

from:

```text
this verification method could not evaluate the claim
```

The latter contributes to an `inconclusive` or partially evidenced result.

---

# 31. Backend Independence

The verification architecture deliberately sits above the computational
engines.

The conceptual dependency is:

```text
verification
    │
    ├──► symbolic engine
    ├──► numerical engine
    ├──► arbitrary precision engine
    └──► formal solver
```

The verification API should not require the LLM to know those backend
implementations.

This preserves the same abstraction principle used by the main tool layer.

---

# 32. Verification and MCP

The MCP server exposes high-level verification operations.

The intended interaction is:

```text
LLM
 │
 │ verify mathematical claim
 ▼
MCP server
 │
 ▼
verification tool
 │
 ▼
verification orchestrator
 │
 ├──► symbolic
 ├──► numerical
 ├──► precision
 ├──► counterexamples
 └──► consistency
 │
 ▼
structured verification result
 │
 ▼
MCP response
 │
 ▼
LLM
```

The LLM therefore does not need to manually invoke every independent
verification method.

This is one of the main reasons for providing a high-level verification
operation.

---

# 33. Relationship to Mathematical Tools

The mathematical tools provide operations such as:

```text
solve_equation()
differentiate()
integrate()
eigenvalues()
sample_distribution()
optimize()
solve_ode()
check_sat()
```

Verification sits above these capabilities.

For example:

```text
solve_equation()
       │
       ▼
candidate solution
       │
       ▼
verification
       │
       ├──► substitution
       ├──► numerical residual
       └──► precision check
```

This preserves the project's central distinction between computation and
independent evidence.

---

# 34. Verification Result Semantics

A verification result should answer four questions:

### 1. What was checked?

The claim or mathematical object.

### 2. Which methods were used?

For example:

```text
symbolic
numerical
precision
counterexamples
consistency
formal
```

### 3. What evidence did each method produce?

Examples:

```text
simplified to zero
10000/10000 samples passed
stable at 100 digits
counterexample found
formal constraints unsatisfiable
```

### 4. What final conclusion follows?

For example:

```text
verified
refuted
inconclusive
numerically_verified
```

The system should not discard the intermediate evidence when producing the
final verdict.

---

# 35. Verification Is Evidence-Aware

The final status should reflect the strength of the available evidence.

A useful conceptual hierarchy is:

```text
counterexample
    │
    ▼
decisive refutation

formal proof / formal unsatisfiability
    │
    ▼
strong formal evidence

exact symbolic identity
    │
    ▼
strong symbolic evidence

high-precision agreement
    │
    ▼
strong numerical evidence

finite numerical testing
    │
    ▼
empirical evidence
```

This is not intended as a universal ranking for every mathematical problem.
Different methods have different applicability and assumptions.

The important principle is that evidence type must remain visible.

---

# 36. Testing the Verification Layer

The verification subsystem should have tests for:

* successful symbolic checks;
* successful numerical checks;
* precision checks;
* counterexample detection;
* consistency checks;
* aggregation of independent evidence;
* final verdict selection;
* empty or invalid claims;
* deterministic checker ordering;
* preservation of per-method evidence.

A verification pipeline test should verify both:

```text
final verdict
```

and:

```text
underlying evidence
```

For example, if a counterexample is discovered, the test should verify that
the counterexample remains attached to the corresponding check.

---

# 37. Deterministic Orchestration

When multiple checkers are configured, their execution order should be
deterministic unless explicitly designed otherwise.

This improves:

* reproducibility;
* debugging;
* testing;
* auditability;
* result interpretation.

The pipeline should preserve the association:

```text
checker
   │
   ▼
method name
   │
   ▼
check result
   │
   ▼
evidence
```

rather than relying on positional interpretation alone.

---

# 38. Verification Errors vs Claim Refutations

These are fundamentally different.

### Claim refutation

A verification method establishes that the claim is false.

Example:

$$
P(x_0)=\text{False}.
$$

### Verification error

The verifier could not execute the method because of:

* malformed input;
* unsupported operation;
* unavailable backend;
* resource limits;
* numerical failure;
* insufficient precision.

An execution failure should not be converted into a mathematical refutation.

---

# 39. Computational Limits

Verification can itself become computationally expensive.

Potentially expensive operations include:

* symbolic simplification;
* formal satisfiability solving;
* high-precision arithmetic;
* exhaustive enumeration;
* large randomized experiments;
* nonlinear counterexample search.

The verification subsystem should therefore operate within the project's
execution and resource-management policies.

When a check is terminated because of a computational limit, the result
should communicate that limitation.

---

# 40. Recommended Verification Strategy

For a general mathematical identity, a useful default strategy is:

```text
1. Parse and normalize
2. Attempt symbolic verification
3. Perform numerical sanity testing
4. Perform a precision check when numerical sensitivity is plausible
5. Search for counterexamples when appropriate
6. Aggregate evidence
7. Return a structured verdict
```

For a universal inequality or proposition:

```text
1. Formalize the domain
2. Attempt symbolic/formal analysis
3. Search for counterexamples
4. Perform numerical testing
5. Use high precision where useful
6. Aggregate evidence
```

For a numerical algorithm:

```text
1. Define reference behavior
2. Test representative inputs
3. Test edge cases
4. Compare against an independent implementation
5. Examine numerical stability
6. Increase precision where relevant
7. Search for counterexamples
```

These are strategies rather than mandatory pipelines.

The verification orchestrator should remain configurable.

---

# 41. Summary

The Numerawis verification layer provides computational evidence about
mathematical claims.

Its central architecture is:

```text
                       claim
                         │
                         ▼
                  verification
                   orchestrator
                         │
          ┌──────────────┼──────────────┐
          ▼              ▼              ▼
       symbolic       numerical       formal
         check          testing        check
          │              │              │
          └──────────────┼──────────────┘
                         ▼
                  counterexamples
                         │
                         ▼
                     precision
                         │
                         ▼
                    consistency
                         │
                         ▼
                      evidence
                         │
                         ▼
                      verdict
```

The key principles are:

1. verification is distinct from calculation;
2. independent evidence should be preserved;
3. numerical testing is not automatically proof;
4. counterexamples can decisively refute universal claims;
5. precision sweeps can reveal numerical instability;
6. formal methods can provide stronger guarantees for supported formulations;
7. failed verification methods must not be confused with false claims;
8. assumptions and domains must remain explicit;
9. randomized verification should support reproducibility;
10. final verdicts must reflect the evidence actually obtained.

The long-term purpose is to give an LLM a computational mechanism for
challenging its own mathematical reasoning rather than simply executing the
same reasoning it already performed internally.

