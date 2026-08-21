# Numerawis Architecture

## 1. Overview

Numerawis is a Python-based Model Context Protocol (MCP) server that provides
Large Language Models with access to a computational mathematics and reasoning
environment.

The primary architectural objective is to separate:

1. mathematical reasoning interfaces;
2. computational backend implementations;
3. independent verification;
4. controlled execution;
5. shared infrastructure; and
6. the MCP transport/server boundary.

The system is designed so that an LLM does not need to know whether a
calculation is ultimately performed by NumPy, SciPy, SymPy, mpmath, Z3, a
statistics backend, or Matplotlib.

Instead, the model interacts with meaningful mathematical operations such as:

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

This abstraction is a central design principle of Numerawis.

## 2. Architectural Layers

The conceptual dependency structure is:

                    ┌───────────────────────┐
                    │       LLM / MCP       │
                    └───────────┬───────────┘
                                │
                                ▼
                    ┌───────────────────────┐
                    │        server         │
                    │ MCP application layer │
                    └───────────┬───────────┘
                                │
                                ▼
                    ┌───────────────────────┐
                    │        tools          │
                    │ Mathematical APIs     │
                    └───────┬───────┬───────┘
                            │       │
                ┌───────────┘       └────────────┐
                ▼                                ▼
       ┌──────────────────┐             ┌──────────────────┐
       │     engines      │             │    verification  │
       │ Numerical/Symbolic│            │ Independent      │
       │ backends          │             │ evidence         │
       └────────┬─────────┘             └────────┬─────────┘
                │                                │
                └────────────┬───────────────────┘
                             ▼
                    ┌───────────────────┐
                    │ models / parsing  │
                    │ shared structures │
                    └───────────────────┘


                    ┌───────────────────┐
                    │     execution     │
                    │ controlled code   │
                    │ execution         │
                    └───────────────────┘


                    ┌───────────────────┐
                    │      utils        │
                    │ shared utilities  │
                    └───────────────────┘

The diagram represents architectural responsibilities rather than a literal
Python import graph. Individual modules should maintain the narrower
dependencies required by their implementation.

## 3. Server Layer

The server/ package is the application-facing boundary of Numerawis.

Its responsibilities include:

MCP server construction;
tool registration;
server configuration;
application startup;
transport integration;
exposing high-level Numerawis operations through MCP.

The server should not contain mathematical algorithms.

Instead, it connects the MCP protocol to the already-defined mathematical
tool layer.

Conceptually:

MCP request
    │
    ▼
server
    │
    ▼
registered mathematical tool
    │
    ▼
models / parsing / engines / verification
    │
    ▼
structured result
    │
    ▼
MCP response

This keeps protocol concerns separate from computational concerns.

## 4. Mathematical Tool Layer

The tools/ package is the primary mathematical abstraction exposed to the
LLM.

The tools are organized around mathematical operations rather than backend
libraries.

The intended categories include:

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
├── number_theory.py
├── combinatorics.py
├── geometry.py
├── simulation.py
├── logic.py
├── visualization.py
├── numerical_analysis.py
├── verification.py
├── mcp_wrappers.py
├── graph_theory.py
├── sequences_series.py
├── complex_analysis.py
├── tensor.py
└── algebraic.py

A tool should answer a mathematical request without requiring the caller to
understand which backend library performs the computation.

For example:

LLM
 │
 │ solve equation
 ▼
solve_equation()
 │
 ▼
SymPy engine
 │
 ▼
structured result

The tool layer therefore acts as an abstraction boundary between reasoning
requests and implementation-specific numerical or symbolic libraries.

## 5. Engine Layer

The engines/ package contains adapters around established computational
libraries.

The planned backend categories are:

engines/
├── numpy.py
├── scipy.py
├── sympy.py
├── mpmath.py
├── z3.py
├── statistics.py
├── matplotlib.py
├── units.py
├── interval.py
└── autodiff.py

The units engine wraps SymPy's unit system, the interval engine provides
certified bounds via mpmath's interval context, and the autodiff engine
implements forward-mode automatic differentiation with no external
dependency.

The engine layer is deliberately lower-level than the tool layer.

For example:

tools.equations.solve_equation()
            │
            ▼
engines.sympy.SympyEngine.solve()
            │
            ▼
         SymPy

The LLM should generally not interact directly with these adapters.

This separation allows Numerawis to change backend implementations without
requiring the mathematical interface presented to the LLM to change.

## 6. Models

The models/ package contains structured domain objects shared between
subsystems.

The model layer represents concepts such as:

expressions;
equations;
computational results;
verification results;
standardized errors.

The models provide stable structures across the system.

A simplified conceptual flow is:

text
 │
 ▼
parser
 │
 ▼
expression/equation model
 │
 ▼
tool
 │
 ▼
engine
 │
 ▼
result model

This prevents individual engines from defining incompatible result formats.

## 7. Parsing

The parsing/ package converts user-facing mathematical representations
into normalized internal representations.

Its planned components are:

parsing/
├── expressions.py
├── latex.py
└── normalization.py

Parsing is intentionally separated from the backend engines.

For example:

"x^2 + 2x + 1"
       │
       ▼
expression parser
       │
       ▼
normalized expression
       │
       ▼
SymPy / numerical backend

The parser should perform representation and normalization work rather than
implementing mathematical algorithms that belong to the engines or tools.

## 8. Verification Layer

Verification is one of the defining features of Numerawis.

The purpose of verification/ is not merely to repeat a calculation. It is
to obtain independent computational evidence about a mathematical claim.

The verification architecture includes:

verification/
├── symbolic.py
├── numerical.py
├── precision.py
├── counterexamples.py
├── consistency.py
└── orchestrator.py

A conceptual verification pipeline is:

                     verify_claim()
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
           Symbolic     Numerical      Z3 /
            check        testing      formal check
              │            │            │
              └────────────┼────────────┘
                           ▼
                  counterexample search
                           │
                           ▼
                    precision checks
                           │
                           ▼
                     final verdict

Depending on the claim, not every verification method needs to run.

The final result should distinguish outcomes such as:

verified
refuted
inconclusive
numerically_verified

The verification layer should preserve the evidence generated by each
independent method.

## 9. Verification Is Not the Same as Calculation

A critical architectural distinction is:

calculation
    ≠
verification

For example, calculating a symbolic solution provides an answer.

Verification asks whether that answer survives an independent check.

A solve-and-verify workflow can therefore be represented as:

equation
   │
   ▼
solver
   │
   ▼
candidate solutions
   │
   ▼
substitution
   │
   ▼
residual
   │
   ▼
verification

This separation reduces the risk that a single computational pathway silently
confirms its own assumptions.

## 10. Execution Layer

The execution/ package provides controlled execution of computational
workloads.

Its components are:

execution/
├── sandbox.py
├── limits.py
└── runner.py

The responsibilities are separated as follows.

### limits.py

Defines resource policies such as:

execution timeout;
output limits;
memory/resource policy;
other execution constraints.

It should not itself execute subprocesses.

### sandbox.py

Provides subprocess isolation and execution mechanics.

It should not depend on mathematical tools.

### runner.py

Provides the application-facing execution abstraction and converts execution
outcomes into structured results.

The dependency direction is:

runner
  │
  ▼
sandbox
  │
  ▼
limits

The execution layer should remain independent of the MCP server and the
mathematical tool layer.

### Security boundary

Controlled subprocess execution must not be confused with a hardened hostile
code sandbox.

If Numerawis is deployed where an LLM can execute arbitrary Python, stronger
OS/container/VM isolation should be used for hostile workloads.

Possible deployment controls include:

non-root execution;
network isolation;
filesystem isolation;
resource quotas;
process limits;
read-only base filesystems;
ephemeral writable workspaces;
operating-system sandboxing.

## 11. Utility Layer

The utils/ package provides shared infrastructure:

utils/
├── serialization.py
├── random.py
├── logging.py
└── validation.py

### Serialization

Provides consistent conversion between Python/domain values and
JSON-compatible representations.

This is especially important because MCP responses should be structured and
predictable.

### Randomness

Provides reproducible random-number generation for simulations and numerical
experiments.

### Logging

Provides consistent application logging.

### Validation

Provides reusable validation helpers and integrates with the common Numerawis
error model.

Utilities should remain generic and should not contain mathematical business
logic.

## 12. Structured Results

Numerawis is designed around structured computational results.

A conceptual result may contain fields such as:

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

The exact model used by a particular operation may contain additional or
fewer fields, but the general principle is that results should communicate
more than a raw numerical value.

A result should make it possible for an LLM to determine:

what happened;
what result was obtained;
which method produced it;
what precision was used;
whether an error estimate exists;
which assumptions were made;
whether warnings occurred;
whether independent verification was performed.

## 13. Dependency Direction

The preferred conceptual dependency direction is:

server
  │
  ▼
tools
  │
  ├──────────────► engines
  │
  ├──────────────► parsing
  │
  └──────────────► models
                     ▲
                     │
verification ────────┘


execution
  │
  └── independent infrastructure


utils
  │
  └── shared low-level infrastructure

The exact import graph can be more granular, but the following dependencies
should generally be avoided:

engine  ──X──► tools
engine  ──X──► server
parser  ──X──► server
execution ──X──► tools
execution ──X──► server
model  ──X──► concrete backend implementation

In particular, backend adapters should not become aware of MCP protocol
details.

## 14. Optional Backend Considerations

Numerawis integrates multiple computational libraries.

These libraries have different installation requirements and should not be
treated as though they are all interchangeable.

The engine abstraction allows the project to isolate backend-specific
dependencies.

For example:

SymPy
  │
  ▼
SympyEngine
  │
  ▼
symbolic tools


NumPy
  │
  ▼
NumPyEngine
  │
  ▼
numerical tools

The package initializer should avoid unnecessarily importing every backend
eagerly when doing so would make the entire package dependent on an unrelated
optional library.

This is particularly relevant to backends such as visualization and formal
constraint solving.

## 15. Error Handling

Numerawis should distinguish computational errors from ordinary Python
exceptions.

The common error model should provide enough context for callers and tools to
produce structured failure results.

Conceptually:

invalid input
     │
     ▼
validation
     │
     ▼
Numerawis error
     │
     ▼
structured tool result

Backend-specific exceptions should normally be translated at the appropriate
boundary rather than leaking implementation-specific exception types through
the MCP interface.

## 16. Verification and Trust

Numerawis does not treat computational output as automatically equivalent to
mathematical proof.

Different evidence levels have different meanings.

For example:

symbolic simplification
    │
    └── symbolic evidence


finite numerical testing
    │
    └── bounded numerical evidence


high-precision evaluation
    │
    └── stronger numerical evidence


automatic differentiation
    │
    └── exact derivative evidence (rounding only, no truncation error)


formal constraint solving
    │
    └── formal evidence for supported formulations


counterexample discovery
    │
    └── refutation evidence

A finite numerical test that finds no counterexample should not automatically
be represented as a universal proof.

Similarly, a discovered counterexample can directly refute a universal
claim.

This distinction is fundamental to the verification architecture.

## 17. Typical Request Flow

A normal mathematical request can follow this path:

LLM
 │
 │ MCP request
 ▼
Server
 │
 ▼
Tool
 │
 ├──► Parser
 │
 ├──► Model
 │
 └──► Engine
        │
        ▼
     Backend
        │
        ▼
     Result
        │
        ▼
     Tool
        │
        ▼
     Server
        │
        ▼
       LLM

A verification request adds an independent evidence path:

LLM
 │
 ▼
verify_claim
 │
 ├────► symbolic check
 │
 ├────► numerical check
 │
 ├────► precision check
 │
 ├────► counterexample search
 │
 └────► consistency check
              │
              ▼
       evidence aggregation
              │
              ▼
          final verdict
              │
              ▼
             LLM

## 18. Design Principles

The architecture follows these principles.

18.1 Mathematical abstraction over library exposure

The LLM should request mathematical operations rather than raw library
functions.

18.2 Independent verification

Important mathematical claims should be testable through multiple
independent computational approaches.

18.3 Structured results

Results should communicate provenance, precision, diagnostics, and
verification evidence rather than only raw values.

18.4 Backend isolation

Backend-specific implementations should remain behind engine adapters.

18.5 Protocol isolation

MCP concerns should remain in the server layer rather than leaking into
mathematical engines.

18.6 Deterministic and reproducible computation

Numerical experiments and simulations should support explicit random seeds
and reproducible execution where appropriate.

18.7 Explicit uncertainty

Numerical evidence, approximation, precision limitations, and inconclusive
verification should remain distinguishable from exact symbolic or formal
results.

18.8 Incremental extensibility

New mathematical capabilities should normally be implementable by adding or
extending:

tool
  │
  ├── model
  ├── parser support
  ├── engine capability
  └── verification support

without redesigning the MCP server itself.

## 19. Project Structure

The intended high-level structure is:

numerawis/
├── src/
│   └── numerawis/
│       ├── tools/
│       ├── engines/
│       ├── verification/
│       ├── models/
│       ├── parsing/
│       ├── execution/
│       ├── utils/
│       └── server/
│
├── tests/
│   ├── unit/
│   │   ├── tools/
│   │   ├── engines/
│   │   ├── verification/
│   │   └── parsing/
│   ├── integration/
│   └── examples/
│
├── examples/
│
├── docs/
│
├── pyproject.toml
├── README.md
├── LICENSE
├── CHANGELOG.md
└── CONTRIBUTING.md

The project should be developed incrementally while maintaining consistency
between these layers.

## 20. Extension Workflow

A new mathematical capability should normally follow this workflow:

1. Define the mathematical operation
             │
             ▼
2. Identify required domain models
             │
             ▼
3. Add/extend parsing if necessary
             │
             ▼
4. Implement backend engine support
             │
             ▼
5. Implement high-level tool
             │
             ▼
6. Add independent verification
             │
             ▼
7. Register the tool with the server
             │
             ▼
8. Add unit/integration/example tests
             │
             ▼
9. Document the capability

This prevents individual backend implementations from becoming the public
API of Numerawis.

## 21. Summary

Numerawis is structured as a layered computational reasoning system:

                 LLM
                  │
                  ▼
              MCP Server
                  │
                  ▼
            Mathematical Tools
             /            \
            /              \
           ▼                ▼
       Engines         Verification
           │                │
           ▼                ▼
      Backends          Evidence
           \                /
            \              /
             ▼            ▼
             Structured Results

The defining feature is the combination of a high-level mathematical tool
interface with independent computational verification.

This allows Numerawis to serve not merely as a calculator, but as a
computational reasoning environment in which an LLM can formulate ideas,
execute mathematical operations, test hypotheses, discover counterexamples,
and obtain structured evidence about its conclusions.