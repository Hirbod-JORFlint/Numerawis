# Numerawis

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)

Numerawis is a Python-based **Model Context Protocol (MCP) server for
computational mathematics, scientific computing, and mathematical
verification**.

- **Author:** [Hirbod-JORFlint](https://github.com/Hirbod-JORFlint)
- **Repository:** <https://github.com/Hirbod-JORFlint/Numerawis>
- **Issues:** <https://github.com/Hirbod-JORFlint/Numerawis/issues>

It is designed to give large language models access to an executable
mathematical workspace rather than requiring them to rely exclusively on
internal calculation and reasoning.

Numerawis combines established mathematical libraries behind higher-level,
reasoning-oriented operations such as:

- symbolic manipulation;
- equation solving;
- differentiation and integration;
- linear algebra;
- probability;
- statistics;
- optimization;
- differential equations;
- number theory;
- combinatorics;
- geometry;
- simulation;
- numerical analysis;
- formal logical constraints;
- arbitrary-precision computation;
- counterexample discovery;
- numerical stability analysis;
- mathematical verification.

The central design principle is:

```text
LLM reasoning
      |
      v
high-level mathematical tool
      |
      v
Numerawis engine
      |
      v
specialized mathematical backend
      |
      v
structured computational evidence
```

The LLM interacts primarily with meaningful mathematical operations rather than
directly with low-level NumPy, SciPy, SymPy, or other backend APIs.

---

## Why Numerawis?

LLMs are excellent at proposing mathematical ideas, transformations,
derivations, algorithms, and conjectures.

They are not, however, inherently reliable numerical calculators or formal
mathematical verification systems.

Numerawis provides an external computational layer where a model can:

1. formulate a mathematical problem;
2. execute a computation;
3. inspect the result;
4. independently verify the result;
5. search for counterexamples;
6. compare numerical and symbolic formulations;
7. obtain structured evidence.

This creates a useful separation:

```text
                 LLM
                  |
           mathematical idea
                  |
                  v
             Numerawis
                  |
       +----------+----------+
       |          |          |
       v          v          v
    symbolic   numerical    formal
     checks     checks      checks
       |          |          |
       +----------+----------+
                  |
                  v
            evidence/result
```

---

## Core Verification Concept

Verification is one of Numerawis' primary goals.

For example, a model may submit a claim conceptually equivalent to:

```json
{
  "claim": "x^2 + 2*x + 1 = (x + 1)^2",
  "domain": "real numbers"
}
```

A verification pipeline can combine multiple independent approaches:

```text
                    verify_claim()
                           |
                +----------+----------+
                |          |          |
                v          v          v
             SymPy      numerical    Z3
             check       testing    checking
                |          |          |
                +----------+----------+
                           |
                           v
                    counterexample
                       search
                           |
                           v
                    precision sweep
                           |
                           v
                      final verdict
```

A successful verification result can preserve evidence rather than returning
only a Boolean value.

Conceptually:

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

The distinction between mathematical intuition and externally generated
computational evidence is fundamental to the project.

---

# Architecture

Numerawis uses a layered architecture.

```text
                        MCP Client / LLM
                               |
                               v
                            server
                               |
                               v
                         tool registry
                               |
                               v
                             tools
                               |
              +----------------+----------------+
              |                |                |
              v                v                v
           parsing        verification      execution
              |                |                |
              +----------------+----------------+
                               |
                               v
                            engines
                               |
              +----------------+----------------+
              |        |        |       |       |
              v        v        v       v       v
            NumPy    SciPy    SymPy   mpmath    Z3
              |
              +-------- statsmodels / Matplotlib
```

The source tree is organized around these boundaries:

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

This architecture prevents the MCP layer from becoming tightly coupled to
individual scientific libraries.

---

# Mathematical Engines

Numerawis integrates established Python scientific-computing libraries through
the engine layer.

| Backend     | Primary role                                |
| ----------- | ------------------------------------------- |
| NumPy       | Numerical arrays and numerical computation  |
| SciPy       | Scientific algorithms and numerical methods |
| SymPy       | Symbolic mathematics                        |
| mpmath      | Arbitrary-precision numerical computation   |
| Z3          | Formal constraint solving                   |
| statsmodels | Statistical modeling and inference          |
| Matplotlib  | Visualization                               |

The engines are adapters, not the primary LLM-facing API.

For example, the conceptual interface is:

```text
solve_equation()
      |
      v
equations tool
      |
      v
SympyEngine
      |
      v
SymPy
```

rather than:

```text
LLM
 |
 +--> arbitrary SymPy API
 +--> arbitrary NumPy API
 +--> arbitrary SciPy API
```

This keeps the mathematical interface stable even if implementation details
change.

---

# High-Level Tools

The project is organized around mathematical operations.

Representative operations include:

```python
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

The complete tool subsystem includes categories for:

* arithmetic;
* symbolic mathematics;
* equations;
* calculus;
* linear algebra;
* probability;
* statistics;
* optimization;
* differential equations;
* number theory;
* combinatorics;
* geometry;
* simulation;
* logic;
* visualization;
* numerical analysis;
* verification.

Each tool should return structured information suitable for both programmatic
consumption and interpretation by an LLM.

---

# Structured Results

Numerawis avoids reducing every operation to an unstructured Python value.

A result can contain fields such as:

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

The exact fields depend on the operation.

The important principle is that a result should communicate both:

1. the computational answer; and
2. information about how that answer was obtained.

This is particularly important for numerical and verification operations.

---

# Verification Outcomes

Verification distinguishes mathematical evidence from ordinary computation.

Possible outcomes include:

```text
verified
refuted
inconclusive
numerically_verified
```

For example:

* **verified** — available independent checks support the claim;
* **refuted** — a valid counterexample or decisive contradiction was found;
* **inconclusive** — available computational evidence does not establish the
  claim either way;
* **numerically_verified** — numerical testing strongly supports the claim,
  without necessarily establishing a formal proof.

Passing a finite collection of numerical tests is not automatically a proof of
a universal mathematical statement.

---

# Execution Subsystem

Numerawis also contains a controlled execution subsystem for computational
workloads.

```text
execution/
├── limits.py
├── sandbox.py
└── runner.py
```

The execution layer provides:

* execution time limits;
* CPU limits where supported;
* memory limits where supported;
* output limits;
* input limits;
* process limits where supported;
* controlled subprocess execution;
* structured execution results.

The execution subsystem should be understood as **controlled subprocess
execution**, not as a complete hostile-code security boundary.

For deployments where an LLM can execute arbitrary code, stronger OS/container
isolation should be added.

Recommended production controls include:

* container or VM isolation;
* network isolation;
* non-root execution;
* filesystem isolation;
* cgroup resource limits;
* process/PID limits;
* read-only base filesystem;
* ephemeral writable storage.

---

# Installation

## Requirements

Numerawis targets Python 3.10 and newer.

Install the package from a source checkout:

```bash
python -m pip install .
```

For development:

```bash
python -m pip install -e ".[dev]"
```

---

# Running Numerawis

The package provides a command-line entry point:

```bash
numerawis
```

It can also be invoked as a Python module:

```bash
python -m numerawis
```

The exact transport and server configuration are controlled by the server
configuration layer.

Refer to:

```text
docs/configuration.md
```

for configuration details.

---

# MCP Client Configuration

Numerawis is a standard MCP server. Once installed, it can be registered with
any MCP-capable client. Local clients launch the server over **stdio**, which
is the default transport and requires no extra flags.

The examples below register the server under the name `numerawis`. If the
`numerawis` command is not on the client's `PATH`, use the Python fallback
instead:

```json
{
  "mcpServers": {
    "numerawis": {
      "command": "python",
      "args": ["-m", "numerawis", "serve"]
    }
  }
}
```

or replace `"command": "numerawis"` with the absolute path to the `numerawis`
executable.

## Common JSON template

Most clients accept the Claude-style `mcpServers` format:

```json
{
  "mcpServers": {
    "numerawis": {
      "command": "numerawis",
      "args": ["serve"]
    }
  }
}
```

## Claude Desktop

File: `%APPDATA%\Claude\claude_desktop_config.json` on Windows, or
`~/Library/Application Support/Claude/claude_desktop_config.json` on macOS.

```json
{
  "mcpServers": {
    "numerawis": {
      "command": "numerawis",
      "args": ["serve"]
    }
  }
}
```

## Claude Code

Register from the CLI:

```bash
claude mcp add numerawis --scope user -- numerawis serve
```

or add a project-level `.mcp.json`:

```json
{
  "mcpServers": {
    "numerawis": {
      "command": "numerawis",
      "args": ["serve"]
    }
  }
}
```

## Cursor

Project file: `.cursor/mcp.json`.

```json
{
  "mcpServers": {
    "numerawis": {
      "command": "numerawis",
      "args": ["serve"]
    }
  }
}
```

## Visual Studio Code (Copilot)

File: `.vscode/mcp.json`. VS Code uses `servers` instead of `mcpServers` and
requires the `type` field:

```json
{
  "servers": {
    "numerawis": {
      "type": "stdio",
      "command": "numerawis",
      "args": ["serve"]
    }
  }
}
```

## Visual Studio

File: `.mcp.json` in the solution folder, using the same `servers` shape as
VS Code.

## Zed

Add to `settings.json` (`~/.config/zed/settings.json` on macOS/Linux,
`%APPDATA%\Zed\settings.json` on Windows). Zed uses `context_servers` instead
of `mcpServers`:

```json
{
  "context_servers": {
    "numerawis": {
      "command": "numerawis",
      "args": ["serve"]
    }
  }
}
```

## Continue

Add an entry to the `mcpServers` list in `~/.continue/config.json`:

```json
{
  "mcpServers": [
    {
      "name": "numerawis",
      "command": "numerawis",
      "args": ["serve"]
    }
  ]
}
```

Continue can also read a Claude-style JSON file placed in the workspace
`.continue/mcpServers/` directory.

## Windsurf

File: `%USERPROFILE%\.codeium\windsurf\mcp_config.json` on Windows, or
`~/.codeium/windsurf/mcp_config.json` on macOS/Linux.

```json
{
  "mcpServers": {
    "numerawis": {
      "command": "numerawis",
      "args": ["serve"]
    }
  }
}
```

## Cline

In VS Code, Cline stores servers in `cline_mcp_settings.json` (open it via the
Cline panel → MCP Servers → Configure). The standalone CLI reads
`~/.cline/mcp.json`. Cline supports the standard shape plus `disabled` and
`autoApprove`:

```json
{
  "mcpServers": {
    "numerawis": {
      "command": "numerawis",
      "args": ["serve"],
      "disabled": false,
      "autoApprove": []
    }
  }
}
```

## Remote (Streamable HTTP)

Some clients (for example Claude Desktop, Cursor, Windsurf, Zed, and Cline) can
connect to a remote MCP endpoint. Start Numerawis with the
`streamable-http` transport:

```bash
numerawis serve --transport streamable-http --host 127.0.0.1 --port 8000
```

then register the endpoint `http://127.0.0.1:8000/mcp` in the client's remote
server configuration. Field names vary by client — for example:

```json
{
  "mcpServers": {
    "numerawis": {
      "url": "http://127.0.0.1:8000/mcp"
    }
  }
}
```

Windsurf uses `serverUrl`, while Zed places the remote entry under
`context_servers` with a `url` field.

---

# Development

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it.

On POSIX systems:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install development dependencies:

```bash
python -m pip install -e ".[dev]"
```

Run the test suite:

```bash
pytest
```

The project deliberately does not require every development operation to depend
on a live MCP service.

---

# Project Layout

```text
numerawis/
├── pyproject.toml
├── README.md
├── LICENSE
├── CONTRIBUTING.md
│
├── src/
│   └── numerawis/
│       ├── __init__.py
│       ├── __main__.py
│       │
│       ├── server/
│       ├── tools/
│       ├── engines/
│       ├── verification/
│       ├── models/
│       ├── parsing/
│       ├── execution/
│       └── utils/
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── examples/
│
├── examples/
│
└── docs/
```

---

# Testing

Tests are separated by architectural purpose.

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

Unit tests verify individual components.

Integration tests verify boundaries between components.

Example tests verify the documented user-facing workflows.

Numerical tests should use appropriate tolerances rather than assuming exact
floating-point equality.

Randomized tests should use deterministic seeds whenever reproducibility is
important.

---

# Examples

The repository contains examples covering:

```text
examples/
├── basic_calculation.py
├── symbolic_reasoning.py
├── numerical_verification.py
├── counterexample_search.py
└── solve_and_verify.py
```

They demonstrate the intended public-facing style of Numerawis.

Examples should use public package interfaces rather than private implementation
details.

---

# Documentation

Additional documentation is available under `docs/`:

```text
docs/
├── architecture.md
├── tools.md
├── verification.md
├── configuration.md
└── development.md
```

Start with:

```text
docs/architecture.md
```

for the architectural overview.

For verification behavior, see:

```text
docs/verification.md
```

For development conventions, see:

```text
docs/development.md
```

---

# Design Principles

Numerawis follows several principles.

## 1. Mathematical operations over backend APIs

Expose:

```text
differentiate()
```

rather than exposing the entire symbolic backend.

## 2. Independent verification

Whenever practical, use multiple complementary methods.

## 3. Structured evidence

Return enough metadata for an LLM to understand the result.

## 4. Explicit uncertainty

Numerical approximations should not be presented as exact results.

## 5. Reproducibility

Randomized computations should support deterministic seeds.

## 6. Layered dependencies

Higher layers may depend on lower layers, but lower-level infrastructure should
not depend on the MCP server or high-level tools.

## 7. Security honesty

Controlled subprocess execution should not be described as a hardened sandbox.

---

# Numerical Reliability

Numerical computation requires care.

A result can be affected by:

* floating-point roundoff;
* cancellation;
* overflow;
* underflow;
* poor conditioning;
* convergence failure;
* insufficient precision;
* inappropriate tolerances.

Numerawis therefore includes numerical-analysis and verification capabilities
that can expose computational diagnostics where appropriate.

For two floating-point quantities `x` and `y`, an appropriate comparison may
use a criterion such as:

$$
|x-y|
\leq
\varepsilon
$$

or a relative criterion such as:

$$
\frac{|x-y|}
{\max(1,|x|,|y|)}
\leq
\varepsilon.
$$

The correct tolerance depends on the mathematical problem.

---

# Reproducibility

Computational experiments should record relevant parameters such as:

```text
algorithm
input
precision
tolerance
random seed
backend
software version
verification method
```

Numerawis provides centralized random-state utilities for this purpose.

A reproducible experiment should avoid hidden global random state whenever
possible.

---

# Extending Numerawis

A new mathematical capability should normally follow this pattern:

```text
1. Define mathematical behavior
2. Identify model requirements
3. Identify parsing requirements
4. Identify backend requirements
5. Implement/update engine
6. Implement high-level tool
7. Add verification support where appropriate
8. Add tests
9. Add example
10. Update documentation
```

The engine layer should isolate third-party dependencies.

The tool layer should provide the meaningful mathematical interface.

The verification layer should independently challenge results where appropriate.

---

# Current Project Status

Numerawis currently contains the major architectural layers:

```text
models
parsing
engines
tools
verification
execution
utils
server
```

and associated unit, integration, and example coverage.

The remaining work is primarily final packaging, documentation alignment, and
integration validation as the project evolves.

---

# License

Numerawis is distributed under the **GNU Affero General Public License v3.0
(AGPL-3.0)** — the strictest of the common copyleft open-source licenses.

Key obligations of the AGPL-3.0 include:

* any modified version that runs as a network service must offer users the
  corresponding source code (section 13);
* derivative works must be released under the same license (copyleft);
* no warranty is provided;
* liability is limited to the extent permitted by law.

The full license text is contained in:

```text
LICENSE
```

Refer to that file for the authoritative licensing terms. A copy is also
available at <https://www.gnu.org/licenses/agpl-3.0.html>.

