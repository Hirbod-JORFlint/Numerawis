# Numerawis Configuration

## 1. Overview

Numerawis contains several configuration layers.

The most important configuration concerns:

1. MCP server behavior;
2. computational execution;
3. resource limits;
4. logging;
5. numerical reproducibility;
6. optional mathematical backends.

The project deliberately separates these concerns so that mathematical
operations do not need to know how the MCP server or execution environment is
configured.

The high-level architecture is:

```text
                    Numerawis
                       │
        ┌──────────────┼──────────────┐
        │              │              │
        ▼              ▼              ▼
      server       execution       utilities
        │              │              │
        │              ▼              │
        │           limits            │
        │                             ▼
        │                           random
        │                             │
        ▼                             ▼
                     MCP API                    reproducibility
```

---

# 2. Configuration Principles

Numerawis follows several configuration principles.

### Explicit configuration

Configuration that materially affects computation should be explicit rather
than hidden in individual tools.

### Safe defaults

Operations exposed to an LLM should prefer conservative defaults where
unbounded computation could consume excessive resources.

### Separation of concerns

Server configuration should not be mixed with mathematical parameters.

For example:

```text
server configuration
    ├── host
    ├── port
    ├── logging
    └── debug behavior

execution configuration
    ├── timeout
    ├── CPU limit
    ├── memory limit
    └── output limit

mathematical configuration
    ├── numerical tolerance
    ├── precision
    ├── sample count
    └── random seed
```

A mathematical operation should receive its mathematical parameters directly,
while infrastructure configuration is provided by the corresponding service
layer.

---

# 3. Server Configuration

The server layer is responsible for MCP-facing configuration.

The project structure defines:

```text
src/numerawis/server/
├── __init__.py
├── app.py
├── config.py
├── registry.py
└── errors.py
```

The server configuration should remain concerned with server behavior rather
than individual mathematical algorithms.

Conceptually:

```text
ServerConfig
    │
    ├── server identity
    ├── logging configuration
    ├── debug configuration
    └── transport/application settings
```

The exact public fields exposed by the installed `server.config` implementation
are authoritative.

This document intentionally does not prescribe additional configuration keys
that are not part of that implementation.

---

# 4. Execution Configuration

Numerawis includes a dedicated execution subsystem:

```text
src/numerawis/execution/
├── __init__.py
├── limits.py
├── sandbox.py
└── runner.py
```

The execution subsystem is separate from the mathematical engines and tools.

Its dependency direction is:

```text
ExecutionRunner
      │
      ▼
   Sandbox
      │
      ▼
ExecutionLimits
```

This separation allows the execution policy to be changed without modifying
the mathematical tools themselves.

---

# 5. Execution Limits

`ExecutionLimits` defines resource constraints for computational workloads.

The available limits include:

| Setting            | Purpose                           |
| ------------------ | --------------------------------- |
| `timeout_seconds`  | Maximum wall-clock execution time |
| `cpu_seconds`      | Optional CPU-time limit           |
| `memory_bytes`     | Optional address-space limit      |
| `max_output_bytes` | Maximum retained combined output  |
| `max_input_bytes`  | Maximum accepted source payload   |
| `max_processes`    | Optional process-count limit      |
| `max_open_files`   | Optional open-file limit          |

The implementation validates these values when an `ExecutionLimits` instance is
created.

Positive numeric values are required for enabled limits.

---

# 6. Conservative Execution Policy

The execution subsystem provides a conservative configuration intended for
LLM-generated code.

The conservative policy uses:

```text
timeout:
    10 seconds

CPU:
    10 seconds

memory:
    256 MiB

maximum output:
    512 KiB

maximum input:
    512 KiB

maximum processes:
    8

maximum open files:
    128
```

These values are intended to prevent an individual computational request from
consuming an excessive amount of local resources.

They are policy defaults, not universal requirements for every deployment.

For expensive scientific workloads, a deployment may require different
limits.

---

# 7. Unrestricted Local Execution Policy

The execution subsystem also provides an unrestricted-style configuration for
trusted local workloads.

Its current policy is:

```text
timeout:
    300 seconds

CPU:
    no explicit CPU ceiling

memory:
    no explicit memory ceiling

maximum output:
    16 MiB

maximum input:
    16 MiB

maximum processes:
    no explicit process-count ceiling

maximum open files:
    no explicit file-count ceiling
```

This configuration is intended for trusted local execution.

It should not be interpreted as a secure sandbox for arbitrary hostile code.

---

# 8. Adjusting Execution Time

An existing execution-limit configuration can be copied with a different
wall-clock timeout.

Conceptually:

```python
limits = ExecutionLimits.conservative()

longer_limits = limits.with_timeout(
    60.0
)
```

The resulting configuration retains the other resource limits while changing
the timeout.

This is preferable to mutating an existing configuration because execution
limits are immutable configuration objects.

---

# 9. Resource Limits and Platforms

Some resource controls depend on operating-system facilities.

For example, POSIX systems can expose process resource limits that are not
available in exactly the same form on every platform.

Therefore:

```text
configured limit
       │
       ▼
platform support
       │
       ├── supported
       │      │
       │      ▼
       │   enforce
       │
       └── unsupported
              │
              ▼
       rely on supported
       execution controls
```

The execution layer should not claim that a platform-specific resource limit
is enforced when the underlying operating system does not provide the required
mechanism.

---

# 10. Subprocess Environment

The execution sandbox constructs a restricted subprocess environment rather
than blindly inheriting every environment variable from the parent process.

The implementation retains a controlled set of common variables and forces:

```text
PYTHONNOUSERSITE=1
```

Additional environment variables may be supplied explicitly to an execution
request.

This provides a clearer boundary between:

```text
host process environment
```

and:

```text
Numerawis execution environment
```

However, environment sanitization should not be considered a complete
security boundary.

---

# 11. Python Isolation Mode

The subprocess execution path invokes Python in isolated mode.

The generated execution command uses:

```text
python -I -B
```

where:

* `-I` enables Python isolated mode;
* `-B` prevents creation of bytecode cache files.

The script itself is placed in a temporary working directory by default.

This reduces environmental coupling between executions.

---

# 12. Temporary Working Directories

Unless a working directory is explicitly supplied, the sandbox creates a
temporary directory for each execution.

Conceptually:

```text
execution request
      │
      ▼
temporary directory
      │
      ├── generated Python script
      │
      └── execution artifacts
      │
      ▼
process terminates
      │
      ▼
temporary directory removed
```

This prevents normal execution artifacts from accumulating in a persistent
Numerawis directory.

A caller can explicitly provide a working directory when the execution policy
requires persistent local files.

Such a directory should only be used for trusted workloads.

---

# 13. Input Limits

The execution runner validates source size before execution.

The relevant configuration is:

```text
max_input_bytes
```

The source is encoded as UTF-8 and its byte size is checked against this
limit.

This is intentionally a byte-level limit rather than a character-count
limit.

For example:

```text
source text
    │
    ▼
UTF-8 encoding
    │
    ▼
byte count
    │
    ├── within limit ──► execute
    │
    └── exceeds limit ─► reject
```

This provides deterministic resource accounting for submitted source code.

---

# 14. Output Limits

Execution output is similarly constrained by:

```text
max_output_bytes
```

The limit applies to the retained combined output from:

```text
stdout + stderr
```

When output exceeds the configured retention limit, the execution result can
indicate that output was truncated.

This is important because a computationally trivial program can otherwise
produce an arbitrarily large response.

For MCP usage, output limits also prevent excessive response payloads from
being propagated to the LLM.

---

# 15. Timeouts

The execution sandbox enforces a wall-clock timeout.

The distinction between wall-clock and CPU limits is important.

### Wall-clock time

Measures elapsed real time:

$$
t_{\mathrm{wall}} = t_{\mathrm{end}}-t_{\mathrm{start}}.
$$

### CPU time

Measures processor time consumed by the process.

A process may consume relatively little CPU while waiting on an external
resource, so the two limits serve different purposes.

Numerawis can therefore expose both where the underlying platform supports the
CPU-time control.

---

# 16. Process Termination

When an execution exceeds its timeout, the sandbox terminates the process.

On POSIX systems, the implementation can terminate the process group rather
than only the immediate child process.

This is important for workloads that create descendants.

Conceptually:

```text
Numerawis
   │
   ▼
parent process
   │
   ├── child
   │    ├── grandchild
   │    └── grandchild
   │
   └── child
```

The termination policy attempts to prevent descendants from remaining alive
after the original execution has timed out.

---

# 17. Security Boundary

The current execution subsystem provides:

* subprocess isolation;
* sanitized environment variables;
* isolated Python mode;
* input-size limits;
* output-size limits;
* wall-clock timeouts;
* optional CPU limits;
* optional memory limits;
* optional process limits;
* optional open-file limits;
* temporary execution directories.

However, it is **not a hardened hostile-code sandbox**.

A subprocess running on the host may still have access to operating-system
resources that are not explicitly isolated.

For deployments in which an LLM can submit genuinely untrusted Python code,
the recommended architecture is:

```text
MCP server
     │
     ▼
execution service
     │
     ▼
container / VM boundary
     │
     ├── isolated filesystem
     ├── restricted network
     ├── non-root identity
     ├── CPU limits
     ├── memory limits
     ├── process limits
     └── ephemeral workspace
```

A container or VM should therefore be considered a deployment-level security
boundary rather than relying solely on `subprocess`.

---

# 18. Logging Configuration

Numerawis contains centralized logging utilities under:

```text
src/numerawis/utils/logging.py
```

The logging layer provides:

* a stable Numerawis logger namespace;
* logger creation;
* logging configuration;
* log-level management;
* standard formatting constants.

The intended dependency direction is:

```text
application/service
       │
       ▼
numerawis.utils.logging
       │
       ▼
Python logging
```

Mathematical engines should not need to configure the global logging system
themselves.

---

# 19. Randomness and Reproducibility

Numerical experiments and simulations should use the project's centralized
random utilities where possible.

The utility layer provides deterministic random-number-generator construction
and seed normalization.

A reproducible experiment should conceptually specify:

```text
algorithm
+
parameters
+
random seed
+
software environment
```

For example:

```python
rng = create_rng(
    seed=12345
)
```

The exact public API should follow the installed
`numerawis.utils.random` implementation.

---

# 20. Numerical Precision

Numerawis supports arbitrary-precision computation through the mathematical
backend layer.

Precision should be treated as part of the computation rather than merely a
display setting.

For a numerical result, a useful conceptual configuration is:

```text
precision
tolerance
algorithm
```

These values should be distinguished.

For example:

$$
p = 100
$$

digits of working precision does not imply that every returned quantity is
correct to exactly 100 decimal digits.

Accuracy also depends on:

* conditioning;
* algorithmic stability;
* input accuracy;
* convergence;
* rounding;
* cancellation.

---

# 21. Verification Configuration

Verification can combine multiple computational approaches.

The project architecture identifies approaches including:

```text
symbolic checking
numerical testing
formal constraint checking
counterexample search
precision sweeps
consistency comparisons
```

A verification configuration may therefore conceptually specify:

```text
claim
domain
assumptions
verification methods
numerical tolerance
sample count
precision
random seed
```

The verifier should only use methods appropriate to the claim.

For example, symbolic verification may be suitable for an algebraic identity,
while numerical experiments may be more appropriate for an empirical numerical
algorithm.

---

# 22. Optional Mathematical Backends

Numerawis is designed around multiple mathematical engines:

```text
NumPy
SciPy
SymPy
mpmath
Z3
statistics-related functionality
Matplotlib
```

These engines are intentionally hidden behind the higher-level tool layer.

The architecture is:

```text
LLM
 │
 ▼
MCP tools
 │
 ▼
Numerawis engines
 │
 ├── NumPy
 ├── SciPy
 ├── SymPy
 ├── mpmath
 ├── Z3
 ├── statistics
 └── Matplotlib
```

The LLM should normally interact with operations such as:

```text
calculate(), add(), subtract(), multiply(), divide()
simplify(), expand(), factor(), substitute()
differentiate(), integrate(), limit(), series()
solve_equation(), solve_ode()
eigenvalues()
sample_distribution(), bayes_theorem()
statistics_mean(), statistics_variance(), statistics_correlation(), summary()
optimize()
gcd(), lcm(), is_prime(), prime_factors(), modular_power()
factorial(), permutations(), combinations()
distance(), triangle_area(), circle_properties(), sphere_properties()
monte_carlo_integral(), bootstrap_mean()
check_sat()
numerical_differentiate(), numerical_integrate(), find_root()
interpolate(), condition_number(), stability_analysis()
plot_function(), plot_scatter(), plot_histogram(), verify_claim()
```

rather than directly invoking backend adapters.

This separation is a central architectural requirement of Numerawis. 

---

# 23. Backend Availability

Backend availability should not be confused with mathematical capability.

For example:

```text
SymPy unavailable
```

does not mean:

```text
all Numerawis computation unavailable
```

because other tools may rely on different engines.

Similarly, importing the engine package should not unnecessarily force every
optional backend to initialize.

The project's engine architecture deliberately avoids eager importing of
future adapters when their implementations or third-party dependencies are not
yet present. 

---

# 24. Configuration and Structured Results

Numerawis results are intended to communicate not only a result but also how
that result was obtained.

A conceptual structured result can contain:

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

This structure is part of the project's stated design goal. 

Configuration affecting interpretation should therefore be preserved where
appropriate.

For example, if a result depends on:

```text
precision = 100 digits
tolerance = 1e-12
samples = 10000
seed = 12345
```

those values are useful provenance information.

---

# 25. Configuration Precedence

Configuration should follow a predictable precedence model.

A practical deployment hierarchy is:

```text
hard-coded safe defaults
          │
          ▼
application configuration
          │
          ▼
deployment configuration
          │
          ▼
explicit request parameters
```

However, an explicit mathematical request must not be allowed to override
security-critical server policy.

For example:

```text
request:
    timeout = 10 hours

server policy:
    maximum timeout = 30 seconds
```

The request must not silently bypass the server's maximum execution policy.

The effective value should remain bounded by the server policy.

---

# 26. Security-Sensitive Configuration

The following settings should be treated as security-sensitive:

* execution enablement;
* execution timeout;
* memory limits;
* process limits;
* filesystem access;
* network access;
* environment-variable inheritance;
* external command availability;
* working-directory permissions.

These settings should be controlled by the deployment rather than by
LLM-generated mathematical input.

The principle is:

```text
LLM controls mathematical parameters
        │
        X
        │
        └── does not control host security policy
```

---

# 27. Configuration Validation

Configuration objects should validate their values when constructed.

This prevents invalid configuration from propagating into lower layers.

For example, an execution timeout must be positive:

$$
t_{\mathrm{timeout}}>0.
$$

Likewise, enabled integer resource limits must be positive integers.

Invalid configuration should fail close to the configuration boundary rather
than producing an obscure subprocess failure later.

---

# 28. Configuration Immutability

Execution limits are immutable configuration objects.

This is useful because an execution request can safely retain a reference to
its policy without another component unexpectedly changing the policy while
the request is running.

Conceptually:

```text
configuration
     │
     ▼
immutable policy
     │
     ├── execution A
     ├── execution B
     └── execution C
```

A modified policy is represented by a new configuration object.

---

# 29. Development Configuration

Development environments may require less restrictive execution limits than
production LLM deployments.

For example:

```text
development
    larger timeout
    larger output
    easier debugging

production
    conservative timeout
    bounded memory
    bounded output
    restricted execution
```

The production configuration should remain the security-oriented baseline.

Developers should not interpret a permissive local configuration as evidence
that arbitrary remote code is safe to execute.

---

# 30. Testing Configuration

Configuration should be testable without depending on a particular production
deployment.

Tests should verify:

* default construction;
* conservative configuration;
* unrestricted configuration;
* validation failures;
* timeout overrides;
* serialization where applicable;
* platform-specific behavior;
* execution-policy propagation.

Tests should use small resource limits and deterministic inputs so that they
remain fast and reproducible.

---

# 31. Configuration and MCP Deployment

A typical deployment can be viewed as:

```text
                 MCP Client
                     │
                     ▼
              Numerawis Server
                     │
        ┌────────────┼────────────┐
        ▼            ▼            ▼
      tools      verification   execution
        │            │            │
        │            │            ▼
        │            │        resource policy
        │            │            │
        └────────────┴────────────┘
                     │
                     ▼
               mathematical
                 engines
```

The server configuration establishes the operating policy, while individual
tools supply mathematical parameters.

This prevents infrastructure configuration from leaking into the public
mathematical API.

### MCP Client Registration

To connect Numerawis from an MCP client, register the server so that the
client launches the `serve` subcommand over stdio:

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

If the `numerawis` entry point is not on the client's `PATH`, launch it as a
Python module instead:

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

Config file locations and key names vary by client:

* Claude Desktop — `claude_desktop_config.json`; key `mcpServers`.
* Claude Code — `claude mcp add` or a project `.mcp.json`; key `mcpServers`.
* Cursor — `.cursor/mcp.json`; key `mcpServers`.
* VS Code / Visual Studio — `.vscode/mcp.json` / `.mcp.json`; key `servers`
  with `"type": "stdio"`.
* Zed — `settings.json`; key `context_servers`.
* Continue — `~/.continue/config.json`; `mcpServers` as an array, or a JSON
  file in `.continue/mcpServers/`.
* Windsurf — `~/.codeium/windsurf/mcp_config.json`; key `mcpServers`.
* Cline — `cline_mcp_settings.json` (or `~/.cline/mcp.json` for the CLI);
  key `mcpServers`.

Complete JSON templates for each client are provided in the
"MCP Client Configuration" section of the project README.

For clients that support remote servers, Numerawis can be served over
Streamable HTTP:

```bash
numerawis serve --transport streamable-http --host 127.0.0.1 --port 8000
```

The default endpoint is `http://127.0.0.1:8000/mcp`.

---

# 32. Recommended Production Policy

For an MCP server accepting LLM-generated computational requests, a sensible
starting policy is:

```text
execution:
    enabled only when required
    conservative resource limits

filesystem:
    temporary workspace
    no unnecessary persistent access

environment:
    sanitized inheritance

network:
    disabled unless explicitly required

processes:
    bounded

output:
    bounded

logging:
    enabled at an operationally appropriate level

randomness:
    explicit seeds for reproducible experiments

precision:
    explicitly reported for sensitive calculations

verification:
    preserve individual evidence sources
```

If the server accepts genuinely untrusted Python, place the execution service
behind a container or VM boundary.

---

# 33. Configuration Checklist

Before deploying Numerawis, verify:

### Server

* [ ] Server identity is configured.
* [ ] Logging level is appropriate.
* [ ] Debug mode is disabled for production unless explicitly required.
* [ ] MCP transport configuration is appropriate.

### Execution

* [ ] Execution is enabled only when required.
* [ ] Timeout is bounded.
* [ ] Memory usage is bounded where supported.
* [ ] Output is bounded.
* [ ] Input size is bounded.
* [ ] Process count is bounded where supported.
* [ ] Open-file count is bounded where supported.

### Security

* [ ] Untrusted execution is isolated with a container or VM.
* [ ] Network access is restricted.
* [ ] Filesystem access is restricted.
* [ ] Environment inheritance is minimized.
* [ ] The execution identity is non-privileged.

### Reproducibility

* [ ] Random seeds are recorded where applicable.
* [ ] Numerical precision is recorded where applicable.
* [ ] Tolerances are explicit.
* [ ] Verification evidence is preserved.

---

# 34. Configuration Philosophy

The central configuration principle of Numerawis is:

> Mathematical flexibility should not imply infrastructure permissiveness.

An LLM should be able to request:

```text
higher precision
more samples
a different numerical method
a different optimization algorithm
```

when the deployment permits it.

It should not automatically be able to request:

```text
unlimited CPU
unlimited memory
unrestricted filesystem access
unrestricted network access
unbounded subprocess creation
```

Those controls belong to the deployment and execution policy.

---

# 35. Summary

Numerawis configuration is divided into clear layers:

```text
server configuration
        │
        ▼
MCP application behavior

execution configuration
        │
        ▼
resource and process policy

mathematical configuration
        │
        ▼
numerical/computational behavior

verification configuration
        │
        ▼
independent computational evidence
```

The execution subsystem provides explicit resource controls through
`ExecutionLimits`, while the mathematical architecture keeps backend-specific
configuration behind the higher-level tools.

The most important operational rule is that security-sensitive execution
limits remain deployment-controlled. Mathematical requests may select
computation parameters, but they should not be able to bypass infrastructure
security policy.
