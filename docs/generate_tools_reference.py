"""Generate docs/TOOLS_REFERENCE.md from the live Numerawis MCP registry.

Run from the repository root:
    .venv/Scripts/python.exe docs/generate_tools_reference.py

The generated reference groups every registered MCP tool by the tool
module that defines it, using the registered name and description as
the authoritative documentation.
"""

from __future__ import annotations

import collections
import pathlib

import numerawis.tools as tools_package
from numerawis.server.app import get_server

SECTION_TITLES = {
    "arithmetic": "Arithmetic",
    "symbolic": "Symbolic Mathematics",
    "calculus": "Calculus",
    "equations": "Equation Solving",
    "linear_algebra": "Linear Algebra",
    "probability": "Probability",
    "statistics": "Statistics",
    "optimization": "Optimization",
    "differential_equations": "Differential Equations",
    "number_theory": "Number Theory",
    "combinatorics": "Combinatorics",
    "geometry": "Geometry",
    "simulation": "Simulation",
    "logic": "Logic",
    "visualization": "Visualization",
    "numerical_analysis": "Numerical Analysis",
    "verification": "Verification",
    "graph_theory": "Graph Theory",
    "sequences_series": "Sequences and Series",
    "complex_analysis": "Complex Analysis",
    "tensor": "Tensor Operations",
    "algebraic": "Algebraic / Exact Numbers",
    "analysis": "High-Level Analysis",
    "domain": "Domain Analysis",
    "reasoning": "Reasoning and Verification",
    "units": "Units and Dimensional Analysis",
    "intervals": "Interval Arithmetic",
    "pde": "Partial Differential Equations",
    "dynamical_systems": "Dynamical Systems",
    "transforms": "Integral Transforms",
    "autodiff": "Automatic Differentiation",
}

# MCP wrapper functions are defined in mcp_wrappers.py and delegate to
# a domain tool class; this map assigns each wrapper its mathematical
# category.
WRAPPER_CATEGORIES = {
    "angle_between_vectors": "geometry",
    "apart_expression": "symbolic",
    "cancel_expression": "symbolic",
    "circle_properties": "geometry",
    "compare_integration_methods": "numerical_analysis",
    "compare_ode_methods": "differential_equations",
    "constraint_optimization": "optimization",
    "derivative_convergence": "numerical_analysis",
    "differentiate": "calculus",
    "entropy": "probability",
    "find_counterexample": "reasoning",
    "global_optimize": "optimization",
    "grid_search": "optimization",
    "integrate": "calculus",
    "least_squares": "optimization",
    "limit": "calculus",
    "linear_program": "optimization",
    "minimize_scalar": "optimization",
    "normalize_logic": "logic",
    "series": "calculus",
    "sphere_properties": "geometry",
    "statistics_correlation": "statistics",
    "statistics_mean": "statistics",
    "statistics_median": "statistics",
    "statistics_mode": "statistics",
    "statistics_percentile": "statistics",
    "statistics_quantile": "statistics",
    "statistics_summary": "statistics",
    "together_expression": "symbolic",
    "trajectory": "differential_equations",
    "vector_create": "linear_algebra",
    "vector_norm": "linear_algebra",
}

HEADER = """# Numerawis MCP Tools Reference

This reference documents every MCP tool exposed by the Numerawis
server. It is generated from the live tool registry, so tool names,
parameters, and behavior descriptions always match the running
server.

Each entry lists the tool name followed by its registered
description, including parameters and returned structure.
"""

def main() -> None:
    grouped: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    unmapped: list[tuple[str, str]] = []

    for tool in sorted(
        get_server().list_tools(), key=lambda t: t["name"]
    ):
        name = tool["name"]
        description = tool["description"] or ""
        if name in WRAPPER_CATEGORIES:
            grouped[WRAPPER_CATEGORIES[name]].append((name, description))
            continue
        module_name: object = None
        candidate = getattr(tools_package, name, None)
        if candidate is not None:
            module_name = getattr(candidate, "__module__", None)
        if isinstance(module_name, str) and module_name.startswith(
            "numerawis.tools."
        ):
            short = module_name.split(".")[2]
            grouped[short].append((name, description))
        else:
            unmapped.append((name, description))

    lines: list[str] = [HEADER]
    ordered_modules = [
        m for m in SECTION_TITLES if m in grouped
    ]
    for extra in sorted(set(grouped) - set(SECTION_TITLES)):
        ordered_modules.append(extra)

    total = 0
    for module in ordered_modules:
        title = SECTION_TITLES.get(module, module.replace("_", " ").title())
        entries = grouped[module]
        lines.append(f"\n## {title}\n")
        for name, description in entries:
            lines.append(f"- **`{name}`** -- {description}")
            total += 1

    if unmapped:
        lines.append("\n## Other Tools\n")
        for name, description in sorted(unmapped):
            lines.append(f"- **`{name}`** -- {description}")
            total += 1

    lines.append(f"\n---\n\n*Total: {total} tools*\n")

    out_path = pathlib.Path(__file__).parent / "TOOLS_REFERENCE.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_path} with {total} tools")


if __name__ == "__main__":
    main()
