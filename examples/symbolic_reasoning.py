"""Demonstrate symbolic reasoning with Numerawis.

This example shows a small symbolic workflow:

1. Parse a mathematical expression.
2. Factor it.
3. Differentiate it.
4. Integrate it.
5. Substitute a concrete value.
6. Solve an equation.

The example uses the completed SymPy backend adapter directly because its
public interface is explicitly defined by the existing Numerawis
implementation. Higher-level MCP-facing tools can build on the same
operations without exposing SymPy itself to the model.
"""

from __future__ import annotations

from numerawis.engines.sympy import SympyEngine


def main() -> None:
    """Run a symbolic reasoning demonstration."""
    engine = SympyEngine()

    expression = "x**2 + 2*x + 1"

    parsed = engine.parse(
        expression
    )

    factored = engine.factor(
        expression
    )

    derivative = engine.differentiate(
        expression,
        "x",
    )

    integral = engine.integrate(
        expression,
        "x",
    )

    substituted = engine.substitute(
        expression,
        {
            "x": 3,
        },
    )

    solutions = engine.solve(
        "x**2 - 4",
        "x",
    )

    print("Original expression:")
    print(
        parsed.original
    )
    print()

    print("Parsed symbolic expression:")
    print(
        parsed.symbolic
    )
    print()

    print("Factored:")
    print(
        factored
    )
    print()

    print("Derivative:")
    print(
        derivative
    )
    print()

    print("Indefinite integral:")
    print(
        integral
    )
    print()

    print("Substitution x = 3:")
    print(
        substituted
    )
    print()

    print("Solutions of x**2 - 4 = 0:")
    print(
        solutions
    )


if __name__ == "__main__":
    main()
