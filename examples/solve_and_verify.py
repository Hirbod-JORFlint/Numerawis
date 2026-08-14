"""Solve a mathematical equation and independently verify its solutions.

This example demonstrates a useful Numerawis workflow:

    equation
       |
       v
    symbolic solver
       |
       v
    candidate solutions
       |
       v
    substitute candidates into the original equation
       |
       v
    symbolic verification

The important distinction is that obtaining candidate solutions and checking
those candidates are treated as separate operations.
"""

from __future__ import annotations

from numerawis.engines.sympy import SympyEngine


def main() -> None:
    """Solve and verify a quadratic equation."""
    engine = SympyEngine()

    equation = "x**2 - 5*x + 6"
    variable = "x"

    solutions = engine.solve(
        equation,
        variable,
    )

    print("Numerawis solve-and-verify example")
    print("=" * 36)
    print()

    print("Equation:")
    print(
        f"  {equation} = 0"
    )
    print()

    print("Candidate solutions:")
    for solution in solutions:
        print(
            f"  {solution}"
        )

    print()

    verified_solutions: list[object] = []
    rejected_solutions: list[object] = []

    for solution in solutions:
        substituted = engine.substitute(
            equation,
            {
                variable: solution,
            },
        )

        residual = engine.simplify(
            substituted,
        )

        if residual == 0:
            verified_solutions.append(
                solution
            )
        else:
            rejected_solutions.append(
                solution
            )

        print(
            f"Candidate {solution}:"
        )
        print(
            f"  residual = {residual}"
        )
        print(
            f"  verified = {residual == 0}"
        )
        print()

    all_verified = (
        len(solutions) > 0
        and len(verified_solutions) == len(solutions)
        and not rejected_solutions
    )

    print("Final result:")
    print(
        f"  solutions found: {len(solutions)}"
    )
    print(
        f"  solutions verified: {len(verified_solutions)}"
    )
    print(
        f"  solutions rejected: {len(rejected_solutions)}"
    )
    print(
        f"  status: {'verified' if all_verified else 'inconclusive'}"
    )


if __name__ == "__main__":
    main()
