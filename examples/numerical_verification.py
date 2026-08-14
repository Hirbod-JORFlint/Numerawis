"""Demonstrate independent numerical verification with Numerawis.

The example verifies a simple mathematical identity numerically at multiple
points and compares the numerical evidence with an independent symbolic
simplification.

The workflow illustrates the central Numerawis principle:

    mathematical claim
            |
            +---- symbolic check
            |
            +---- numerical check
            |
            +---- aggregate evidence

The example intentionally uses deterministic inputs so that it is suitable
both as documentation and as a lightweight executable example.
"""

from __future__ import annotations

import math

from numerawis.engines.sympy import SympyEngine


def main() -> None:
    """Run a numerical verification demonstration."""
    engine = SympyEngine()

    claim_left = "sin(x)**2 + cos(x)**2"
    claim_right = "1"

    samples = (
        -10.0,
        -5.0,
        -2.5,
        -1.0,
        -0.5,
        0.0,
        0.5,
        1.0,
        2.5,
        5.0,
        10.0,
    )

    tolerance = 1e-12

    symbolic_difference = engine.simplify(
        f"({claim_left}) - ({claim_right})"
    )

    symbolic_passed = (
        str(symbolic_difference) == "0"
    )

    maximum_error = 0.0
    numerical_passed = True

    for value in samples:
        left_value = (
            math.sin(value) ** 2
            + math.cos(value) ** 2
        )
        right_value = 1.0

        error = abs(
            left_value - right_value
        )

        maximum_error = max(
            maximum_error,
            error,
        )

        if error > tolerance:
            numerical_passed = False

    verified = (
        symbolic_passed
        and numerical_passed
    )

    print("Numerawis numerical verification")
    print("=" * 34)
    print()

    print("Claim:")
    print(
        f"  {claim_left} = {claim_right}"
    )
    print()

    print("Symbolic check:")
    print(
        f"  simplified difference: {symbolic_difference}"
    )
    print(
        f"  passed: {symbolic_passed}"
    )
    print()

    print("Numerical check:")
    print(
        f"  samples: {len(samples)}"
    )
    print(
        f"  tolerance: {tolerance:.1e}"
    )
    print(
        f"  maximum absolute error: {maximum_error:.3e}"
    )
    print(
        f"  passed: {numerical_passed}"
    )
    print()

    print("Final evidence:")
    print(
        f"  status: {'verified' if verified else 'inconclusive'}"
    )
    print(
        f"  symbolic: {symbolic_passed}"
    )
    print(
        f"  numerical: {numerical_passed}"
    )


if __name__ == "__main__":
    main()
