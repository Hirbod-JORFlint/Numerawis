"""Basic Numerawis calculation example.

This example demonstrates the intended high-level usage pattern:

    user-level mathematical operation
        -> Numerawis tool
        -> structured result

The example deliberately avoids direct interaction with low-level numerical
engine adapters. Numerawis is designed so that callers use mathematical
operations exposed by ``tools/`` rather than importing NumPy, SciPy, or SymPy
directly.
"""

from __future__ import annotations

from pprint import pprint

from numerawis.tools.arithmetic import calculate


def main() -> None:
    """Run a small collection of basic arithmetic calculations."""
    expressions = (
        "2 + 3 * 4",
        "(10 - 2) / 4",
        "2**8",
    )

    for expression in expressions:
        result = calculate(
            expression,
        )

        print(f"Expression: {expression}")
        pprint(
            result,
        )
        print()


if __name__ == "__main__":
    main()
