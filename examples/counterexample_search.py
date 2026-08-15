"""Demonstrate counterexample-oriented verification with Numerawis.

A counterexample search attempts to find an input for which a mathematical
claim fails. Failure to find a counterexample over a specified finite search
domain is evidence about that domain; it is not, by itself, a universal
proof.

This example therefore reports the search domain explicitly and distinguishes
between:

* a counterexample being found, and
* no counterexample being found in the tested domain.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class CounterexampleResult:
    """Result of a finite counterexample search.

    Parameters
    ----------
    found:
        Whether a counterexample was found.
    value:
        The first counterexample, or ``None`` when none was found.
    checked:
        Number of candidate inputs examined.
    """

    found: bool
    value: float | None
    checked: int


def search_counterexample(
    claim: Callable[[float], bool],
    candidates: Iterable[float],
) -> CounterexampleResult:
    """Search a finite candidate set for a failing input.

    Parameters
    ----------
    claim:
        Predicate representing the mathematical claim.
    candidates:
        Finite sequence or iterable of candidate inputs.

    Returns
    -------
    CounterexampleResult
        Search outcome and the first failing candidate, if one exists.
    """
    checked = 0

    for value in candidates:
        checked += 1

        if not claim(value):
            return CounterexampleResult(
                found=True,
                value=value,
                checked=checked,
            )

    return CounterexampleResult(
        found=False,
        value=None,
        checked=checked,
    )


def main() -> None:
    """Run a finite counterexample-search demonstration."""
    candidates = (
        -10.0,
        -5.0,
        -2.0,
        -1.0,
        -0.5,
        0.0,
        0.5,
        1.0,
        2.0,
        5.0,
        10.0,
    )

    tolerance = 1e-12

    def claim(value: float) -> bool:
        """Check the identity sin²(x) + cos²(x) = 1."""
        import math

        lhs = (
            math.sin(value) ** 2
            + math.cos(value) ** 2
        )

        return abs(
            lhs - 1.0
        ) <= tolerance

    result = search_counterexample(
        claim,
        candidates,
    )

    print("Numerawis counterexample search")
    print("=" * 33)
    print()

    print("Claim:")
    print("  sin(x)**2 + cos(x)**2 = 1")
    print()

    print("Search domain:")
    print(
        f"  {candidates}"
    )
    print()

    print(
        f"Candidates checked: {result.checked}"
    )

    if result.found:
        print(
            "Counterexample found:"
        )
        print(
            f"  x = {result.value}"
        )
    else:
        print(
            "No counterexample found in the tested domain."
        )
        print(
            "This is finite-domain evidence, not a universal proof."
        )


if __name__ == "__main__":
    main()
