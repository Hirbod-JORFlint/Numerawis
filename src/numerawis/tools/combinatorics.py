"""High-level combinatorial operations for Numerawis."""

from __future__ import annotations

from collections.abc import Sequence
from math import comb, factorial, perm
from typing import Any

from numerawis.models.errors import ModelValidationError


class CombinatoricsTool:
    """Reasoning-oriented interface for exact combinatorial computation.

    All counting operations use Python arbitrary-precision integers. This
    keeps the results exact and avoids floating-point approximation for
    inherently discrete quantities.
    """

    name = "combinatorics"

    def factorial(
        self,
        n: int,
    ) -> dict[str, Any]:
        """Compute the factorial $n!$.

        For a non-negative integer $n$,

        $$n! = \\prod_{k=1}^{n} k.$$
        """
        self._validate_nonnegative_integer(
            n,
            "n",
        )

        value = factorial(n)

        return self._result(
            result=value,
            method="exact_factorial",
            precision="exact",
            verification={
                "nonnegative_input": n >= 0,
                "exact": True,
            },
        )

    def permutations(
        self,
        n: int,
        r: int | None = None,
    ) -> dict[str, Any]:
        """Count ordered selections from $n$ distinct objects.

        The number of arrangements of $r$ objects chosen from $n$ is

        $$P(n,r) = \\frac{n!}{(n-r)!}.$$

        If ``r`` is omitted, ``r = n``.
        """
        self._validate_nonnegative_integer(
            n,
            "n",
        )

        if r is None:
            r = n

        self._validate_nonnegative_integer(
            r,
            "r",
        )

        if r > n:
            raise ModelValidationError(
                "r cannot exceed n."
            )

        value = perm(
            n,
            r,
        )

        return self._result(
            result=value,
            method="exact_permutation_count",
            precision="exact",
            verification={
                "range_valid": 0 <= r <= n,
                "formula": (
                    value
                    == factorial(n) // factorial(n - r)
                ),
            },
        )

    def combinations(
        self,
        n: int,
        r: int,
    ) -> dict[str, Any]:
        """Count unordered selections from $n$ distinct objects.

        The binomial coefficient is

        $$\\binom{n}{r}
        = \\frac{n!}{r!(n-r)!}.$$
        """
        self._validate_nonnegative_integer(
            n,
            "n",
        )
        self._validate_nonnegative_integer(
            r,
            "r",
        )

        if r > n:
            raise ModelValidationError(
                "r cannot exceed n."
            )

        value = comb(
            n,
            r,
        )

        return self._result(
            result=value,
            method="exact_binomial_coefficient",
            precision="exact",
            verification={
                "range_valid": 0 <= r <= n,
                "symmetry": value == comb(n, n - r),
            },
        )

    def combinations_with_replacement(
        self,
        n: int,
        r: int,
    ) -> dict[str, Any]:
        """Count multisets of size $r$ chosen from $n$ types.

        The count is

        $$\\binom{n+r-1}{r}.$$
        """
        self._validate_nonnegative_integer(
            n,
            "n",
        )
        self._validate_nonnegative_integer(
            r,
            "r",
        )

        if n == 0 and r > 0:
            value = 0
        elif r == 0:
            value = 1
        else:
            value = comb(
                n + r - 1,
                r,
            )

        return self._result(
            result=value,
            method="stars_and_bars",
            precision="exact",
            verification={
                "empty_selection": (
                    value == 1
                    if r == 0
                    else True
                ),
                "zero_types": (
                    value == 0
                    if n == 0 and r > 0
                    else True
                ),
            },
        )

    def multinomial(
        self,
        counts: Sequence[int],
    ) -> dict[str, Any]:
        """Compute a multinomial coefficient.

        For non-negative counts $n_1,\\ldots,n_k$,

        $$\\binom{n_1+\\cdots+n_k}
        {n_1,\\ldots,n_k}
        =
        \\frac{(n_1+\\cdots+n_k)!}
        {n_1!\\cdots n_k!}.$$
        """
        normalized = self._validate_count_sequence(
            counts,
            "counts",
        )

        total = sum(normalized)

        numerator = factorial(total)
        denominator = 1

        for count in normalized:
            denominator *= factorial(count)

        value = numerator // denominator

        return self._result(
            result=value,
            method="exact_multinomial_coefficient",
            precision="exact",
            verification={
                "nonnegative_counts": True,
                "sum_of_counts": total,
                "exact_division": numerator % denominator == 0,
            },
        )

    def derangements(
        self,
        n: int,
    ) -> dict[str, Any]:
        """Count derangements of $n$ distinct objects.

        The recurrence is

        $$!n = (n-1)(!(n-1)+!(n-2)),$$

        with $!0=1$ and $!1=0$.
        """
        self._validate_nonnegative_integer(
            n,
            "n",
        )

        if n == 0:
            value = 1
        elif n == 1:
            value = 0
        else:
            previous_previous = 1
            previous = 0

            for size in range(2, n + 1):
                current = (size - 1) * (
                    previous + previous_previous
                )
                previous_previous = previous
                previous = current

            value = previous

        return self._result(
            result=value,
            method="derangement_recurrence",
            precision="exact",
            verification={
                "base_cases": (
                    value == 1 if n == 0
                    else value == 0 if n == 1
                    else True
                ),
                "exact": True,
            },
        )

    def catalan(
        self,
        n: int,
    ) -> dict[str, Any]:
        """Compute the $n$-th Catalan number.

        The closed form is

        $$C_n =
        \\frac{1}{n+1}\\binom{2n}{n}.$$
        """
        self._validate_nonnegative_integer(
            n,
            "n",
        )

        value = comb(
            2 * n,
            n,
        ) // (n + 1)

        return self._result(
            result=value,
            method="exact_catalan_formula",
            precision="exact",
            verification={
                "integral": (
                    comb(2 * n, n) % (n + 1) == 0
                ),
                "nonnegative": value >= 0,
            },
        )

    def bell(
        self,
        n: int,
    ) -> dict[str, Any]:
        """Compute the $n$-th Bell number.

        The Bell number $B_n$ counts set partitions of an $n$-element
        set.

        The recurrence used here is

        $$B_{n+1}
        =
        \\sum_{k=0}^{n}
        \\binom{n}{k}B_k.$$
        """
        self._validate_nonnegative_integer(
            n,
            "n",
        )

        bell_numbers = [1]

        for size in range(n):
            next_value = sum(
                comb(size, k) * bell_numbers[k]
                for k in range(size + 1)
            )
            bell_numbers.append(next_value)

        value = bell_numbers[n]

        return self._result(
            result=value,
            method="bell_recurrence",
            precision="exact",
            verification={
                "empty_set": (
                    value == 1
                    if n == 0
                    else True
                ),
                "exact": True,
            },
        )

    def stirling_second_kind(
        self,
        n: int,
        k: int,
    ) -> dict[str, Any]:
        """Compute a Stirling number of the second kind.

        $S(n,k)$ counts partitions of an $n$-element set into exactly
        $k$ non-empty unlabeled blocks.

        The recurrence is

        $$S(n,k)
        =
        kS(n-1,k)+S(n-1,k-1).$$
        """
        self._validate_nonnegative_integer(
            n,
            "n",
        )
        self._validate_nonnegative_integer(
            k,
            "k",
        )

        if k > n:
            value = 0
        elif n == 0:
            value = 1 if k == 0 else 0
        elif k == 0:
            value = 0
        elif k == 1 or k == n:
            value = 1
        else:
            previous = [0] * (k + 1)
            previous[0] = 1

            for size in range(1, n + 1):
                current = [0] * (k + 1)

                upper = min(
                    size,
                    k,
                )

                for blocks in range(1, upper + 1):
                    current[blocks] = (
                        blocks * previous[blocks]
                        + previous[blocks - 1]
                    )

                previous = current

            value = previous[k]

        return self._result(
            result=value,
            method="stirling_second_kind_recurrence",
            precision="exact",
            verification={
                "zero_when_k_greater_than_n": (
                    value == 0
                    if k > n
                    else True
                ),
                "exact": True,
            },
        )

    def stirling_first_kind(
        self,
        n: int,
        k: int,
        *,
        signed: bool = True,
    ) -> dict[str, Any]:
        """Compute a Stirling number of the first kind.

        The signed recurrence is

        $$s(n,k)
        =
        s(n-1,k-1)-(n-1)s(n-1,k).$$

        If ``signed=False``, the unsigned quantity $c(n,k)=|s(n,k)|$
        is returned.
        """
        self._validate_nonnegative_integer(
            n,
            "n",
        )
        self._validate_nonnegative_integer(
            k,
            "k",
        )

        if k > n:
            value = 0
        elif n == 0:
            value = 1 if k == 0 else 0
        else:
            previous = [0] * (k + 1)
            previous[0] = 1

            for size in range(1, n + 1):
                current = [0] * (k + 1)

                upper = min(
                    size,
                    k,
                )

                for index in range(1, upper + 1):
                    current[index] = (
                        previous[index - 1]
                        - (size - 1) * previous[index]
                    )

                previous = current

            value = previous[k]

        if not signed:
            value = abs(value)

        return self._result(
            result=value,
            method=(
                "signed_stirling_first_kind_recurrence"
                if signed
                else "unsigned_stirling_first_kind_recurrence"
            ),
            precision="exact",
            verification={
                "zero_when_k_greater_than_n": (
                    value == 0
                    if k > n
                    else True
                ),
                "exact": True,
            },
        )

    def integer_partition_number(
        self,
        n: int,
    ) -> dict[str, Any]:
        """Compute the number $p(n)$ of integer partitions of $n$.

        Euler's generalized pentagonal-number recurrence is used:

        $$p(n)
        =
        \\sum_{j\\neq0}
        (-1)^{j-1}
        p\\left(n-\\frac{j(3j-1)}{2}\\right).$$
        """
        self._validate_nonnegative_integer(
            n,
            "n",
        )

        partitions = [0] * (n + 1)
        partitions[0] = 1

        for target in range(1, n + 1):
            total = 0
            generalized_index = 1

            while True:
                first = (
                    generalized_index
                    * (3 * generalized_index - 1)
                    // 2
                )

                if first > target:
                    break

                sign = (
                    1
                    if generalized_index % 2 == 1
                    else -1
                )

                total += sign * partitions[target - first]

                second = (
                    generalized_index
                    * (3 * generalized_index + 1)
                    // 2
                )

                if second <= target:
                    total += sign * partitions[target - second]

                generalized_index += 1

            partitions[target] = total

        value = partitions[n]

        return self._result(
            result=value,
            method="euler_pentagonal_recurrence",
            precision="exact",
            verification={
                "p_0": (
                    value == 1
                    if n == 0
                    else True
                ),
                "nonnegative": value >= 0,
            },
        )

    def compositions(
        self,
        n: int,
        parts: int,
        *,
        positive: bool = True,
    ) -> dict[str, Any]:
        """Count ordered compositions of an integer.

        For positive parts,

        $$\\#\\mathrm{Comp}(n,k)
        =
        \\binom{n-1}{k-1}.$$

        If ``positive=False``, zero-valued parts are allowed and

        $$\\#\\mathrm{Comp}_0(n,k)
        =
        \\binom{n+k-1}{k-1}.$$
        """
        self._validate_nonnegative_integer(
            n,
            "n",
        )
        self._validate_nonnegative_integer(
            parts,
            "parts",
        )

        if parts == 0:
            value = 1 if n == 0 else 0
        elif positive:
            if n == 0:
                value = 0
            elif parts > n:
                value = 0
            else:
                value = comb(
                    n - 1,
                    parts - 1,
                )
        else:
            value = comb(
                n + parts - 1,
                parts - 1,
            )

        return self._result(
            result=value,
            method=(
                "positive_composition_stars_and_bars"
                if positive
                else "weak_composition_stars_and_bars"
            ),
            precision="exact",
            verification={
                "integer": True,
                "nonnegative": value >= 0,
            },
        )

    def multinomial_from_total(
        self,
        n: int,
        counts: Sequence[int],
    ) -> dict[str, Any]:
        """Compute a multinomial coefficient with an explicit total.

        The supplied counts must satisfy

        $$\\sum_i n_i=n.$$
        """
        self._validate_nonnegative_integer(
            n,
            "n",
        )

        normalized = self._validate_count_sequence(
            counts,
            "counts",
        )

        if sum(normalized) != n:
            raise ModelValidationError(
                "The counts must sum exactly to n."
            )

        denominator = 1

        for count in normalized:
            denominator *= factorial(count)

        value = factorial(n) // denominator

        return self._result(
            result=value,
            method="exact_multinomial_coefficient",
            precision="exact",
            verification={
                "counts_sum_to_n": True,
                "exact_division": (
                    factorial(n) % denominator == 0
                ),
            },
        )

    def occupancy_count(
        self,
        objects: int,
        boxes: int,
        *,
        allow_empty: bool = True,
    ) -> dict[str, Any]:
        """Count assignments of labeled objects to labeled boxes.

        If empty boxes are allowed, the number of assignments is

        $$m^n.$$

        If every box must be non-empty, the count is

        $$m!S(n,m).$$
        """
        self._validate_nonnegative_integer(
            objects,
            "objects",
        )
        self._validate_nonnegative_integer(
            boxes,
            "boxes",
        )

        if boxes == 0:
            value = 1 if objects == 0 else 0
        elif allow_empty:
            value = boxes**objects
        elif boxes > objects:
            value = 0
        else:
            stirling = self._stirling_second_kind_value(
                objects,
                boxes,
            )
            value = factorial(boxes) * stirling

        return self._result(
            result=value,
            method=(
                "labeled_box_assignment"
                if allow_empty
                else "surjection_via_stirling_numbers"
            ),
            precision="exact",
            verification={
                "nonnegative": value >= 0,
            },
        )

    @staticmethod
    def _stirling_second_kind_value(
        n: int,
        k: int,
    ) -> int:
        """Compute $S(n,k)$ internally for dependent exact counts."""
        if k > n:
            return 0

        if n == 0:
            return 1 if k == 0 else 0

        previous = [0] * (k + 1)
        previous[0] = 1

        for size in range(1, n + 1):
            current = [0] * (k + 1)

            for blocks in range(
                1,
                min(size, k) + 1,
            ):
                current[blocks] = (
                    blocks * previous[blocks]
                    + previous[blocks - 1]
                )

            previous = current

        return previous[k]

    @staticmethod
    def _validate_nonnegative_integer(
        value: int,
        name: str,
    ) -> None:
        """Validate a non-negative integer argument."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise ModelValidationError(
                f"{name} must be an integer."
            )

        if value < 0:
            raise ModelValidationError(
                f"{name} must be non-negative."
            )

    @classmethod
    def _validate_count_sequence(
        cls,
        values: Sequence[int],
        name: str,
    ) -> list[int]:
        """Validate a sequence of non-negative integer counts."""
        if not values:
            raise ModelValidationError(
                f"{name} cannot be empty."
            )

        normalized: list[int] = []

        for index, value in enumerate(values):
            cls._validate_nonnegative_integer(
                value,
                f"{name}[{index}]",
            )
            normalized.append(value)

        return normalized

    @staticmethod
    def _result(
        *,
        result: Any,
        method: str,
        precision: str,
        error_estimate: Any = None,
        assumptions: list[str] | None = None,
        warnings: list[str] | None = None,
        verification: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Construct the standard Numerawis result envelope."""
        return {
            "status": "success",
            "result": result,
            "method": method,
            "precision": precision,
            "error_estimate": error_estimate,
            "assumptions": assumptions or [],
            "warnings": warnings or [],
            "verification": verification or {},
        }


# ----------------------------------------------------------------------
# Public module-level interface
# ----------------------------------------------------------------------


_default_tool: CombinatoricsTool | None = None


def get_combinatorics_tool() -> CombinatoricsTool:
    """Return the lazily initialized default combinatorics tool."""
    global _default_tool

    if _default_tool is None:
        _default_tool = CombinatoricsTool()

    return _default_tool


def factorial(n: int) -> dict[str, Any]:
    """Compute the factorial n!."""
    return get_combinatorics_tool().factorial(n)


def permutations(n: int, r: int | None = None) -> dict[str, Any]:
    """Count ordered selections from n distinct objects."""
    return get_combinatorics_tool().permutations(n, r)


def combinations(n: int, r: int) -> dict[str, Any]:
    """Count unordered selections from n distinct objects."""
    return get_combinatorics_tool().combinations(n, r)


def combinations_with_replacement(n: int, r: int) -> dict[str, Any]:
    """Count multisets of size r chosen from n types."""
    return get_combinatorics_tool().combinations_with_replacement(n, r)


def multinomial(counts: Sequence[int]) -> dict[str, Any]:
    """Compute a multinomial coefficient."""
    return get_combinatorics_tool().multinomial(counts)


def derangements(n: int) -> dict[str, Any]:
    """Count derangements of n distinct objects."""
    return get_combinatorics_tool().derangements(n)


def catalan(n: int) -> dict[str, Any]:
    """Compute the n-th Catalan number."""
    return get_combinatorics_tool().catalan(n)


def bell(n: int) -> dict[str, Any]:
    """Compute the n-th Bell number."""
    return get_combinatorics_tool().bell(n)


def stirling_second_kind(n: int, k: int) -> dict[str, Any]:
    """Compute a Stirling number of the second kind."""
    return get_combinatorics_tool().stirling_second_kind(n, k)


def stirling_first_kind(
    n: int,
    k: int,
    *,
    signed: bool = True,
) -> dict[str, Any]:
    """Compute a Stirling number of the first kind."""
    return get_combinatorics_tool().stirling_first_kind(n, k, signed=signed)


def integer_partition_number(n: int) -> dict[str, Any]:
    """Compute the number p(n) of integer partitions of n."""
    return get_combinatorics_tool().integer_partition_number(n)


def compositions(
    n: int,
    parts: int,
    *,
    positive: bool = True,
) -> dict[str, Any]:
    """Count ordered compositions of an integer."""
    return get_combinatorics_tool().compositions(n, parts, positive=positive)


def multinomial_from_total(
    n: int,
    counts: Sequence[int],
) -> dict[str, Any]:
    """Compute a multinomial coefficient with an explicit total."""
    return get_combinatorics_tool().multinomial_from_total(n, counts)


def occupancy_count(
    objects: int,
    boxes: int,
    *,
    allow_empty: bool = True,
) -> dict[str, Any]:
    """Count assignments of labeled objects to labeled boxes."""
    return get_combinatorics_tool().occupancy_count(objects, boxes, allow_empty=allow_empty)


__all__ = [
    "CombinatoricsTool",
    "bell",
    "catalan",
    "combinations",
    "combinations_with_replacement",
    "compositions",
    "derangements",
    "factorial",
    "get_combinatorics_tool",
    "integer_partition_number",
    "multinomial",
    "multinomial_from_total",
    "occupancy_count",
    "permutations",
    "stirling_first_kind",
    "stirling_second_kind",
]
