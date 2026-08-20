"""High-level number-theory operations for Numerawis."""

from __future__ import annotations

from math import gcd, isqrt
from typing import Any

import sympy as sp

from numerawis.engines.sympy import SympyEngine
from numerawis.models.errors import ModelValidationError


class NumberTheoryTool:
    """Reasoning-oriented interface for elementary number theory.

    The tool provides exact integer and modular arithmetic operations while
    delegating symbolic number-theoretic functionality to ``SympyEngine``.
    """

    name = "number_theory"

    def __init__(
        self,
        *,
        engine: SympyEngine | None = None,
    ) -> None:
        """Initialize the number-theory tool."""
        self.engine = engine or SympyEngine()

    def gcd(
        self,
        a: int,
        b: int,
    ) -> dict[str, Any]:
        """Compute the greatest common divisor.

        The result is the unique non-negative integer $d$ satisfying

        $$d = \\gcd(a,b).$$
        """
        self._validate_integer(a, "a")
        self._validate_integer(b, "b")

        value = gcd(a, b)

        return self._result(
            result=value,
            method="euclidean_algorithm",
            precision="exact",
            verification={
                "exact": True,
                "divides_a": a % value == 0 if value else a == 0,
                "divides_b": b % value == 0 if value else b == 0,
            },
        )

    def extended_gcd(
        self,
        a: int,
        b: int,
    ) -> dict[str, Any]:
        """Compute the extended Euclidean algorithm.

        Returns integers $(g,x,y)$ satisfying

        $$ax + by = g = \\gcd(a,b).$$
        """
        self._validate_integer(a, "a")
        self._validate_integer(b, "b")

        old_r, r = abs(a), abs(b)
        old_s, s = 1, 0
        old_t, t = 0, 1

        while r != 0:
            quotient = old_r // r
            old_r, r = r, old_r - quotient * r
            old_s, s = s, old_s - quotient * s
            old_t, t = t, old_t - quotient * t

        if a < 0:
            old_s = -old_s

        if b < 0:
            old_t = -old_t

        return self._result(
            result={
                "gcd": old_r,
                "x": old_s,
                "y": old_t,
            },
            method="extended_euclidean_algorithm",
            precision="exact",
            verification={
                "identity": a * old_s + b * old_t == old_r,
                "gcd_nonnegative": old_r >= 0,
            },
        )

    def lcm(
        self,
        a: int,
        b: int,
    ) -> dict[str, Any]:
        """Compute the least common multiple."""
        self._validate_integer(a, "a")
        self._validate_integer(b, "b")

        if a == 0 or b == 0:
            value = 0
        else:
            value = abs(a // gcd(a, b) * b)

        return self._result(
            result=value,
            method="gcd_reduction",
            precision="exact",
            verification={
                "exact": True,
            },
        )

    def is_prime(
        self,
        n: int,
    ) -> dict[str, Any]:
        """Determine whether an integer is prime.

        A prime number is an integer $p > 1$ whose only positive divisors
        are $1$ and $p$.
        """
        self._validate_integer(n, "n")

        result = bool(sp.isprime(n))

        return self._result(
            result=result,
            method="sympy.isprime",
            precision="exact",
            verification={
                "exact": True,
                "tested_integer": n,
            },
        )

    def next_prime(
        self,
        n: int,
    ) -> dict[str, Any]:
        """Return the smallest prime strictly greater than ``n``."""
        self._validate_integer(n, "n")

        value = int(sp.nextprime(n))

        return self._result(
            result=value,
            method="sympy.nextprime",
            precision="exact",
            verification={
                "is_prime": bool(sp.isprime(value)),
                "strictly_greater": value > n,
            },
        )

    def previous_prime(
        self,
        n: int,
    ) -> dict[str, Any]:
        """Return the largest prime strictly smaller than ``n``."""
        self._validate_integer(n, "n")

        if n <= 2:
            return self._result(
                result=None,
                method="sympy.prevprime",
                precision="exact",
                warnings=[
                    "There is no prime strictly smaller than 2."
                ],
                verification={
                    "exists": False,
                },
            )

        value = int(sp.prevprime(n))

        return self._result(
            result=value,
            method="sympy.prevprime",
            precision="exact",
            verification={
                "is_prime": bool(sp.isprime(value)),
                "strictly_less": value < n,
            },
        )

    def prime_factors(
        self,
        n: int,
    ) -> dict[str, Any]:
        """Return the prime factorization of an integer.

        For nonzero $n$,

        $$|n| = \\prod_i p_i^{e_i}.$$
        """
        self._validate_integer(n, "n")

        if n == 0:
            raise ModelValidationError(
                "Prime factorization of zero is undefined."
            )

        sign = -1 if n < 0 else 1
        factors = {
            int(prime): int(exponent)
            for prime, exponent in sp.factorint(abs(n)).items()
        }

        reconstructed = 1

        for prime, exponent in factors.items():
            reconstructed *= prime**exponent

        reconstructed *= sign

        return self._result(
            result={
                "sign": sign,
                "factors": factors,
            },
            method="sympy.factorint",
            precision="exact",
            verification={
                "reconstructed": reconstructed == n,
                "all_factors_prime": all(
                    bool(sp.isprime(prime))
                    for prime in factors
                ),
            },
        )

    def divisors(
        self,
        n: int,
        *,
        proper: bool = False,
    ) -> dict[str, Any]:
        """Return the positive divisors of a nonzero integer."""
        self._validate_integer(n, "n")

        if n == 0:
            raise ModelValidationError(
                "Zero has infinitely many divisors."
            )

        values = [
            int(value)
            for value in sp.divisors(abs(n))
        ]

        if proper and values:
            values.pop()

        return self._result(
            result=values,
            method="sympy.divisors",
            precision="exact",
            verification={
                "count": len(values),
                "all_divide": all(
                    n % divisor == 0
                    for divisor in values
                ),
            },
        )

    def totient(
        self,
        n: int,
    ) -> dict[str, Any]:
        """Compute Euler's totient function.

        For positive $n$, $\varphi(n)$ counts integers in
        $\\{1,\\ldots,n\\}$ that are coprime to $n$.
        """
        self._validate_integer(n, "n")

        if n <= 0:
            raise ModelValidationError(
                "Euler's totient is defined here for positive integers."
            )

        value = int(sp.totient(n))

        return self._result(
            result=value,
            method="sympy.totient",
            precision="exact",
            verification={
                "bounds": 1 <= value <= n,
                "known_for_one": (
                    value == 1
                    if n == 1
                    else True
                ),
            },
        )

    def mobius(
        self,
        n: int,
    ) -> dict[str, Any]:
        """Compute the Möbius function $\\mu(n)$."""
        self._validate_integer(n, "n")

        if n <= 0:
            raise ModelValidationError(
                "The Möbius function is defined here for positive integers."
            )

        value = int(sp.mobius(n))

        return self._result(
            result=value,
            method="sympy.mobius",
            precision="exact",
            verification={
                "allowed_values": value in {-1, 0, 1},
            },
        )

    def modular_power(
        self,
        base: int,
        exponent: int,
        modulus: int,
    ) -> dict[str, Any]:
        """Compute modular exponentiation.

        The result is

        $$a^e \bmod m.$$

        Negative exponents are supported only when the modular inverse
        exists.
        """
        self._validate_integer(base, "base")
        self._validate_integer(exponent, "exponent")
        self._validate_integer(modulus, "modulus")

        if modulus <= 0:
            raise ModelValidationError(
                "modulus must be positive."
            )

        try:
            value = pow(
                base,
                exponent,
                modulus,
            )
        except ValueError as exc:
            raise ModelValidationError(
                "A negative exponent requires a modular inverse."
            ) from exc

        return self._result(
            result=value,
            method="binary_modular_exponentiation",
            precision="exact",
            verification={
                "range": 0 <= value < modulus,
                "congruent": (
                    pow(base, exponent, modulus) == value
                ),
            },
        )

    def modular_inverse(
        self,
        a: int,
        modulus: int,
    ) -> dict[str, Any]:
        """Compute the multiplicative inverse of ``a`` modulo ``modulus``.

        An inverse exists precisely when

        $$\\gcd(a,m)=1.$$
        """
        self._validate_integer(a, "a")
        self._validate_integer(modulus, "modulus")

        if modulus <= 1:
            raise ModelValidationError(
                "modulus must be greater than 1."
            )

        g = gcd(a, modulus)

        if g != 1:
            return self._result(
                result=None,
                method="extended_euclidean_algorithm",
                precision="exact",
                warnings=[
                    "A modular inverse does not exist because "
                    "gcd(a, modulus) != 1."
                ],
                verification={
                    "invertible": False,
                    "gcd": g,
                },
            )

        inverse = pow(
            a,
            -1,
            modulus,
        )

        return self._result(
            result=inverse,
            method="extended_euclidean_algorithm",
            precision="exact",
            verification={
                "invertible": True,
                "identity": (
                    (a * inverse) % modulus == 1
                ),
            },
        )

    def legendre_symbol(
        self,
        a: int,
        prime: int,
    ) -> dict[str, Any]:
        """Compute the Legendre symbol $(a/p)$ for an odd prime ``p``."""
        self._validate_integer(a, "a")
        self._validate_integer(prime, "prime")

        if prime <= 2 or not sp.isprime(prime):
            raise ModelValidationError(
                "prime must be an odd prime."
            )

        value = int(sp.legendre(a, prime))

        return self._result(
            result=value,
            method="Euler_criterion",
            precision="exact",
            verification={
                "allowed_values": value in {-1, 0, 1},
                "prime": True,
            },
        )

    def jacobi_symbol(
        self,
        a: int,
        modulus: int,
    ) -> dict[str, Any]:
        """Compute the Jacobi symbol $(a/n)$."""
        self._validate_integer(a, "a")
        self._validate_integer(modulus, "modulus")

        if modulus <= 0 or modulus % 2 == 0:
            raise ModelValidationError(
                "Jacobi modulus must be a positive odd integer."
            )

        value = int(sp.jacobi_symbol(a, modulus))

        return self._result(
            result=value,
            method="sympy.jacobi_symbol",
            precision="exact",
            verification={
                "allowed_values": value in {-1, 0, 1},
                "modulus_odd": modulus % 2 == 1,
            },
        )

    def binomial_coefficient(
        self,
        n: int,
        k: int,
    ) -> dict[str, Any]:
        """Compute the binomial coefficient $\\binom{n}{k}$.

        This operation is included here because exact binomial arithmetic
        is frequently used in number-theoretic identities.
        """
        self._validate_integer(n, "n")
        self._validate_integer(k, "k")

        if n < 0:
            raise ModelValidationError(
                "n must be non-negative."
            )

        if k < 0 or k > n:
            value = 0
        else:
            value = int(sp.binomial(n, k))

        return self._result(
            result=value,
            method="exact_binomial_arithmetic",
            precision="exact",
            verification={
                "integer": True,
                "symmetry": (
                    value == int(sp.binomial(n, n - k))
                    if 0 <= k <= n
                    else True
                ),
            },
        )

    def integer_roots(
        self,
        n: int,
        degree: int,
    ) -> dict[str, Any]:
        """Find integer solutions to $x^d=n$.

        Returns all integer roots when they exist.
        """
        self._validate_integer(n, "n")
        self._validate_integer(degree, "degree")

        if degree <= 0:
            raise ModelValidationError(
                "degree must be positive."
            )

        if n < 0 and degree % 2 == 0:
            roots: list[int] = []
        else:
            magnitude = isqrt(abs(n)) if degree == 2 else None

            if degree == 1:
                roots = [n]
            elif degree == 2 and magnitude is not None:
                if magnitude * magnitude == abs(n):
                    if n >= 0:
                        roots = [-magnitude, magnitude]
                    else:
                        roots = []
                else:
                    roots = []
            else:
                candidate = int(
                    sp.integer_nthroot(
                        abs(n),
                        degree,
                    )[0]
                )

                while (candidate + 1) ** degree <= abs(n):
                    candidate += 1

                while candidate**degree > abs(n):
                    candidate -= 1

                if candidate**degree == abs(n):
                    if n < 0:
                        roots = [-candidate]
                    elif candidate == 0:
                        roots = [0]
                    else:
                        roots = [-candidate, candidate]
                else:
                    roots = []

        return self._result(
            result=roots,
            method="exact_integer_root_test",
            precision="exact",
            verification={
                "all_integer_roots": all(
                    root**degree == n
                    for root in roots
                ),
            },
        )

    @staticmethod
    def _validate_integer(
        value: int,
        name: str,
    ) -> None:
        """Validate an integer argument."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise ModelValidationError(
                f"{name} must be an integer."
            )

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


_default_tool: NumberTheoryTool | None = None


def get_number_theory_tool() -> NumberTheoryTool:
    """Return the lazily initialized default number-theory tool."""
    global _default_tool

    if _default_tool is None:
        _default_tool = NumberTheoryTool()

    return _default_tool


def gcd(a: int, b: int) -> dict[str, Any]:
    """Compute the greatest common divisor."""
    return get_number_theory_tool().gcd(a, b)


def lcm(a: int, b: int) -> dict[str, Any]:
    """Compute the least common multiple."""
    return get_number_theory_tool().lcm(a, b)


def is_prime(n: int) -> dict[str, Any]:
    """Determine whether an integer is prime."""
    return get_number_theory_tool().is_prime(n)


def prime_factors(n: int) -> dict[str, Any]:
    """Return the prime factorization of an integer."""
    return get_number_theory_tool().prime_factors(n)


def modular_power(base: int, exponent: int, modulus: int) -> dict[str, Any]:
    """Compute modular exponentiation."""
    return get_number_theory_tool().modular_power(base, exponent, modulus)


def extended_gcd(a: int, b: int) -> dict[str, Any]:
    """Compute the extended Euclidean algorithm."""
    return get_number_theory_tool().extended_gcd(a, b)


def next_prime(n: int) -> dict[str, Any]:
    """Return the smallest prime strictly greater than n."""
    return get_number_theory_tool().next_prime(n)


def previous_prime(n: int) -> dict[str, Any]:
    """Return the largest prime strictly smaller than n."""
    return get_number_theory_tool().previous_prime(n)


def divisors(n: int, *, proper: bool = False) -> dict[str, Any]:
    """Return the positive divisors of a nonzero integer."""
    return get_number_theory_tool().divisors(n, proper=proper)


def totient(n: int) -> dict[str, Any]:
    """Compute Euler's totient function."""
    return get_number_theory_tool().totient(n)


def mobius(n: int) -> dict[str, Any]:
    """Compute the Mobius function mu(n)."""
    return get_number_theory_tool().mobius(n)


def modular_inverse(a: int, modulus: int) -> dict[str, Any]:
    """Compute the multiplicative inverse of a modulo modulus."""
    return get_number_theory_tool().modular_inverse(a, modulus)


def legendre_symbol(a: int, prime: int) -> dict[str, Any]:
    """Compute the Legendre symbol (a/p) for an odd prime p."""
    return get_number_theory_tool().legendre_symbol(a, prime)


def jacobi_symbol(a: int, modulus: int) -> dict[str, Any]:
    """Compute the Jacobi symbol (a/n)."""
    return get_number_theory_tool().jacobi_symbol(a, modulus)


def binomial_coefficient(n: int, k: int) -> dict[str, Any]:
    """Compute the binomial coefficient C(n,k)."""
    return get_number_theory_tool().binomial_coefficient(n, k)


def integer_roots(n: int, degree: int) -> dict[str, Any]:
    """Find integer solutions to x^degree = n."""
    return get_number_theory_tool().integer_roots(n, degree)


__all__ = [
    "NumberTheoryTool",
    "binomial_coefficient",
    "divisors",
    "extended_gcd",
    "gcd",
    "get_number_theory_tool",
    "integer_roots",
    "is_prime",
    "jacobi_symbol",
    "lcm",
    "legendre_symbol",
    "modular_inverse",
    "modular_power",
    "mobius",
    "next_prime",
    "previous_prime",
    "prime_factors",
    "totient",
]
