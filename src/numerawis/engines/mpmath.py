"""mpmath backend adapter for arbitrary-precision computation."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from typing import Any, Iterator

import mpmath as mp

from numerawis.models.errors import ModelValidationError


class MpmathEngine:
    """Backend adapter for arbitrary-precision numerical computation."""

    name = "mpmath"

    def __init__(self, digits: int = 50) -> None:
        """Initialize the arbitrary-precision engine.

        Parameters
        ----------
        digits:
            Decimal precision used by default.

        Raises
        ------
        ModelValidationError
            If ``digits`` is less than one.
        """
        if digits < 1:
            raise ModelValidationError(
                "Precision must be at least one decimal digit."
            )

        self._digits = digits

    @property
    def digits(self) -> int:
        """Return the configured decimal precision."""
        return self._digits

    @contextmanager
    def precision(self, digits: int) -> Iterator[None]:
        """Temporarily change arbitrary-precision settings.

        Parameters
        ----------
        digits:
            Temporary decimal precision.

        Yields
        ------
        None
            Execution occurs at the requested precision.

        Raises
        ------
        ModelValidationError
            If ``digits`` is invalid.
        """
        if digits < 1:
            raise ModelValidationError(
                "Precision must be at least one decimal digit."
            )

        with mp.workdps(digits):
            yield

    def evaluate(
        self,
        function: Callable[..., Any],
        *args: Any,
        digits: int | None = None,
        **kwargs: Any,
    ) -> mp.mpf | mp.mpc | Any:
        """Evaluate a callable at arbitrary precision.

        Parameters
        ----------
        function:
            Callable to evaluate.
        args:
            Positional arguments.
        digits:
            Optional temporary decimal precision.
        kwargs:
            Keyword arguments.

        Returns
        -------
        mpmath.mpf or mpmath.mpc or Any
            Numerical result.
        """
        if not callable(function):
            raise ModelValidationError(
                "function must be callable."
            )

        target_digits = self._digits if digits is None else digits

        with self.precision(target_digits):
            try:
                return function(*args, **kwargs)
            except (ValueError, TypeError, ArithmeticError) as exc:
                raise ModelValidationError(
                    "Arbitrary-precision evaluation failed."
                ) from exc

    def mpf(
        self,
        value: Any,
        *,
        digits: int | None = None,
    ) -> mp.mpf:
        """Convert a value to an arbitrary-precision real.

        Parameters
        ----------
        value:
            Numeric value.
        digits:
            Optional temporary precision.

        Returns
        -------
        mpmath.mpf
            Arbitrary-precision real.
        """
        target_digits = self._digits if digits is None else digits

        with self.precision(target_digits):
            try:
                return mp.mpf(value)
            except (ValueError, TypeError) as exc:
                raise ModelValidationError(
                    f"Unable to convert {value!r} to mpmath.mpf."
                ) from exc

    def exp(
        self,
        value: Any,
        *,
        digits: int | None = None,
    ) -> mp.mpf | mp.mpc:
        """Compute the exponential at arbitrary precision."""
        return self.evaluate(
            mp.exp,
            value,
            digits=digits,
        )

    def log(
        self,
        value: Any,
        *,
        digits: int | None = None,
    ) -> mp.mpf | mp.mpc:
        """Compute the natural logarithm at arbitrary precision."""
        return self.evaluate(
            mp.log,
            value,
            digits=digits,
        )

    def sqrt(
        self,
        value: Any,
        *,
        digits: int | None = None,
    ) -> mp.mpf | mp.mpc:
        """Compute a square root at arbitrary precision."""
        return self.evaluate(
            mp.sqrt,
            value,
            digits=digits,
        )

    def sin(
        self,
        value: Any,
        *,
        digits: int | None = None,
    ) -> mp.mpf | mp.mpc:
        """Compute a sine at arbitrary precision."""
        return self.evaluate(
            mp.sin,
            value,
            digits=digits,
        )

    def cos(
        self,
        value: Any,
        *,
        digits: int | None = None,
    ) -> mp.mpf | mp.mpc:
        """Compute a cosine at arbitrary precision."""
        return self.evaluate(
            mp.cos,
            value,
            digits=digits,
        )

    def integrate(
        self,
        function: Callable[[Any], Any],
        lower: Any,
        upper: Any,
        *,
        digits: int | None = None,
    ) -> mp.mpf | mp.mpc:
        """Compute a one-dimensional arbitrary-precision integral.

        Parameters
        ----------
        function:
            Callable defining the integrand.
        lower:
            Lower integration limit.
        upper:
            Upper integration limit.
        digits:
            Optional decimal precision.

        Returns
        -------
        mpmath.mpf or mpmath.mpc
            Numerical integral.
        """
        return self.evaluate(
            mp.quad,
            function,
            [lower, upper],
            digits=digits,
        )

    def derivative(
        self,
        function: Callable[[Any], Any],
        x: Any,
        *,
        order: int = 1,
        digits: int | None = None,
    ) -> Any:
        """Compute an arbitrary-precision numerical derivative.

        Parameters
        ----------
        function:
            Function to differentiate.
        x:
            Evaluation point.
        order:
            Derivative order.
        digits:
            Optional decimal precision.

        Returns
        -------
        Any
            Numerical derivative.

        Raises
        ------
        ModelValidationError
            If the derivative order is invalid.
        """
        if order < 1:
            raise ModelValidationError(
                "Derivative order must be at least 1."
            )

        return self.evaluate(
            mp.diff,
            function,
            x,
            n=order,
            digits=digits,
        )

    def nsum(
        self,
        function: Callable[[Any], Any],
        start: Any,
        end: Any,
        *,
        digits: int | None = None,
    ) -> Any:
        """Compute an arbitrary-precision numerical series."""
        return self.evaluate(
            mp.nsum,
            function,
            [start, end],
            digits=digits,
        )