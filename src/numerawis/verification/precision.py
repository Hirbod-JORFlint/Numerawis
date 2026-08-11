"""Arbitrary-precision verification utilities for Numerawis.

This module provides an independent high-precision verification layer for
mathematical claims.  Unlike the ordinary numerical verifier, which operates
primarily with machine-precision floating-point values, this module evaluates
claims at progressively higher decimal precision.

The implementation is deliberately independent of the symbolic verifier.
A high-precision result therefore provides a separate numerical line of
evidence for the verification orchestrator.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import mpmath as mp

from numerawis.models.errors import ModelValidationError


PrecisionCallable = Callable[..., Any]


@dataclass(frozen=True)
class PrecisionLevelResult:
    """Result obtained at one arbitrary-precision level.

    Parameters
    ----------
    digits:
        Decimal precision used for the evaluation.
    passed:
        Whether the claim satisfied the requested tolerance.
    absolute_error:
        Absolute discrepancy observed at this precision.
    relative_error:
        Relative discrepancy observed at this precision.
    left:
        Evaluated left-hand value.
    right:
        Evaluated right-hand value.
    stable:
        Whether the result is numerically stable relative to the preceding
        precision level.
    warning:
        Optional diagnostic message.
    """

    digits: int
    passed: bool | None
    absolute_error: str | None
    relative_error: str | None
    left: str | None
    right: str | None
    stable: bool | None
    warning: str | None

    def to_dict(self) -> dict[str, Any]:
        """Convert this result to a JSON-compatible mapping."""
        return {
            "digits": self.digits,
            "passed": self.passed,
            "absolute_error": self.absolute_error,
            "relative_error": self.relative_error,
            "left": self.left,
            "right": self.right,
            "stable": self.stable,
            "warning": self.warning,
        }


@dataclass(frozen=True)
class PrecisionVerificationResult:
    """Structured result of an arbitrary-precision verification.

    Parameters
    ----------
    status:
        Verification status.
    claim:
        Human-readable claim.
    method:
        Precision verification method.
    requested_digits:
        Precision levels requested by the caller.
    levels:
        Individual precision-level results.
    passed_levels:
        Number of precision levels that passed.
    failed_levels:
        Number of precision levels that failed.
    inconclusive_levels:
        Number of precision levels that could not be evaluated.
    stable:
        Whether the observed result is stable across precision levels.
    final_absolute_error:
        Final absolute error.
    final_relative_error:
        Final relative error.
    warnings:
        Diagnostics.
    """

    status: str
    claim: str
    method: str
    requested_digits: list[int]
    levels: list[PrecisionLevelResult]
    passed_levels: int
    failed_levels: int
    inconclusive_levels: int
    stable: bool | None
    final_absolute_error: str | None
    final_relative_error: str | None
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Convert the result into a JSON-compatible mapping."""
        return {
            "status": self.status,
            "claim": self.claim,
            "method": self.method,
            "requested_digits": self.requested_digits,
            "levels": [
                level.to_dict()
                for level in self.levels
            ],
            "passed_levels": self.passed_levels,
            "failed_levels": self.failed_levels,
            "inconclusive_levels": self.inconclusive_levels,
            "stable": self.stable,
            "final_absolute_error": self.final_absolute_error,
            "final_relative_error": self.final_relative_error,
            "warnings": self.warnings,
        }


class PrecisionVerifier:
    """Verify mathematical claims using arbitrary-precision arithmetic.

    The verifier supports:

    * callable-versus-callable equality checks,
    * explicit-point precision sweeps,
    * arbitrary-precision scalar comparisons,
    * precision stability analysis,
    * relative and absolute error criteria.

    The central idea is to evaluate the same claim at several precision
    levels.  A discrepancy that remains approximately constant as precision
    increases is evidence of a genuine mathematical/numerical discrepancy,
    whereas a discrepancy that shrinks rapidly with precision may have been
    caused by floating-point rounding.

    Notes
    -----
    Arbitrary precision does not itself establish mathematical proof.
    It provides substantially stronger numerical evidence than ordinary
    machine-precision evaluation.
    """

    name = "precision_verifier"

    def __init__(
        self,
        *,
        default_digits: Sequence[int] = (30, 50, 80, 120),
    ) -> None:
        """Initialize the precision verifier.

        Parameters
        ----------
        default_digits:
            Decimal precision levels used when no explicit sweep is supplied.
        """
        self.default_digits = self._normalize_precision_levels(
            default_digits
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def verify_equality(
        self,
        left: PrecisionCallable,
        right: PrecisionCallable,
        *,
        points: Sequence[Sequence[Any]]
        | Sequence[Any]
        | None = None,
        digits: Sequence[int] | None = None,
        absolute_tolerance: str | mp.mpf = "1e-25",
        relative_tolerance: str | mp.mpf = "1e-20",
        claim: str | None = None,
    ) -> dict[str, Any]:
        """Verify equality through an arbitrary-precision sweep.

        Parameters
        ----------
        left:
            Callable representing the left-hand side.
        right:
            Callable representing the right-hand side.
        points:
            Explicit evaluation points. A one-dimensional sequence represents
            scalar points. A two-dimensional sequence represents
            ``(n_samples, n_variables)``.
        digits:
            Decimal precision levels to test.
        absolute_tolerance:
            Absolute error tolerance.
        relative_tolerance:
            Relative error tolerance.
        claim:
            Optional textual claim.

        Returns
        -------
        dict
            Structured precision verification result.
        """
        precision_levels = self._normalize_precision_levels(
            digits
            if digits is not None
            else self.default_digits
        )

        abs_tol = self._coerce_nonnegative_mpf(
            absolute_tolerance,
            "absolute_tolerance",
        )
        rel_tol = self._coerce_nonnegative_mpf(
            relative_tolerance,
            "relative_tolerance",
        )

        evaluation_points = self._normalize_points(
            points
        )

        level_results: list[PrecisionLevelResult] = []
        previous_error: mp.mpf | None = None
        warnings: list[str] = []

        for precision in precision_levels:
            result = self._evaluate_level(
                left,
                right,
                evaluation_points,
                precision=precision,
                absolute_tolerance=abs_tol,
                relative_tolerance=rel_tol,
                previous_error=previous_error,
            )

            level_results.append(
                result
            )

            if result.absolute_error is not None:
                try:
                    previous_error = mp.mpf(
                        result.absolute_error
                    )
                except (ValueError, TypeError):
                    previous_error = None

            if result.warning:
                warnings.append(
                    result.warning
                )

        status = self._determine_status(
            level_results
        )

        stable = self._determine_stability(
            level_results
        )

        final = (
            level_results[-1]
            if level_results
            else None
        )

        textual_claim = (
            claim
            if claim is not None
            else "left(x) = right(x)"
        )

        verification = PrecisionVerificationResult(
            status=status,
            claim=textual_claim,
            method="arbitrary_precision_sweep",
            requested_digits=precision_levels,
            levels=level_results,
            passed_levels=sum(
                level.passed is True
                for level in level_results
            ),
            failed_levels=sum(
                level.passed is False
                for level in level_results
            ),
            inconclusive_levels=sum(
                level.passed is None
                for level in level_results
            ),
            stable=stable,
            final_absolute_error=(
                final.absolute_error
                if final is not None
                else None
            ),
            final_relative_error=(
                final.relative_error
                if final is not None
                else None
            ),
            warnings=self._unique_strings(
                warnings
            ),
        )

        return self._finalize(
            verification
        )

    def compare_values(
        self,
        left: Any,
        right: Any,
        *,
        digits: Sequence[int] | None = None,
        absolute_tolerance: str | mp.mpf = "1e-25",
        relative_tolerance: str | mp.mpf = "1e-20",
        claim: str | None = None,
    ) -> dict[str, Any]:
        """Compare two scalar values at increasing precision.

        Parameters
        ----------
        left:
            First scalar value or arbitrary-precision-compatible value.
        right:
            Second scalar value or arbitrary-precision-compatible value.
        digits:
            Precision levels.
        absolute_tolerance:
            Absolute tolerance.
        relative_tolerance:
            Relative tolerance.
        claim:
            Optional textual claim.

        Returns
        -------
        dict
            Structured precision comparison result.
        """
        left_value = self._coerce_value(
            left
        )
        right_value = self._coerce_value(
            right
        )

        return self._verify_scalar_values(
            left_value,
            right_value,
            digits=(
                digits
                if digits is not None
                else self.default_digits
            ),
            absolute_tolerance=absolute_tolerance,
            relative_tolerance=relative_tolerance,
            claim=(
                claim
                if claim is not None
                else f"{left!s} = {right!s}"
            ),
        )

    def verify_function(
        self,
        function: PrecisionCallable,
        expected: PrecisionCallable,
        *,
        points: Sequence[Sequence[Any]]
        | Sequence[Any]
        | None = None,
        digits: Sequence[int] | None = None,
        absolute_tolerance: str | mp.mpf = "1e-25",
        relative_tolerance: str | mp.mpf = "1e-20",
        claim: str | None = None,
    ) -> dict[str, Any]:
        """Alias for precision equality verification."""
        return self.verify_equality(
            function,
            expected,
            points=points,
            digits=digits,
            absolute_tolerance=absolute_tolerance,
            relative_tolerance=relative_tolerance,
            claim=claim,
        )

    def sweep(
        self,
        function: PrecisionCallable,
        *,
        points: Sequence[Sequence[Any]]
        | Sequence[Any]
        | None = None,
        digits: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Evaluate a function at several arbitrary-precision levels.

        This method is useful when the goal is to diagnose numerical
        convergence rather than compare two expressions.

        Parameters
        ----------
        function:
            Callable to evaluate.
        points:
            Evaluation points.
        digits:
            Precision levels.

        Returns
        -------
        dict
            Precision sweep diagnostics.
        """
        precision_levels = self._normalize_precision_levels(
            digits
            if digits is not None
            else self.default_digits
        )

        evaluation_points = self._normalize_points(
            points
        )

        levels: list[dict[str, Any]] = []
        warnings: list[str] = []

        for precision in precision_levels:
            with mp.workdps(
                precision
            ):
                try:
                    values = [
                        self._evaluate_function_at_point(
                            function,
                            point,
                        )
                        for point in evaluation_points
                    ]

                    serialized = [
                        self._serialize_value(
                            value
                        )
                        for value in values
                    ]

                    levels.append(
                        {
                            "digits": precision,
                            "values": serialized,
                            "status": "success",
                        }
                    )
                except Exception as exc:
                    warning = (
                        f"Precision level {precision} failed: {exc}"
                    )

                    warnings.append(
                        warning
                    )

                    levels.append(
                        {
                            "digits": precision,
                            "values": None,
                            "status": "inconclusive",
                            "error": str(exc),
                        }
                    )

        return {
            "status": (
                "success"
                if any(
                    level["status"] == "success"
                    for level in levels
                )
                else "inconclusive"
            ),
            "result": levels,
            "method": "arbitrary_precision_sweep",
            "precision": precision_levels,
            "error_estimate": None,
            "assumptions": [],
            "warnings": self._unique_strings(
                warnings
            ),
            "verification": {
                "precision": True,
                "levels": len(
                    precision_levels
                ),
            },
        }

    # ------------------------------------------------------------------
    # Scalar comparison
    # ------------------------------------------------------------------

    def _verify_scalar_values(
        self,
        left: Any,
        right: Any,
        *,
        digits: Sequence[int],
        absolute_tolerance: str | mp.mpf,
        relative_tolerance: str | mp.mpf,
        claim: str,
    ) -> dict[str, Any]:
        """Compare two values repeatedly under increased precision."""
        precision_levels = self._normalize_precision_levels(
            digits
        )

        abs_tol = self._coerce_nonnegative_mpf(
            absolute_tolerance,
            "absolute_tolerance",
        )
        rel_tol = self._coerce_nonnegative_mpf(
            relative_tolerance,
            "relative_tolerance",
        )

        results: list[PrecisionLevelResult] = []
        previous_error: mp.mpf | None = None

        for precision in precision_levels:
            with mp.workdps(
                precision
            ):
                try:
                    left_value = self._coerce_value(
                        left
                    )
                    right_value = self._coerce_value(
                        right
                    )

                    absolute_error = abs(
                        left_value - right_value
                    )

                    scale = max(
                        abs(left_value),
                        abs(right_value),
                        mp.mpf("1e-100"),
                    )

                    relative_error = (
                        absolute_error / scale
                    )

                    passed = (
                        absolute_error <= abs_tol
                        or relative_error <= rel_tol
                    )

                    stable = self._stable_error(
                        previous_error,
                        absolute_error,
                    )

                    results.append(
                        PrecisionLevelResult(
                            digits=precision,
                            passed=bool(
                                passed
                            ),
                            absolute_error=self._format_mpf(
                                absolute_error
                            ),
                            relative_error=self._format_mpf(
                                relative_error
                            ),
                            left=self._format_value(
                                left_value
                            ),
                            right=self._format_value(
                                right_value
                            ),
                            stable=stable,
                            warning=None,
                        )
                    )

                    previous_error = absolute_error

                except Exception as exc:
                    results.append(
                        PrecisionLevelResult(
                            digits=precision,
                            passed=None,
                            absolute_error=None,
                            relative_error=None,
                            left=None,
                            right=None,
                            stable=None,
                            warning=(
                                f"Evaluation failed at "
                                f"{precision} digits: {exc}"
                            ),
                        )
                    )

        verification = PrecisionVerificationResult(
            status=self._determine_status(
                results
            ),
            claim=claim,
            method="arbitrary_precision_scalar_comparison",
            requested_digits=precision_levels,
            levels=results,
            passed_levels=sum(
                level.passed is True
                for level in results
            ),
            failed_levels=sum(
                level.passed is False
                for level in results
            ),
            inconclusive_levels=sum(
                level.passed is None
                for level in results
            ),
            stable=self._determine_stability(
                results
            ),
            final_absolute_error=(
                results[-1].absolute_error
                if results
                else None
            ),
            final_relative_error=(
                results[-1].relative_error
                if results
                else None
            ),
            warnings=self._unique_strings(
                level.warning
                for level in results
                if level.warning is not None
            ),
        )

        return self._finalize(
            verification
        )

    # ------------------------------------------------------------------
    # Precision-level evaluation
    # ------------------------------------------------------------------

    def _evaluate_level(
        self,
        left: PrecisionCallable,
        right: PrecisionCallable,
        points: list[tuple[Any, ...]],
        *,
        precision: int,
        absolute_tolerance: mp.mpf,
        relative_tolerance: mp.mpf,
        previous_error: mp.mpf | None,
    ) -> PrecisionLevelResult:
        """Evaluate one precision level across all supplied points."""
        with mp.workdps(
            precision
        ):
            errors: list[mp.mpf] = []
            relative_errors: list[mp.mpf] = []
            first_left: Any = None
            first_right: Any = None

            try:
                for point in points:
                    left_value = self._evaluate_function_at_point(
                        left,
                        point,
                    )

                    right_value = self._evaluate_function_at_point(
                        right,
                        point,
                    )

                    if first_left is None:
                        first_left = left_value
                        first_right = right_value

                    left_value = self._coerce_value(
                        left_value
                    )
                    right_value = self._coerce_value(
                        right_value
                    )

                    absolute_error = abs(
                        left_value - right_value
                    )

                    scale = max(
                        abs(left_value),
                        abs(right_value),
                        mp.mpf("1e-100"),
                    )

                    relative_error = (
                        absolute_error / scale
                    )

                    errors.append(
                        absolute_error
                    )
                    relative_errors.append(
                        relative_error
                    )

                if not errors:
                    return PrecisionLevelResult(
                        digits=precision,
                        passed=None,
                        absolute_error=None,
                        relative_error=None,
                        left=None,
                        right=None,
                        stable=None,
                        warning="No evaluation points were supplied.",
                    )

                max_absolute_error = max(
                    errors
                )
                max_relative_error = max(
                    relative_errors
                )

                passed = (
                    max_absolute_error <= absolute_tolerance
                    or max_relative_error <= relative_tolerance
                )

                stable = self._stable_error(
                    previous_error,
                    max_absolute_error,
                )

                return PrecisionLevelResult(
                    digits=precision,
                    passed=bool(
                        passed
                    ),
                    absolute_error=self._format_mpf(
                        max_absolute_error
                    ),
                    relative_error=self._format_mpf(
                        max_relative_error
                    ),
                    left=self._format_value(
                        first_left
                    ),
                    right=self._format_value(
                        first_right
                    ),
                    stable=stable,
                    warning=None,
                )

            except Exception as exc:
                return PrecisionLevelResult(
                    digits=precision,
                    passed=None,
                    absolute_error=None,
                    relative_error=None,
                    left=None,
                    right=None,
                    stable=None,
                    warning=(
                        f"Evaluation failed at "
                        f"{precision} digits: {exc}"
                    ),
                )

    @staticmethod
    def _evaluate_function_at_point(
        function: PrecisionCallable,
        point: tuple[Any, ...],
    ) -> Any:
        """Evaluate a callable at one point."""
        if not callable(function):
            raise ModelValidationError(
                "Precision verification requires callable expressions."
            )

        return function(
            *point
        )

    # ------------------------------------------------------------------
    # Point handling
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_points(
        points: Sequence[Sequence[Any]]
        | Sequence[Any]
        | None,
    ) -> list[tuple[Any, ...]]:
        """Normalize scalar and multidimensional evaluation points."""
        if points is None:
            return [
                (0,),
                (1,),
                (-1,),
                (mp.mpf("0.5"),),
                (mp.mpf("-0.5"),),
                (mp.mpf("2.5"),),
            ]

        if isinstance(
            points,
            (str, bytes),
        ):
            raise ModelValidationError(
                "points must be numeric values, not text."
            )

        try:
            raw_points = list(
                points
            )
        except TypeError as exc:
            raise ModelValidationError(
                "points must be an iterable."
            ) from exc

        if not raw_points:
            raise ModelValidationError(
                "At least one precision test point is required."
            )

        normalized: list[tuple[Any, ...]] = []

        for point in raw_points:
            if isinstance(
                point,
                (str, bytes),
            ):
                raise ModelValidationError(
                    "Evaluation points cannot be strings."
                )

            if isinstance(
                point,
                Sequence,
            ) and not isinstance(
                point,
                (str, bytes),
            ):
                normalized.append(
                    tuple(
                        point
                    )
                )
            else:
                normalized.append(
                    (point,)
                )

        return normalized

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_precision_levels(
        digits: Sequence[int],
    ) -> list[int]:
        """Validate and normalize precision levels."""
        if isinstance(
            digits,
            (str, bytes),
        ):
            raise ModelValidationError(
                "Precision levels must be a sequence of integers."
            )

        normalized: list[int] = []

        try:
            values = list(
                digits
            )
        except TypeError as exc:
            raise ModelValidationError(
                "Precision levels must be iterable."
            ) from exc

        if not values:
            raise ModelValidationError(
                "At least one precision level is required."
            )

        for value in values:
            if not isinstance(
                value,
                int,
            ):
                raise ModelValidationError(
                    "Precision levels must be integers."
                )

            if value < 15:
                raise ModelValidationError(
                    "Precision must be at least 15 decimal digits."
                )

            if value > 100_000:
                raise ModelValidationError(
                    "Precision cannot exceed 100000 decimal digits."
                )

            normalized.append(
                int(value)
            )

        return sorted(
            set(normalized)
        )

    @staticmethod
    def _coerce_nonnegative_mpf(
        value: str | mp.mpf,
        name: str,
    ) -> mp.mpf:
        """Convert and validate a non-negative arbitrary-precision value."""
        try:
            result = mp.mpf(
                value
            )
        except (TypeError, ValueError) as exc:
            raise ModelValidationError(
                f"{name} must be a valid arbitrary-precision number."
            ) from exc

        if result < 0 or not mp.isfinite(
            result
        ):
            raise ModelValidationError(
                f"{name} must be finite and non-negative."
            )

        return result

    @staticmethod
    def _coerce_value(
        value: Any,
    ) -> Any:
        """Convert common values to mpmath-compatible values."""
        if isinstance(
            value,
            (mp.mpf, mp.mpc),
        ):
            return value

        if isinstance(
            value,
            bool,
        ):
            return mp.mpf(
                int(value)
            )

        if isinstance(
            value,
            int,
        ):
            return mp.mpf(
                value
            )

        if isinstance(
            value,
            float,
        ):
            return mp.mpf(
                repr(value)
            )

        if isinstance(
            value,
            str,
        ):
            try:
                return mp.mpf(
                    value
                )
            except (TypeError, ValueError):
                try:
                    return mp.mpc(
                        value
                    )
                except (TypeError, ValueError) as exc:
                    raise ModelValidationError(
                        f"Unable to interpret value {value!r} "
                        "as an arbitrary-precision number."
                    ) from exc

        return value

    # ------------------------------------------------------------------
    # Stability
    # ------------------------------------------------------------------

    @staticmethod
    def _stable_error(
        previous: mp.mpf | None,
        current: mp.mpf,
    ) -> bool | None:
        """Determine whether an error has stabilized between levels."""
        if previous is None:
            return None

        if current == previous:
            return True

        if previous == 0:
            return current == 0

        ratio = current / previous

        # A result is considered stable when increasing precision changes
        # the measured error by less than roughly two decimal digits.
        return (
            mp.mpf("0.01")
            <= abs(ratio)
            <= mp.mpf("100")
        )

    @staticmethod
    def _determine_stability(
        levels: Sequence[PrecisionLevelResult],
    ) -> bool | None:
        """Determine whether the precision sweep has stabilized."""
        observed = [
            level.stable
            for level in levels
            if level.stable is not None
        ]

        if not observed:
            return None

        return all(
            observed
        )

    @staticmethod
    def _determine_status(
        levels: Sequence[PrecisionLevelResult],
    ) -> str:
        """Determine the aggregate precision verdict."""
        if not levels:
            return "inconclusive"

        failed = any(
            level.passed is False
            for level in levels
        )

        inconclusive = any(
            level.passed is None
            for level in levels
        )

        if failed:
            return "refuted"

        if inconclusive:
            return "inconclusive"

        return "numerically_verified"

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    @staticmethod
    def _format_mpf(
        value: mp.mpf,
    ) -> str:
        """Serialize an arbitrary-precision value without reducing it to float."""
        return mp.nstr(
            value,
            n=max(
                20,
                mp.mp.dps,
            ),
        )

    @classmethod
    def _format_value(
        cls,
        value: Any,
    ) -> str:
        """Serialize an evaluated arbitrary-precision value."""
        if isinstance(
            value,
            (mp.mpf, mp.mpc),
        ):
            return mp.nstr(
                value,
                n=max(
                    20,
                    mp.mp.dps,
                ),
            )

        return str(
            value
        )

    @staticmethod
    def _serialize_value(
        value: Any,
    ) -> Any:
        """Convert arbitrary-precision values to JSON-compatible strings."""
        if isinstance(
            value,
            (mp.mpf, mp.mpc),
        ):
            return mp.nstr(
                value,
                n=max(
                    20,
                    mp.mp.dps,
                ),
            )

        if isinstance(
            value,
            list,
        ):
            return [
                PrecisionVerifier._serialize_value(
                    item
                )
                for item in value
            ]

        if isinstance(
            value,
            tuple,
        ):
            return [
                PrecisionVerifier._serialize_value(
                    item
                )
                for item in value
            ]

        if isinstance(
            value,
            dict,
        ):
            return {
                str(key): PrecisionVerifier._serialize_value(
                    item
                )
                for key, item in value.items()
            }

        if isinstance(
            value,
            (str, int, float, bool),
        ) or value is None:
            return value

        return str(
            value
        )

    @staticmethod
    def _unique_strings(
        values: Sequence[str]
        | Any,
    ) -> list[str]:
        """Return strings while preserving insertion order."""
        result: list[str] = []
        seen: set[str] = set()

        for value in values:
            if value in seen:
                continue

            seen.add(
                value
            )
            result.append(
                value
            )

        return result

    @staticmethod
    def _finalize(
        result: PrecisionVerificationResult,
    ) -> dict[str, Any]:
        """Convert the internal result to the common Numerawis schema."""
        payload = result.to_dict()

        payload.update(
            {
                "result": (
                    "passed"
                    if result.status
                    == "numerically_verified"
                    else result.status
                ),
                "precision": result.requested_digits,
                "error_estimate": result.final_absolute_error,
                "assumptions": [],
                "verification": {
                    "precision": True,
                    "stable": result.stable,
                    "passed_levels": result.passed_levels,
                    "failed_levels": result.failed_levels,
                    "inconclusive_levels": (
                        result.inconclusive_levels
                    ),
                },
            }
        )

        return payload


# ----------------------------------------------------------------------
# Module-level convenience functions
# ----------------------------------------------------------------------


def verify_equality(
    left: PrecisionCallable,
    right: PrecisionCallable,
    *,
    points: Sequence[Sequence[Any]]
    | Sequence[Any]
    | None = None,
    digits: Sequence[int] | None = None,
    absolute_tolerance: str | mp.mpf = "1e-25",
    relative_tolerance: str | mp.mpf = "1e-20",
    claim: str | None = None,
) -> dict[str, Any]:
    """Verify callable equality using arbitrary precision."""
    return PrecisionVerifier().verify_equality(
        left,
        right,
        points=points,
        digits=digits,
        absolute_tolerance=absolute_tolerance,
        relative_tolerance=relative_tolerance,
        claim=claim,
    )


def compare_values(
    left: Any,
    right: Any,
    *,
    digits: Sequence[int] | None = None,
    absolute_tolerance: str | mp.mpf = "1e-25",
    relative_tolerance: str | mp.mpf = "1e-20",
    claim: str | None = None,
) -> dict[str, Any]:
    """Compare two values using arbitrary precision."""
    return PrecisionVerifier().compare_values(
        left,
        right,
        digits=digits,
        absolute_tolerance=absolute_tolerance,
        relative_tolerance=relative_tolerance,
        claim=claim,
    )


def sweep(
    function: PrecisionCallable,
    *,
    points: Sequence[Sequence[Any]]
    | Sequence[Any]
    | None = None,
    digits: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Run an arbitrary-precision sweep."""
    return PrecisionVerifier().sweep(
        function,
        points=points,
        digits=digits,
    )


__all__ = [
    "PrecisionCallable",
    "PrecisionLevelResult",
    "PrecisionVerificationResult",
    "PrecisionVerifier",
    "compare_values",
    "sweep",
    "verify_equality",
]
