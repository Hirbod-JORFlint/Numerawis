"""Numerical verification utilities for Numerawis.

This module provides independent numerical testing of mathematical claims.
It deliberately does not depend on the symbolic verification layer so that
numerical evidence remains an independent verification channel.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from numerawis.models.errors import ModelValidationError


NumericExpression = Callable[..., Any]
ScalarOrArray = float | np.ndarray


@dataclass(frozen=True)
class NumericalVerificationResult:
    """Structured result of a numerical verification operation.

    Parameters
    ----------
    status:
        Verification status.
    claim:
        Human-readable description of the tested claim.
    method:
        Numerical verification method.
    samples:
        Number of numerical test points used.
    passed:
        Number of samples satisfying the claim.
    failed:
        Number of samples violating the claim.
    inconclusive:
        Number of samples that could not be evaluated reliably.
    max_absolute_error:
        Maximum observed absolute discrepancy.
    max_relative_error:
        Maximum observed relative discrepancy.
    mean_absolute_error:
        Mean absolute discrepancy over valid samples.
    worst_case:
        Information about the worst observed sample.
    warnings:
        Diagnostics generated during verification.
    """

    status: str
    claim: str
    method: str
    samples: int
    passed: int
    failed: int
    inconclusive: int
    max_absolute_error: float | None
    max_relative_error: float | None
    mean_absolute_error: float | None
    worst_case: dict[str, Any] | None
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Convert the result to a JSON-compatible mapping."""
        return {
            "status": self.status,
            "claim": self.claim,
            "method": self.method,
            "samples": self.samples,
            "passed": self.passed,
            "failed": self.failed,
            "inconclusive": self.inconclusive,
            "max_absolute_error": self.max_absolute_error,
            "max_relative_error": self.max_relative_error,
            "mean_absolute_error": self.mean_absolute_error,
            "worst_case": self.worst_case,
            "warnings": self.warnings,
        }


class NumericalVerifier:
    """Perform independent numerical verification of mathematical claims.

    The verifier supports:

    * equality testing,
    * inequality testing,
    * callable-vs-callable comparison,
    * equation residual testing,
    * deterministic random sampling,
    * explicit test-point evaluation,
    * domain-aware sampling.

    Numerical verification is evidence-based rather than proof-based.
    Passing a finite sample does not establish a mathematical identity.
    """

    name = "numerical_verifier"

    def __init__(
        self,
        *,
        seed: int = 0,
    ) -> None:
        """Initialize the numerical verifier.

        Parameters
        ----------
        seed:
            Seed used for reproducible random sampling.
        """
        if not isinstance(seed, (int, np.integer)):
            raise ModelValidationError(
                "seed must be an integer."
            )

        self.seed = int(seed)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def verify_equality(
        self,
        left: NumericExpression,
        right: NumericExpression,
        *,
        points: Sequence[Sequence[float]] | np.ndarray | None = None,
        bounds: Sequence[tuple[float, float]] | None = None,
        samples: int = 1000,
        absolute_tolerance: float = 1e-10,
        relative_tolerance: float = 1e-8,
        claim: str | None = None,
        vectorized: bool = True,
    ) -> dict[str, Any]:
        """Numerically test whether two functions are equal.

        Parameters
        ----------
        left:
            Callable representing the left-hand side.
        right:
            Callable representing the right-hand side.
        points:
            Explicit test points. Shape should be ``(n_samples, n_variables)``.
        bounds:
            Variable bounds as ``[(lower, upper), ...]``. Used when
            ``points`` is not supplied.
        samples:
            Number of random test points when sampling is required.
        absolute_tolerance:
            Absolute error tolerance.
        relative_tolerance:
            Relative error tolerance.
        claim:
            Optional textual claim description.
        vectorized:
            Whether to attempt vectorized callable evaluation first.

        Returns
        -------
        dict
            Structured numerical verification result.
        """
        self._validate_tolerances(
            absolute_tolerance,
            relative_tolerance,
        )

        test_points = self._prepare_points(
            points=points,
            bounds=bounds,
            samples=samples,
        )

        result = self._compare_callables(
            left,
            right,
            test_points,
            absolute_tolerance=absolute_tolerance,
            relative_tolerance=relative_tolerance,
            vectorized=vectorized,
        )

        textual_claim = (
            claim
            if claim is not None
            else "left(x) = right(x)"
        )

        return self._finalize(
            result,
            claim=textual_claim,
            method="randomized_numerical_equality_testing",
        )

    def verify_inequality(
        self,
        expression: NumericExpression,
        *,
        relation: str,
        points: Sequence[Sequence[float]] | np.ndarray | None = None,
        bounds: Sequence[tuple[float, float]] | None = None,
        samples: int = 1000,
        tolerance: float = 1e-10,
        claim: str | None = None,
        vectorized: bool = True,
    ) -> dict[str, Any]:
        """Numerically test an inequality.

        Parameters
        ----------
        expression:
            Callable whose value is tested against zero.
        relation:
            One of ``">"``, ``">="``, ``"<"``, or ``"<="``.
        points:
            Explicit test points.
        bounds:
            Bounds for random sampling.
        samples:
            Number of random test points.
        tolerance:
            Numerical tolerance around zero.
        claim:
            Optional textual claim.
        vectorized:
            Whether to attempt vectorized evaluation.

        Returns
        -------
        dict
            Structured inequality verification result.
        """
        if relation not in {">", ">=", "<", "<="}:
            raise ModelValidationError(
                "relation must be one of '>', '>=', '<', or '<='."
            )

        if tolerance < 0 or not np.isfinite(tolerance):
            raise ModelValidationError(
                "tolerance must be a finite non-negative number."
            )

        test_points = self._prepare_points(
            points=points,
            bounds=bounds,
            samples=samples,
        )

        values, warnings = self._evaluate_callable(
            expression,
            test_points,
            vectorized=vectorized,
        )

        values = np.asarray(
            values,
            dtype=float,
        ).reshape(-1)

        valid = np.isfinite(values)

        passed_mask = np.zeros(
            values.shape,
            dtype=bool,
        )

        if relation == ">":
            passed_mask = values > tolerance
        elif relation == ">=":
            passed_mask = values >= -tolerance
        elif relation == "<":
            passed_mask = values < -tolerance
        elif relation == "<=":
            passed_mask = values <= tolerance

        passed_mask &= valid

        failed_mask = valid & ~passed_mask
        inconclusive_mask = ~valid

        failed_indices = np.flatnonzero(
            failed_mask
        )

        worst_case = None

        if failed_indices.size:
            magnitudes = np.abs(
                values[failed_indices]
            )
            index = int(
                failed_indices[
                    int(np.argmax(magnitudes))
                ]
            )

            worst_case = {
                "index": index,
                "point": test_points[index].tolist(),
                "value": float(values[index]),
            }

        passed = int(
            np.count_nonzero(
                passed_mask
            )
        )
        failed = int(
            np.count_nonzero(
                failed_mask
            )
        )
        inconclusive = int(
            np.count_nonzero(
                inconclusive_mask
            )
        )

        if failed > 0:
            status = "refuted"
        elif inconclusive > 0:
            status = "inconclusive"
        else:
            status = "numerically_verified"

        textual_claim = (
            claim
            if claim is not None
            else f"expression {relation} 0"
        )

        result = NumericalVerificationResult(
            status=status,
            claim=textual_claim,
            method="randomized_numerical_inequality_testing",
            samples=len(test_points),
            passed=passed,
            failed=failed,
            inconclusive=inconclusive,
            max_absolute_error=(
                float(
                    np.max(
                        np.abs(values)
                    )
                )
                if values.size and np.any(valid)
                else None
            ),
            max_relative_error=None,
            mean_absolute_error=(
                float(
                    np.mean(
                        np.abs(
                            values[valid]
                        )
                    )
                )
                if np.any(valid)
                else None
            ),
            worst_case=worst_case,
            warnings=warnings,
        )

        return self._finalize_result(
            result
        )

    def compare(
        self,
        left: NumericExpression,
        right: NumericExpression,
        *,
        points: Sequence[Sequence[float]] | np.ndarray,
        absolute_tolerance: float = 1e-10,
        relative_tolerance: float = 1e-8,
        vectorized: bool = True,
    ) -> dict[str, Any]:
        """Compare two numerical functions on explicit test points.

        Parameters
        ----------
        left:
            First callable.
        right:
            Second callable.
        points:
            Explicit points with shape ``(n_samples, n_variables)``.
        absolute_tolerance:
            Absolute comparison tolerance.
        relative_tolerance:
            Relative comparison tolerance.
        vectorized:
            Whether vectorized evaluation should be attempted.

        Returns
        -------
        dict
            Detailed comparison result.
        """
        self._validate_tolerances(
            absolute_tolerance,
            relative_tolerance,
        )

        test_points = self._coerce_points(
            points
        )

        result = self._compare_callables(
            left,
            right,
            test_points,
            absolute_tolerance=absolute_tolerance,
            relative_tolerance=relative_tolerance,
            vectorized=vectorized,
        )

        return self._finalize(
            result,
            claim="left(x) = right(x)",
            method="explicit_point_numerical_comparison",
        )

    def verify_residual(
        self,
        residual: NumericExpression,
        *,
        points: Sequence[Sequence[float]] | np.ndarray | None = None,
        bounds: Sequence[tuple[float, float]] | None = None,
        samples: int = 1000,
        absolute_tolerance: float = 1e-10,
        claim: str | None = None,
        vectorized: bool = True,
    ) -> dict[str, Any]:
        """Verify that a residual is numerically zero.

        Parameters
        ----------
        residual:
            Callable whose output should be zero.
        points:
            Explicit test points.
        bounds:
            Bounds for random sampling.
        samples:
            Number of samples.
        absolute_tolerance:
            Tolerance around zero.
        claim:
            Optional textual claim.
        vectorized:
            Whether vectorized evaluation should be attempted.

        Returns
        -------
        dict
            Structured residual verification result.
        """
        return self.verify_equality(
            residual,
            lambda *args: np.zeros(
                self._infer_sample_count(args)
            ),
            points=points,
            bounds=bounds,
            samples=samples,
            absolute_tolerance=absolute_tolerance,
            relative_tolerance=0.0,
            claim=claim or "residual(x) = 0",
            vectorized=vectorized,
        )

    def find_counterexample(
        self,
        predicate: NumericExpression,
        *,
        bounds: Sequence[tuple[float, float]],
        samples: int = 10_000,
        seed: int | None = None,
        vectorized: bool = True,
    ) -> dict[str, Any]:
        """Search for a point where a predicate is false.

        Parameters
        ----------
        predicate:
            Callable returning truth-like values.
        bounds:
            Sampling bounds for each variable.
        samples:
            Maximum number of random points to test.
        seed:
            Optional temporary seed overriding the verifier seed.
        vectorized:
            Whether vectorized evaluation should be attempted.

        Returns
        -------
        dict
            Counterexample search result.
        """
        test_points = self._prepare_points(
            points=None,
            bounds=bounds,
            samples=samples,
            seed=seed,
        )

        values, warnings = self._evaluate_callable(
            predicate,
            test_points,
            vectorized=vectorized,
        )

        array = np.asarray(
            values
        ).reshape(-1)

        valid = np.ones(
            array.shape,
            dtype=bool,
        )

        if np.issubdtype(
            array.dtype,
            np.number,
        ):
            valid = np.isfinite(
                array.astype(float)
            )

        for index, value in enumerate(array):
            if not valid[index]:
                continue

            try:
                satisfied = bool(
                    value
                )
            except (TypeError, ValueError):
                continue

            if not satisfied:
                return {
                    "status": "counterexample_found",
                    "method": "randomized_counterexample_search",
                    "samples_tested": index + 1,
                    "counterexample": {
                        "point": test_points[index].tolist(),
                        "value": self._serialize_value(
                            value
                        ),
                    },
                    "warnings": warnings,
                    "precision": "floating_point",
                    "error_estimate": None,
                    "assumptions": [],
                    "verification": {
                        "numerical": True,
                        "counterexample": True,
                    },
                }

        return {
            "status": "none_found",
            "method": "randomized_counterexample_search",
            "samples_tested": len(test_points),
            "counterexample": None,
            "warnings": warnings,
            "precision": "floating_point",
            "error_estimate": None,
            "assumptions": [],
            "verification": {
                "numerical": True,
                "counterexample": False,
            },
        }

    def sample_points(
        self,
        bounds: Sequence[tuple[float, float]],
        *,
        samples: int = 1000,
        seed: int | None = None,
    ) -> np.ndarray:
        """Generate reproducible uniformly distributed test points.

        Parameters
        ----------
        bounds:
            Lower and upper bound for each variable.
        samples:
            Number of points to generate.
        seed:
            Optional random seed.

        Returns
        -------
        numpy.ndarray
            Array with shape ``(samples, n_variables)``.
        """
        normalized_bounds = self._normalize_bounds(
            bounds
        )

        if samples < 1:
            raise ModelValidationError(
                "samples must be at least 1."
            )

        rng = np.random.default_rng(
            self.seed
            if seed is None
            else seed
        )

        lower = np.asarray(
            [item[0] for item in normalized_bounds],
            dtype=float,
        )
        upper = np.asarray(
            [item[1] for item in normalized_bounds],
            dtype=float,
        )

        return rng.uniform(
            lower,
            upper,
            size=(
                samples,
                len(normalized_bounds),
            ),
        )

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def _compare_callables(
        self,
        left: NumericExpression,
        right: NumericExpression,
        points: np.ndarray,
        *,
        absolute_tolerance: float,
        relative_tolerance: float,
        vectorized: bool,
    ) -> NumericalVerificationResult:
        """Evaluate and compare two callables."""
        left_values, left_warnings = self._evaluate_callable(
            left,
            points,
            vectorized=vectorized,
        )

        right_values, right_warnings = self._evaluate_callable(
            right,
            points,
            vectorized=vectorized,
        )

        warnings = [
            *left_warnings,
            *right_warnings,
        ]

        try:
            left_array = np.asarray(
                left_values,
                dtype=float,
            ).reshape(-1)
            right_array = np.asarray(
                right_values,
                dtype=float,
            ).reshape(-1)
        except (TypeError, ValueError) as exc:
            return NumericalVerificationResult(
                status="inconclusive",
                claim="left(x) = right(x)",
                method="numerical_comparison",
                samples=len(points),
                passed=0,
                failed=0,
                inconclusive=len(points),
                max_absolute_error=None,
                max_relative_error=None,
                mean_absolute_error=None,
                worst_case=None,
                warnings=[
                    *warnings,
                    f"Non-numeric callable output: {exc}",
                ],
            )

        if left_array.size != right_array.size:
            raise ModelValidationError(
                "The compared callables returned different numbers "
                "of values."
            )

        if left_array.size != len(points):
            if left_array.size == 1 and len(points) > 1:
                left_array = np.full(
                    len(points),
                    left_array.item(),
                    dtype=float,
                )

            if right_array.size == 1 and len(points) > 1:
                right_array = np.full(
                    len(points),
                    right_array.item(),
                    dtype=float,
                )

        if left_array.size != len(points):
            raise ModelValidationError(
                "Callable outputs must contain one value per test point."
            )

        finite = (
            np.isfinite(left_array)
            & np.isfinite(right_array)
        )

        absolute_error = np.abs(
            left_array - right_array
        )

        scale = np.maximum(
            np.maximum(
                np.abs(left_array),
                np.abs(right_array),
            ),
            np.finfo(float).tiny,
        )

        relative_error = (
            absolute_error / scale
        )

        passed_mask = finite & (
            (absolute_error <= absolute_tolerance)
            | (
                relative_error
                <= relative_tolerance
            )
        )

        failed_mask = finite & ~passed_mask
        inconclusive_mask = ~finite

        passed = int(
            np.count_nonzero(
                passed_mask
            )
        )
        failed = int(
            np.count_nonzero(
                failed_mask
            )
        )
        inconclusive = int(
            np.count_nonzero(
                inconclusive_mask
            )
        )

        valid_errors = absolute_error[
            finite
        ]
        valid_relative_errors = relative_error[
            finite
        ]

        worst_case = None

        if valid_errors.size:
            valid_indices = np.flatnonzero(
                finite
            )
            local_index = int(
                np.argmax(
                    valid_errors
                )
            )
            global_index = int(
                valid_indices[
                    local_index
                ]
            )

            worst_case = {
                "index": global_index,
                "point": points[
                    global_index
                ].tolist(),
                "left": float(
                    left_array[
                        global_index
                    ]
                ),
                "right": float(
                    right_array[
                        global_index
                    ]
                ),
                "absolute_error": float(
                    absolute_error[
                        global_index
                    ]
                ),
                "relative_error": float(
                    relative_error[
                        global_index
                    ]
                ),
            }

        if failed > 0:
            status = "refuted"
        elif inconclusive > 0:
            status = "inconclusive"
        else:
            status = "numerically_verified"

        return NumericalVerificationResult(
            status=status,
            claim="left(x) = right(x)",
            method="numerical_comparison",
            samples=len(points),
            passed=passed,
            failed=failed,
            inconclusive=inconclusive,
            max_absolute_error=(
                float(
                    np.max(
                        valid_errors
                    )
                )
                if valid_errors.size
                else None
            ),
            max_relative_error=(
                float(
                    np.max(
                        valid_relative_errors
                    )
                )
                if valid_relative_errors.size
                else None
            ),
            mean_absolute_error=(
                float(
                    np.mean(
                        valid_errors
                    )
                )
                if valid_errors.size
                else None
            ),
            worst_case=worst_case,
            warnings=warnings,
        )

    def _evaluate_callable(
        self,
        function: NumericExpression,
        points: np.ndarray,
        *,
        vectorized: bool,
    ) -> tuple[np.ndarray, list[str]]:
        """Evaluate a callable against all test points."""
        if not callable(function):
            raise ModelValidationError(
                "Numerical expressions must be callable."
            )

        warnings: list[str] = []

        if vectorized:
            try:
                values = function(
                    *[
                        points[:, index]
                        for index in range(
                            points.shape[1]
                        )
                    ]
                )

                array = np.asarray(
                    values
                )

                if array.size == len(points):
                    return array.reshape(-1), warnings

                if array.size == 1:
                    return np.full(
                        len(points),
                        array.item(),
                    ), warnings
            except Exception as exc:
                warnings.append(
                    "Vectorized evaluation failed; "
                    f"falling back to pointwise evaluation: {exc}"
                )

        values: list[Any] = []

        for point in points:
            try:
                value = function(
                    *point.tolist()
                )
            except Exception as exc:
                warnings.append(
                    f"Evaluation failed at point {point.tolist()}: {exc}"
                )
                value = np.nan

            values.append(
                value
            )

        try:
            return np.asarray(
                values
            ), warnings
        except ValueError:
            return np.asarray(
                [np.nan] * len(points)
            ), warnings

    # ------------------------------------------------------------------
    # Point generation and validation
    # ------------------------------------------------------------------

    def _prepare_points(
        self,
        *,
        points: Sequence[Sequence[float]] | np.ndarray | None,
        bounds: Sequence[tuple[float, float]] | None,
        samples: int,
        seed: int | None = None,
    ) -> np.ndarray:
        """Prepare explicit or randomly sampled test points."""
        if points is not None and bounds is not None:
            raise ModelValidationError(
                "Specify either points or bounds, not both."
            )

        if points is not None:
            return self._coerce_points(
                points
            )

        if bounds is None:
            raise ModelValidationError(
                "Either points or bounds must be supplied."
            )

        return self.sample_points(
            bounds,
            samples=samples,
            seed=seed,
        )

    @staticmethod
    def _coerce_points(
        points: Sequence[Sequence[float]] | np.ndarray,
    ) -> np.ndarray:
        """Validate and normalize explicit test points."""
        try:
            array = np.asarray(
                points,
                dtype=float,
            )
        except (TypeError, ValueError) as exc:
            raise ModelValidationError(
                "points must be a numeric array-like object."
            ) from exc

        if array.ndim == 1:
            array = array.reshape(
                -1,
                1,
            )

        if array.ndim != 2:
            raise ModelValidationError(
                "points must have shape (n_samples, n_variables)."
            )

        if array.shape[0] == 0:
            raise ModelValidationError(
                "At least one test point is required."
            )

        if not np.all(
            np.isfinite(array)
        ):
            raise ModelValidationError(
                "Test points must contain only finite values."
            )

        return array

    @staticmethod
    def _normalize_bounds(
        bounds: Sequence[tuple[float, float]],
    ) -> list[tuple[float, float]]:
        """Validate and normalize sampling bounds."""
        if not bounds:
            raise ModelValidationError(
                "At least one sampling bound is required."
            )

        normalized: list[tuple[float, float]] = []

        for bound in bounds:
            if len(bound) != 2:
                raise ModelValidationError(
                    "Each bound must contain exactly two values."
                )

            lower = float(
                bound[0]
            )
            upper = float(
                bound[1]
            )

            if not (
                np.isfinite(lower)
                and np.isfinite(upper)
            ):
                raise ModelValidationError(
                    "Sampling bounds must be finite."
                )

            if lower > upper:
                raise ModelValidationError(
                    "Each lower bound must not exceed its upper bound."
                )

            normalized.append(
                (lower, upper)
            )

        return normalized

    @staticmethod
    def _validate_tolerances(
        absolute_tolerance: float,
        relative_tolerance: float,
    ) -> None:
        """Validate numerical tolerances."""
        for name, value in (
            (
                "absolute_tolerance",
                absolute_tolerance,
            ),
            (
                "relative_tolerance",
                relative_tolerance,
            ),
        ):
            if value < 0 or not np.isfinite(value):
                raise ModelValidationError(
                    f"{name} must be a finite non-negative number."
                )

    # ------------------------------------------------------------------
    # Result construction
    # ------------------------------------------------------------------

    def _finalize(
        self,
        result: NumericalVerificationResult,
        *,
        claim: str,
        method: str,
    ) -> dict[str, Any]:
        """Finalize a numerical verification result."""
        updated = NumericalVerificationResult(
            status=result.status,
            claim=claim,
            method=method,
            samples=result.samples,
            passed=result.passed,
            failed=result.failed,
            inconclusive=result.inconclusive,
            max_absolute_error=result.max_absolute_error,
            max_relative_error=result.max_relative_error,
            mean_absolute_error=result.mean_absolute_error,
            worst_case=result.worst_case,
            warnings=result.warnings,
        )

        return self._finalize_result(
            updated
        )

    @staticmethod
    def _finalize_result(
        result: NumericalVerificationResult,
    ) -> dict[str, Any]:
        """Convert the internal result into the common Numerawis schema."""
        payload = result.to_dict()

        payload.update(
            {
                "result": (
                    "passed"
                    if result.status
                    == "numerically_verified"
                    else result.status
                ),
                "precision": "floating_point",
                "error_estimate": (
                    result.max_absolute_error
                ),
                "assumptions": [],
                "verification": {
                    "numerical": (
                        result.status
                        in {
                            "numerically_verified",
                            "refuted",
                        }
                    ),
                    "samples_tested": result.samples,
                    "samples_passed": result.passed,
                    "samples_failed": result.failed,
                },
            }
        )

        return payload

    @staticmethod
    def _infer_sample_count(
        args: Sequence[Any],
    ) -> int:
        """Infer the number of samples passed to a generated zero function."""
        if not args:
            return 1

        first = np.asarray(
            args[0]
        )

        if first.ndim == 0:
            return 1

        return int(
            first.shape[0]
        )

    @staticmethod
    def _serialize_value(
        value: Any,
    ) -> Any:
        """Serialize common numerical values."""
        if isinstance(
            value,
            np.ndarray,
        ):
            return value.tolist()

        if isinstance(
            value,
            np.generic,
        ):
            return value.item()

        if isinstance(
            value,
            (str, int, float, bool),
        ) or value is None:
            return value

        return str(value)


# ----------------------------------------------------------------------
# Module-level convenience functions
# ----------------------------------------------------------------------


def verify_equality(
    left: NumericExpression,
    right: NumericExpression,
    *,
    points: Sequence[Sequence[float]] | np.ndarray | None = None,
    bounds: Sequence[tuple[float, float]] | None = None,
    samples: int = 1000,
    absolute_tolerance: float = 1e-10,
    relative_tolerance: float = 1e-8,
    claim: str | None = None,
    seed: int = 0,
    vectorized: bool = True,
) -> dict[str, Any]:
    """Numerically verify equality of two callables."""
    return NumericalVerifier(
        seed=seed
    ).verify_equality(
        left,
        right,
        points=points,
        bounds=bounds,
        samples=samples,
        absolute_tolerance=absolute_tolerance,
        relative_tolerance=relative_tolerance,
        claim=claim,
        vectorized=vectorized,
    )


def verify_inequality(
    expression: NumericExpression,
    *,
    relation: str,
    points: Sequence[Sequence[float]] | np.ndarray | None = None,
    bounds: Sequence[tuple[float, float]] | None = None,
    samples: int = 1000,
    tolerance: float = 1e-10,
    claim: str | None = None,
    seed: int = 0,
    vectorized: bool = True,
) -> dict[str, Any]:
    """Numerically verify an inequality."""
    return NumericalVerifier(
        seed=seed
    ).verify_inequality(
        expression,
        relation=relation,
        points=points,
        bounds=bounds,
        samples=samples,
        tolerance=tolerance,
        claim=claim,
        vectorized=vectorized,
    )


def compare(
    left: NumericExpression,
    right: NumericExpression,
    *,
    points: Sequence[Sequence[float]] | np.ndarray,
    absolute_tolerance: float = 1e-10,
    relative_tolerance: float = 1e-8,
    seed: int = 0,
    vectorized: bool = True,
) -> dict[str, Any]:
    """Compare two callables at explicit numerical points."""
    return NumericalVerifier(
        seed=seed
    ).compare(
        left,
        right,
        points=points,
        absolute_tolerance=absolute_tolerance,
        relative_tolerance=relative_tolerance,
        vectorized=vectorized,
    )


def verify_residual(
    residual: NumericExpression,
    *,
    points: Sequence[Sequence[float]] | np.ndarray | None = None,
    bounds: Sequence[tuple[float, float]] | None = None,
    samples: int = 1000,
    absolute_tolerance: float = 1e-10,
    claim: str | None = None,
    seed: int = 0,
    vectorized: bool = True,
) -> dict[str, Any]:
    """Numerically verify that a residual is zero."""
    return NumericalVerifier(
        seed=seed
    ).verify_residual(
        residual,
        points=points,
        bounds=bounds,
        samples=samples,
        absolute_tolerance=absolute_tolerance,
        claim=claim,
        vectorized=vectorized,
    )


def find_counterexample(
    predicate: NumericExpression,
    *,
    bounds: Sequence[tuple[float, float]],
    samples: int = 10_000,
    seed: int = 0,
    vectorized: bool = True,
) -> dict[str, Any]:
    """Search numerically for a counterexample."""
    return NumericalVerifier(
        seed=seed
    ).find_counterexample(
        predicate,
        bounds=bounds,
        samples=samples,
        seed=seed,
        vectorized=vectorized,
    )


__all__ = [
    "NumericalExpression",
    "NumericalVerificationResult",
    "NumericalVerifier",
    "compare",
    "find_counterexample",
    "verify_equality",
    "verify_inequality",
    "verify_residual",
]
