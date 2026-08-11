"""Canonical models for mathematical verification.

This module defines backend-independent data models for representing the
evidence and final verdict produced by Numerawis verification workflows.

Verification is intentionally modeled separately from ordinary computation.
A computation answers a mathematical question; verification evaluates a
claim, derivation, equation, algorithm, or result using one or more
independent computational approaches.

The verification pipeline may combine:

* symbolic simplification,
* numerical testing,
* arbitrary-precision evaluation,
* counterexample search,
* formal constraint checking,
* consistency checks,
* and alternative computational formulations.

The models in this module do not depend on any particular verification
backend.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class VerificationStatus(str, Enum):
    """Final status of a verification attempt."""

    VERIFIED = "verified"
    REFUTED = "refuted"
    INCONCLUSIVE = "inconclusive"
    NUMERICALLY_VERIFIED = "numerically_verified"


class CheckStatus(str, Enum):
    """Status of an individual verification check."""

    PASSED = "passed"
    FAILED = "failed"
    INCONCLUSIVE = "inconclusive"
    NOT_RUN = "not_run"
    ERROR = "error"


@dataclass(frozen=True)
class SymbolicCheck:
    """Evidence produced by symbolic verification.

    Parameters
    ----------
    status:
        Outcome of the symbolic check.
    method:
        Symbolic method used, such as simplification or exact solving.
    expression:
        Optional symbolic residual or transformed expression.
    details:
        Additional symbolic diagnostics.
    """

    status: CheckStatus
    method: str | None = None
    expression: str | None = None
    details: Mapping[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        """Normalize symbolic-check metadata."""
        object.__setattr__(
            self,
            "status",
            _coerce_enum(
                self.status,
                CheckStatus,
                "symbolic check status",
            ),
        )

        object.__setattr__(
            self,
            "method",
            _normalize_optional_string(
                self.method,
                "method",
            ),
        )

        object.__setattr__(
            self,
            "expression",
            _normalize_optional_string(
                self.expression,
                "expression",
            ),
        )

        object.__setattr__(
            self,
            "details",
            dict(
                self.details
            ),
        )

    @property
    def passed(self) -> bool:
        """Return whether the symbolic check passed."""
        return self.status is CheckStatus.PASSED

    def to_dict(self) -> dict[str, Any]:
        """Return a serializable representation."""
        result: dict[str, Any] = {
            "status": self.status.value,
        }

        if self.method is not None:
            result["method"] = self.method

        if self.expression is not None:
            result["expression"] = self.expression

        if self.details:
            result["details"] = dict(
                self.details
            )

        return result


@dataclass(frozen=True)
class NumericalCheck:
    """Evidence produced by randomized or deterministic numerical testing.

    Parameters
    ----------
    status:
        Outcome of numerical testing.
    samples:
        Number of numerical test cases evaluated.
    passed:
        Number of tests that passed.
    failed:
        Number of tests that failed.
    max_error:
        Largest observed absolute or configured error measure.
    tolerance:
        Numerical tolerance used for comparison.
    method:
        Sampling or numerical evaluation method.
    details:
        Additional numerical diagnostics.
    """

    status: CheckStatus
    samples: int = 0
    passed: int = 0
    failed: int = 0
    max_error: float | None = None
    tolerance: float | None = None
    method: str | None = None
    details: Mapping[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        """Validate numerical-check metadata."""
        object.__setattr__(
            self,
            "status",
            _coerce_enum(
                self.status,
                CheckStatus,
                "numerical check status",
            ),
        )

        _validate_nonnegative_integer(
            self.samples,
            "samples",
        )
        _validate_nonnegative_integer(
            self.passed,
            "passed",
        )
        _validate_nonnegative_integer(
            self.failed,
            "failed",
        )

        if (
            self.passed + self.failed
            > self.samples
        ):
            raise ValueError(
                "passed + failed cannot exceed samples."
            )

        if self.max_error is not None:
            _validate_nonnegative_finite(
                self.max_error,
                "max_error",
            )

        if self.tolerance is not None:
            _validate_nonnegative_finite(
                self.tolerance,
                "tolerance",
            )

        object.__setattr__(
            self,
            "method",
            _normalize_optional_string(
                self.method,
                "method",
            ),
        )

        object.__setattr__(
            self,
            "details",
            dict(
                self.details
            ),
        )

    @property
    def all_passed(self) -> bool:
        """Return whether every executed numerical sample passed."""
        return (
            self.samples > 0
            and self.failed == 0
            and self.passed == self.samples
        )

    @property
    def pass_rate(self) -> float | None:
        """Return the numerical pass rate."""
        if self.samples == 0:
            return None

        return self.passed / self.samples

    def to_dict(self) -> dict[str, Any]:
        """Return a serializable representation."""
        result: dict[str, Any] = {
            "status": self.status.value,
            "samples": self.samples,
            "passed": self.passed,
            "failed": self.failed,
        }

        if self.max_error is not None:
            result["max_error"] = self.max_error

        if self.tolerance is not None:
            result["tolerance"] = self.tolerance

        if self.method is not None:
            result["method"] = self.method

        if self.details:
            result["details"] = dict(
                self.details
            )

        return result


@dataclass(frozen=True)
class PrecisionCheck:
    """Evidence produced by an arbitrary-precision comparison.

    Parameters
    ----------
    status:
        Outcome of the precision check.
    digits:
        Number of decimal digits used in the high-precision calculation.
    passed:
        Whether the precision comparison passed.
    error:
        Observed discrepancy between precision levels.
    tolerance:
        Maximum acceptable discrepancy.
    details:
        Additional precision diagnostics.
    """

    status: CheckStatus
    digits: int | None = None
    passed: bool | None = None
    error: float | None = None
    tolerance: float | None = None
    details: Mapping[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        """Validate precision-check metadata."""
        object.__setattr__(
            self,
            "status",
            _coerce_enum(
                self.status,
                CheckStatus,
                "precision check status",
            ),
        )

        if self.digits is not None:
            if not isinstance(
                self.digits,
                int,
            ):
                raise TypeError(
                    "digits must be an integer or None."
                )

            if self.digits < 1:
                raise ValueError(
                    "digits must be at least 1."
                )

        if self.error is not None:
            _validate_nonnegative_finite(
                self.error,
                "error",
            )

        if self.tolerance is not None:
            _validate_nonnegative_finite(
                self.tolerance,
                "tolerance",
            )

        object.__setattr__(
            self,
            "details",
            dict(
                self.details
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a serializable representation."""
        result: dict[str, Any] = {
            "status": self.status.value,
        }

        if self.digits is not None:
            result["digits"] = self.digits

        if self.passed is not None:
            result["passed"] = self.passed

        if self.error is not None:
            result["error"] = self.error

        if self.tolerance is not None:
            result["tolerance"] = self.tolerance

        if self.details:
            result["details"] = dict(
                self.details
            )

        return result


@dataclass(frozen=True)
class Counterexample:
    """A concrete counterexample discovered during verification.

    Parameters
    ----------
    values:
        Variable assignments producing the contradiction.
    expected:
        Expected mathematical value or predicate result.
    observed:
        Observed value or predicate result.
    error:
        Optional numerical discrepancy.
    details:
        Additional counterexample information.
    """

    values: Mapping[str, Any]
    expected: Any = None
    observed: Any = None
    error: float | None = None
    details: Mapping[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        """Validate counterexample metadata."""
        normalized_values = dict(
            self.values
        )

        if not normalized_values:
            raise ValueError(
                "A counterexample must contain at least one variable value."
            )

        object.__setattr__(
            self,
            "values",
            normalized_values,
        )

        if self.error is not None:
            _validate_nonnegative_finite(
                self.error,
                "error",
            )

        object.__setattr__(
            self,
            "details",
            dict(
                self.details
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a serializable representation."""
        result: dict[str, Any] = {
            "values": dict(
                self.values
            ),
        }

        if self.expected is not None:
            result["expected"] = self.expected

        if self.observed is not None:
            result["observed"] = self.observed

        if self.error is not None:
            result["error"] = self.error

        if self.details:
            result["details"] = dict(
                self.details
            )

        return result


@dataclass(frozen=True)
class CounterexampleCheck:
    """Evidence produced by a counterexample-search procedure.

    Parameters
    ----------
    status:
        Outcome of the search.
    samples:
        Number of candidate points or states examined.
    counterexamples:
        Counterexamples found during the search.
    method:
        Search strategy used.
    details:
        Additional search diagnostics.
    """

    status: CheckStatus
    samples: int = 0
    counterexamples: tuple[
        Counterexample,
        ...,
    ] = ()
    method: str | None = None
    details: Mapping[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        """Validate counterexample-check metadata."""
        object.__setattr__(
            self,
            "status",
            _coerce_enum(
                self.status,
                CheckStatus,
                "counterexample check status",
            ),
        )

        _validate_nonnegative_integer(
            self.samples,
            "samples",
        )

        normalized: list[
            Counterexample
        ] = []

        for counterexample in self.counterexamples:
            if not isinstance(
                counterexample,
                Counterexample,
            ):
                raise TypeError(
                    "counterexamples must contain Counterexample objects."
                )

            normalized.append(
                counterexample
            )

        object.__setattr__(
            self,
            "counterexamples",
            tuple(
                normalized
            ),
        )

        object.__setattr__(
            self,
            "method",
            _normalize_optional_string(
                self.method,
                "method",
            ),
        )

        object.__setattr__(
            self,
            "details",
            dict(
                self.details
            ),
        )

    @property
    def found_counterexample(self) -> bool:
        """Return whether at least one counterexample was found."""
        return bool(
            self.counterexamples
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a serializable representation."""
        result: dict[str, Any] = {
            "status": self.status.value,
            "samples": self.samples,
            "counterexamples": [
                counterexample.to_dict()
                for counterexample in self.counterexamples
            ],
        }

        if self.method is not None:
            result["method"] = self.method

        if self.details:
            result["details"] = dict(
                self.details
            )

        return result


@dataclass(frozen=True)
class VerificationEvidence:
    """Collection of evidence from independent verification methods.

    Parameters
    ----------
    symbolic:
        Symbolic verification evidence.
    numerical:
        Numerical verification evidence.
    precision:
        High-precision verification evidence.
    counterexample_search:
        Counterexample-search evidence.
    formal:
        Optional formal-solver evidence.
    consistency:
        Optional consistency-check evidence.
    methods:
        Names of the verification methods that were used.
    """

    symbolic: SymbolicCheck | None = None
    numerical: NumericalCheck | None = None
    precision: PrecisionCheck | None = None
    counterexample_search: CounterexampleCheck | None = None
    formal: CheckStatus | str | None = None
    consistency: CheckStatus | str | None = None
    methods: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate verification evidence."""
        for field_name, value, expected_type in (
            (
                "symbolic",
                self.symbolic,
                SymbolicCheck,
            ),
            (
                "numerical",
                self.numerical,
                NumericalCheck,
            ),
            (
                "precision",
                self.precision,
                PrecisionCheck,
            ),
            (
                "counterexample_search",
                self.counterexample_search,
                CounterexampleCheck,
            ),
        ):
            if value is not None and not isinstance(
                value,
                expected_type,
            ):
                raise TypeError(
                    f"{field_name} has an invalid type."
                )

        if self.formal is not None:
            object.__setattr__(
                self,
                "formal",
                _coerce_enum(
                    self.formal,
                    CheckStatus,
                    "formal check status",
                ),
            )

        if self.consistency is not None:
            object.__setattr__(
                self,
                "consistency",
                _coerce_enum(
                    self.consistency,
                    CheckStatus,
                    "consistency check status",
                ),
            )

        normalized_methods = _normalize_strings(
            self.methods,
            "methods",
        )

        object.__setattr__(
            self,
            "methods",
            normalized_methods,
        )

    @property
    def checks_run(self) -> int:
        """Return the number of verification channels that were executed."""
        checks = (
            self.symbolic,
            self.numerical,
            self.precision,
            self.counterexample_search,
            self.formal,
            self.consistency,
        )

        return sum(
            check is not None
            for check in checks
        )

    @property
    def passed_checks(self) -> int:
        """Return the number of explicitly passed checks."""
        statuses: list[
            CheckStatus
        ] = []

        if self.symbolic is not None:
            statuses.append(
                self.symbolic.status
            )

        if self.numerical is not None:
            statuses.append(
                self.numerical.status
            )

        if self.precision is not None:
            statuses.append(
                self.precision.status
            )

        if self.counterexample_search is not None:
            statuses.append(
                self.counterexample_search.status
            )

        if self.formal is not None:
            statuses.append(
                self.formal
            )

        if self.consistency is not None:
            statuses.append(
                self.consistency
            )

        return sum(
            status is CheckStatus.PASSED
            for status in statuses
        )

    @property
    def failed_checks(self) -> int:
        """Return the number of explicitly failed checks."""
        statuses: list[
            CheckStatus
        ] = []

        if self.symbolic is not None:
            statuses.append(
                self.symbolic.status
            )

        if self.numerical is not None:
            statuses.append(
                self.numerical.status
            )

        if self.precision is not None:
            statuses.append(
                self.precision.status
            )

        if self.counterexample_search is not None:
            statuses.append(
                self.counterexample_search.status
            )

        if self.formal is not None:
            statuses.append(
                self.formal
            )

        if self.consistency is not None:
            statuses.append(
                self.consistency
            )

        return sum(
            status is CheckStatus.FAILED
            for status in statuses
        )

    @property
    def has_counterexample(self) -> bool:
        """Return whether any discovered counterexample exists."""
        return (
            self.counterexample_search is not None
            and self.counterexample_search.found_counterexample
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a serializable representation."""
        result: dict[str, Any] = {}

        if self.symbolic is not None:
            result["symbolic"] = (
                self.symbolic.to_dict()
            )

        if self.numerical is not None:
            result["numerical"] = (
                self.numerical.to_dict()
            )

        if self.precision is not None:
            result["precision"] = (
                self.precision.to_dict()
            )

        if self.counterexample_search is not None:
            result["counterexample_search"] = (
                self.counterexample_search.to_dict()
            )

        if self.formal is not None:
            result["formal"] = self.formal.value

        if self.consistency is not None:
            result["consistency"] = (
                self.consistency.value
            )

        if self.methods:
            result["methods"] = list(
                self.methods
            )

        return result


@dataclass(frozen=True)
class VerificationResult:
    """Complete result of a mathematical verification workflow.

    Parameters
    ----------
    status:
        Final verification verdict.
    claim:
        Original mathematical claim.
    evidence:
        Independent computational evidence.
    confidence:
        Optional confidence score in the interval ``[0, 1]``.
    explanation:
        Human-readable explanation of the verdict.
    warnings:
        Non-fatal limitations or warnings.
    metadata:
        Additional structured information.

    Notes
    -----
    ``NUMERICALLY_VERIFIED`` is intentionally distinct from
    ``VERIFIED``. Numerical testing can provide strong empirical evidence
    without constituting an exact symbolic or formal proof.

    A claim can therefore be numerically verified while remaining
    mathematically unproved.
    """

    status: VerificationStatus
    claim: str
    evidence: VerificationEvidence
    confidence: float | None = None
    explanation: str | None = None
    warnings: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        """Validate the complete verification result."""
        object.__setattr__(
            self,
            "status",
            _coerce_enum(
                self.status,
                VerificationStatus,
                "verification status",
            ),
        )

        if not isinstance(
            self.claim,
            str,
        ):
            raise TypeError(
                "claim must be a string."
            )

        normalized_claim = self.claim.strip()

        if not normalized_claim:
            raise ValueError(
                "claim must not be empty."
            )

        object.__setattr__(
            self,
            "claim",
            normalized_claim,
        )

        if not isinstance(
            self.evidence,
            VerificationEvidence,
        ):
            raise TypeError(
                "evidence must be a VerificationEvidence object."
            )

        if self.confidence is not None:
            if not isinstance(
                self.confidence,
                (int, float),
            ):
                raise TypeError(
                    "confidence must be numeric or None."
                )

            if not 0.0 <= float(
                self.confidence
            ) <= 1.0:
                raise ValueError(
                    "confidence must lie in [0, 1]."
                )

            object.__setattr__(
                self,
                "confidence",
                float(
                    self.confidence
                ),
            )

        object.__setattr__(
            self,
            "explanation",
            _normalize_optional_string(
                self.explanation,
                "explanation",
            ),
        )

        object.__setattr__(
            self,
            "warnings",
            _normalize_strings(
                self.warnings,
                "warnings",
            ),
        )

        object.__setattr__(
            self,
            "metadata",
            dict(
                self.metadata
            ),
        )

    @property
    def is_verified(self) -> bool:
        """Return whether the claim has an exact verification verdict."""
        return self.status is VerificationStatus.VERIFIED

    @property
    def is_refuted(self) -> bool:
        """Return whether the claim has been refuted."""
        return self.status is VerificationStatus.REFUTED

    @property
    def is_inconclusive(self) -> bool:
        """Return whether verification was inconclusive."""
        return self.status is VerificationStatus.INCONCLUSIVE

    @property
    def is_numerically_verified(self) -> bool:
        """Return whether the claim passed numerical verification."""
        return self.status is VerificationStatus.NUMERICALLY_VERIFIED

    @property
    def has_counterexample(self) -> bool:
        """Return whether verification found a counterexample."""
        return self.evidence.has_counterexample

    @property
    def methods(self) -> tuple[str, ...]:
        """Return the methods used during verification."""
        return self.evidence.methods

    def to_dict(self) -> dict[str, Any]:
        """Return the structured JSON-oriented representation."""
        result: dict[str, Any] = {
            "status": self.status.value,
            "claim": self.claim,
            "evidence": self.evidence.to_dict(),
            "methods": list(
                self.methods
            ),
            "warnings": list(
                self.warnings
            ),
        }

        if self.confidence is not None:
            result["confidence"] = self.confidence

        if self.explanation is not None:
            result["explanation"] = self.explanation

        if self.metadata:
            result["metadata"] = dict(
                self.metadata
            )

        return result

    def model_dump(self) -> dict[str, Any]:
        """Return a model-dump-compatible representation."""
        return self.to_dict()


def verified_result(
    claim: str,
    evidence: VerificationEvidence,
    *,
    confidence: float | None = None,
    explanation: str | None = None,
    warnings: Sequence[str] = (),
    metadata: Mapping[str, Any] | None = None,
) -> VerificationResult:
    """Construct a verified result.

    Parameters
    ----------
    claim:
        Mathematical claim being verified.
    evidence:
        Independent verification evidence.
    confidence:
        Optional confidence score.
    explanation:
        Optional explanation.
    warnings:
        Verification limitations or warnings.
    metadata:
        Additional metadata.

    Returns
    -------
    VerificationResult
        Result with ``verified`` status.
    """
    return VerificationResult(
        status=VerificationStatus.VERIFIED,
        claim=claim,
        evidence=evidence,
        confidence=confidence,
        explanation=explanation,
        warnings=tuple(
            warnings
        ),
        metadata=(
            {}
            if metadata is None
            else metadata
        ),
    )


def refuted_result(
    claim: str,
    evidence: VerificationEvidence,
    *,
    confidence: float | None = None,
    explanation: str | None = None,
    warnings: Sequence[str] = (),
    metadata: Mapping[str, Any] | None = None,
) -> VerificationResult:
    """Construct a refuted result."""
    return VerificationResult(
        status=VerificationStatus.REFUTED,
        claim=claim,
        evidence=evidence,
        confidence=confidence,
        explanation=explanation,
        warnings=tuple(
            warnings
        ),
        metadata=(
            {}
            if metadata is None
            else metadata
        ),
    )


def inconclusive_result(
    claim: str,
    evidence: VerificationEvidence,
    *,
    confidence: float | None = None,
    explanation: str | None = None,
    warnings: Sequence[str] = (),
    metadata: Mapping[str, Any] | None = None,
) -> VerificationResult:
    """Construct an inconclusive result."""
    return VerificationResult(
        status=VerificationStatus.INCONCLUSIVE,
        claim=claim,
        evidence=evidence,
        confidence=confidence,
        explanation=explanation,
        warnings=tuple(
            warnings
        ),
        metadata=(
            {}
            if metadata is None
            else metadata
        ),
    )


def numerically_verified_result(
    claim: str,
    evidence: VerificationEvidence,
    *,
    confidence: float | None = None,
    explanation: str | None = None,
    warnings: Sequence[str] = (),
    metadata: Mapping[str, Any] | None = None,
) -> VerificationResult:
    """Construct a numerically verified result.

    This verdict indicates that the available numerical evidence supports the
    claim but does not assert an exact mathematical proof.
    """
    return VerificationResult(
        status=VerificationStatus.NUMERICALLY_VERIFIED,
        claim=claim,
        evidence=evidence,
        confidence=confidence,
        explanation=explanation,
        warnings=tuple(
            warnings
        ),
        metadata=(
            {}
            if metadata is None
            else metadata
        ),
    )


def _coerce_enum(
    value: Any,
    enum_type: type[Enum],
    field_name: str,
) -> Enum:
    """Convert a value to the requested string enum."""
    if isinstance(
        value,
        enum_type,
    ):
        return value

    try:
        return enum_type(
            value
        )
    except (
        TypeError,
        ValueError,
    ) as exc:
        raise ValueError(
            f"Invalid {field_name}: {value!r}."
        ) from exc


def _normalize_optional_string(
    value: str | None,
    field_name: str,
) -> str | None:
    """Normalize an optional string."""
    if value is None:
        return None

    if not isinstance(
        value,
        str,
    ):
        raise TypeError(
            f"{field_name} must be a string or None."
        )

    normalized = value.strip()

    if not normalized:
        raise ValueError(
            f"{field_name} must not be empty."
        )

    return normalized


def _normalize_strings(
    values: Sequence[str],
    field_name: str,
) -> tuple[str, ...]:
    """Normalize a sequence of strings."""
    normalized: list[str] = []

    for value in values:
        if not isinstance(
            value,
            str,
        ):
            raise TypeError(
                f"{field_name} must contain only strings."
            )

        item = value.strip()

        if not item:
            raise ValueError(
                f"{field_name} must not contain empty strings."
            )

        normalized.append(
            item
        )

    return tuple(
        normalized
    )


def _validate_nonnegative_integer(
    value: int,
    field_name: str,
) -> None:
    """Validate a non-negative integer."""
    if not isinstance(
        value,
        int,
    ):
        raise TypeError(
            f"{field_name} must be an integer."
        )

    if value < 0:
        raise ValueError(
            f"{field_name} must be non-negative."
        )


def _validate_nonnegative_finite(
    value: float,
    field_name: str,
) -> None:
    """Validate a finite non-negative numeric value."""
    if not isinstance(
        value,
        (int, float),
    ):
        raise TypeError(
            f"{field_name} must be numeric."
        )

    numeric = float(
        value
    )

    if numeric < 0.0:
        raise ValueError(
            f"{field_name} must be non-negative."
        )

    if numeric != numeric:
        raise ValueError(
            f"{field_name} must be finite."
        )

    if numeric == float(
        "inf"
    ):
        raise ValueError(
            f"{field_name} must be finite."
        )


__all__ = [
    "CheckStatus",
    "Counterexample",
    "CounterexampleCheck",
    "NumericalCheck",
    "PrecisionCheck",
    "SymbolicCheck",
    "VerificationEvidence",
    "VerificationResult",
    "VerificationStatus",
    "inconclusive_result",
    "numerically_verified_result",
    "refuted_result",
    "verified_result",
]
