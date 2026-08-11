"""Structured result models for Numerawis mathematical operations.

The result layer provides a backend-independent representation of computation
outcomes. Mathematical tools use these models to communicate not only the
computed value but also how it was obtained, its precision, estimated error,
assumptions, warnings, and available verification evidence.

The models intentionally do not depend on a particular mathematical engine.
This keeps the result protocol stable when SymPy, NumPy, SciPy, mpmath, Z3,
or another backend is used.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ResultStatus(str, Enum):
    """Status of a mathematical computation."""

    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"
    INCONCLUSIVE = "inconclusive"


class Precision(str, Enum):
    """Precision classification for a computation result."""

    EXACT = "exact"
    SYMBOLIC = "symbolic"
    FLOAT64 = "float64"
    FLOAT32 = "float32"
    ARBITRARY = "arbitrary"
    APPROXIMATE = "approximate"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class VerificationSummary:
    """Compact verification metadata attached to a computation result.

    Parameters
    ----------
    symbolic:
        Whether an independent symbolic verification succeeded.
    numerical:
        Whether an independent numerical verification succeeded.
    precision:
        Whether an independent precision check succeeded.
    counterexample_search:
        Whether a counterexample search was performed and passed.
    status:
        Optional overall verification status.
    details:
        Additional verification-specific information.

    Notes
    -----
    This model deliberately remains lightweight. The full verification
    pipeline has its own model in ``models.verification`` and can attach
    richer evidence there.
    """

    symbolic: bool | None = None
    numerical: bool | None = None
    precision: bool | None = None
    counterexample_search: bool | None = None
    status: str | None = None
    details: Mapping[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        """Validate verification metadata."""
        if self.status is not None:
            if not isinstance(
                self.status,
                str,
            ):
                raise TypeError(
                    "Verification status must be a string or None."
                )

            if not self.status.strip():
                raise ValueError(
                    "Verification status must not be empty."
                )

        normalized_details = dict(
            self.details
        )

        object.__setattr__(
            self,
            "details",
            normalized_details,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation."""
        result: dict[str, Any] = {
            "symbolic": self.symbolic,
            "numerical": self.numerical,
            "precision": self.precision,
            "counterexample_search": self.counterexample_search,
        }

        if self.status is not None:
            result["status"] = self.status

        if self.details:
            result["details"] = dict(
                self.details
            )

        return result


@dataclass(frozen=True)
class ComputationResult:
    """Canonical structured result returned by a Numerawis tool.

    Parameters
    ----------
    status:
        Outcome of the computation.
    result:
        Primary mathematical result. This may be a scalar, symbolic object,
        collection, mapping, or another structured value.
    method:
        Backend or mathematical method used to obtain the result.
    precision:
        Precision classification of the returned result.
    error_estimate:
        Estimated numerical or methodological error, when applicable.
    assumptions:
        Assumptions under which the result is valid.
    warnings:
        Non-fatal warnings associated with the computation.
    verification:
        Optional verification evidence.
    metadata:
        Additional structured metadata specific to the operation.

    Notes
    -----
    ``ComputationResult`` is deliberately permissive about the type of
    ``result``. Mathematical operations have fundamentally different result
    structures: equation solving can return solution sets, eigenvalue
    computation can return arrays, integration can return symbolic objects,
    and optimization can return a collection of parameters and diagnostics.

    The serialization boundary should therefore be responsible for converting
    backend-specific objects into transport-safe representations.
    """

    status: ResultStatus
    result: Any = None
    method: str | None = None
    precision: Precision = Precision.UNKNOWN
    error_estimate: Any = None
    assumptions: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    verification: VerificationSummary | Mapping[str, Any] | None = None
    metadata: Mapping[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        """Normalize and validate result metadata."""
        if not isinstance(
            self.status,
            ResultStatus,
        ):
            object.__setattr__(
                self,
                "status",
                ResultStatus(
                    self.status
                ),
            )

        if not isinstance(
            self.precision,
            Precision,
        ):
            object.__setattr__(
                self,
                "precision",
                Precision(
                    self.precision
                ),
            )

        if self.method is not None:
            if not isinstance(
                self.method,
                str,
            ):
                raise TypeError(
                    "method must be a string or None."
                )

            normalized_method = (
                self.method.strip()
            )

            if not normalized_method:
                raise ValueError(
                    "method must not be empty."
                )

            object.__setattr__(
                self,
                "method",
                normalized_method,
            )

        normalized_assumptions = _normalize_strings(
            self.assumptions,
            field_name="assumptions",
        )

        normalized_warnings = _normalize_strings(
            self.warnings,
            field_name="warnings",
        )

        object.__setattr__(
            self,
            "assumptions",
            normalized_assumptions,
        )

        object.__setattr__(
            self,
            "warnings",
            normalized_warnings,
        )

        object.__setattr__(
            self,
            "metadata",
            dict(
                self.metadata
            ),
        )

        if isinstance(
            self.verification,
            VerificationSummary,
        ):
            return

        if self.verification is not None:
            object.__setattr__(
                self,
                "verification",
                dict(
                    self.verification
                ),
            )

    @classmethod
    def success(
        cls,
        result: Any,
        *,
        method: str | None = None,
        precision: Precision = Precision.UNKNOWN,
        error_estimate: Any = None,
        assumptions: tuple[str, ...] = (),
        warnings: tuple[str, ...] = (),
        verification: VerificationSummary
        | Mapping[str, Any]
        | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> "ComputationResult":
        """Construct a successful computation result.

        Parameters
        ----------
        result:
            Computed mathematical result.
        method:
            Mathematical or computational method.
        precision:
            Precision classification.
        error_estimate:
            Optional error estimate.
        assumptions:
            Validity assumptions.
        warnings:
            Non-fatal warnings.
        verification:
            Optional verification information.
        metadata:
            Additional structured metadata.

        Returns
        -------
        ComputationResult
            Successful result object.
        """
        return cls(
            status=ResultStatus.SUCCESS,
            result=result,
            method=method,
            precision=precision,
            error_estimate=error_estimate,
            assumptions=assumptions,
            warnings=warnings,
            verification=verification,
            metadata=(
                {}
                if metadata is None
                else metadata
            ),
        )

    @classmethod
    def partial(
        cls,
        result: Any = None,
        *,
        method: str | None = None,
        precision: Precision = Precision.UNKNOWN,
        error_estimate: Any = None,
        assumptions: tuple[str, ...] = (),
        warnings: tuple[str, ...] = (),
        verification: VerificationSummary
        | Mapping[str, Any]
        | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> "ComputationResult":
        """Construct a partially successful result.

        A partial result is appropriate when useful computational evidence
        exists but the requested operation could not be completed fully.
        """
        return cls(
            status=ResultStatus.PARTIAL,
            result=result,
            method=method,
            precision=precision,
            error_estimate=error_estimate,
            assumptions=assumptions,
            warnings=warnings,
            verification=verification,
            metadata=(
                {}
                if metadata is None
                else metadata
            ),
        )

    @classmethod
    def failed(
        cls,
        *,
        method: str | None = None,
        error: Any = None,
        warnings: tuple[str, ...] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> "ComputationResult":
        """Construct a failed computation result.

        Parameters
        ----------
        method:
            Method that was attempted.
        error:
            Structured description of the failure.
        warnings:
            Additional non-fatal warnings.
        metadata:
            Additional structured metadata.

        Returns
        -------
        ComputationResult
            Failed result object.
        """
        return cls(
            status=ResultStatus.FAILED,
            result=None,
            method=method,
            precision=Precision.UNKNOWN,
            error_estimate=error,
            warnings=warnings,
            metadata=(
                {}
                if metadata is None
                else metadata
            ),
        )

    @classmethod
    def inconclusive(
        cls,
        *,
        result: Any = None,
        method: str | None = None,
        precision: Precision = Precision.UNKNOWN,
        warnings: tuple[str, ...] = (),
        verification: VerificationSummary
        | Mapping[str, Any]
        | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> "ComputationResult":
        """Construct an inconclusive result."""
        return cls(
            status=ResultStatus.INCONCLUSIVE,
            result=result,
            method=method,
            precision=precision,
            warnings=warnings,
            verification=verification,
            metadata=(
                {}
                if metadata is None
                else metadata
            ),
        )

    @property
    def is_success(self) -> bool:
        """Return whether the computation completed successfully."""
        return self.status is ResultStatus.SUCCESS

    @property
    def is_terminal_failure(self) -> bool:
        """Return whether the result represents a failed computation."""
        return self.status is ResultStatus.FAILED

    @property
    def is_verified(self) -> bool:
        """Return whether attached verification explicitly passed."""
        if self.verification is None:
            return False

        if isinstance(
            self.verification,
            VerificationSummary,
        ):
            if self.verification.status is not None:
                return self.verification.status.lower() == (
                    "verified"
                )

            checks = (
                self.verification.symbolic,
                self.verification.numerical,
                self.verification.precision,
                self.verification.counterexample_search,
            )

            available = [
                check
                for check in checks
                if check is not None
            ]

            return bool(
                available
            ) and all(
                available
            )

        status = self.verification.get(
            "status"
        )

        return (
            isinstance(
                status,
                str,
            )
            and status.lower() == "verified"
        )

    def with_warning(
        self,
        warning: str,
    ) -> "ComputationResult":
        """Return a copy with an additional warning.

        Parameters
        ----------
        warning:
            Warning message to append.

        Returns
        -------
        ComputationResult
            New result containing the warning.
        """
        normalized = _normalize_string(
            warning,
            field_name="warning",
        )

        return ComputationResult(
            status=self.status,
            result=self.result,
            method=self.method,
            precision=self.precision,
            error_estimate=self.error_estimate,
            assumptions=self.assumptions,
            warnings=(
                *self.warnings,
                normalized,
            ),
            verification=self.verification,
            metadata=self.metadata,
        )

    def with_assumption(
        self,
        assumption: str,
    ) -> "ComputationResult":
        """Return a copy with an additional validity assumption."""
        normalized = _normalize_string(
            assumption,
            field_name="assumption",
        )

        return ComputationResult(
            status=self.status,
            result=self.result,
            method=self.method,
            precision=self.precision,
            error_estimate=self.error_estimate,
            assumptions=(
                *self.assumptions,
                normalized,
            ),
            warnings=self.warnings,
            verification=self.verification,
            metadata=self.metadata,
        )

    def to_dict(
        self,
        *,
        result_serializer: Any | None = None,
    ) -> dict[str, Any]:
        """Convert the result into a transport-oriented dictionary.

        Parameters
        ----------
        result_serializer:
            Optional callable used to convert the primary result into a
            JSON-compatible representation.

        Returns
        -------
        dict[str, Any]
            Structured result dictionary.
        """
        serializer = (
            result_serializer
            if result_serializer is not None
            else _identity
        )

        result: dict[str, Any] = {
            "status": self.status.value,
            "result": serializer(
                self.result
            ),
            "method": self.method,
            "precision": self.precision.value,
            "error_estimate": serializer(
                self.error_estimate
            ),
            "assumptions": list(
                self.assumptions
            ),
            "warnings": list(
                self.warnings
            ),
        }

        if self.verification is not None:
            if isinstance(
                self.verification,
                VerificationSummary,
            ):
                result["verification"] = (
                    self.verification.to_dict()
                )
            else:
                result["verification"] = dict(
                    self.verification
                )

        if self.metadata:
            result["metadata"] = dict(
                self.metadata
            )

        return result

    def model_dump(
        self,
        *,
        result_serializer: Any | None = None,
    ) -> dict[str, Any]:
        """Provide a familiar model-dump API.

        This method intentionally avoids introducing a Pydantic dependency
        solely for data modeling.
        """
        return self.to_dict(
            result_serializer=result_serializer
        )


def _normalize_string(
    value: str,
    *,
    field_name: str,
) -> str:
    """Normalize one required textual metadata value."""
    if not isinstance(
        value,
        str,
    ):
        raise TypeError(
            f"{field_name} must be a string."
        )

    normalized = value.strip()

    if not normalized:
        raise ValueError(
            f"{field_name} must not be empty."
        )

    return normalized


def _normalize_strings(
    values: tuple[str, ...] | list[str],
    *,
    field_name: str,
) -> tuple[str, ...]:
    """Normalize a collection of textual metadata values."""
    if values is None:
        return ()

    normalized: list[str] = []

    for value in values:
        normalized.append(
            _normalize_string(
                value,
                field_name=field_name,
            )
        )

    return tuple(
        normalized
    )


def _identity(
    value: Any,
) -> Any:
    """Return a value unchanged."""
    return value


__all__ = [
    "ComputationResult",
    "Precision",
    "ResultStatus",
    "VerificationSummary",
]
