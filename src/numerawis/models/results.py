"""Structured result models returned by Numerawis computations."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from numerawis.models.errors import ModelValidationError

ResultStatus = Literal[
    "success",
    "error",
    "partial",
    "inconclusive",
]

PrecisionKind = Literal[
    "exact",
    "floating",
    "arbitrary",
    "unknown",
]


@dataclass(frozen=True, slots=True)
class VerificationMetadata:
    """Verification information attached to a computational result.

    Parameters
    ----------
    symbolic:
        Whether symbolic verification was performed and passed.
    numerical:
        Whether numerical verification was performed and passed.
    high_precision:
        Whether an arbitrary-precision verification was performed and
        passed.
    counterexample_found:
        Whether a counterexample was discovered.
    details:
        Additional verification metadata.
    """

    symbolic: bool | None = None
    numerical: bool | None = None
    high_precision: bool | None = None
    counterexample_found: bool | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize verification metadata to a JSON-compatible mapping.

        Returns
        -------
        dict[str, Any]
            Serialized verification metadata.
        """
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ComputationResult:
    """Standard result envelope for Numerawis computations.

    This model provides the common result contract used by higher-level
    mathematical tools. Individual tools may place domain-specific
    information inside ``result`` and ``metadata``.

    Parameters
    ----------
    status:
        Overall computation status.
    result:
        Computed value or structured computational output.
    method:
        Computational method or engine used.
    precision:
        Precision classification of the result.
    error_estimate:
        Estimated numerical error when available.
    assumptions:
        Assumptions under which the result was obtained.
    warnings:
        Non-fatal warnings generated during computation.
    verification:
        Optional verification information.
    metadata:
        Additional tool-specific metadata.
    """

    status: ResultStatus
    result: Any = None
    method: str | None = None
    precision: PrecisionKind = "unknown"
    error_estimate: float | str | None = None
    assumptions: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    verification: VerificationMetadata | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the result envelope."""
        if self.status not in {
            "success",
            "error",
            "partial",
            "inconclusive",
        }:
            raise ModelValidationError(
                f"Unsupported computation status: {self.status!r}."
            )

        if self.precision not in {
            "exact",
            "floating",
            "arbitrary",
            "unknown",
        }:
            raise ModelValidationError(
                f"Unsupported precision classification: {self.precision!r}."
            )

        if self.error_estimate is not None:
            if isinstance(self.error_estimate, bool):
                raise ModelValidationError(
                    "error_estimate cannot be a boolean."
                )

            if not isinstance(self.error_estimate, (int, float, str)):
                raise ModelValidationError(
                    "error_estimate must be numeric, textual, or None."
                )

        if self.status == "error" and self.result is not None:
            raise ModelValidationError(
                "An error result must not contain a successful result payload."
            )

    @classmethod
    def success(
        cls,
        result: Any,
        *,
        method: str | None = None,
        precision: PrecisionKind = "unknown",
        error_estimate: float | str | None = None,
        assumptions: tuple[str, ...] = (),
        warnings: tuple[str, ...] = (),
        verification: VerificationMetadata | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ComputationResult:
        """Construct a successful computation result."""
        return cls(
            status="success",
            result=result,
            method=method,
            precision=precision,
            error_estimate=error_estimate,
            assumptions=assumptions,
            warnings=warnings,
            verification=verification,
            metadata={} if metadata is None else metadata,
        )

    @classmethod
    def error(
        cls,
        message: str,
        *,
        method: str | None = None,
        warnings: tuple[str, ...] = (),
        metadata: dict[str, Any] | None = None,
    ) -> ComputationResult:
        """Construct a failed computation result.

        Parameters
        ----------
        message:
            Human-readable description of the computation failure.
        """
        if not message.strip():
            raise ModelValidationError("Error message cannot be empty.")

        return cls(
            status="error",
            result=None,
            method=method,
            warnings=warnings,
            metadata={
                "error": message,
                **({} if metadata is None else metadata),
            },
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the result into a JSON-oriented mapping.

        Returns
        -------
        dict[str, Any]
            Structured result mapping.
        """
        data = asdict(self)

        data["assumptions"] = list(self.assumptions)
        data["warnings"] = list(self.warnings)

        return data