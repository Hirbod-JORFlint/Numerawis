"""Data models for mathematical verification results."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from numerawis.models.errors import ModelValidationError

VerificationStatus = Literal[
    "verified",
    "refuted",
    "inconclusive",
    "numerically_verified",
]


@dataclass(frozen=True, slots=True)
class VerificationMethodResult:
    """Result produced by one verification method.

    Parameters
    ----------
    method:
        Name of the verification method.
    status:
        Outcome of this verification method.
    passed:
        Whether the method supports the claim.
    evidence:
        Supporting computational evidence.
    warnings:
        Non-fatal issues encountered by the method.
    metadata:
        Additional method-specific information.
    """

    method: str
    status: VerificationStatus
    passed: bool | None
    evidence: Any = None
    warnings: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate method-level verification data."""
        if not self.method.strip():
            raise ModelValidationError(
                "Verification method name cannot be empty."
            )

        if self.status not in {
            "verified",
            "refuted",
            "inconclusive",
            "numerically_verified",
        }:
            raise ModelValidationError(
                f"Unsupported verification status: {self.status!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the method result."""
        data = asdict(self)
        data["warnings"] = list(self.warnings)
        return data


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Structured result of an independent mathematical verification.

    Parameters
    ----------
    status:
        Overall verification verdict.
    claim:
        Original mathematical claim.
    methods:
        Results produced by independent verification methods.
    counterexamples:
        Counterexamples discovered during verification.
    assumptions:
        Domain or logical assumptions used during verification.
    warnings:
        Non-fatal verification warnings.
    metadata:
        Additional orchestration metadata.
    """

    status: VerificationStatus
    claim: str
    methods: tuple[VerificationMethodResult, ...] = ()
    counterexamples: tuple[Any, ...] = ()
    assumptions: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the verification result."""
        if self.status not in {
            "verified",
            "refuted",
            "inconclusive",
            "numerically_verified",
        }:
            raise ModelValidationError(
                f"Unsupported verification status: {self.status!r}."
            )

        if not self.claim.strip():
            raise ModelValidationError(
                "Verification claim cannot be empty."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the verification result.

        Returns
        -------
        dict[str, Any]
            JSON-oriented verification result.
        """
        data = asdict(self)
        data["assumptions"] = list(self.assumptions)
        data["warnings"] = list(self.warnings)
        return data

    @property
    def verified(self) -> bool:
        """Return whether the final verdict verifies the claim."""
        return self.status in {
            "verified",
            "numerically_verified",
        }

    @property
    def refuted(self) -> bool:
        """Return whether the final verdict refutes the claim."""
        return self.status == "refuted"