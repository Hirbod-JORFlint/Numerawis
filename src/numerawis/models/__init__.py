"""Core data models for Numerawis.

The :mod:`numerawis.models` package contains backend-independent domain
objects used throughout the computational, parsing, and verification layers.

The package initializer intentionally exposes stable domain, result,
verification, and error types while avoiding eager imports of computational
engines. This keeps the model layer independent from optional third-party
dependencies such as SymPy, NumPy, SciPy, mpmath, and Z3.
"""

from __future__ import annotations

from numerawis.models.errors import (
    BackendError,
    ComputationError,
    DomainError,
    ErrorCode,
    ErrorInfo,
    ErrorSeverity,
    InputError,
    InternalError,
    MissingParameterError,
    NumerawisError,
    NumericalError,
    ParseError,
    ResourceLimitError,
    SymbolicError,
    TimeoutError,
    TypeValidationError,
    UnsupportedOperationError,
    ValidationError,
    VerificationError,
    error_info_from_exception,
)
from numerawis.models.results import (
    ComputationResult,
    Precision,
    ResultStatus,
    VerificationSummary,
)
from numerawis.models.verification import (
    CheckStatus,
    Counterexample,
    CounterexampleCheck,
    NumericalCheck,
    PrecisionCheck,
    SymbolicCheck,
    VerificationEvidence,
    VerificationResult,
    VerificationStatus,
    inconclusive_result,
    numerically_verified_result,
    refuted_result,
    verified_result,
)

__all__ = [
    "BackendError",
    "CheckStatus",
    "ComputationError",
    "ComputationResult",
    "Counterexample",
    "CounterexampleCheck",
    "DomainError",
    "ErrorCode",
    "ErrorInfo",
    "ErrorSeverity",
    "InputError",
    "InternalError",
    "MissingParameterError",
    "NumerawisError",
    "NumericalCheck",
    "NumericalError",
    "ParseError",
    "Precision",
    "PrecisionCheck",
    "ResourceLimitError",
    "ResultStatus",
    "SymbolicCheck",
    "SymbolicError",
    "TimeoutError",
    "TypeValidationError",
    "UnsupportedOperationError",
    "ValidationError",
    "VerificationError",
    "VerificationEvidence",
    "VerificationResult",
    "VerificationStatus",
    "VerificationSummary",
    "error_info_from_exception",
    "inconclusive_result",
    "numerically_verified_result",
    "refuted_result",
    "verified_result",
]
