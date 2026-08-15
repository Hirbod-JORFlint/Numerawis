"""Independent mathematical verification subsystem for Numerawis.

The verification subsystem provides multiple complementary computational
evidence-gathering strategies for mathematical claims:

* symbolic verification;
* numerical testing;
* arbitrary-precision analysis;
* counterexample search;
* consistency analysis.

These strategies are coordinated by the :class:`VerificationOrchestrator`
in :mod:`numerawis.verification.orchestrator`.
"""

from __future__ import annotations

from numerawis.verification.consistency import ConsistencyAnalyzer
from numerawis.verification.counterexamples import CounterexampleSearcher
from numerawis.verification.numerical import NumericalVerifier
from numerawis.verification.orchestrator import (
    VerificationOrchestrator,
    VerificationReport,
    VerificationRequest,
    verify_claim,
)
from numerawis.verification.precision import PrecisionVerifier
from numerawis.verification.symbolic import SymbolicVerifier

__all__ = [
    "ConsistencyAnalyzer",
    "CounterexampleSearcher",
    "NumericalVerifier",
    "PrecisionVerifier",
    "SymbolicVerifier",
    "VerificationOrchestrator",
    "VerificationReport",
    "VerificationRequest",
    "verify_claim",
]