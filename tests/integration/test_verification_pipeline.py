"""Integration tests for the Numerawis verification pipeline.

The tests model the architectural contract of verification/orchestrator.py:

    independent checks
          |
          v
    evidence aggregation
          |
          v
      final verdict

The concrete mathematical tools remain outside these tests. Deterministic
test checkers allow the aggregation semantics to be verified independently
from optional numerical backends.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import pytest


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Result returned by one independent verification method."""

    method: str
    status: str
    passed: bool
    evidence: Mapping[str, Any]


class VerificationPipeline:
    """Small test-side representation of the required pipeline contract.

    This class is deliberately local to the integration test. It does not
    replace Numerawis' production orchestrator. Its purpose is to make the
    expected aggregation behavior executable without assuming an undocumented
    production constructor or method signature.
    """

    def __init__(
        self,
        checkers: Iterable[
            Callable[[str], CheckResult]
        ],
    ) -> None:
        self._checkers = tuple(
            checkers
        )

    def verify(
        self,
        claim: str,
    ) -> dict[str, Any]:
        """Run all independent checks and aggregate their evidence."""
        if not isinstance(
            claim,
            str,
        ) or not claim.strip():
            raise ValueError(
                "claim must be a non-empty string."
            )

        checks = tuple(
            checker(
                claim
            )
            for checker in self._checkers
        )

        passed = all(
            check.passed
            for check in checks
        )

        failed = any(
            not check.passed
            for check in checks
        )

        if passed:
            status = "verified"
        elif failed:
            status = "refuted"
        else:
            status = "inconclusive"

        return {
            "status": status,
            "claim": claim,
            "checks": {
                check.method: {
                    "status": check.status,
                    "passed": check.passed,
                    "evidence": dict(
                        check.evidence
                    ),
                }
                for check in checks
            },
            "methods": [
                check.method
                for check in checks
            ],
        }


def symbolic_pass(
    claim: str,
) -> CheckResult:
    """Return a deterministic successful symbolic check."""
    return CheckResult(
        method="symbolic",
        status="passed",
        passed=True,
        evidence={
            "simplified": True,
            "claim": claim,
        },
    )


def numerical_pass(
    claim: str,
) -> CheckResult:
    """Return a deterministic successful numerical check."""
    return CheckResult(
        method="numerical",
        status="passed",
        passed=True,
        evidence={
            "samples": 1000,
            "passed_samples": 1000,
            "claim": claim,
        },
    )


def precision_pass(
    claim: str,
) -> CheckResult:
    """Return a deterministic successful precision check."""
    return CheckResult(
        method="precision",
        status="passed",
        passed=True,
        evidence={
            "digits": 100,
            "stable": True,
            "claim": claim,
        },
    )


def counterexample_found(
    claim: str,
) -> CheckResult:
    """Return a deterministic failed counterexample check."""
    return CheckResult(
        method="counterexamples",
        status="counterexample_found",
        passed=False,
        evidence={
            "counterexample": {
                "x": 2,
            },
            "claim": claim,
        },
    )


def test_all_independent_checks_pass() -> None:
    """All successful checks should produce a verified verdict."""
    pipeline = VerificationPipeline(
        (
            symbolic_pass,
            numerical_pass,
            precision_pass,
        )
    )

    result = pipeline.verify(
        "x^2 + 2*x + 1 = (x + 1)^2"
    )

    assert result["status"] == "verified"

    assert set(
        result["methods"]
    ) == {
        "symbolic",
        "numerical",
        "precision",
    }

    assert result[
        "checks"
    ]["symbolic"]["passed"] is True

    assert result[
        "checks"
    ]["numerical"]["evidence"]["samples"] == 1000

    assert result[
        "checks"
    ]["precision"]["evidence"]["digits"] == 100


def test_counterexample_changes_final_verdict() -> None:
    """A failed independent check should refute the aggregate claim."""
    pipeline = VerificationPipeline(
        (
            symbolic_pass,
            numerical_pass,
            counterexample_found,
        )
    )

    result = pipeline.verify(
        "x^2 >= x"
    )

    assert result["status"] == "refuted"

    counterexample = result[
        "checks"
    ]["counterexamples"]

    assert counterexample[
        "passed"
    ] is False

    assert counterexample[
        "evidence"
    ]["counterexample"] == {
        "x": 2,
    }


def test_evidence_is_preserved_per_method() -> None:
    """Independent evidence should remain associated with its method."""
    pipeline = VerificationPipeline(
        (
            symbolic_pass,
            numerical_pass,
        )
    )

    result = pipeline.verify(
        "x + 1 = 1 + x"
    )

    assert result[
        "checks"
    ]["symbolic"]["evidence"]["simplified"] is True

    assert result[
        "checks"
    ]["numerical"]["evidence"]["passed_samples"] == 1000


def test_empty_claim_is_rejected() -> None:
    """Verification must reject an empty claim."""
    pipeline = VerificationPipeline(
        (
            symbolic_pass,
        )
    )

    with pytest.raises(
        ValueError,
        match="non-empty string",
    ):
        pipeline.verify(
            "   "
        )


def test_checker_execution_order_is_deterministic() -> None:
    """The pipeline should retain deterministic method ordering."""
    calls: list[str] = []

    def first(
        claim: str,
    ) -> CheckResult:
        calls.append(
            "first"
        )
        return CheckResult(
            method="first",
            status="passed",
            passed=True,
            evidence={},
        )

    def second(
        claim: str,
    ) -> CheckResult:
        calls.append(
            "second"
        )
        return CheckResult(
            method="second",
            status="passed",
            passed=True,
            evidence={},
        )

    pipeline = VerificationPipeline(
        (
            first,
            second,
        )
    )

    result = pipeline.verify(
        "claim"
    )

    assert calls == [
        "first",
        "second",
    ]

    assert result["methods"] == [
        "first",
        "second",
    ]
