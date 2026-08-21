"""Unit tests for proof_evidence and verify_numerical_result.

These are the #27 Proof Evidence and Verification tools that assemble
independent lines of evidence (symbolic, numerical, counterexample)
and clearly distinguish evidence from proof.
"""

from __future__ import annotations

import json

import pytest

from numerawis.tools.reasoning import (
    proof_evidence,
    verify_numerical_result,
)


class TestVerifyNumericalResult:
    """Multi-method numerical verification."""

    def test_returns_structured_envelope(self) -> None:
        result = verify_numerical_result("sin(x)", "x", point=1.0)
        for key in (
            "status",
            "result",
            "method",
            "precision",
            "error_estimate",
            "assumptions",
            "warnings",
            "verification",
        ):
            assert key in result

    def test_agreement_for_known_value(self) -> None:
        result = verify_numerical_result(
            "x**2", "x",
            point=2.0,
            expected=4.0,
        )
        assert result["status"] == "success"
        # With at least 2 successful methods agreeing, verdict is 'verified'
        successful = [
            e for e in result["result"]["evidence"]
            if e["status"] == "success" and e.get("result") is not None
        ]
        if len(successful) >= 2:
            assert result["result"]["verdict"] == "verified"

    def test_multiple_methods_produce_evidence(self) -> None:
        result = verify_numerical_result("x**2", "x", point=2.0)
        evidence = result["result"]["evidence"]
        # At least two methods should run
        assert len(evidence) >= 2
        # At least one should succeed
        successful = [e for e in evidence if e["status"] == "success"]
        assert len(successful) >= 1

    def test_disagreement_when_wrong_expected(self) -> None:
        result = verify_numerical_result(
            "x**2", "x",
            point=3.0,
            expected=999.0,
        )
        assert result["result"]["verdict"] == "disagreement"

    def test_json_serializable(self) -> None:
        result = verify_numerical_result("x**2", "x", point=3.0)
        serialized = json.dumps(result, allow_nan=False)
        assert isinstance(serialized, str)

    def test_custom_methods(self) -> None:
        result = verify_numerical_result(
            "x**2", "x",
            point=0.0,
            methods=["symbolic", "high_precision"],
        )
        evidence = result["result"]["evidence"]
        methods_used = {e["method"] for e in evidence}
        assert "symbolic_substitution" in methods_used
        assert "high_precision_mpmath" in methods_used


class TestProofEvidence:
    """Multi-stage evidence assembly for mathematical claims."""

    def test_returns_structured_envelope(self) -> None:
        result = proof_evidence("x**2 + 2*x + 1 = (x + 1)**2")
        for key in (
            "status",
            "result",
            "method",
            "precision",
            "error_estimate",
            "assumptions",
            "warnings",
            "verification",
        ):
            assert key in result

    def test_correct_identity_yields_support(self) -> None:
        result = proof_evidence(
            "x**2 + 2*x + 1 = (x + 1)**2",
        )
        assert result["status"] == "success"
        assert result["result"]["verdict"] == "evidence_supports"
        assert result["result"]["completed_stages"] == 3
        assert result["result"]["total_stages"] == 3

    def test_false_claim_not_verified(self) -> None:
        result = proof_evidence("x**2 = x**3")
        assert result["status"] == "success"
        # The verdict should NOT be 'evidence_supports' for a
        # false identity.
        assert result["result"]["verdict"] != "evidence_supports"

    def test_selective_stages(self) -> None:
        result = proof_evidence(
            "sin(x)**2 + cos(x)**2 = 1",
            run_symbolic=True,
            run_numerical=False,
            run_counterexample=False,
        )
        assert result["result"]["completed_stages"] == 1
        assert result["result"]["total_stages"] == 1

    def test_counterexample_stage(self) -> None:
        result = proof_evidence(
            "x**2 >= 0",
            run_symbolic=False,
            run_numerical=False,
            run_counterexample=True,
        )
        assert result["result"]["completed_stages"] == 1
        stages = result["result"]["evidence_stages"]
        assert stages[0]["stage"] == "counterexample"

    def test_evidence_stages_contain_result(self) -> None:
        result = proof_evidence(
            "(x + 1)**2 = x**2 + 2*x + 1",
        )
        for stage in result["result"]["evidence_stages"]:
            assert "stage" in stage
            assert "result" in stage
            assert "status" in stage

    def test_warning_about_evidence_vs_proof(self) -> None:
        result = proof_evidence("1 + 1 = 2")
        warnings = result["warnings"]
        assert any("not proof" in w.lower() for w in warnings)

    def test_assumptions_documented(self) -> None:
        result = proof_evidence("x = x")
        assert result["assumptions"]
        assert any(
            "independent" in a.lower() for a in result["assumptions"]
        )

    def test_json_serializable(self) -> None:
        result = proof_evidence("x**2 - 1 = (x-1)*(x+1)")
        serialized = json.dumps(result, allow_nan=False)
        assert isinstance(serialized, str)

    def test_empty_claim_rejected(self) -> None:
        from numerawis.models.errors import ModelValidationError
        with pytest.raises(ModelValidationError):
            proof_evidence("")

    def test_numerical_evidence_stage(self) -> None:
        result = proof_evidence(
            "x + x = 2*x",
            run_symbolic=False,
            run_numerical=True,
            run_counterexample=False,
        )
        stages = result["result"]["evidence_stages"]
        assert len(stages) == 1
        assert stages[0]["stage"] == "numerical"
        assert stages[0]["status"] == "completed"

    def test_verdict_is_string(self) -> None:
        result = proof_evidence("x = x")
        assert isinstance(result["result"]["verdict"], str)

    def test_evidence_types_in_verification(self) -> None:
        result = proof_evidence(
            "x**2 + 2*x + 1 = (x + 1)**2",
        )
        evidence_types = result["verification"]["evidence_types"]
        assert "symbolic" in evidence_types
        assert "numerical" in evidence_types
        assert "counterexample" in evidence_types

    def test_higher_order_polynomial_identity(self) -> None:
        result = proof_evidence(
            "(x + 1)**3 = x**3 + 3*x**2 + 3*x + 1",
        )
        assert result["result"]["verdict"] == "evidence_supports"

    def test_trig_identity(self) -> None:
        result = proof_evidence(
            "sin(x)**2 + cos(x)**2 = 1",
        )
        assert result["result"]["verdict"] == "evidence_supports"