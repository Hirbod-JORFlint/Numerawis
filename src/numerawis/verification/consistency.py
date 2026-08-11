"""Consistency analysis for independent mathematical verification methods.

This module compares evidence produced by independent verification stages and
determines whether those methods agree, disagree, or provide insufficient
evidence for a common conclusion.

The consistency layer deliberately does not perform mathematical verification
itself. It evaluates the *relationship between verification results* so that
the orchestration layer can distinguish, for example:

* multiple methods independently supporting a claim,
* a counterexample contradicting otherwise positive numerical evidence,
* numerical evidence without symbolic confirmation,
* contradictory verifier outcomes,
* insufficient evidence for a definitive conclusion.

The resulting evidence is structured for direct inclusion in the common
Numerawis verification response.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from numerawis.models.errors import ModelValidationError


# Canonical evidence states understood by the consistency layer.
_PASS_STATES = frozenset(
    {
        "passed",
        "pass",
        "verified",
        "true",
        "success",
        "valid",
        "satisfied",
        "confirmed",
    }
)

_FAIL_STATES = frozenset(
    {
        "failed",
        "fail",
        "refuted",
        "false",
        "invalid",
        "violated",
        "counterexample",
        "rejected",
    }
)

_INCONCLUSIVE_STATES = frozenset(
    {
        "inconclusive",
        "unknown",
        "undetermined",
        "not_checked",
        "skipped",
        "unavailable",
        "error",
    }
)


@dataclass(frozen=True)
class VerificationEvidence:
    """Normalized evidence produced by one verification method.

    Parameters
    ----------
    method:
        Name of the verification method.
    state:
        Normalized evidence state.
    confidence:
        Optional confidence value in ``[0, 1]``.
    independent:
        Whether this method is considered independent of the other methods.
    details:
        Original or method-specific diagnostic information.
    """

    method: str
    state: str
    confidence: float | None
    independent: bool
    details: dict[str, Any]

    @property
    def supports_claim(self) -> bool:
        """Return whether the evidence supports the claim."""
        return self.state == "passed"

    @property
    def refutes_claim(self) -> bool:
        """Return whether the evidence refutes the claim."""
        return self.state == "refuted"

    @property
    def is_inconclusive(self) -> bool:
        """Return whether the evidence is inconclusive."""
        return self.state == "inconclusive"

    def to_dict(self) -> dict[str, Any]:
        """Convert the evidence to a JSON-compatible mapping."""
        return {
            "method": self.method,
            "state": self.state,
            "confidence": self.confidence,
            "independent": self.independent,
            "details": _serialize_value(self.details),
        }


@dataclass(frozen=True)
class ConsistencyResult:
    """Result of cross-method verification consistency analysis.

    Parameters
    ----------
    status:
        Overall consistency status.
    conclusion:
        Combined evidence conclusion.
    evidence:
        Normalized evidence entries.
    supporting_methods:
        Methods supporting the claim.
    refuting_methods:
        Methods refuting the claim.
    inconclusive_methods:
        Methods unable to establish a conclusion.
    independent_support:
        Number of independent supporting methods.
    independent_refutation:
        Number of independent refuting methods.
    agreement_ratio:
        Fraction of decisive methods agreeing with the dominant conclusion.
    warnings:
        Diagnostics generated during analysis.
    """

    status: str
    conclusion: str
    evidence: list[VerificationEvidence]
    supporting_methods: list[str]
    refuting_methods: list[str]
    inconclusive_methods: list[str]
    independent_support: int
    independent_refutation: int
    agreement_ratio: float | None
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Convert the consistency result to the common result structure."""
        return {
            "status": self.status,
            "result": self.conclusion,
            "method": "verification_consistency",
            "precision": "mixed",
            "error_estimate": None,
            "assumptions": [
                (
                    "Consistency measures agreement between verification "
                    "methods; it does not constitute an independent proof."
                )
            ],
            "warnings": list(self.warnings),
            "verification": {
                "consistency_checked": True,
                "supporting_methods": list(
                    self.supporting_methods
                ),
                "refuting_methods": list(
                    self.refuting_methods
                ),
                "inconclusive_methods": list(
                    self.inconclusive_methods
                ),
                "independent_support": (
                    self.independent_support
                ),
                "independent_refutation": (
                    self.independent_refutation
                ),
                "agreement_ratio": (
                    self.agreement_ratio
                ),
            },
            "evidence": [
                item.to_dict()
                for item in self.evidence
            ],
        }


class ConsistencyAnalyzer:
    """Analyze agreement between independent verification results.

    The analyzer accepts results from arbitrary verification components rather
    than importing those components directly. This keeps the consistency
    layer decoupled from SymPy, numerical solvers, precision engines,
    counterexample search, and future formal methods such as Z3.

    The central rule is deliberately conservative:

    * any decisive refutation is sufficient to prevent a ``verified`` result;
    * multiple supporting methods can establish strong agreement;
    * absence of a counterexample is not itself positive proof;
    * inconclusive methods do not vote for either side;
    * contradictory decisive evidence produces ``conflict``.
    """

    name = "verification_consistency"

    def __init__(
        self,
        *,
        minimum_independent_support: int = 2,
        minimum_independent_refutation: int = 1,
        agreement_threshold: float = 0.75,
    ) -> None:
        """Initialize the consistency analyzer.

        Parameters
        ----------
        minimum_independent_support:
            Number of independent supporting methods required for the
            ``strong_support`` classification.
        minimum_independent_refutation:
            Number of independent refuting methods required for the
            ``refuted`` classification.
        agreement_threshold:
            Fraction of decisive methods that must agree before the evidence
            is classified as consistent.

        Raises
        ------
        ModelValidationError
            If configuration values are invalid.
        """
        if (
            not isinstance(
                minimum_independent_support,
                int,
            )
            or minimum_independent_support < 1
        ):
            raise ModelValidationError(
                "minimum_independent_support must be a positive integer."
            )

        if (
            not isinstance(
                minimum_independent_refutation,
                int,
            )
            or minimum_independent_refutation < 1
        ):
            raise ModelValidationError(
                "minimum_independent_refutation must be a positive integer."
            )

        if not (
            isinstance(
                agreement_threshold,
                (int, float),
            )
            and 0.0
            <= float(
                agreement_threshold
            )
            <= 1.0
        ):
            raise ModelValidationError(
                "agreement_threshold must be in [0, 1]."
            )

        self.minimum_independent_support = (
            minimum_independent_support
        )
        self.minimum_independent_refutation = (
            minimum_independent_refutation
        )
        self.agreement_threshold = float(
            agreement_threshold
        )

    def analyze(
        self,
        results: Mapping[str, Any]
        | Iterable[Mapping[str, Any]],
        *,
        independent_methods: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Analyze consistency across verification results.

        Parameters
        ----------
        results:
            Mapping from method names to result mappings, or an iterable of
            result mappings containing a ``method`` field.
        independent_methods:
            Optional explicit list of methods to treat as independent.

        Returns
        -------
        dict
            Structured consistency result.
        """
        entries = self._normalize_results(
            results
        )

        if not entries:
            return ConsistencyResult(
                status="inconclusive",
                conclusion="insufficient_evidence",
                evidence=[],
                supporting_methods=[],
                refuting_methods=[],
                inconclusive_methods=[],
                independent_support=0,
                independent_refutation=0,
                agreement_ratio=None,
                warnings=[
                    "No verification results were supplied."
                ],
            ).to_dict()

        independent_set = (
            set(
                independent_methods
            )
            if independent_methods is not None
            else None
        )

        evidence: list[VerificationEvidence] = []
        warnings: list[str] = []

        for method, result in entries:
            independent = (
                method in independent_set
                if independent_set is not None
                else self._infer_independence(
                    method
                )
            )

            evidence.append(
                self._normalize_evidence(
                    method,
                    result,
                    independent=independent,
                    warnings=warnings,
                )
            )

        return self._build_result(
            evidence,
            warnings=warnings,
        ).to_dict()

    def compare(
        self,
        left: Mapping[str, Any],
        right: Mapping[str, Any],
        *,
        left_method: str = "method_a",
        right_method: str = "method_b",
    ) -> dict[str, Any]:
        """Compare two verification results directly.

        Parameters
        ----------
        left:
            First verification result.
        right:
            Second verification result.
        left_method:
            Name assigned to the first method.
        right_method:
            Name assigned to the second method.

        Returns
        -------
        dict
            Pairwise consistency result.
        """
        return self.analyze(
            {
                left_method: left,
                right_method: right,
            }
        )

    def summarize(
        self,
        result: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Produce a compact summary of a consistency result.

        Parameters
        ----------
        result:
            Result returned by :meth:`analyze`.

        Returns
        -------
        dict
            Compact summary suitable for an LLM-facing response.
        """
        verification = result.get(
            "verification",
            {},
        )

        return {
            "status": result.get(
                "status",
                "inconclusive",
            ),
            "conclusion": result.get(
                "result",
                "insufficient_evidence",
            ),
            "supporting_methods": verification.get(
                "supporting_methods",
                [],
            ),
            "refuting_methods": verification.get(
                "refuting_methods",
                [],
            ),
            "inconclusive_methods": verification.get(
                "inconclusive_methods",
                [],
            ),
            "agreement_ratio": verification.get(
                "agreement_ratio"
            ),
        }

    # ------------------------------------------------------------------
    # Result normalization
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_results(
        results: Mapping[str, Any]
        | Iterable[Mapping[str, Any]],
    ) -> list[tuple[str, Mapping[str, Any]]]:
        """Normalize supported result container formats."""
        if isinstance(
            results,
            Mapping,
        ):
            normalized: list[
                tuple[str, Mapping[str, Any]]
            ] = []

            for method, result in results.items():
                if not isinstance(
                    result,
                    Mapping,
                ):
                    raise ModelValidationError(
                        f"Verification result for '{method}' "
                        "must be a mapping."
                    )

                normalized.append(
                    (
                        str(
                            method
                        ),
                        result,
                    )
                )

            return normalized

        normalized = []

        for index, result in enumerate(
            results
        ):
            if not isinstance(
                result,
                Mapping,
            ):
                raise ModelValidationError(
                    f"Verification result at index {index} "
                    "must be a mapping."
                )

            method = result.get(
                "method"
            )

            if method is None:
                method = result.get(
                    "name",
                    f"method_{index}",
                )

            normalized.append(
                (
                    str(
                        method
                    ),
                    result,
                )
            )

        return normalized

    def _normalize_evidence(
        self,
        method: str,
        result: Mapping[str, Any],
        *,
        independent: bool,
        warnings: list[str],
    ) -> VerificationEvidence:
        """Normalize one verifier result."""
        state = self._extract_state(
            result
        )

        confidence = self._extract_confidence(
            result
        )

        if confidence is not None and not (
            0.0
            <= confidence
            <= 1.0
        ):
            warnings.append(
                f"Confidence for '{method}' is outside [0, 1]; "
                "it was ignored."
            )
            confidence = None

        return VerificationEvidence(
            method=method,
            state=state,
            confidence=confidence,
            independent=independent,
            details=dict(
                result
            ),
        )

    @staticmethod
    def _extract_state(
        result: Mapping[str, Any],
    ) -> str:
        """Extract a canonical state from a verifier result."""
        status = _normalize_state(
            result.get(
                "status"
            )
        )

        result_value = _normalize_state(
            result.get(
                "result"
            )
        )

        # Explicit verification verdicts take precedence over generic
        # execution statuses such as "success".
        for candidate in (
            result_value,
            status,
        ):
            if candidate in _FAIL_STATES:
                return "refuted"

        for candidate in (
            result_value,
            status,
        ):
            if candidate in _PASS_STATES:
                return "passed"

        for candidate in (
            result_value,
            status,
        ):
            if candidate in _INCONCLUSIVE_STATES:
                return "inconclusive"

        verification = result.get(
            "verification"
        )

        if isinstance(
            verification,
            Mapping,
        ):
            if verification.get(
                "refuted"
            ) is True:
                return "refuted"

            if verification.get(
                "verified"
            ) is True:
                return "passed"

            if verification.get(
                "passed"
            ) is True:
                return "passed"

            if verification.get(
                "inconclusive"
            ) is True:
                return "inconclusive"

        # Counterexample search has a special structured convention.
        if result.get(
            "counterexamples"
        ):
            return "refuted"

        if result.get(
            "counterexample_search"
        ) == "found":
            return "refuted"

        if result.get(
            "counterexample_search"
        ) == "none found":
            return "inconclusive"

        return "inconclusive"

    @staticmethod
    def _extract_confidence(
        result: Mapping[str, Any],
    ) -> float | None:
        """Extract an optional confidence score."""
        value = result.get(
            "confidence"
        )

        if value is None:
            verification = result.get(
                "verification"
            )

            if isinstance(
                verification,
                Mapping,
            ):
                value = verification.get(
                    "confidence"
                )

        if value is None:
            return None

        try:
            return float(
                value
            )
        except (
            TypeError,
            ValueError,
        ):
            return None

    # ------------------------------------------------------------------
    # Consistency classification
    # ------------------------------------------------------------------

    def _build_result(
        self,
        evidence: Sequence[VerificationEvidence],
        *,
        warnings: list[str],
    ) -> ConsistencyResult:
        """Build the final consistency classification."""
        supporting = [
            item.method
            for item in evidence
            if item.supports_claim
        ]

        refuting = [
            item.method
            for item in evidence
            if item.refutes_claim
        ]

        inconclusive = [
            item.method
            for item in evidence
            if item.is_inconclusive
        ]

        independent_support = sum(
            item.supports_claim
            and item.independent
            for item in evidence
        )

        independent_refutation = sum(
            item.refutes_claim
            and item.independent
            for item in evidence
        )

        decisive = [
            item
            for item in evidence
            if not item.is_inconclusive
        ]

        agreement_ratio = self._agreement_ratio(
            decisive
        )

        if (
            independent_refutation
            >= self.minimum_independent_refutation
            and independent_support > 0
        ):
            status = "conflict"
            conclusion = "conflicting_evidence"

            warnings.append(
                "At least one independent method refutes the claim "
                "while another supports it."
            )

        elif independent_refutation >= (
            self.minimum_independent_refutation
        ):
            status = "refuted"
            conclusion = "refuted"

        elif independent_support >= (
            self.minimum_independent_support
        ):
            if (
                agreement_ratio is not None
                and agreement_ratio
                >= self.agreement_threshold
            ):
                status = "consistent"
                conclusion = "strong_support"
            else:
                status = "inconclusive"
                conclusion = "insufficient_agreement"
        elif independent_support > 0:
            status = "inconclusive"
            conclusion = "limited_support"
        else:
            status = "inconclusive"
            conclusion = "insufficient_evidence"

        if not decisive:
            warnings.append(
                "No verifier produced a decisive pass or refutation."
            )

        if inconclusive:
            warnings.append(
                "One or more verification methods were inconclusive."
            )

        return ConsistencyResult(
            status=status,
            conclusion=conclusion,
            evidence=list(
                evidence
            ),
            supporting_methods=supporting,
            refuting_methods=refuting,
            inconclusive_methods=inconclusive,
            independent_support=independent_support,
            independent_refutation=independent_refutation,
            agreement_ratio=agreement_ratio,
            warnings=_unique_strings(
                warnings
            ),
        )

    @staticmethod
    def _agreement_ratio(
        evidence: Sequence[VerificationEvidence],
    ) -> float | None:
        """Calculate agreement among decisive methods."""
        if not evidence:
            return None

        states = [
            item.state
            for item in evidence
            if item.state
            in {
                "passed",
                "refuted",
            }
        ]

        if not states:
            return None

        counts = Counter(
            states
        )

        return max(
            counts.values()
        ) / len(
            states
        )

    @staticmethod
    def _infer_independence(
        method: str,
    ) -> bool:
        """Infer whether a method is an independent evidence source."""
        normalized = method.lower().replace(
            "-",
            "_",
        )

        # Methods that merely summarize or combine other evidence should not
        # count as independent evidence.
        derived_methods = {
            "verification_consistency",
            "consistency",
            "orchestrator",
            "verification_orchestrator",
            "combined",
            "summary",
        }

        return normalized not in derived_methods


# ----------------------------------------------------------------------
# Convenience functions
# ----------------------------------------------------------------------


def analyze_consistency(
    results: Mapping[str, Any]
    | Iterable[Mapping[str, Any]],
    *,
    independent_methods: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Analyze verification-result consistency."""
    return ConsistencyAnalyzer().analyze(
        results,
        independent_methods=independent_methods,
    )


def compare_verification_results(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    *,
    left_method: str = "method_a",
    right_method: str = "method_b",
) -> dict[str, Any]:
    """Compare two verification results."""
    return ConsistencyAnalyzer().compare(
        left,
        right,
        left_method=left_method,
        right_method=right_method,
    )


# ----------------------------------------------------------------------
# Private helpers
# ----------------------------------------------------------------------


def _normalize_state(
    value: Any,
) -> str:
    """Normalize an arbitrary state value."""
    if value is None:
        return ""

    return str(
        value
    ).strip().lower().replace(
        " ",
        "_",
    ).replace(
        "-",
        "_",
    )


def _serialize_value(
    value: Any,
) -> Any:
    """Convert common scientific values into JSON-compatible objects."""
    if value is None or isinstance(
        value,
        (str, int, float, bool),
    ):
        return value

    if isinstance(
        value,
        Mapping,
    ):
        return {
            str(key): _serialize_value(
                item
            )
            for key, item in value.items()
        }

    if isinstance(
        value,
        (list, tuple),
    ):
        return [
            _serialize_value(
                item
            )
            for item in value
        ]

    if hasattr(
        value,
        "item",
    ):
        try:
            return _serialize_value(
                value.item()
            )
        except Exception:
            pass

    return str(
        value
    )


def _unique_strings(
    values: Iterable[str],
) -> list[str]:
    """Deduplicate strings while preserving insertion order."""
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


__all__ = [
    "ConsistencyAnalyzer",
    "ConsistencyResult",
    "VerificationEvidence",
    "analyze_consistency",
    "compare_verification_results",
]
