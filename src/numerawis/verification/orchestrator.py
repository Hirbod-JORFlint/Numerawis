"""High-level orchestration of Numerawis mathematical verification.

This module coordinates the independent verification components and produces
one structured verification result suitable for the public Numerawis API.

The orchestrator deliberately does not implement symbolic algebra, numerical
evaluation, precision analysis, counterexample discovery, or consistency
analysis itself. Each concern remains delegated to its corresponding
verification component.

The resulting workflow is intentionally conservative:

* a discovered counterexample refutes a claim;
* contradictory independent evidence is reported as a conflict;
* agreement between independent methods strengthens evidence;
* failure to find a counterexample does not constitute proof;
* unavailable verification stages are reported rather than silently ignored.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from numerawis.models.errors import ModelValidationError
from numerawis.verification.consistency import (
    ConsistencyAnalyzer,
)
from numerawis.verification.counterexamples import (
    CounterexampleSearcher,
)
from numerawis.verification.numerical import (
    NumericalVerifier,
)
from numerawis.verification.precision import (
    PrecisionVerifier,
)
from numerawis.verification.symbolic import (
    SymbolicVerifier,
)


@dataclass
class VerificationRequest:
    """Configuration for one verification run.

    Parameters
    ----------
    claim:
        Human-readable description of the mathematical claim.
    expression:
        Optional symbolic expression or claim representation.
    variables:
        Optional symbolic variables associated with ``expression``.
    numerical_function:
        Optional callable used for numerical verification.
    numerical_points:
        Optional numerical points at which to evaluate the claim.
    counterexample_predicate:
        Optional predicate used to search for violations.
    counterexample_sampler:
        Optional candidate-point sampler.
    counterexample_domain:
        Optional domain predicate.
    precision_function:
        Optional callable used by the precision verifier.
    precision_values:
        Optional precision values to test.
    run_symbolic:
        Whether symbolic verification should be attempted.
    run_numerical:
        Whether numerical verification should be attempted.
    run_counterexamples:
        Whether counterexample search should be attempted.
    run_precision:
        Whether precision analysis should be attempted.
    metadata:
        Arbitrary request metadata.
    """

    claim: str
    expression: Any = None
    variables: Sequence[Any] | None = None
    numerical_function: Callable[..., Any] | None = None
    numerical_points: Sequence[Any] | None = None
    counterexample_predicate: Callable[..., Any] | None = None
    counterexample_sampler: Callable[..., Any] | None = None
    counterexample_domain: Callable[..., Any] | None = None
    precision_function: Callable[..., Any] | None = None
    precision_values: Sequence[int] | None = None
    run_symbolic: bool = True
    run_numerical: bool = True
    run_counterexamples: bool = True
    run_precision: bool = False
    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def validate(self) -> None:
        """Validate the verification request."""
        if not isinstance(
            self.claim,
            str,
        ) or not self.claim.strip():
            raise ModelValidationError(
                "claim must be a non-empty string."
            )

        flags = (
            self.run_symbolic,
            self.run_numerical,
            self.run_counterexamples,
            self.run_precision,
        )

        if not all(
            isinstance(
                flag,
                bool,
            )
            for flag in flags
        ):
            raise ModelValidationError(
                "Verification stage flags must be Boolean."
            )

        if self.numerical_function is not None and not callable(
            self.numerical_function
        ):
            raise ModelValidationError(
                "numerical_function must be callable."
            )

        if (
            self.counterexample_predicate is not None
            and not callable(
                self.counterexample_predicate
            )
        ):
            raise ModelValidationError(
                "counterexample_predicate must be callable."
            )

        if (
            self.counterexample_sampler is not None
            and not callable(
                self.counterexample_sampler
            )
        ):
            raise ModelValidationError(
                "counterexample_sampler must be callable."
            )

        if (
            self.counterexample_domain is not None
            and not callable(
                self.counterexample_domain
            )
        ):
            raise ModelValidationError(
                "counterexample_domain must be callable."
            )

        if (
            self.precision_function is not None
            and not callable(
                self.precision_function
            )
        ):
            raise ModelValidationError(
                "precision_function must be callable."
            )

        if self.precision_values is not None:
            if not self.precision_values:
                raise ModelValidationError(
                    "precision_values must not be empty."
                )

            if not all(
                isinstance(
                    value,
                    int,
                )
                and value > 0
                for value in self.precision_values
            ):
                raise ModelValidationError(
                    "precision_values must contain positive integers."
                )


@dataclass(frozen=True)
class VerificationReport:
    """Structured report returned by the verification orchestrator.

    Parameters
    ----------
    status:
        Final verification status.
    verdict:
        High-level mathematical verdict.
    claim:
        Original claim.
    stages:
        Results produced by individual verification stages.
    consistency:
        Cross-method consistency analysis.
    evidence_count:
        Number of available verification stages.
    warnings:
        Diagnostics generated during verification.
    metadata:
        Request metadata.
    """

    status: str
    verdict: str
    claim: str
    stages: dict[str, Any]
    consistency: dict[str, Any]
    evidence_count: int
    warnings: list[str]
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Convert the report to the public Numerawis result format."""
        return {
            "status": self.status,
            "result": self.verdict,
            "method": "verification_orchestrator",
            "precision": self._precision_label(),
            "error_estimate": None,
            "assumptions": [
                (
                    "Computational verification provides evidence and "
                    "does not replace mathematical proof unless a formal "
                    "method establishes the required proposition."
                )
            ],
            "warnings": list(self.warnings),
            "verification": {
                "claim": self.claim,
                "stages": self.stages,
                "consistency": self.consistency,
                "evidence_count": self.evidence_count,
                "verdict": self.verdict,
            },
            "metadata": self.metadata,
        }

    def _precision_label(self) -> str:
        """Determine the precision label represented by the report."""
        precision_result = self.stages.get(
            "precision"
        )

        if isinstance(
            precision_result,
            Mapping,
        ):
            value = precision_result.get(
                "precision"
            )

            if value is not None:
                return str(
                    value
                )

        return "mixed"


class VerificationOrchestrator:
    """Coordinate independent mathematical verification methods.

    Parameters
    ----------
    symbolic_verifier:
        Symbolic verification component.
    numerical_verifier:
        Numerical verification component.
    counterexample_searcher:
        Counterexample-search component.
    precision_verifier:
        Precision-analysis component.
    consistency_analyzer:
        Cross-method consistency component.
    """

    name = "verification_orchestrator"

    def __init__(
        self,
        *,
        symbolic_verifier: SymbolicVerifier | None = None,
        numerical_verifier: NumericalVerifier | None = None,
        counterexample_searcher: CounterexampleSearcher | None = None,
        precision_verifier: PrecisionVerifier | None = None,
        consistency_analyzer: ConsistencyAnalyzer | None = None,
    ) -> None:
        """Initialize the verification orchestrator."""
        self.symbolic_verifier = (
            symbolic_verifier
            if symbolic_verifier is not None
            else SymbolicVerifier()
        )

        self.numerical_verifier = (
            numerical_verifier
            if numerical_verifier is not None
            else NumericalVerifier()
        )

        self.counterexample_searcher = (
            counterexample_searcher
            if counterexample_searcher is not None
            else CounterexampleSearcher()
        )

        self.precision_verifier = (
            precision_verifier
            if precision_verifier is not None
            else PrecisionVerifier()
        )

        self.consistency_analyzer = (
            consistency_analyzer
            if consistency_analyzer is not None
            else ConsistencyAnalyzer()
        )

    def verify(
        self,
        request: VerificationRequest,
    ) -> dict[str, Any]:
        """Execute the configured verification pipeline.

        Parameters
        ----------
        request:
            Verification configuration.

        Returns
        -------
        dict
            Structured verification report.
        """
        if not isinstance(
            request,
            VerificationRequest,
        ):
            raise ModelValidationError(
                "request must be a VerificationRequest."
            )

        request.validate()

        stages: dict[str, Any] = {}
        warnings: list[str] = []

        if request.run_symbolic:
            self._run_stage(
                stages,
                warnings,
                "symbolic",
                lambda: self._verify_symbolic(
                    request
                ),
            )

        if request.run_numerical:
            self._run_stage(
                stages,
                warnings,
                "numerical",
                lambda: self._verify_numerical(
                    request
                ),
            )

        if request.run_counterexamples:
            self._run_stage(
                stages,
                warnings,
                "counterexamples",
                lambda: self._verify_counterexamples(
                    request
                ),
            )

        if request.run_precision:
            self._run_stage(
                stages,
                warnings,
                "precision",
                lambda: self._verify_precision(
                    request
                ),
            )

        consistency = self._analyze_consistency(
            stages,
            warnings,
        )

        report = self._build_report(
            claim=request.claim,
            stages=stages,
            consistency=consistency,
            warnings=warnings,
            metadata=request.metadata,
        )

        return report.to_dict()

    def verify_claim(
        self,
        claim: str,
        *,
        expression: Any = None,
        variables: Sequence[Any] | None = None,
        numerical_function: Callable[..., Any] | None = None,
        numerical_points: Sequence[Any] | None = None,
        counterexample_predicate: Callable[..., Any] | None = None,
        counterexample_sampler: Callable[..., Any] | None = None,
        counterexample_domain: Callable[..., Any] | None = None,
        precision_function: Callable[..., Any] | None = None,
        precision_values: Sequence[int] | None = None,
        run_symbolic: bool = True,
        run_numerical: bool = True,
        run_counterexamples: bool = True,
        run_precision: bool = False,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Convenience interface for verifying a claim.

        Parameters
        ----------
        claim:
            Human-readable mathematical claim.
        expression:
            Optional symbolic expression or proposition.
        variables:
            Optional symbolic variables.
        numerical_function:
            Optional numerical evaluation callable.
        numerical_points:
            Optional points for numerical evaluation.
        counterexample_predicate:
            Optional counterexample predicate.
        counterexample_sampler:
            Optional candidate sampler.
        counterexample_domain:
            Optional domain predicate.
        precision_function:
            Optional precision-analysis callable.
        precision_values:
            Optional precision levels.
        run_symbolic:
            Enable symbolic verification.
        run_numerical:
            Enable numerical verification.
        run_counterexamples:
            Enable counterexample search.
        run_precision:
            Enable precision analysis.
        metadata:
            Optional metadata.

        Returns
        -------
        dict
            Structured verification report.
        """
        request = VerificationRequest(
            claim=claim,
            expression=expression,
            variables=variables,
            numerical_function=numerical_function,
            numerical_points=numerical_points,
            counterexample_predicate=counterexample_predicate,
            counterexample_sampler=counterexample_sampler,
            counterexample_domain=counterexample_domain,
            precision_function=precision_function,
            precision_values=precision_values,
            run_symbolic=run_symbolic,
            run_numerical=run_numerical,
            run_counterexamples=run_counterexamples,
            run_precision=run_precision,
            metadata=dict(
                metadata
                if metadata is not None
                else {}
            ),
        )

        return self.verify(
            request
        )

    # ------------------------------------------------------------------
    # Stage execution
    # ------------------------------------------------------------------

    def _verify_symbolic(
        self,
        request: VerificationRequest,
    ) -> dict[str, Any]:
        """Run the symbolic verification stage.

        Uses ``SymbolicVerifier.verify_identity`` when the expression is
        a difference expression (should simplify to zero), or
        ``SymbolicVerifier.verify_equality`` when the expression contains
        an equation.
        """
        if request.expression is None:
            return self._stage_not_available(
                "No symbolic expression was supplied."
            )

        verifier = self.symbolic_verifier

        # The expression may itself be an equation string like
        # "LHS = RHS".  Detect this and route to the appropriate
        # verifier method.
        expr_str = (
            str(request.expression)
            if not isinstance(request.expression, str)
            else request.expression
        )

        eq_split = _split_top_level_equation(expr_str)

        if eq_split is not None:
            lhs_text, rhs_text = eq_split

            return self._call_first_supported(
                verifier,
                ("verify_equality",),
                left=lhs_text,
                right=rhs_text,
            )

        # Fallback: treat the expression as something that should
        # simplify to zero (identity check).
        variable = None

        if request.variables and len(request.variables) == 1:
            variable = request.variables[0]

        return self._call_first_supported(
            verifier,
            ("verify_identity",),
            expression=expr_str,
            variable=variable,
        )

    def _verify_numerical(
        self,
        request: VerificationRequest,
    ) -> dict[str, Any]:
        """Run the numerical verification stage.

        Uses ``NumericalVerifier.verify_residual`` to test whether the
        supplied numerical function evaluates close to zero.
        """
        if request.numerical_function is None:
            return self._stage_not_available(
                "No numerical function was supplied."
            )

        verifier = self.numerical_verifier

        # verify_residual requires either explicit points or bounds for
        # random sampling.  When the caller did not supply points, we
        # use a default bounded domain for random testing.
        numerical_points = request.numerical_points

        if numerical_points is None:
            num_vars = (
                len(request.variables)
                if request.variables
                else 1
            )
            bounds = [
                (-10.0, 10.0)
                for _ in range(num_vars)
            ]

            return self._call_first_supported(
                verifier,
                ("verify_residual",),
                residual=request.numerical_function,
                bounds=bounds,
                samples=1000,
            )

        return self._call_first_supported(
            verifier,
            ("verify_residual",),
            residual=request.numerical_function,
            points=numerical_points,
        )

    def _verify_counterexamples(
        self,
        request: VerificationRequest,
    ) -> dict[str, Any]:
        """Run the counterexample-search stage.

        When no explicit sampler is provided, the search uses the same
        [-10, 10] default bounds as the numerical verification stage to
        ensure the search domain is consistent.
        """
        if request.counterexample_predicate is None:
            return self._stage_not_available(
                "No counterexample predicate was supplied."
            )

        import random as _random

        sampler = request.counterexample_sampler

        if sampler is None and request.variables:
            num_vars = len(request.variables)
            default_bounds = (-10.0, 10.0)

            def _default_sampler(
                rng: _random.Random,
            ) -> tuple[float, ...]:
                return tuple(
                    rng.uniform(
                        default_bounds[0],
                        default_bounds[1],
                    )
                    for _ in range(num_vars)
                )

            sampler = _default_sampler

        result = self.counterexample_searcher.search(
            request.counterexample_predicate,
            sampler=sampler,
            domain=request.counterexample_domain,
            claim=request.claim,
            violation_tolerance=1e-10, # set to zero for strict detection
        )

        return result

    def _verify_precision(
        self,
        request: VerificationRequest,
    ) -> dict[str, Any]:
        """Run the precision-analysis stage."""
        if request.precision_function is None:
            return self._stage_not_available(
                "No precision function was supplied."
            )

        verifier = self.precision_verifier

        return self._call_first_supported(
            verifier,
            (
                "verify",
                "analyze",
                "check",
            ),
            function=request.precision_function,
            precisions=request.precision_values,
            claim=request.claim,
        )

    # ------------------------------------------------------------------
    # Consistency and verdict
    # ------------------------------------------------------------------

    def _analyze_consistency(
        self,
        stages: Mapping[str, Any],
        warnings: list[str],
    ) -> dict[str, Any]:
        """Analyze consistency among completed verification stages."""
        available = {
            name: result
            for name, result in stages.items()
            if isinstance(
                result,
                Mapping,
            )
            and result.get(
                "status"
            ) != "not_available"
        }

        if not available:
            return {
                "status": "inconclusive",
                "result": "insufficient_evidence",
                "method": "verification_consistency",
                "verification": {
                    "consistency_checked": False
                },
                "warnings": [
                    "No verification stage produced usable evidence."
                ],
            }

        try:
            return self.consistency_analyzer.analyze(
                available
            )
        except Exception as exc:
            warnings.append(
                "Consistency analysis failed: "
                f"{exc}"
            )

            return {
                "status": "inconclusive",
                "result": "consistency_analysis_failed",
                "method": "verification_consistency",
                "verification": {
                    "consistency_checked": False
                },
                "warnings": [
                    str(
                        exc
                    )
                ],
            }

    def _build_report(
        self,
        *,
        claim: str,
        stages: Mapping[str, Any],
        consistency: Mapping[str, Any],
        warnings: Sequence[str],
        metadata: Mapping[str, Any],
    ) -> VerificationReport:
        """Construct the final high-level verification report."""
        verdict = self._determine_verdict(
            stages,
            consistency,
        )

        status = self._status_for_verdict(
            verdict
        )

        combined_warnings = list(
            warnings
        )

        for warning in self._collect_stage_warnings(
            stages
        ):
            if warning not in combined_warnings:
                combined_warnings.append(
                    warning
                )

        combined_warnings.extend(
            self._collect_stage_warnings(
                {
                    "consistency": consistency
                }
            )
        )

        return VerificationReport(
            status=status,
            verdict=verdict,
            claim=claim,
            stages=dict(
                stages
            ),
            consistency=dict(
                consistency
            ),
            evidence_count=sum(
                1
                for result in stages.values()
                if self._is_evidence_result(
                    result
                )
            ),
            warnings=_unique_strings(
                combined_warnings
            ),
            metadata=dict(
                metadata
            ),
        )

    @staticmethod
    def _determine_verdict(
        stages: Mapping[str, Any],
        consistency: Mapping[str, Any],
    ) -> str:
        """Determine the conservative final mathematical verdict.

        The verdict logic considers evidence from all available stages
        in priority order:

        1. Counterexample discovery always refutes.
        2. Cross-method consistency analysis provides the primary signal.
        3. When only one method ran (``limited_support``), the verdict
           falls back to the explicit stage result — a definitive symbolic
           verification or refutation is still conclusive even without
           independent numerical confirmation (e.g. for constant-only
           claims where numerical sampling is impossible).
        """
        counterexample = stages.get(
            "counterexamples"
        )

        if isinstance(
            counterexample,
            Mapping,
        ):
            if counterexample.get(
                "status"
            ) == "refuted":
                return "refuted"

            if counterexample.get(
                "result"
            ) == "counterexample_found":
                return "refuted"

        consistency_result = consistency.get(
            "result"
        )

        if consistency_result == "refuted":
            return "refuted"

        if consistency_result == "conflicting_evidence":
            return "conflicting_evidence"

        if consistency_result == "strong_support":
            symbolic = stages.get(
                "symbolic"
            )

            if (
                isinstance(
                    symbolic,
                    Mapping,
                )
                and symbolic.get(
                    "status"
                ) == "verified"
            ):
                return "verified"

            return "numerically_supported"

        if consistency_result in {
            "limited_support",
            "insufficient_agreement",
        }:
            # When only one verification method produced evidence
            # (e.g. constant-only claims where numerical testing is
            # impossible), trust the explicit stage result if it is
            # definitive.  A symbolic proof or disproof is still
            # conclusive even without independent numerical confirmation.
            if _stage_is_verified(
                stages.get(
                    "symbolic"
                )
            ):
                return "verified"

            if _stage_is_refuted(
                stages.get(
                    "symbolic"
                )
            ):
                return "refuted"

            # Also check numerical stage when symbolic is inconclusive
            # but numerical is definitive.
            if _stage_is_refuted(
                stages.get(
                    "numerical"
                )
            ):
                return "refuted"

            if _stage_is_verified(
                stages.get(
                    "numerical"
                )
            ):
                return "numerically_supported"

            return "inconclusive"

        if consistency_result == "insufficient_evidence":
            # Even with insufficient evidence from consistency analysis,
            # check if any individual stage produced a definitive result.
            if _stage_is_verified(
                stages.get(
                    "symbolic"
                )
            ):
                return "verified"

            if _stage_is_refuted(
                stages.get(
                    "symbolic"
                )
            ):
                return "refuted"

            return "inconclusive"

        # Fall back to explicit formal evidence if consistency analysis did
        # not produce a usable conclusion.
        if _stage_is_verified(
            stages.get(
                "symbolic"
            )
        ):
            return "verified"

        if _stage_is_refuted(
            stages.get(
                "symbolic"
            )
        ):
            return "refuted"

        return "inconclusive"

    @staticmethod
    def _status_for_verdict(
        verdict: str,
    ) -> str:
        """Map a high-level verdict to a standard status."""
        if verdict == "verified":
            return "verified"

        if verdict == "refuted":
            return "refuted"

        if verdict == "numerically_supported":
            return "verified_numerically"

        if verdict == "conflicting_evidence":
            return "conflict"

        return "inconclusive"

    # ------------------------------------------------------------------
    # Defensive stage execution
    # ------------------------------------------------------------------

    @staticmethod
    def _run_stage(
        stages: dict[str, Any],
        warnings: list[str],
        name: str,
        function: Callable[[], dict[str, Any]],
    ) -> None:
        """Execute one verification stage defensively."""
        try:
            result = function()

            if not isinstance(
                result,
                Mapping,
            ):
                raise ModelValidationError(
                    f"Verification stage '{name}' returned "
                    "a non-mapping result."
                )

            stages[name] = dict(
                result
            )
        except Exception as exc:
            stages[name] = {
                "status": "error",
                "result": "stage_failed",
                "method": name,
                "precision": "unknown",
                "error_estimate": None,
                "assumptions": [],
                "warnings": [
                    str(
                        exc
                    )
                ],
                "verification": {
                    "stage_failed": True
                },
            }

            warnings.append(
                f"Verification stage '{name}' failed: {exc}"
            )

    @staticmethod
    def _call_first_supported(
        verifier: Any,
        method_names: Sequence[str],
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Call the first supported verifier API.

        The adapter exists to keep the orchestrator compatible with the
        already implemented verification components without imposing a
        second parallel interface on them.
        """
        for method_name in method_names:
            method = getattr(
                verifier,
                method_name,
                None,
            )

            if not callable(
                method
            ):
                continue

            filtered_kwargs = {
                key: value
                for key, value in kwargs.items()
                if value is not None
            }

            try:
                result = method(
                    **filtered_kwargs
                )
            except TypeError as first_error:
                # Some verifier implementations expose positional APIs.
                # Retry only when a compatible positional fallback exists.
                try:
                    result = method(
                        filtered_kwargs
                    )
                except TypeError:
                    raise first_error from None

            if not isinstance(
                result,
                Mapping,
            ):
                return {
                    "status": "success",
                    "result": result,
                    "method": method_name,
                    "precision": "unknown",
                    "error_estimate": None,
                    "assumptions": [],
                    "warnings": [],
                    "verification": {},
                }

            return dict(
                result
            )

        raise ModelValidationError(
            "Verifier does not expose a supported API. "
            f"Expected one of: {', '.join(method_names)}."
        )

    @staticmethod
    def _stage_not_available(
        reason: str,
    ) -> dict[str, Any]:
        """Create a standard unavailable-stage result."""
        return {
            "status": "not_available",
            "result": "not_checked",
            "method": "verification_stage",
            "precision": "unknown",
            "error_estimate": None,
            "assumptions": [],
            "warnings": [
                reason
            ],
            "verification": {
                "available": False
            },
        }

    @staticmethod
    def _is_evidence_result(
        result: Any,
    ) -> bool:
        """Determine whether a stage produced usable evidence."""
        if not isinstance(
            result,
            Mapping,
        ):
            return False

        return result.get(
            "status"
        ) not in {
            "not_available",
            "error",
        }

    @staticmethod
    def _collect_stage_warnings(
        stages: Mapping[str, Any],
    ) -> list[str]:
        """Collect warnings from nested stage results."""
        warnings: list[str] = []

        for result in stages.values():
            if not isinstance(
                result,
                Mapping,
            ):
                continue

            stage_warnings = result.get(
                "warnings",
                [],
            )

            if isinstance(
                stage_warnings,
                Sequence,
            ) and not isinstance(
                stage_warnings,
                (str, bytes),
            ):
                warnings.extend(
                    str(
                        warning
                    )
                    for warning in stage_warnings
                )

        return warnings


# ----------------------------------------------------------------------
# Convenience API
# ----------------------------------------------------------------------


def verify_claim(
    claim: str,
    *,
    expression: Any = None,
    variables: Sequence[Any] | None = None,
    numerical_function: Callable[..., Any] | None = None,
    numerical_points: Sequence[Any] | None = None,
    counterexample_predicate: Callable[..., Any] | None = None,
    counterexample_sampler: Callable[..., Any] | None = None,
    counterexample_domain: Callable[..., Any] | None = None,
    precision_function: Callable[..., Any] | None = None,
    precision_values: Sequence[int] | None = None,
    run_symbolic: bool = True,
    run_numerical: bool = True,
    run_counterexamples: bool = True,
    run_precision: bool = False,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify a mathematical claim using the configured pipeline."""
    return VerificationOrchestrator().verify_claim(
        claim,
        expression=expression,
        variables=variables,
        numerical_function=numerical_function,
        numerical_points=numerical_points,
        counterexample_predicate=counterexample_predicate,
        counterexample_sampler=counterexample_sampler,
        counterexample_domain=counterexample_domain,
        precision_function=precision_function,
        precision_values=precision_values,
        run_symbolic=run_symbolic,
        run_numerical=run_numerical,
        run_counterexamples=run_counterexamples,
        run_precision=run_precision,
        metadata=metadata,
    )


# ----------------------------------------------------------------------
# Private helpers
# ----------------------------------------------------------------------


def _split_top_level_equation(
    text: str,
) -> tuple[str, str] | None:
    """Split ``text`` on the last top-level ``=`` sign.

    Returns ``(lhs, rhs)`` or ``None`` when no top-level ``=`` is found.
    """
    depth = 0
    positions: list[int] = []

    for idx, ch in enumerate(text):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == "=" and depth == 0:
            if idx + 1 < len(text) and text[idx + 1] == "=":
                continue
            if idx > 0 and text[idx - 1] == "=":
                continue
            positions.append(idx)

    if not positions:
        return None

    pos = positions[-1]
    lhs = text[:pos].strip()
    rhs = text[pos + 1 :].strip()

    if not lhs or not rhs:
        return None

    return (lhs, rhs)


def _stage_is_verified(
    result: Any,
) -> bool:
    """Check whether a stage explicitly reports verification."""
    if not isinstance(
        result,
        Mapping,
    ):
        return False

    return result.get(
        "status"
    ) in {
        "verified",
        "passed",
    } or result.get(
        "result"
    ) in {
        "verified",
        "passed",
        "true",
    }


def _stage_is_refuted(
    result: Any,
) -> bool:
    """Check whether a stage explicitly reports refutation."""
    if not isinstance(
        result,
        Mapping,
    ):
        return False

    return result.get(
        "status"
    ) in {
        "refuted",
        "failed",
    } or result.get(
        "result"
    ) in {
        "refuted",
        "failed",
        "false",
        "counterexample_found",
    }


def _unique_strings(
    values: Sequence[str],
) -> list[str]:
    """Deduplicate strings while preserving order."""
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
    "VerificationOrchestrator",
    "VerificationReport",
    "VerificationRequest",
    "verify_claim",
]
