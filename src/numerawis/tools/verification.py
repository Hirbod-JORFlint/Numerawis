"""Public verification tool for the Numerawis toolkit.

This module exposes the high-level mathematical verification pipeline through
the Numerawis tool interface.

The implementation delegates verification to
:class:`numerawis.verification.orchestrator.VerificationOrchestrator` and
does not duplicate symbolic, numerical, precision, counterexample, or
consistency logic here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from numerawis.models.errors import ModelValidationError
from numerawis.verification.orchestrator import (
    VerificationOrchestrator,
    VerificationRequest,
)


class VerificationTool:
    """Expose mathematical claim verification as a Numerawis tool.

    Parameters
    ----------
    orchestrator:
        Optional verification orchestrator. Dependency injection is supported
        so callers and tests can provide a configured implementation.
    """

    name = "verify_claim"

    description = (
        "Verify a mathematical claim using independent symbolic, numerical, "
        "counterexample, precision, and consistency checks."
    )

    def __init__(
        self,
        orchestrator: VerificationOrchestrator | None = None,
    ) -> None:
        """Initialize the verification tool."""
        self.orchestrator = (
            orchestrator
            if orchestrator is not None
            else VerificationOrchestrator()
        )

    def execute(
        self,
        claim: str,
        *,
        expression: Any = None,
        variables: Sequence[Any] | None = None,
        numerical_function: Any = None,
        numerical_points: Sequence[Any] | None = None,
        counterexample_predicate: Any = None,
        counterexample_sampler: Any = None,
        counterexample_domain: Any = None,
        precision_function: Any = None,
        precision_values: Sequence[int] | None = None,
        run_symbolic: bool = True,
        run_numerical: bool = True,
        run_counterexamples: bool = True,
        run_precision: bool = False,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Verify a mathematical claim.

        Parameters
        ----------
        claim:
            Human-readable mathematical claim.
        expression:
            Optional symbolic representation of the claim.
        variables:
            Optional symbolic variables.
        numerical_function:
            Optional callable used by numerical verification.
        numerical_points:
            Optional points for numerical verification.
        counterexample_predicate:
            Optional predicate identifying violations of the claim.
        counterexample_sampler:
            Optional candidate-point sampler.
        counterexample_domain:
            Optional domain predicate.
        precision_function:
            Optional callable for precision analysis.
        precision_values:
            Optional positive integer precision levels.
        run_symbolic:
            Whether symbolic verification should be attempted.
        run_numerical:
            Whether numerical verification should be attempted.
        run_counterexamples:
            Whether counterexample search should be attempted.
        run_precision:
            Whether precision analysis should be attempted.
        metadata:
            Optional caller-supplied metadata.

        Returns
        -------
        dict
            Standard Numerawis verification result.

        Raises
        ------
        ModelValidationError
            If the claim or verification configuration is invalid.
        """
        if not isinstance(
            claim,
            str,
        ) or not claim.strip():
            raise ModelValidationError(
                "claim must be a non-empty string."
            )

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

        request.validate()

        return self.orchestrator.verify(
            request
        )

    def verify(
        self,
        claim: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Alias for :meth:`execute`."""
        return self.execute(
            claim,
            **kwargs,
        )

    def schema(self) -> dict[str, Any]:
        """Return the public tool schema."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": {
                "type": "object",
                "properties": {
                    "claim": {
                        "type": "string",
                        "description": (
                            "Mathematical claim to verify."
                        ),
                    },
                    "expression": {
                        "description": (
                            "Optional symbolic expression."
                        ),
                    },
                    "variables": {
                        "type": "array",
                        "description": (
                            "Optional symbolic variables."
                        ),
                    },
                    "numerical_points": {
                        "type": "array",
                        "description": (
                            "Optional numerical evaluation points."
                        ),
                    },
                    "precision_values": {
                        "type": "array",
                        "items": {
                            "type": "integer",
                            "minimum": 1,
                        },
                        "description": (
                            "Precision levels for precision analysis."
                        ),
                    },
                    "run_symbolic": {
                        "type": "boolean",
                        "default": True,
                    },
                    "run_numerical": {
                        "type": "boolean",
                        "default": True,
                    },
                    "run_counterexamples": {
                        "type": "boolean",
                        "default": True,
                    },
                    "run_precision": {
                        "type": "boolean",
                        "default": False,
                    },
                    "metadata": {
                        "type": "object",
                    },
                },
                "required": [
                    "claim",
                ],
            },
        }


# ----------------------------------------------------------------------
# Module-level convenience API
# ----------------------------------------------------------------------


_default_tool: VerificationTool | None = None


def get_verification_tool() -> VerificationTool:
    """Return the lazily initialized default verification tool."""
    global _default_tool

    if _default_tool is None:
        _default_tool = VerificationTool()

    return _default_tool


def verify_claim(
    claim: str,
    **kwargs: Any,
) -> dict[str, Any]:
    """Verify a mathematical claim using the default tool."""
    return get_verification_tool().execute(
        claim,
        **kwargs,
    )


__all__ = [
    "VerificationTool",
    "get_verification_tool",
    "verify_claim",
]
