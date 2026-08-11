"""High-level mathematical verification tools for Numerawis.

This module provides two related interfaces:

* :class:`VerificationTool` for internal Python callers that may provide
  executable numerical/counterexample functions.
* :func:`verify_claim` for LLM/MCP callers. The latter accepts only
  serializable mathematical descriptions and never requires Python
  callables from the caller.

The public MCP interface is intentionally narrow. The LLM should describe
the mathematical claim, while Numerawis owns parsing, verification strategy,
sampling, precision, and execution.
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
    """Expose mathematical claim verification.

    Parameters
    ----------
    orchestrator:
        Optional verification orchestrator. Dependency injection is supported
        for testing and specialized deployments.
    """

    name = "verify_claim"

    description = (
        "Independently verify a mathematical claim using complementary "
        "symbolic, numerical, precision, and counterexample checks."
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
        """Verify a mathematical claim using the internal API.

        Parameters
        ----------
        claim:
            Human-readable mathematical claim.
        expression:
            Optional parsed symbolic expression.
        variables:
            Optional symbolic variables.
        numerical_function:
            Optional executable numerical verification function.
        numerical_points:
            Optional numerical evaluation points.
        counterexample_predicate:
            Optional executable counterexample predicate.
        counterexample_sampler:
            Optional candidate-point sampler.
        counterexample_domain:
            Optional domain predicate.
        precision_function:
            Optional executable high-precision function.
        precision_values:
            Optional precision levels.
        run_symbolic:
            Whether symbolic verification should be attempted.
        run_numerical:
            Whether numerical verification should be attempted.
        run_counterexamples:
            Whether counterexample search should be attempted.
        run_precision:
            Whether precision analysis should be attempted.
        metadata:
            Optional caller metadata.

        Returns
        -------
        dict
            Structured verification result.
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
        """Return the internal/public tool schema."""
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
                        "type": "string",
                        "description": (
                            "Optional symbolic expression used by "
                            "the verification engine."
                        ),
                    },
                    "variables": {
                        "type": "array",
                        "items": {
                            "type": "string",
                        },
                        "description": (
                            "Optional symbolic variable names."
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
                    "precision_values": {
                        "type": "array",
                        "items": {
                            "type": "integer",
                            "minimum": 1,
                        },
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
# MCP-safe public interface
# ----------------------------------------------------------------------


def verify_claim(
    claim: str,
    *,
    expression: str | None = None,
    variables: list[str] | None = None,
    domain: str | None = None,
    run_symbolic: bool = True,
    run_numerical: bool = True,
    run_counterexamples: bool = True,
    run_precision: bool = False,
    precision_values: list[int] | None = None,
) -> dict[str, Any]:
    """Verify a mathematical claim through a serializable interface.

    This is the intended high-level interface for MCP clients.

    Parameters
    ----------
    claim:
        Mathematical claim written in natural mathematical notation.
    expression:
        Optional explicit symbolic expression or equation.
    variables:
        Optional variable names.
    domain:
        Optional human-readable domain specification.
    run_symbolic:
        Enable symbolic verification.
    run_numerical:
        Enable numerical testing.
    run_counterexamples:
        Enable counterexample search.
    run_precision:
        Enable arbitrary-precision verification.
    precision_values:
        Optional precision levels.

    Returns
    -------
    dict
        Structured verification result.

    Notes
    -----
    ``domain`` is retained as semantic metadata until the dedicated parsing
    and domain-analysis layer is implemented. It is never silently converted
    into an executable Python predicate.
    """
    if not isinstance(
        claim,
        str,
    ) or not claim.strip():
        raise ModelValidationError(
            "claim must be a non-empty string."
        )

    if expression is not None and not isinstance(
        expression,
        str,
    ):
        raise ModelValidationError(
            "expression must be a string or None."
        )

    if variables is not None:
        if not isinstance(
            variables,
            list,
        ):
            raise ModelValidationError(
                "variables must be a list of strings or None."
            )

        if any(
            not isinstance(
                variable,
                str,
            )
            or not variable.strip()
            for variable in variables
        ):
            raise ModelValidationError(
                "variables must contain only non-empty strings."
            )

    if domain is not None and (
        not isinstance(
            domain,
            str,
        )
        or not domain.strip()
    ):
        raise ModelValidationError(
            "domain must be a non-empty string or None."
        )

    if precision_values is not None:
        if any(
            not isinstance(
                value,
                int,
            )
            or isinstance(
                value,
                bool,
            )
            or value <= 0
            for value in precision_values
        ):
            raise ModelValidationError(
                "precision_values must contain positive integers."
            )

    tool = get_verification_tool()

    metadata: dict[str, Any] = {}

    if domain is not None:
        metadata["domain"] = domain

    metadata["interface"] = "mcp"

    # The expression remains a string at this boundary. The parsing layer
    # will become responsible for converting it into the symbolic
    # representation consumed by the verification engines.
    return tool.execute(
        claim,
        expression=expression,
        variables=variables,
        run_symbolic=run_symbolic,
        run_numerical=run_numerical,
        run_counterexamples=run_counterexamples,
        run_precision=run_precision,
        precision_values=precision_values,
        metadata=metadata,
    )


# ----------------------------------------------------------------------
# Default tool
# ----------------------------------------------------------------------


_default_tool: VerificationTool | None = None


def get_verification_tool() -> VerificationTool:
    """Return the lazily initialized default verification tool."""
    global _default_tool

    if _default_tool is None:
        _default_tool = VerificationTool()

    return _default_tool


__all__ = [
    "VerificationTool",
    "get_verification_tool",
    "verify_claim",
]
