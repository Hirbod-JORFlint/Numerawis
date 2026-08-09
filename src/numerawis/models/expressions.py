"""Models representing mathematical expressions."""

from __future__ import annotations

from dataclasses import dataclass, field

from numerawis.models.errors import ModelValidationError


@dataclass(frozen=True, slots=True)
class Expression:
    """A normalized mathematical expression supplied to Numerawis.

    Parameters
    ----------
    expression:
        Expression represented as a string.
    variables:
        Variables explicitly associated with the expression.
    assumptions:
        Assumptions applying to the expression or its variables.
    syntax:
        Input syntax, such as ``"plain"`` or ``"latex"``.
    """

    expression: str
    variables: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    syntax: str = "plain"

    def __post_init__(self) -> None:
        """Validate the expression."""
        if not self.expression.strip():
            raise ModelValidationError(
                "Expression cannot be empty."
            )

        if not self.syntax.strip():
            raise ModelValidationError(
                "Expression syntax cannot be empty."
            )

        for variable in self.variables:
            if not variable.strip():
                raise ModelValidationError(
                    "Expression variables cannot be empty."
                )

    def to_dict(self) -> dict[str, object]:
        """Serialize the expression."""
        return {
            "expression": self.expression,
            "variables": list(self.variables),
            "assumptions": list(self.assumptions),
            "syntax": self.syntax,
        }