"""Models representing mathematical equations and equation systems."""

from __future__ import annotations

from dataclasses import dataclass

from numerawis.models.errors import ModelValidationError
from numerawis.models.expressions import Expression


@dataclass(frozen=True, slots=True)
class Equation:
    """A mathematical equation.

    Parameters
    ----------
    left:
        Left-hand-side expression.
    right:
        Right-hand-side expression.
    variables:
        Variables with respect to which the equation is interpreted.
    assumptions:
        Domain assumptions applying to the equation.
    """

    left: Expression
    right: Expression
    variables: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate equation consistency."""
        if self.left.syntax != self.right.syntax:
            raise ModelValidationError(
                "Equation sides must use the same syntax representation."
            )

        if self.variables:
            expression_variables = set(self.left.variables) | set(
                self.right.variables
            )

            missing = set(self.variables) - expression_variables

            if missing:
                raise ModelValidationError(
                    "Equation variables are not present in either expression: "
                    f"{sorted(missing)!r}."
                )

    def to_dict(self) -> dict[str, object]:
        """Serialize the equation."""
        return {
            "left": self.left.to_dict(),
            "right": self.right.to_dict(),
            "variables": list(self.variables),
            "assumptions": list(self.assumptions),
        }


@dataclass(frozen=True, slots=True)
class EquationSystem:
    """A system of mathematical equations.

    Parameters
    ----------
    equations:
        Equations comprising the system.
    variables:
        Variables to solve for.
    assumptions:
        Domain assumptions applying to the system.
    """

    equations: tuple[Equation, ...]
    variables: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate the equation system."""
        if not self.equations:
            raise ModelValidationError(
                "Equation system must contain at least one equation."
            )

        if self.variables:
            system_variables = {
                variable
                for equation in self.equations
                for variable in equation.variables
            }

            missing = set(self.variables) - system_variables

            if missing:
                raise ModelValidationError(
                    "System variables are not represented by the equations: "
                    f"{sorted(missing)!r}."
                )

    def to_dict(self) -> dict[str, object]:
        """Serialize the equation system."""
        return {
            "equations": [
                equation.to_dict()
                for equation in self.equations
            ],
            "variables": list(self.variables),
            "assumptions": list(self.assumptions),
        }