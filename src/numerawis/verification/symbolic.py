"""Symbolic verification utilities for Numerawis.

This module provides independent symbolic checks for mathematical claims.
It is intentionally implemented above the SymPy engine so that callers
receive verification-oriented results rather than raw SymPy operations.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import sympy as sp

from numerawis.engines.sympy import SympyEngine
from numerawis.models.errors import ModelValidationError


@dataclass(frozen=True)
class SymbolicVerificationResult:
    """Structured result of a symbolic verification operation.

    Parameters
    ----------
    status:
        Verification status, such as ``"verified"``, ``"refuted"``,
        or ``"inconclusive"``.
    claim:
        Original mathematical claim.
    normalized_claim:
        Canonical symbolic representation used for verification.
    equivalent:
        Whether the compared symbolic expressions were proven equivalent.
    method:
        Symbolic verification method used.
    evidence:
        Human-readable and machine-readable supporting information.
    warnings:
        Diagnostics that may affect interpretation.
    """

    status: str
    claim: str
    normalized_claim: str
    equivalent: bool | None
    method: str
    evidence: dict[str, Any]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Convert the verification result into a JSON-compatible mapping."""
        return {
            "status": self.status,
            "claim": self.claim,
            "normalized_claim": self.normalized_claim,
            "equivalent": self.equivalent,
            "method": self.method,
            "evidence": self.evidence,
            "warnings": self.warnings,
        }


class SymbolicVerifier:
    """Perform symbolic mathematical verification using SymPy.

    The verifier provides operations for:

    * equality verification,
    * inequality verification where symbolic proof is available,
    * expression equivalence,
    * identity checking,
    * substitution-based claim checking,
    * symbolic equation consistency.

    The class does not expose the underlying SymPy engine directly.
    """

    name = "symbolic_verifier"

    def __init__(
        self,
        engine: SympyEngine | None = None,
    ) -> None:
        """Initialize the symbolic verifier.

        Parameters
        ----------
        engine:
            Optional SymPy backend instance. Supplying an engine allows
            dependency injection and testing without changing the verifier API.
        """
        self._engine = (
            engine
            if engine is not None
            else SympyEngine()
        )

    # ------------------------------------------------------------------
    # Public verification API
    # ------------------------------------------------------------------

    def verify_equality(
        self,
        left: str | sp.Basic,
        right: str | sp.Basic,
        *,
        assumptions: Mapping[str, Any] | None = None,
        claim: str | None = None,
    ) -> dict[str, Any]:
        """Verify symbolic equality of two expressions.

        The primary test simplifies the symbolic difference

        ``left - right``

        and checks whether it is identically zero.

        Parameters
        ----------
        left:
            Left-hand mathematical expression.
        right:
            Right-hand mathematical expression.
        assumptions:
            Optional symbol assumptions used during verification.
        claim:
            Optional textual representation of the complete claim.

        Returns
        -------
        dict
            Structured symbolic verification result.
        """
        left_expr = self._parse_expression(
            left
        )
        right_expr = self._parse_expression(
            right
        )

        normalized_left = self._apply_assumptions(
            left_expr,
            assumptions,
        )
        normalized_right = self._apply_assumptions(
            right_expr,
            assumptions,
        )

        difference = sp.simplify(
            normalized_left - normalized_right
        )

        simplified_left = sp.simplify(
            normalized_left
        )
        simplified_right = sp.simplify(
            normalized_right
        )

        equivalent = self._is_zero(
            difference
        )

        textual_claim = (
            claim
            if claim is not None
            else (
                f"{sp.sstr(left_expr)} = "
                f"{sp.sstr(right_expr)}"
            )
        )

        if equivalent is True:
            status = "verified"
        elif equivalent is False:
            status = "refuted"
        else:
            status = "inconclusive"

        warnings = self._collect_expression_warnings(
            left_expr,
            right_expr,
            assumptions,
        )

        result = SymbolicVerificationResult(
            status=status,
            claim=textual_claim,
            normalized_claim=(
                f"{sp.sstr(simplified_left)} = "
                f"{sp.sstr(simplified_right)}"
            ),
            equivalent=equivalent,
            method="sympy_symbolic_simplification",
            evidence={
                "left": sp.sstr(left_expr),
                "right": sp.sstr(right_expr),
                "simplified_left": sp.sstr(
                    simplified_left
                ),
                "simplified_right": sp.sstr(
                    simplified_right
                ),
                "difference": sp.sstr(
                    difference
                ),
                "difference_is_zero": equivalent,
                "assumptions": self._serialize_assumptions(
                    assumptions
                ),
            },
            warnings=warnings,
        )

        return self._with_common_metadata(
            result
        )

    def verify_identity(
        self,
        expression: str | sp.Basic,
        *,
        variable: str | sp.Symbol | None = None,
        assumptions: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Determine whether an expression is symbolically identical to zero.

        Parameters
        ----------
        expression:
            Expression that should simplify to zero.
        variable:
            Optional variable associated with the identity.
        assumptions:
            Optional symbol assumptions.

        Returns
        -------
        dict
            Structured verification result.
        """
        symbolic = self._parse_expression(
            expression
        )

        if variable is not None:
            symbol = self._coerce_symbol(
                variable
            )
        else:
            symbol = None

        normalized = self._apply_assumptions(
            symbolic,
            assumptions,
        )

        simplified = sp.simplify(
            normalized
        )

        equivalent = self._is_zero(
            simplified
        )

        if equivalent is True:
            status = "verified"
        elif equivalent is False:
            status = "refuted"
        else:
            status = "inconclusive"

        warnings: list[str] = []

        if symbol is not None and symbol not in symbolic.free_symbols:
            warnings.append(
                "The supplied variable does not occur in the expression."
            )

        result = SymbolicVerificationResult(
            status=status,
            claim=(
                f"{sp.sstr(symbolic)} = 0"
            ),
            normalized_claim=(
                f"{sp.sstr(simplified)} = 0"
            ),
            equivalent=equivalent,
            method="sympy_identity_simplification",
            evidence={
                "expression": sp.sstr(symbolic),
                "simplified_expression": sp.sstr(
                    simplified
                ),
                "is_zero": equivalent,
                "variable": (
                    None
                    if symbol is None
                    else symbol.name
                ),
                "assumptions": self._serialize_assumptions(
                    assumptions
                ),
            },
            warnings=warnings,
        )

        return self._with_common_metadata(
            result
        )

    def compare_expressions(
        self,
        expressions: Sequence[str | sp.Basic],
        *,
        assumptions: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compare several expressions for symbolic equivalence.

        Parameters
        ----------
        expressions:
            Sequence of expressions to compare.
        assumptions:
            Optional symbol assumptions.

        Returns
        -------
        dict
            Structured comparison result.
        """
        if len(expressions) < 2:
            raise ModelValidationError(
                "At least two expressions are required."
            )

        parsed = [
            self._parse_expression(
                expression
            )
            for expression in expressions
        ]

        normalized = [
            self._apply_assumptions(
                expression,
                assumptions,
            )
            for expression in parsed
        ]

        simplified = [
            sp.simplify(
                expression
            )
            for expression in normalized
        ]

        reference = simplified[0]

        equivalence: list[bool | None] = []

        for expression in simplified[1:]:
            difference = sp.simplify(
                reference - expression
            )

            equivalence.append(
                self._is_zero(
                    difference
                )
            )

        if all(
            result is True
            for result in equivalence
        ):
            status = "verified"
            equivalent: bool | None = True
        elif any(
            result is False
            for result in equivalence
        ):
            status = "refuted"
            equivalent = False
        else:
            status = "inconclusive"
            equivalent = None

        warnings = self._collect_expression_warnings(
            *parsed
        )

        return self._with_common_metadata(
            SymbolicVerificationResult(
                status=status,
                claim="All supplied expressions are equivalent.",
                normalized_claim=" = ".join(
                    sp.sstr(expression)
                    for expression in simplified
                ),
                equivalent=equivalent,
                method="sympy_multi_expression_equivalence",
                evidence={
                    "expressions": [
                        sp.sstr(expression)
                        for expression in parsed
                    ],
                    "simplified_expressions": [
                        sp.sstr(expression)
                        for expression in simplified
                    ],
                    "pairwise_reference_results": equivalence,
                    "assumptions": self._serialize_assumptions(
                        assumptions
                    ),
                },
                warnings=warnings,
            )
        )

    def verify_equation(
        self,
        equation: str | sp.Equality,
        *,
        variables: str | Sequence[str | sp.Symbol] | None = None,
        assumptions: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Check whether a symbolic equation is internally consistent.

        This operation solves the equation and reports whether SymPy obtains
        at least one symbolic solution.

        Parameters
        ----------
        equation:
            Equation or expression representing an equation.
        variables:
            Variables for which solutions should be obtained.
        assumptions:
            Optional symbol assumptions.

        Returns
        -------
        dict
            Structured equation-consistency result.
        """
        symbolic = self._parse_expression(
            equation
        )

        normalized = self._apply_assumptions(
            symbolic,
            assumptions,
        )

        if variables is None:
            symbols = sorted(
                normalized.free_symbols,
                key=lambda symbol: symbol.name,
            )
        elif isinstance(
            variables,
            (str, sp.Symbol),
        ):
            symbols = [
                self._coerce_symbol(
                    variables
                )
            ]
        else:
            symbols = [
                self._coerce_symbol(
                    variable
                )
                for variable in variables
            ]

        if not symbols:
            raise ModelValidationError(
                "At least one equation variable is required."
            )

        try:
            solutions = self._engine.solve(
                normalized,
                symbols,
            )
        except Exception as exc:
            return self._with_common_metadata(
                SymbolicVerificationResult(
                    status="inconclusive",
                    claim=sp.sstr(symbolic),
                    normalized_claim=sp.sstr(
                        normalized
                    ),
                    equivalent=None,
                    method="sympy_equation_solving",
                    evidence={
                        "variables": [
                            symbol.name
                            for symbol in symbols
                        ],
                        "solver_error": str(exc),
                    },
                    warnings=[
                        "The symbolic solver could not determine "
                        "whether the equation is consistent."
                    ],
                )
            )

        has_solution = bool(
            solutions
        )

        status = (
            "verified"
            if has_solution
            else "refuted"
        )

        return self._with_common_metadata(
            SymbolicVerificationResult(
                status=status,
                claim=sp.sstr(symbolic),
                normalized_claim=sp.sstr(
                    normalized
                ),
                equivalent=has_solution,
                method="sympy_equation_solving",
                evidence={
                    "variables": [
                        symbol.name
                        for symbol in symbols
                    ],
                    "solutions": [
                        self._serialize_sympy(
                            solution
                        )
                        for solution in solutions
                    ],
                    "solution_count": len(
                        solutions
                    ),
                },
                warnings=[],
            )
        )

    def verify_derivative(
        self,
        expression: str | sp.Basic,
        variable: str | sp.Symbol,
        proposed_derivative: str | sp.Basic,
        *,
        order: int = 1,
        assumptions: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Verify a proposed symbolic derivative.

        Parameters
        ----------
        expression:
            Original expression.
        variable:
            Differentiation variable.
        proposed_derivative:
            Proposed derivative expression.
        order:
            Derivative order.
        assumptions:
            Optional symbol assumptions.

        Returns
        -------
        dict
            Structured derivative verification result.
        """
        if order < 1:
            raise ModelValidationError(
                "Derivative order must be at least 1."
            )

        derivative = self._engine.differentiate(
            expression,
            variable,
            order=order,
        )

        return self.verify_equality(
            derivative,
            self._parse_expression(
                proposed_derivative
            ),
            assumptions=assumptions,
            claim=(
                f"d^{order}/d{self._coerce_symbol(variable)}^"
                f"{order}({sp.sstr(self._parse_expression(expression))}) "
                f"= {sp.sstr(self._parse_expression(proposed_derivative))}"
            ),
        )

    def verify_integral(
        self,
        expression: str | sp.Basic,
        variable: str | sp.Symbol,
        proposed_integral: str | sp.Basic,
        *,
        assumptions: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Verify a proposed indefinite integral by differentiation.

        An arbitrary additive constant is permitted.

        Parameters
        ----------
        expression:
            Integrand.
        variable:
            Integration variable.
        proposed_integral:
            Proposed antiderivative.
        assumptions:
            Optional symbol assumptions.

        Returns
        -------
        dict
            Structured integral verification result.
        """
        integrand = self._parse_expression(
            expression
        )
        antiderivative = self._parse_expression(
            proposed_integral
        )
        symbol = self._coerce_symbol(
            variable
        )

        derived = sp.diff(
            antiderivative,
            symbol,
        )

        result = self.verify_equality(
            derived,
            integrand,
            assumptions=assumptions,
            claim=(
                f"d/d{symbol}({sp.sstr(antiderivative)}) "
                f"= {sp.sstr(integrand)}"
            ),
        )

        result["evidence"]["verification_target"] = (
            "derivative_of_proposed_antiderivative"
        )

        return result

    def verify_limit(
        self,
        expression: str | sp.Basic,
        variable: str | sp.Symbol,
        point: Any,
        proposed_limit: str | sp.Basic,
        *,
        direction: str = "+-",
        assumptions: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Verify a proposed symbolic limit."""
        symbol = self._coerce_symbol(
            variable
        )

        computed = self._engine.limit(
            expression,
            symbol,
            point,
            direction=direction,
        )

        return self.verify_equality(
            computed,
            self._parse_expression(
                proposed_limit
            ),
            assumptions=assumptions,
            claim=(
                f"lim_{{{symbol}->{sp.sstr(point)}}} "
                f"{sp.sstr(self._parse_expression(expression))} "
                f"= {sp.sstr(self._parse_expression(proposed_limit))}"
            ),
        )

    def normalize(
        self,
        expression: str | sp.Basic,
        *,
        operation: str = "simplify",
    ) -> dict[str, Any]:
        """Return a canonical symbolic representation.

        Parameters
        ----------
        expression:
            Expression to normalize.
        operation:
            One of ``"simplify"``, ``"expand"``, or ``"factor"``.

        Returns
        -------
        dict
            Structured normalization result.
        """
        symbolic = self._parse_expression(
            expression
        )

        if operation == "simplify":
            normalized = self._engine.simplify(
                symbolic
            )
        elif operation == "expand":
            normalized = self._engine.expand(
                symbolic
            )
        elif operation == "factor":
            normalized = self._engine.factor(
                symbolic
            )
        else:
            raise ModelValidationError(
                "operation must be 'simplify', 'expand', or 'factor'."
            )

        return {
            "status": "success",
            "result": sp.sstr(
                normalized
            ),
            "method": f"sympy_{operation}",
            "precision": "exact",
            "error_estimate": None,
            "assumptions": [],
            "warnings": [],
            "verification": {
                "symbolic": True,
                "normalized": True,
            },
        }

    # ------------------------------------------------------------------
    # Internal expression handling
    # ------------------------------------------------------------------

    def _parse_expression(
        self,
        expression: str | sp.Basic,
    ) -> sp.Basic:
        """Parse or validate a symbolic expression."""
        if isinstance(
            expression,
            sp.Basic,
        ):
            return expression

        if not isinstance(
            expression,
            str,
        ):
            raise ModelValidationError(
                "Symbolic expressions must be strings or SymPy expressions."
            )

        if not expression.strip():
            raise ModelValidationError(
                "Symbolic expression cannot be empty."
            )

        try:
            parsed = self._engine.parse(
                expression
            )

            # ParsedExpression stores the SymPy object in ``symbolic``.
            if hasattr(
                parsed,
                "symbolic",
            ) and isinstance(
                parsed.symbolic,
                sp.Basic,
            ):
                return parsed.symbolic

            if isinstance(
                parsed,
                sp.Basic,
            ):
                return parsed

            raise ModelValidationError(
                "The expression parser returned an unsupported representation."
            ) from None
        except AttributeError:
            parsed = self._engine.parse(
                expression
            )

            if isinstance(
                parsed,
                sp.Basic,
            ):
                return parsed

            raise ModelValidationError(
                "The expression parser returned an unsupported representation."
            ) from None
        except Exception as exc:
            raise ModelValidationError(
                f"Unable to parse symbolic expression: {exc}"
            ) from exc

    @staticmethod
    def _coerce_symbol(
        variable: str | sp.Symbol,
    ) -> sp.Symbol:
        """Normalize a symbolic variable."""
        if isinstance(
            variable,
            sp.Symbol,
        ):
            return variable

        if not isinstance(
            variable,
            str,
        ):
            raise ModelValidationError(
                "Variable must be a string or SymPy Symbol."
            )

        name = variable.strip()

        if not name:
            raise ModelValidationError(
                "Variable name cannot be empty."
            )

        return sp.Symbol(
            name
        )

    @staticmethod
    def _apply_assumptions(
        expression: sp.Basic,
        assumptions: Mapping[str, Any] | None,
    ) -> sp.Basic:
        """Apply value substitutions represented as assumptions.

        This deliberately treats supplied assumptions as symbolic
        substitutions rather than attempting to mutate SymPy's global
        assumption system.
        """
        if assumptions is None:
            return expression

        if not isinstance(
            assumptions,
            Mapping,
        ):
            raise ModelValidationError(
                "assumptions must be a mapping."
            )

        substitutions: dict[sp.Symbol, Any] = {}

        for name, value in assumptions.items():
            symbol = (
                name
                if isinstance(
                    name,
                    sp.Symbol,
                )
                else SymbolicVerifier._coerce_symbol(
                    str(name)
                )
            )

            if isinstance(
                value,
                str,
            ):
                try:
                    normalized_value = sp.sympify(
                        value
                    )
                except Exception as exc:
                    raise ModelValidationError(
                        f"Invalid symbolic assumption for '{name}'."
                    ) from exc
            else:
                normalized_value = value

            substitutions[symbol] = normalized_value

        return expression.subs(
            substitutions
        )

    @staticmethod
    def _is_zero(
        expression: sp.Basic,
    ) -> bool | None:
        """Determine whether SymPy can prove an expression is zero."""
        if expression == sp.S.Zero:
            return True

        if expression.is_zero is True:
            return True

        if expression.is_zero is False:
            return False

        try:
            simplified = sp.simplify(
                expression
            )
        except Exception:
            return None

        if simplified == sp.S.Zero:
            return True

        if simplified.is_zero is True:
            return True

        if simplified.is_zero is False:
            return False

        return None

    @staticmethod
    def _collect_expression_warnings(
        *expressions: sp.Basic,
        assumptions: Mapping[str, Any] | None = None,
    ) -> list[str]:
        """Generate diagnostics relevant to symbolic verification."""
        warnings: list[str] = []

        if any(
            expression.has(
                sp.zoo,
                sp.oo,
                sp.nan,
                -sp.oo,
            )
            for expression in expressions
        ):
            warnings.append(
                "One or more expressions contain symbolic infinity, "
                "complex infinity, or NaN."
            )

        if any(
            expression.has(
                sp.Derivative
            )
            for expression in expressions
        ):
            warnings.append(
                "Unevaluated derivatives remain in the symbolic expressions."
            )

        if assumptions:
            warnings.append(
                "Supplied assumptions were interpreted as symbolic "
                "substitutions rather than global SymPy assumptions."
            )

        return warnings

    @staticmethod
    def _serialize_assumptions(
        assumptions: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """Serialize symbolic assumptions into JSON-compatible values."""
        if assumptions is None:
            return {}

        return {
            str(key): SymbolicVerifier._serialize_sympy(
                value
            )
            for key, value in assumptions.items()
        }

    @staticmethod
    def _serialize_sympy(
        value: Any,
    ) -> Any:
        """Convert common SymPy objects into JSON-compatible values."""
        if isinstance(
            value,
            sp.Basic,
        ):
            return sp.sstr(
                value
            )

        if isinstance(
            value,
            Mapping,
        ):
            return {
                str(key): SymbolicVerifier._serialize_sympy(
                    item
                )
                for key, item in value.items()
            }

        if isinstance(
            value,
            Sequence,
        ) and not isinstance(
            value,
            (str, bytes),
        ):
            return [
                SymbolicVerifier._serialize_sympy(
                    item
                )
                for item in value
            ]

        if isinstance(
            value,
            (str, int, float, bool)
            ) or value is None:
            return value

        return str(value)

    @staticmethod
    def _with_common_metadata(
        result: SymbolicVerificationResult,
    ) -> dict[str, Any]:
        """Convert a symbolic result into the common Numerawis schema."""
        payload = result.to_dict()

        payload.update(
            {
                "precision": "exact",
                "error_estimate": None,
                "assumptions": [],
                "verification": {
                    "symbolic": (
                        result.status
                        in {
                            "verified",
                            "refuted",
                        }
                    ),
                    "symbolic_status": result.status,
                },
            }
        )

        return payload


# ----------------------------------------------------------------------
# Module-level convenience functions
# ----------------------------------------------------------------------


def verify_equality(
    left: str | sp.Basic,
    right: str | sp.Basic,
    *,
    assumptions: Mapping[str, Any] | None = None,
    claim: str | None = None,
) -> dict[str, Any]:
    """Verify symbolic equality."""
    return SymbolicVerifier().verify_equality(
        left,
        right,
        assumptions=assumptions,
        claim=claim,
    )


def verify_identity(
    expression: str | sp.Basic,
    *,
    variable: str | sp.Symbol | None = None,
    assumptions: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify a symbolic identity."""
    return SymbolicVerifier().verify_identity(
        expression,
        variable=variable,
        assumptions=assumptions,
    )


def compare_expressions(
    expressions: Sequence[str | sp.Basic],
    *,
    assumptions: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare several expressions for symbolic equivalence."""
    return SymbolicVerifier().compare_expressions(
        expressions,
        assumptions=assumptions,
    )


def verify_equation(
    equation: str | sp.Equality,
    *,
    variables: str | Sequence[str | sp.Symbol] | None = None,
    assumptions: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify symbolic equation consistency."""
    return SymbolicVerifier().verify_equation(
        equation,
        variables=variables,
        assumptions=assumptions,
    )


def verify_derivative(
    expression: str | sp.Basic,
    variable: str | sp.Symbol,
    proposed_derivative: str | sp.Basic,
    *,
    order: int = 1,
    assumptions: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify a proposed symbolic derivative."""
    return SymbolicVerifier().verify_derivative(
        expression,
        variable,
        proposed_derivative,
        order=order,
        assumptions=assumptions,
    )


def verify_integral(
    expression: str | sp.Basic,
    variable: str | sp.Symbol,
    proposed_integral: str | sp.Basic,
    *,
    assumptions: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify a proposed antiderivative."""
    return SymbolicVerifier().verify_integral(
        expression,
        variable,
        proposed_integral,
        assumptions=assumptions,
    )


def verify_limit(
    expression: str | sp.Basic,
    variable: str | sp.Symbol,
    point: Any,
    proposed_limit: str | sp.Basic,
    *,
    direction: str = "+-",
    assumptions: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify a proposed symbolic limit."""
    return SymbolicVerifier().verify_limit(
        expression,
        variable,
        point,
        proposed_limit,
        direction=direction,
        assumptions=assumptions,
    )


def normalize(
    expression: str | sp.Basic,
    *,
    operation: str = "simplify",
) -> dict[str, Any]:
    """Normalize a symbolic expression."""
    return SymbolicVerifier().normalize(
        expression,
        operation=operation,
    )


__all__ = [
    "SymbolicVerificationResult",
    "SymbolicVerifier",
    "compare_expressions",
    "normalize",
    "verify_derivative",
    "verify_equality",
    "verify_equation",
    "verify_identity",
    "verify_integral",
    "verify_limit",
]
