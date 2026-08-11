"""Z3 backend adapter for formal constraint solving."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import z3

from numerawis.models.errors import ModelValidationError


class Z3Engine:
    """Backend adapter for Z3 satisfiability and logical reasoning.

    The adapter intentionally keeps the Z3 API behind a small interface.
    Higher-level Numerawis tools can therefore construct formal constraints
    without exposing Z3 objects through the MCP protocol.
    """

    name = "z3"

    def __init__(self) -> None:
        """Initialize a fresh Z3 solver."""
        self._solver = z3.Solver()

    def reset(self) -> None:
        """Remove all constraints from the current solver."""
        self._solver.reset()

    def push(self) -> None:
        """Create a solver scope."""
        self._solver.push()

    def pop(self) -> None:
        """Restore the previous solver scope."""
        try:
            self._solver.pop()
        except z3.Z3Exception as exc:
            raise ModelValidationError(
                "Unable to pop the current Z3 solver scope."
            ) from exc

    def add(self, *constraints: z3.BoolRef) -> None:
        """Add Boolean constraints to the solver.

        Parameters
        ----------
        constraints:
            Z3 Boolean expressions.

        Raises
        ------
        ModelValidationError
            If a supplied constraint is not Boolean.
        """
        for constraint in constraints:
            if not isinstance(constraint, z3.BoolRef):
                raise ModelValidationError(
                    "Z3 solver constraints must be Boolean expressions."
                )

        self._solver.add(*constraints)

    def add_many(self, constraints: Sequence[z3.BoolRef]) -> None:
        """Add a sequence of Boolean constraints."""
        self.add(*constraints)

    def check(self) -> str:
        """Check satisfiability of the current constraint set.

        Returns
        -------
        str
            One of ``sat``, ``unsat``, or ``unknown``.
        """
        result = self._solver.check()

        if result == z3.sat:
            return "sat"

        if result == z3.unsat:
            return "unsat"

        return "unknown"

    def is_satisfiable(self, constraints: Sequence[z3.BoolRef]) -> bool:
        """Determine whether a set of constraints is satisfiable.

        Parameters
        ----------
        constraints:
            Boolean constraints.

        Returns
        -------
        bool
            ``True`` if the constraints are satisfiable.

        Raises
        ------
        ModelValidationError
            If Z3 returns ``unknown``.
        """
        self.reset()
        self.add_many(constraints)

        result = self._solver.check()

        if result == z3.sat:
            return True

        if result == z3.unsat:
            return False

        raise ModelValidationError(
            "Z3 could not determine satisfiability."
        )

    def is_unsatisfiable(
        self,
        constraints: Sequence[z3.BoolRef],
    ) -> bool:
        """Determine whether a set of constraints is unsatisfiable."""
        self.reset()
        self.add_many(constraints)

        result = self._solver.check()

        if result == z3.unsat:
            return True

        if result == z3.sat:
            return False

        raise ModelValidationError(
            "Z3 could not determine satisfiability."
        )

    def model(self) -> z3.ModelRef:
        """Return the model for the current satisfiable state.

        Returns
        -------
        z3.ModelRef
            Satisfying model.

        Raises
        ------
        ModelValidationError
            If the current constraint set is not satisfiable.
        """
        if self._solver.check() != z3.sat:
            raise ModelValidationError(
                "A model is only available for a satisfiable constraint set."
            )

        return self._solver.model()

    def model_values(
        self,
        variables: Sequence[z3.ExprRef],
    ) -> dict[str, Any]:
        """Evaluate variables in the current satisfying model.

        Parameters
        ----------
        variables:
            Z3 expressions to evaluate.

        Returns
        -------
        dict[str, Any]
            Mapping from variable names to Python-compatible values.
        """
        current_model = self.model()
        result: dict[str, Any] = {}

        for variable in variables:
            if not isinstance(variable, z3.ExprRef):
                raise ModelValidationError(
                    "model_values expects Z3 expressions."
                )

            value = current_model.eval(
                variable,
                model_completion=True,
            )

            result[str(variable)] = self.to_python(value)

        return result

    def prove(
        self,
        proposition: z3.BoolRef,
        assumptions: Sequence[z3.BoolRef] = (),
    ) -> bool:
        """Determine whether a proposition follows from assumptions.

        The proposition is proved by checking whether its negation is
        unsatisfiable under the supplied assumptions.

        Parameters
        ----------
        proposition:
            Boolean proposition to prove.
        assumptions:
            Optional assumptions.

        Returns
        -------
        bool
            ``True`` if the proposition is logically implied.

        Raises
        ------
        ModelValidationError
            If Z3 returns ``unknown``.
        """
        if not isinstance(proposition, z3.BoolRef):
            raise ModelValidationError(
                "proposition must be a Boolean Z3 expression."
            )

        self.reset()
        self.add_many(assumptions)
        self.add(z3.Not(proposition))

        result = self._solver.check()

        if result == z3.unsat:
            return True

        if result == z3.sat:
            return False

        raise ModelValidationError(
            "Z3 returned unknown while attempting to prove the proposition."
        )

    def find_counterexample(
        self,
        proposition: z3.BoolRef,
        assumptions: Sequence[z3.BoolRef] = (),
    ) -> dict[str, Any] | None:
        """Search for a model violating a proposition.

        Parameters
        ----------
        proposition:
            Boolean proposition being tested.
        assumptions:
            Optional assumptions defining the domain.

        Returns
        -------
        dict[str, Any] or None
            Counterexample model, or ``None`` when no counterexample exists.

        Raises
        ------
        ModelValidationError
            If Z3 returns ``unknown``.
        """
        if not isinstance(proposition, z3.BoolRef):
            raise ModelValidationError(
                "proposition must be a Boolean Z3 expression."
            )

        self.reset()
        self.add_many(assumptions)
        self.add(z3.Not(proposition))

        result = self._solver.check()

        if result == z3.unsat:
            return None

        if result == z3.unknown:
            raise ModelValidationError(
                "Z3 returned unknown during counterexample search."
            )

        current_model = self._solver.model()

        declarations = current_model.decls()

        return {
            declaration.name(): self.to_python(
                current_model.eval(
                    declaration(),
                    model_completion=True,
                )
            )
            for declaration in declarations
        }

    @staticmethod
    def int_variable(name: str) -> z3.IntNumRef | z3.ArithRef:
        """Create an integer variable.

        Parameters
        ----------
        name:
            Variable name.

        Returns
        -------
        z3.ArithRef
            Integer Z3 variable.
        """
        Z3Engine._validate_name(name)
        return z3.Int(name)

    @staticmethod
    def real_variable(name: str) -> z3.ArithRef:
        """Create a real-valued variable."""
        Z3Engine._validate_name(name)
        return z3.Real(name)

    @staticmethod
    def boolean_variable(name: str) -> z3.BoolRef:
        """Create a Boolean variable."""
        Z3Engine._validate_name(name)
        return z3.Bool(name)

    @staticmethod
    def bitvector_variable(
        name: str,
        width: int,
    ) -> z3.BitVecRef:
        """Create a fixed-width bit-vector variable.

        Parameters
        ----------
        name:
            Variable name.
        width:
            Number of bits.

        Returns
        -------
        z3.BitVecRef
            Bit-vector variable.

        Raises
        ------
        ModelValidationError
            If ``width`` is invalid.
        """
        Z3Engine._validate_name(name)

        if width < 1:
            raise ModelValidationError(
                "Bit-vector width must be at least one."
            )

        return z3.BitVec(name, width)

    @staticmethod
    def parse_arithmetic(
        expression: str,
        variables: Mapping[str, z3.ExprRef],
    ) -> z3.ArithRef:
        """Parse a simple arithmetic expression using Z3's SMT parser.

        Parameters
        ----------
        expression:
            SMT-LIB arithmetic expression.
        variables:
            Symbol table used by the parser.

        Returns
        -------
        z3.ArithRef
            Parsed arithmetic expression.

        Notes
        -----
        The input is interpreted as SMT-LIB syntax rather than Python or
        SymPy syntax. For example, ``(+ x (* 2 y))`` represents ``x + 2*y``.
        """
        if not isinstance(expression, str) or not expression.strip():
            raise ModelValidationError(
                "SMT expression cannot be empty."
            )

        try:
            parsed = z3.parse_smtlib2_string(
                f"(assert {expression})",
                decls=dict(variables),
            )
        except z3.Z3Exception as exc:
            raise ModelValidationError(
                f"Unable to parse SMT expression: {expression!r}."
            ) from exc

        assertions = parsed.assertions()

        if len(assertions) != 1:
            raise ModelValidationError(
                "Expected exactly one parsed SMT assertion."
            )

        assertion = assertions[0]

        if not isinstance(assertion, z3.BoolRef):
            raise ModelValidationError(
                "Parsed SMT expression must be Boolean."
            )

        return assertion

    @staticmethod
    def to_python(value: z3.ExprRef) -> Any:
        """Convert a Z3 value into a Python-compatible value.

        Parameters
        ----------
        value:
            Z3 value expression.

        Returns
        -------
        Any
            Python representation where a natural conversion exists.
        """
        if z3.is_true(value):
            return True

        if z3.is_false(value):
            return False

        if z3.is_int_value(value):
            return value.as_long()

        if z3.is_rational_value(value):
            numerator = value.numerator_as_long()
            denominator = value.denominator_as_long()

            if denominator == 1:
                return numerator

            return {
                "numerator": numerator,
                "denominator": denominator,
                "exact": f"{numerator}/{denominator}",
            }

        if z3.is_algebraic_value(value):
            return str(value)

        if z3.is_bv_value(value):
            return {
                "value": value.as_long(),
                "width": value.size(),
            }

        if z3.is_string_value(value):
            return value.as_string()

        return str(value)

    @staticmethod
    def _validate_name(name: str) -> None:
        """Validate a Z3 symbol name."""
        if not isinstance(name, str) or not name.strip():
            raise ModelValidationError(
                "Z3 variable name must be a non-empty string."
            )

        if not name.isidentifier():
            raise ModelValidationError(
                f"Invalid Z3 variable name: {name!r}."
            )
