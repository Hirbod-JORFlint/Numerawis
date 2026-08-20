"""Logical reasoning tools for Numerawis.

This module provides high-level propositional-logic operations without
exposing a solver library directly. The implementation includes parsing,
evaluation, satisfiability checking, truth-table generation, tautology and
contradiction testing, logical equivalence, and entailment.

The future Z3 engine can be integrated behind these high-level operations
when richer SMT capabilities are required.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any


class LogicError(ValueError):
    """Base exception for logical expression errors."""

    def __init__(self, message: str = "") -> None:
        """Initialize the error with a message."""
        super().__init__(message)


class LogicSyntaxError(LogicError):
    """Raised when a logical expression cannot be parsed."""


class LogicOperator(str, Enum):
    """Supported propositional logical operators."""

    NOT = "not"
    AND = "and"
    OR = "or"
    IMPLIES = "implies"
    IFF = "iff"


@dataclass(frozen=True)
class LogicalExpression:
    """Parsed propositional logical expression.

    Parameters
    ----------
    operator:
        Operator represented by this node, or ``None`` for an atom.
    operands:
        Child expressions.
    atom:
        Atom name for atomic expressions.
    """

    operator: LogicOperator | None = None
    operands: tuple[LogicalExpression, ...] = ()
    atom: str | None = None

    def __post_init__(self) -> None:
        """Validate the expression node."""
        if self.operator is None:
            if not self.atom:
                raise LogicError(
                    "An atomic expression requires a non-empty atom."
                )

            if self.operands:
                raise LogicError(
                    "Atomic expressions cannot have operands."
                )

            return

        expected_arity = {
            LogicOperator.NOT: 1,
            LogicOperator.AND: 2,
            LogicOperator.OR: 2,
            LogicOperator.IMPLIES: 2,
            LogicOperator.IFF: 2,
        }[self.operator]

        if len(self.operands) != expected_arity:
            raise LogicError(
                f"Operator {self.operator.value!r} requires "
                f"{expected_arity} operand(s)."
            )

        if self.atom is not None:
            raise LogicError(
                "Compound expressions cannot define an atom."
            )

    @property
    def is_atom(self) -> bool:
        """Return whether this node is an atomic proposition."""
        return self.operator is None

    def atoms(self) -> tuple[str, ...]:
        """Return sorted unique atom names appearing in the expression."""
        if self.is_atom:
            assert self.atom is not None
            return (self.atom,)

        names: set[str] = set()

        for operand in self.operands:
            names.update(operand.atoms())

        return tuple(sorted(names))

    def evaluate(self, assignment: dict[str, bool]) -> bool:
        """Evaluate the expression under a Boolean assignment.

        Parameters
        ----------
        assignment:
            Mapping from atom names to Boolean values.

        Returns
        -------
        bool
            Truth value of the expression.

        Raises
        ------
        LogicError
            If an atom is missing from ``assignment``.
        """
        if self.is_atom:
            assert self.atom is not None

            if self.atom not in assignment:
                raise LogicError(
                    f"Missing truth assignment for atom {self.atom!r}."
                )

            value = assignment[self.atom]

            if not isinstance(value, bool):
                raise LogicError(
                    f"Assignment for atom {self.atom!r} must be Boolean."
                )

            return value

        assert self.operator is not None

        if self.operator is LogicOperator.NOT:
            return not self.operands[0].evaluate(assignment)

        left = self.operands[0].evaluate(assignment)
        right = self.operands[1].evaluate(assignment)

        if self.operator is LogicOperator.AND:
            return left and right

        if self.operator is LogicOperator.OR:
            return left or right

        if self.operator is LogicOperator.IMPLIES:
            return (not left) or right

        if self.operator is LogicOperator.IFF:
            return left == right

        raise LogicError(
            f"Unsupported logical operator: {self.operator!r}."
        )

    def to_string(self) -> str:
        """Return a canonical human-readable representation."""
        if self.is_atom:
            assert self.atom is not None
            return self.atom

        assert self.operator is not None

        if self.operator is LogicOperator.NOT:
            operand = self.operands[0]
            return f"¬({operand.to_string()})"

        symbols = {
            LogicOperator.AND: "∧",
            LogicOperator.OR: "∨",
            LogicOperator.IMPLIES: "→",
            LogicOperator.IFF: "↔",
        }

        symbol = symbols[self.operator]

        return (
            f"({self.operands[0].to_string()} "
            f"{symbol} "
            f"{self.operands[1].to_string()})"
        )


@dataclass(frozen=True)
class _Token:
    """Internal lexical token."""

    kind: str
    value: str


class _TokenKind:
    """Internal token-kind constants."""

    ATOM = "ATOM"
    TRUE = "TRUE"
    FALSE = "FALSE"
    NOT = "NOT"
    AND = "AND"
    OR = "OR"
    IMPLIES = "IMPLIES"
    IFF = "IFF"
    LPAREN = "LPAREN"
    RPAREN = "RPAREN"
    END = "END"


class _Lexer:
    """Lexer for propositional logical expressions."""

    _ATOM_PATTERN = re.compile(
        r"[A-Za-z_][A-Za-z0-9_]*"
    )

    def tokenize(self, expression: str) -> list[_Token]:
        """Convert an expression into lexical tokens."""
        if not isinstance(expression, str):
            raise TypeError(
                "Logical expression must be a string."
            )

        if not expression.strip():
            raise LogicSyntaxError(
                "Logical expression cannot be empty."
            )

        tokens: list[_Token] = []
        position = 0
        length = len(expression)

        while position < length:
            character = expression[position]

            if character.isspace():
                position += 1
                continue

            if expression.startswith("<->", position):
                tokens.append(
                    _Token(
                        _TokenKind.IFF,
                        "<->",
                    )
                )
                position += 3
                continue

            if expression.startswith("->", position):
                tokens.append(
                    _Token(
                        _TokenKind.IMPLIES,
                        "->",
                    )
                )
                position += 2
                continue

            if expression.startswith("=>", position):
                tokens.append(
                    _Token(
                        _TokenKind.IMPLIES,
                        "=>",
                    )
                )
                position += 2
                continue

            if character in ("!", "~", "¬"):
                tokens.append(
                    _Token(
                        _TokenKind.NOT,
                        character,
                    )
                )
                position += 1
                continue

            if character in ("&", "∧"):
                tokens.append(
                    _Token(
                        _TokenKind.AND,
                        character,
                    )
                )
                position += 1
                continue

            if character in ("|", "∨"):
                tokens.append(
                    _Token(
                        _TokenKind.OR,
                        character,
                    )
                )
                position += 1
                continue

            if character in ("(", "["):
                tokens.append(
                    _Token(
                        _TokenKind.LPAREN,
                        character,
                    )
                )
                position += 1
                continue

            if character in (")", "]"):
                tokens.append(
                    _Token(
                        _TokenKind.RPAREN,
                        character,
                    )
                )
                position += 1
                continue

            if character == "↔":
                tokens.append(
                    _Token(
                        _TokenKind.IFF,
                        character,
                    )
                )
                position += 1
                continue

            if character == "→":
                tokens.append(
                    _Token(
                        _TokenKind.IMPLIES,
                        character,
                    )
                )
                position += 1
                continue

            match = self._ATOM_PATTERN.match(
                expression,
                position,
            )

            if match is None:
                raise LogicSyntaxError(
                    f"Unexpected character {character!r} "
                    f"at position {position}."
                )

            word = match.group(0)
            normalized = word.lower()

            if normalized in {"true", "t", "top"}:
                kind = _TokenKind.TRUE
            elif normalized in {"false", "f", "bottom"}:
                kind = _TokenKind.FALSE
            elif normalized in {"not"}:
                kind = _TokenKind.NOT
            elif normalized in {"and"}:
                kind = _TokenKind.AND
            elif normalized in {"or"}:
                kind = _TokenKind.OR
            elif normalized in {"implies"}:
                kind = _TokenKind.IMPLIES
            elif normalized in {"iff", "equiv", "equivalent"}:
                kind = _TokenKind.IFF
            else:
                kind = _TokenKind.ATOM

            tokens.append(
                _Token(
                    kind,
                    word,
                )
            )

            position = match.end()

        tokens.append(
            _Token(
                _TokenKind.END,
                "",
            )
        )

        return tokens


class _Parser:
    """Recursive-descent parser for propositional logic."""

    def __init__(
        self,
        tokens: list[_Token],
    ) -> None:
        self._tokens = tokens
        self._position = 0

    def parse(self) -> LogicalExpression:
        """Parse the complete token stream."""
        expression = self._parse_iff()

        if self._current.kind != _TokenKind.END:
            raise LogicSyntaxError(
                f"Unexpected token {self._current.value!r}."
            )

        return expression

    @property
    def _current(self) -> _Token:
        """Return the current token."""
        return self._tokens[self._position]

    def _advance(self) -> _Token:
        """Consume and return the current token."""
        token = self._current
        self._position += 1
        return token

    def _accept(self, kind: str) -> _Token | None:
        """Consume a token if it has the requested kind."""
        if self._current.kind != kind:
            return None

        return self._advance()

    def _expect(self, kind: str) -> _Token:
        """Consume a token of the requested kind."""
        token = self._accept(kind)

        if token is None:
            raise LogicSyntaxError(
                f"Expected {kind}, found "
                f"{self._current.value!r}."
            )

        return token

    def _parse_iff(self) -> LogicalExpression:
        """Parse biconditional expressions."""
        expression = self._parse_implies()

        while self._accept(_TokenKind.IFF) is not None:
            right = self._parse_implies()

            expression = LogicalExpression(
                operator=LogicOperator.IFF,
                operands=(expression, right),
            )

        return expression

    def _parse_implies(self) -> LogicalExpression:
        """Parse implication expressions."""
        left = self._parse_or()

        if self._accept(_TokenKind.IMPLIES) is None:
            return left

        right = self._parse_implies()

        return LogicalExpression(
            operator=LogicOperator.IMPLIES,
            operands=(left, right),
        )

    def _parse_or(self) -> LogicalExpression:
        """Parse disjunctions."""
        expression = self._parse_and()

        while self._accept(_TokenKind.OR) is not None:
            right = self._parse_and()

            expression = LogicalExpression(
                operator=LogicOperator.OR,
                operands=(expression, right),
            )

        return expression

    def _parse_and(self) -> LogicalExpression:
        """Parse conjunctions."""
        expression = self._parse_not()

        while self._accept(_TokenKind.AND) is not None:
            right = self._parse_not()

            expression = LogicalExpression(
                operator=LogicOperator.AND,
                operands=(expression, right),
            )

        return expression

    def _parse_not(self) -> LogicalExpression:
        """Parse unary negation."""
        if self._accept(_TokenKind.NOT) is not None:
            return LogicalExpression(
                operator=LogicOperator.NOT,
                operands=(self._parse_not(),),
            )

        return self._parse_primary()

    def _parse_primary(self) -> LogicalExpression:
        """Parse atoms and parenthesized expressions."""
        if self._accept(_TokenKind.LPAREN) is not None:
            expression = self._parse_iff()
            self._expect(_TokenKind.RPAREN)
            return expression

        token = self._current

        if token.kind == _TokenKind.TRUE:
            self._advance()
            return LogicalExpression(
                atom="__TRUE__",
            )

        if token.kind == _TokenKind.FALSE:
            self._advance()
            return LogicalExpression(
                atom="__FALSE__",
            )

        if token.kind == _TokenKind.ATOM:
            self._advance()
            return LogicalExpression(
                atom=token.value,
            )

        raise LogicSyntaxError(
            f"Expected an atom or parenthesized expression, "
            f"found {token.value!r}."
        )


class LogicTool:
    """High-level propositional logic operations.

    The tool is intentionally solver-independent. It provides exact
    propositional reasoning by exhaustive assignment search, making it
    suitable for small and medium Boolean formulas. The future Z3 engine
    can extend the same high-level interface to arbitrary SMT constraints.
    """

    name = "logic"

    def parse(
        self,
        expression: str,
    ) -> LogicalExpression:
        """Parse a propositional logical expression.

        Supported operators include:

        - ``not``, ``!``, ``~``, ``¬``
        - ``and``, ``&``, ``∧``
        - ``or``, ``|``, ``∨``
        - ``implies``, ``->``, ``=>``, ``→``
        - ``iff``, ``<->``, ``↔``

        Parameters
        ----------
        expression:
            Logical expression represented as text.

        Returns
        -------
        LogicalExpression
            Parsed expression tree.
        """
        tokens = _Lexer().tokenize(
            expression,
        )

        return _Parser(tokens).parse()

    def evaluate(
        self,
        expression: str | LogicalExpression,
        assignment: dict[str, bool],
    ) -> dict[str, Any]:
        """Evaluate a logical expression under an assignment."""
        parsed = self._coerce_expression(
            expression,
        )

        normalized_assignment = self._validate_assignment(
            assignment,
        )

        required_atoms = set(
            parsed.atoms()
        )

        missing = sorted(
            atom
            for atom in required_atoms
            if atom not in normalized_assignment
        )

        if missing:
            raise LogicError(
                "Missing assignments for atoms: "
                + ", ".join(missing)
            )

        value = parsed.evaluate(
            normalized_assignment,
        )

        return self._result(
            result={
                "value": value,
                "expression": parsed.to_string(),
                "assignment": normalized_assignment,
            },
            method="propositional_evaluation",
            precision="exact",
            assumptions=[],
            verification={
                "all_atoms_assigned": True,
            },
        )

    def check_sat(
        self,
        expression: str | LogicalExpression,
    ) -> dict[str, Any]:
        """Determine whether a propositional formula is satisfiable.

        A formula $\\varphi$ is satisfiable when

        $$\\exists A\\;[\\varphi(A)=\\operatorname{True}].$$

        The solver performs exhaustive search over the finite Boolean
        assignment space.

        Parameters
        ----------
        expression:
            Propositional formula.

        Returns
        -------
        dict[str, Any]
            Structured satisfiability result containing a satisfying
            assignment when one exists.
        """
        parsed = self._coerce_expression(
            expression,
        )

        atoms = tuple(
            atom
            for atom in parsed.atoms()
            if atom not in {"__TRUE__", "__FALSE__"}
        )

        assignment = self._find_satisfying_assignment(
            parsed,
            atoms,
        )

        satisfiable = assignment is not None

        return self._result(
            result={
                "satisfiable": satisfiable,
                "assignment": assignment,
                "expression": parsed.to_string(),
                "atoms": list(atoms),
            },
            method="exhaustive_propositional_sat",
            precision="exact",
            assumptions=[
                "The input is propositional logic.",
            ],
            verification={
                "complete_assignment_search": True,
                "assignments_checked": (
                    2 ** len(atoms)
                    if assignment is None
                    else None
                ),
            },
            warnings=self._complexity_warning(
                len(atoms),
            ),
        )

    def find_model(
        self,
        expression: str | LogicalExpression,
    ) -> dict[str, Any]:
        """Find one satisfying Boolean model.

        This is equivalent to requesting a model from a SAT solver,
        restricted to propositional formulas.
        """
        result = self.check_sat(
            expression,
        )

        model = result["result"]["assignment"]

        if model is None:
            return self._result(
                result={
                    "found": False,
                    "model": None,
                },
                method="exhaustive_propositional_model_search",
                precision="exact",
                assumptions=[
                    "The input is propositional logic.",
                ],
                verification={
                    "satisfiable": False,
                },
            )

        return self._result(
            result={
                "found": True,
                "model": model,
            },
            method="exhaustive_propositional_model_search",
            precision="exact",
            assumptions=[
                "The input is propositional logic.",
            ],
            verification={
                "satisfiable": True,
                "model_valid": self._coerce_expression(
                    expression
                ).evaluate(model),
            },
        )

    def truth_table(
        self,
        expression: str | LogicalExpression,
    ) -> dict[str, Any]:
        """Generate the complete truth table for a formula.

        Parameters
        ----------
        expression:
            Propositional formula.

        Returns
        -------
        dict[str, Any]
            Truth-table rows and summary properties.
        """
        parsed = self._coerce_expression(
            expression,
        )

        atoms = tuple(
            atom
            for atom in parsed.atoms()
            if atom not in {"__TRUE__", "__FALSE__"}
        )

        rows = []

        for assignment in self._assignments(atoms):
            value = parsed.evaluate(
                assignment,
            )

            row = dict(assignment)
            row["result"] = value
            rows.append(row)

        values = [
            row["result"]
            for row in rows
        ]

        return self._result(
            result={
                "expression": parsed.to_string(),
                "atoms": list(atoms),
                "rows": rows,
                "tautology": all(values),
                "contradiction": not any(values),
            },
            method="complete_propositional_truth_table",
            precision="exact",
            assumptions=[
                "The input is propositional logic.",
            ],
            verification={
                "rows_generated": len(rows),
                "expected_rows": 2 ** len(atoms),
            },
            warnings=self._complexity_warning(
                len(atoms),
            ),
        )

    def is_tautology(
        self,
        expression: str | LogicalExpression,
    ) -> dict[str, Any]:
        """Determine whether a formula is true under every assignment.

        A formula $\\varphi$ is a tautology when

        $$\\forall A\\;[\\varphi(A)=\\operatorname{True}].$$
        """
        parsed = self._coerce_expression(
            expression,
        )

        atoms = tuple(
            atom
            for atom in parsed.atoms()
            if atom not in {"__TRUE__", "__FALSE__"}
        )

        counterexample = self._find_assignment(
            parsed,
            atoms,
            target=False,
        )

        tautology = counterexample is None

        return self._result(
            result={
                "tautology": tautology,
                "counterexample": counterexample,
                "expression": parsed.to_string(),
            },
            method="exhaustive_tautology_check",
            precision="exact",
            assumptions=[
                "The input is propositional logic.",
            ],
            verification={
                "counterexample_search_complete": True,
            },
            warnings=self._complexity_warning(
                len(atoms),
            ),
        )

    def is_contradiction(
        self,
        expression: str | LogicalExpression,
    ) -> dict[str, Any]:
        """Determine whether a formula is false under every assignment."""
        parsed = self._coerce_expression(
            expression,
        )

        atoms = tuple(
            atom
            for atom in parsed.atoms()
            if atom not in {"__TRUE__", "__FALSE__"}
        )

        satisfying_assignment = self._find_satisfying_assignment(
            parsed,
            atoms,
        )

        contradiction = (
            satisfying_assignment is None
        )

        return self._result(
            result={
                "contradiction": contradiction,
                "satisfying_assignment": satisfying_assignment,
                "expression": parsed.to_string(),
            },
            method="exhaustive_contradiction_check",
            precision="exact",
            assumptions=[
                "The input is propositional logic.",
            ],
            verification={
                "satisfiability_search_complete": True,
            },
            warnings=self._complexity_warning(
                len(atoms),
            ),
        )

    def equivalent(
        self,
        left: str | LogicalExpression,
        right: str | LogicalExpression,
    ) -> dict[str, Any]:
        """Determine whether two formulas are logically equivalent.

        Two formulas $\\varphi$ and $\\psi$ are equivalent when

        $$\\forall A\\;[
        \\varphi(A)=\\psi(A)
        ].$$

        A counterexample assignment is returned when equivalence fails.
        """
        left_expression = self._coerce_expression(
            left,
        )
        right_expression = self._coerce_expression(
            right,
        )

        atoms = tuple(
            sorted(
                set(left_expression.atoms())
                | set(right_expression.atoms())
                - {"__TRUE__", "__FALSE__"}
            )
        )

        # The set operation above needs explicit normalization because
        # operator precedence makes the exclusion asymmetric otherwise.
        atoms = tuple(
            sorted(
                (
                    set(left_expression.atoms())
                    | set(right_expression.atoms())
                )
                - {"__TRUE__", "__FALSE__"}
            )
        )

        counterexample = None

        for assignment in self._assignments(atoms):
            left_value = left_expression.evaluate(
                assignment,
            )
            right_value = right_expression.evaluate(
                assignment,
            )

            if left_value != right_value:
                counterexample = {
                    "assignment": assignment,
                    "left_value": left_value,
                    "right_value": right_value,
                }
                break

        equivalent = counterexample is None

        return self._result(
            result={
                "equivalent": equivalent,
                "left": left_expression.to_string(),
                "right": right_expression.to_string(),
                "counterexample": counterexample,
            },
            method="exhaustive_logical_equivalence_check",
            precision="exact",
            assumptions=[
                "Both inputs are propositional logic formulas.",
            ],
            verification={
                "comparison_complete": True,
            },
            warnings=self._complexity_warning(
                len(atoms),
            ),
        )

    def entails(
        self,
        premises: list[str | LogicalExpression] | tuple[
            str | LogicalExpression,
            ...,
        ],
        conclusion: str | LogicalExpression,
    ) -> dict[str, Any]:
        """Determine whether premises logically entail a conclusion.

        For premises $P_1,\\ldots,P_n$ and conclusion $C$,

        $$P_1,\\ldots,P_n\\models C$$

        iff there is no assignment satisfying all premises while falsifying
        the conclusion.

        Parameters
        ----------
        premises:
            Collection of propositional premises.
        conclusion:
            Proposed conclusion.

        Returns
        -------
        dict[str, Any]
            Exact entailment result and counterexample if one exists.
        """
        if not isinstance(premises, (list, tuple)):
            raise TypeError(
                "premises must be a list or tuple."
            )

        parsed_premises = [
            self._coerce_expression(
                premise,
            )
            for premise in premises
        ]

        parsed_conclusion = self._coerce_expression(
            conclusion,
        )

        all_atoms: set[str] = set(
            parsed_conclusion.atoms()
        )

        for premise in parsed_premises:
            all_atoms.update(
                premise.atoms()
            )

        atoms = tuple(
            sorted(
                all_atoms
                - {"__TRUE__", "__FALSE__"}
            )
        )

        counterexample = None

        for assignment in self._assignments(atoms):
            premises_hold = all(
                premise.evaluate(
                    assignment,
                )
                for premise in parsed_premises
            )

            conclusion_holds = parsed_conclusion.evaluate(
                assignment,
            )

            if premises_hold and not conclusion_holds:
                counterexample = {
                    "assignment": assignment,
                    "premises": [
                        premise.to_string()
                        for premise in parsed_premises
                    ],
                    "conclusion_value": False,
                }
                break

        entailed = counterexample is None

        return self._result(
            result={
                "entailed": entailed,
                "premises": [
                    premise.to_string()
                    for premise in parsed_premises
                ],
                "conclusion": parsed_conclusion.to_string(),
                "counterexample": counterexample,
            },
            method="exhaustive_propositional_entailment",
            precision="exact",
            assumptions=[
                "The premises and conclusion are propositional formulas.",
            ],
            verification={
                "counterexample_search_complete": True,
            },
            warnings=self._complexity_warning(
                len(atoms),
            ),
        )

    def satisfiable_with(
        self,
        constraints: list[str | LogicalExpression] | tuple[
            str | LogicalExpression,
            ...,
        ],
    ) -> dict[str, Any]:
        """Find an assignment satisfying every supplied constraint.

        This provides a convenient constraint-solving interface equivalent
        to checking satisfiability of their conjunction.
        """
        if not isinstance(constraints, (list, tuple)):
            raise TypeError(
                "constraints must be a list or tuple."
            )

        parsed_constraints = [
            self._coerce_expression(
                constraint,
            )
            for constraint in constraints
        ]

        if not parsed_constraints:
            return self._result(
                result={
                    "satisfiable": True,
                    "assignment": {},
                    "constraints": [],
                },
                method="empty_constraint_set",
                precision="exact",
                assumptions=[],
                verification={
                    "empty_conjunction_is_true": True,
                },
            )

        combined = parsed_constraints[0]

        for constraint in parsed_constraints[1:]:
            combined = LogicalExpression(
                operator=LogicOperator.AND,
                operands=(combined, constraint),
            )

        result = self.check_sat(
            combined,
        )

        result["result"]["constraints"] = [
            constraint.to_string()
            for constraint in parsed_constraints
        ]

        return result

    def normalize(
        self,
        expression: str | LogicalExpression,
    ) -> dict[str, Any]:
        """Parse and return a canonical parenthesized representation.

        This operation intentionally performs syntactic normalization rather
        than claiming a full conjunctive-normal-form transformation.
        """
        parsed = self._coerce_expression(
            expression,
        )

        return self._result(
            result={
                "normalized": parsed.to_string(),
                "atoms": list(parsed.atoms()),
            },
            method="propositional_syntax_normalization",
            precision="exact",
            assumptions=[],
            verification={
                "parser_round_trip_supported": True,
            },
        )

    def _coerce_expression(
        self,
        expression: str | LogicalExpression,
    ) -> LogicalExpression:
        """Convert supported input into a parsed expression."""
        if isinstance(
            expression,
            LogicalExpression,
        ):
            return expression

        if not isinstance(expression, str):
            raise TypeError(
                "Expression must be a string or LogicalExpression."
            )

        return self.parse(
            expression,
        )

    @staticmethod
    def _validate_assignment(
        assignment: dict[str, bool],
    ) -> dict[str, bool]:
        """Validate and copy a Boolean assignment."""
        if not isinstance(assignment, dict):
            raise TypeError(
                "assignment must be a dictionary."
            )

        normalized: dict[str, bool] = {}

        for atom, value in assignment.items():
            if not isinstance(atom, str) or not atom:
                raise LogicError(
                    "Assignment keys must be non-empty strings."
                )

            if not isinstance(value, bool):
                raise LogicError(
                    f"Assignment for {atom!r} must be Boolean."
                )

            normalized[atom] = value

        return normalized

    @staticmethod
    def _assignments(
        atoms: tuple[str, ...],
    ):
        """Generate every Boolean assignment for the supplied atoms."""
        count = len(atoms)

        for mask in range(2 ** count):
            yield {
                atom: bool(
                    mask & (1 << index)
                )
                for index, atom in enumerate(atoms)
            }

    def _find_satisfying_assignment(
        self,
        expression: LogicalExpression,
        atoms: tuple[str, ...],
    ) -> dict[str, bool] | None:
        """Find the first satisfying assignment."""
        return self._find_assignment(
            expression,
            atoms,
            target=True,
        )

    def _find_assignment(
        self,
        expression: LogicalExpression,
        atoms: tuple[str, ...],
        *,
        target: bool,
    ) -> dict[str, bool] | None:
        """Find an assignment producing the requested truth value."""
        for assignment in self._assignments(atoms):
            if expression.evaluate(
                assignment,
            ) == target:
                return assignment

        return None

    @staticmethod
    def _complexity_warning(
        atom_count: int,
    ) -> list[str]:
        """Return warnings associated with exhaustive enumeration."""
        assignments = 2 ** atom_count

        if assignments <= 1024:
            return []

        return [
            "Exhaustive propositional search requires "
            f"{assignments:,} assignments for {atom_count} atoms. "
            "Use the future Z3 engine for larger or richer constraint "
            "systems."
        ]

    @staticmethod
    def _result(
        *,
        result: Any,
        method: str,
        precision: str,
        error_estimate: Any = None,
        assumptions: list[str] | None = None,
        warnings: list[str] | None = None,
        verification: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Construct the standard Numerawis result envelope."""
        return {
            "status": "success",
            "result": result,
            "method": method,
            "precision": precision,
            "error_estimate": error_estimate,
            "assumptions": assumptions or [],
            "warnings": warnings or [],
            "verification": verification or {},
        }


# ----------------------------------------------------------------------
# Public module-level interface
# ----------------------------------------------------------------------


_default_tool: LogicTool | None = None


def get_logic_tool() -> LogicTool:
    """Return the lazily initialized default logic tool."""
    global _default_tool

    if _default_tool is None:
        _default_tool = LogicTool()

    return _default_tool


def check_sat(
    expression: str | LogicalExpression,
) -> dict[str, Any]:
    """Determine whether a propositional formula is satisfiable."""
    return get_logic_tool().check_sat(
        expression,
    )


def evaluate(
    expression: str | LogicalExpression,
    assignment: dict[str, bool],
) -> dict[str, Any]:
    """Evaluate a logical expression under an assignment."""
    return get_logic_tool().evaluate(
        expression,
        assignment,
    )


def find_model(
    expression: str | LogicalExpression,
) -> dict[str, Any]:
    """Find one satisfying Boolean model."""
    return get_logic_tool().find_model(
        expression,
    )


def truth_table(
    expression: str | LogicalExpression,
) -> dict[str, Any]:
    """Generate the complete truth table for a formula."""
    return get_logic_tool().truth_table(
        expression,
    )


def is_tautology(
    expression: str | LogicalExpression,
) -> dict[str, Any]:
    """Determine whether a formula is true under every assignment."""
    return get_logic_tool().is_tautology(
        expression,
    )


def is_contradiction(
    expression: str | LogicalExpression,
) -> dict[str, Any]:
    """Determine whether a formula is false under every assignment."""
    return get_logic_tool().is_contradiction(
        expression,
    )


def equivalent(
    left: str | LogicalExpression,
    right: str | LogicalExpression,
) -> dict[str, Any]:
    """Determine whether two formulas are logically equivalent."""
    return get_logic_tool().equivalent(
        left,
        right,
    )


def entails(
    premises: list[str | LogicalExpression] | tuple[
        str | LogicalExpression,
        ...,
    ],
    conclusion: str | LogicalExpression,
) -> dict[str, Any]:
    """Determine whether premises logically entail a conclusion."""
    return get_logic_tool().entails(
        premises,
        conclusion,
    )


def satisfiable_with(
    constraints: list[str | LogicalExpression] | tuple[
        str | LogicalExpression,
        ...,
    ],
) -> dict[str, Any]:
    """Find an assignment satisfying every supplied constraint."""
    return get_logic_tool().satisfiable_with(
        constraints,
    )


def normalize(
    expression: str | LogicalExpression,
) -> dict[str, Any]:
    """Parse and return a canonical parenthesized representation."""
    return get_logic_tool().normalize(
        expression,
    )


__all__ = [
    "LogicError",
    "LogicOperator",
    "LogicSyntaxError",
    "LogicalExpression",
    "LogicTool",
    "check_sat",
    "entails",
    "equivalent",
    "evaluate",
    "find_model",
    "get_logic_tool",
    "is_contradiction",
    "is_tautology",
    "normalize",
    "satisfiable_with",
    "truth_table",
]
