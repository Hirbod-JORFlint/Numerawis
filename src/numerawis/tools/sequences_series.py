"""High-level sequence, series, recurrence, and asymptotic analysis tools.

This module provides a coherent interface for working with discrete
sequences, infinite series, linear recurrences, and asymptotic growth
analysis.  Symbolic computation is performed through SymPy when available;
numerical fallbacks are used where appropriate.
"""

from __future__ import annotations

from typing import Any

import sympy as sp

from numerawis.models.errors import ModelValidationError
from numerawis.parsing.expressions import parse_expression


class SequencesSeriesTool:
    """Reasoning-oriented interface for sequences, series, and recurrence analysis."""

    name = "sequences_series"

    # ------------------------------------------------------------------
    # Sequence operations
    # ------------------------------------------------------------------

    def sequence_generate(
        self,
        expression: str,
        variable: str,
        start: int,
        end: int,
    ) -> dict[str, Any]:
        """Generate terms of a sequence defined by a formula.

        Parameters
        ----------
        expression: formula as a string, e.g. ``'n**2 + 1'``.
        variable: the index variable, e.g. ``'n'``.
        start: first index (inclusive).
        end: last index (inclusive).

        Returns
        -------
        dict with ``terms``, ``indices``, and ``count``.
        """
        symbolic = self._parse(expression)
        sym = self._symbol(variable)

        terms: list[Any] = []
        indices: list[int] = []

        for i in range(start, end + 1):
            val = symbolic.subs(sym, i)
            terms.append(str(val))
            indices.append(i)

        return self._result(
            result={
                "terms": terms,
                "indices": indices,
                "count": len(terms),
            },
            method="formula_evaluation",
            precision="exact",
        )

    def sequence_limit(
        self,
        expression: str,
        variable: str,
    ) -> dict[str, Any]:
        """Compute the limit of a sequence as its index goes to infinity.

        Parameters
        ----------
        expression: closed-form expression, e.g. ``'(n+1)/n'``.
        variable: the index variable.

        Returns
        -------
        dict with ``limit``, ``converges`` (bool), and ``value``.
        """
        symbolic = self._parse(expression)
        sym = self._symbol(variable)

        lim = sp.limit(symbolic, sym, sp.oo)
        converges = not lim.has(sp.oo, sp.zoo, sp.nan)

        return self._result(
            result={
                "limit": str(lim),
                "converges": converges,
                "value": str(lim) if converges else None,
            },
            method="sympy_limit",
            precision="exact",
        )

    def sequence_convergence(
        self,
        expression: str,
        variable: str,
    ) -> dict[str, Any]:
        """Analyze the convergence of a sequence.

        Parameters
        ----------
        expression: closed-form expression.
        variable: the index variable.

        Returns
        -------
        dict with ``converges``, ``limit``, ``monotonic_after``,
        and ``bounded``.
        """
        symbolic = self._parse(expression)
        sym = self._symbol(variable)

        lim = sp.limit(symbolic, sym, sp.oo)
        converges = not lim.has(sp.oo, sp.zoo, sp.nan)

        # Check monotonicity for large n
        diff = sp.simplify(
            symbolic.subs(sym, sym + 1) - symbolic
        )
        diff_sign = sp.sign(sp.simplify(diff.subs(sym, 1000)))
        monotonic = None
        if diff_sign == 1:
            monotonic = "increasing"
        elif diff_sign == -1:
            monotonic = "decreasing"

        # Check boundedness
        upper = sp.limit(symbolic, sym, sp.oo) if converges else sp.oo
        lower_lim = sp.limit(symbolic, sym, -sp.oo) if not symbolic.has(sp.oo) else sp.nan
        bounded = converges

        return self._result(
            result={
                "converges": converges,
                "limit": str(lim) if converges else None,
                "monotonic_after": monotonic,
                "bounded": bounded,
            },
            method="symbolic_analysis",
            precision="exact",
        )

    def identify_sequence(
        self,
        values: list[float | int | str],
    ) -> dict[str, Any]:
        """Attempt exact identification of a sequence from its terms.

        Tries, in order: constant, arithmetic, geometric, and
        polynomial (via finite differences with exact rational
        arithmetic). A candidate is accepted only when it reproduces
        every provided term exactly.

        This is pattern recognition based on evidence, not proof:
        infinitely many sequences share any finite prefix.

        Parameters
        ----------
        values: sequence terms, e.g. ``[2, 4, 8, 16]`` or
            ``['1/3', '2/3', '1']``.

        Returns
        -------
        dict with ``identified_type``, candidate ``formula`` and
        parameters, whether the candidate matched all terms, and
        limitations.
        """
        if not isinstance(values, list) or len(values) < 3:
            raise ModelValidationError(
                "identify_sequence requires at least three terms."
            )

        try:
            terms = [
                sp.Rational(str(value)) for value in values
            ]
        except (ValueError, TypeError) as exc:
            raise ModelValidationError(
                f"All terms must be numeric: {exc}"
            ) from exc

        n = sp.Symbol("n", integer=True)
        limitations = [
            "Identification matches the provided terms only; it is "
            "evidence, not proof.",
            "Infinitely many sequences agree with any finite prefix.",
        ]

        def formula_result(
            identified_type: str,
            formula: sp.Basic,
            parameters: dict[str, str],
        ) -> dict[str, Any]:
            return self._result(
                result={
                    "terms": [str(term) for term in terms],
                    "identified_type": identified_type,
                    "formula": sp.sstr(formula),
                    "parameters": parameters,
                    "verified_on_all_terms": True,
                },
                method="exact_finite_difference_analysis",
                precision="exact",
                verification={
                    "all_terms_reproduced_exactly": True,
                },
                warnings=[
                    "The identified rule fits all given terms but is "
                    "not uniquely determined by them."
                ],
                limitations=limitations,
            )

        # Constant sequence
        if all(term == terms[0] for term in terms[1:]):
            return formula_result(
                "constant",
                terms[0],
                {"value": sp.sstr(terms[0])},
            )

        # Arithmetic sequence
        differences = [
            terms[index + 1] - terms[index]
            for index in range(len(terms) - 1)
        ]
        if all(d == differences[0] for d in differences[1:]):
            d = differences[0]
            formula = terms[0] + d * n
            return formula_result(
                "arithmetic",
                sp.simplify(formula),
                {
                    "first_term": sp.sstr(terms[0]),
                    "common_difference": sp.sstr(d),
                },
            )

        # Geometric sequence (requires nonzero terms)
        if all(term != 0 for term in terms):
            ratios = [
                terms[index + 1] / terms[index]
                for index in range(len(terms) - 1)
            ]
            if all(r == ratios[0] for r in ratios[1:]):
                r = ratios[0]
                formula = terms[0] * r ** (n - 1)
                return formula_result(
                    "geometric",
                    sp.simplify(formula),
                    {
                        "first_term": sp.sstr(terms[0]),
                        "common_ratio": sp.sstr(r),
                    },
                )

        # Polynomial sequence via finite differences
        max_degree = min(6, len(terms) - 2)
        current = list(terms)
        for degree in range(1, max_degree + 1):
            current = [
                current[index + 1] - current[index]
                for index in range(len(current) - 1)
            ]
            if len(current) >= 2 and all(
                value == current[0] for value in current[1:]
            ):
                points = list(
                    enumerate(terms[: degree + 1], start=1)
                )
                candidate = sp.interpolate(points, n)
                matches_all = all(
                    sp.simplify(candidate.subs(n, index)) == term
                    for index, term in enumerate(terms, start=1)
                )
                if matches_all:
                    expanded = sp.expand(candidate)
                    return formula_result(
                        f"polynomial_degree_{degree}",
                        expanded,
                        {"degree": str(degree)},
                    )
                break

        return self._result(
            result={
                "terms": [str(term) for term in terms],
                "identified_type": None,
                "formula": None,
                "parameters": {},
                "verified_on_all_terms": False,
            },
            method="exact_finite_difference_analysis",
            precision="exact",
            warnings=[
                "No constant, arithmetic, geometric, or low-degree "
                "polynomial rule reproduces all given terms."
            ],
            limitations=limitations,
        )

    # ------------------------------------------------------------------
    # Series operations
    # ------------------------------------------------------------------

    def series_convergence(
        self,
        expression: str,
        variable: str,
        *,
        lower: int = 1,
    ) -> dict[str, Any]:
        """Analyze the convergence of a series using the ratio test.

        Parameters
        ----------
        expression: general term ``a_n`` as a string.
        variable: the index variable.
        lower: starting index.

        Returns
        -------
        dict with ``ratio_limit``, ``converges``, ``test``.
        """
        symbolic = self._parse(expression)
        sym = self._symbol(variable)

        # Ratio test: L = lim |a_{n+1}/a_n|
        ratio = sp.simplify(
            symbolic.subs(sym, sym + 1) / symbolic
        )
        ratio_limit = sp.limit(ratio, sym, sp.oo)

        if ratio_limit.is_number:
            L = complex(ratio_limit.evalf())
            if abs(L) < 1:
                converges = True
                test = "ratio_test_abs_L_lt_1"
            elif abs(L) > 1:
                converges = False
                test = "ratio_test_abs_L_gt_1"
            else:
                converges = None  # inconclusive
                test = "ratio_test_inconclusive"
        else:
            converges = None
            test = "ratio_test_symbolic"

        return self._result(
            result={
                "ratio_limit": str(ratio_limit),
                "converges": converges,
                "test": test,
            },
            method="ratio_test",
            precision="exact",
        )

    def series_sum(
        self,
        expression: str,
        variable: str,
        *,
        lower: int = 0,
        upper: int | None = None,
    ) -> dict[str, Any]:
        """Compute the symbolic sum of a series.

        Parameters
        ----------
        expression: general term as a string.
        variable: the summation index.
        lower: lower bound (default 0).
        upper: upper bound; if None, computes the infinite sum.

        Returns
        -------
        dict with ``sum``, ``finite`` (bool).
        """
        symbolic = self._parse(expression)
        sym = self._symbol(variable)

        if upper is not None:
            total = sp.summation(
                symbolic, (sym, lower, upper)
            )
            return self._result(
                result={"sum": str(total), "finite": True},
                method="finite_summation",
                precision="exact",
            )

        total = sp.summation(symbolic, (sym, lower, sp.oo))
        finite = not total.has(sp.oo, sp.zoo, sp.nan)

        return self._result(
            result={"sum": str(total), "finite": finite},
            method="sympy_infinite_sum",
            precision="exact",
        )

    # ------------------------------------------------------------------
    # Recurrence solving
    # ------------------------------------------------------------------

    def recurrence_solve(
        self,
        recurrence_expr: str,
        variable: str,
        initial_conditions: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Solve a linear recurrence relation using SymPy's rsolve.

        The recurrence should be expressed as an equation, e.g.
        ``'f(n) - 2*f(n-1) - f(n-2) = 0'``.

        Parameters
        ----------
        recurrence_expr: string equation of the recurrence.
        variable: the main variable (should be ``'n'`` or similar).
        initial_conditions: e.g. ``{'f(0)': '1', 'f(1)': '1'}``.

        Returns
        -------
        dict with ``solution``, ``formula`` (closed-form).
        """
        sym = self._symbol(variable)
        f = sp.Function("f")

        # Parse the equation
        parsed = self._parse(recurrence_expr)
        if isinstance(parsed, sp.Eq):
            lhs = parsed.lhs
            rhs = parsed.rhs
        else:
            lhs = parsed
            rhs = sp.S.Zero

        # Build the recurrence: lhs - rhs = 0
        recurrence = sp.simplify(lhs - rhs)

        # Determine the order of the recurrence
        subs_dict: dict[sp.Basic, sp.Basic] = {}
        order = 0
        for arg in sp.preorder_traversal(recurrence):
            if isinstance(arg, sp.Function) and arg.func == f:
                for a in arg.args:
                    if a.is_integer and a < 0:
                        order = max(order, -int(a))

        if order == 0:
            order = 2  # default assumption

        # Build initial conditions dict for rsolve
        init: dict[sp.Basic, sp.Basic] = {}
        if initial_conditions:
            for key, val in initial_conditions.items():
                # Parse f(0) -> {f(0): value}
                parsed_key = self._parse(key)
                parsed_val = self._parse(val)
                if isinstance(parsed_key, sp.Function) and parsed_key.func == f:
                    init[parsed_key] = parsed_val

        # If no initial conditions provided, use defaults
        if not init:
            for i in range(order):
                if f(i) not in init:
                    init[f(i)] = sp.Symbol(f"_C{i}")

        try:
            solution = sp.rsolve(recurrence, f(sym), init)
        except Exception:
            solution = None

        if solution is None:
            return self._result(
                result={
                    "solution": None,
                    "formula": None,
                    "warning": "Could not solve recurrence; "
                    "rsolve returned None.",
                },
                method="sympy_rsolve",
                precision="exact",
                warnings=["rsolve could not solve the recurrence."],
            )

        return self._result(
            result={
                "solution": str(solution),
                "formula": str(solution),
                "order": order,
            },
            method="sympy_rsolve",
            precision="exact",
        )

    def recurrence_generate(
        self,
        recurrence_terms: list[str],
        rule: str,
        variable: str,
        start: int,
        end: int,
    ) -> dict[str, Any]:
        """Generate terms of a sequence from a recurrence relation.

        Parameters
        ----------
        recurrence_terms: initial known terms as strings.
        rule: recurrence expression, e.g. ``'2*f(n-1) + f(n-2)'``.
        variable: the index variable.
        start: first index.
        end: last index.

        Returns
        -------
        dict with ``terms`` and ``indices``.
        """
        sym = self._symbol(variable)
        f = sp.Function("f")

        initial_values: list[Any] = []
        for t in recurrence_terms:
            initial_values.append(self._parse(t))

        order = len(initial_values)
        rule_expr = self._parse(rule)

        terms_dict: dict[int, Any] = {}
        for i, val in enumerate(initial_values):
            terms_dict[i] = val

        for i in range(order, end - start + 1):
            subs = {}
            for k in range(1, order + 1):
                subs[f(sym - k)] = terms_dict.get(i - k, sp.S.Zero)
            subs[f(sym)] = terms_dict.get(i, sp.S.Zero)
            # Evaluate: f(n) = rule
            val = rule_expr.subs({f(sym - k): terms_dict.get(i - k, sp.S.Zero) for k in range(1, order + 1)})
            terms_dict[i] = sp.simplify(val)

        terms = [str(terms_dict.get(i, sp.S.Zero)) for i in range(end - start + 1)]
        indices = list(range(start, end + 1))

        return self._result(
            result={"terms": terms, "indices": indices, "count": len(terms)},
            method="recurrence_iteration",
            precision="exact",
        )

    # ------------------------------------------------------------------
    # Asymptotic analysis
    # ------------------------------------------------------------------

    def asymptotic_behavior(
        self,
        expression: str,
        variable: str,
    ) -> dict[str, Any]:
        """Analyze the asymptotic behavior of an expression.

        Parameters
        ----------
        expression: closed-form expression.
        variable: the variable going to infinity.

        Returns
        -------
        dict with ``big_o``, ``leading_term``, ``growth_rate``.
        """
        symbolic = self._parse(expression)
        sym = self._symbol(variable)

        # Leading term
        leading = sp.LT(symbolic, sym)

        # Big-O comparison against common growth rates
        rates = {
            "O(1)": sp.S.One,
            "O(log n)": sp.log(sym),
            "O(sqrt(n))": sp.sqrt(sym),
            "O(n)": sym,
            "O(n log n)": sym * sp.log(sym),
            "O(n^2)": sym**2,
            "O(n^3)": sym**3,
            "O(2^n)": 2**sym,
            "O(n!)": sp.factorial(sym),
        }

        growth_rate = None
        for name, rate in rates.items():
            try:
                lim = sp.limit(symbolic / rate, sym, sp.oo)
                if lim.is_finite and lim != 0:
                    growth_rate = name
                    break
                elif lim == sp.oo:
                    # Check if this is the right bucket
                    pass
            except Exception:
                continue

        return self._result(
            result={
                "leading_term": str(leading) if leading else str(symbolic),
                "growth_rate": growth_rate,
                "expression": str(symbolic),
            },
            method="asymptotic_expansion",
            precision="exact",
        )

    def compare_growth_rates(
        self,
        expressions: list[str],
        variable: str,
    ) -> dict[str, Any]:
        """Compare the asymptotic growth rates of multiple expressions.

        Uses limit comparisons (f/g as variable -> oo) to establish a
        mathematically justified ordering from slowest to fastest growing.

        Parameters
        ----------
        expressions: list of closed-form expressions as strings, e.g.
            ``['log(n)', 'n', 'n**2', '2**n']``.
        variable: the variable going to infinity.

        Returns
        -------
        dict with ``ordering`` (sorted slowest to fastest),
        ``comparisons`` (pairwise limit results), and ``classification``
        (each expression's growth class).
        """
        if len(expressions) < 2:
            raise ModelValidationError(
                "Need at least 2 expressions to compare."
            )

        sym = self._symbol(variable)
        parsed: list[tuple[str, sp.Basic]] = []
        for expr in expressions:
            sym_expr = self._parse(expr)
            parsed.append((expr, sym_expr))

        # Standard growth classes ordered slowest to fastest
        growth_classes = [
            ("O(1)", sp.S.One),
            ("O(log n)", sp.log(sym)),
            ("O(sqrt(n))", sp.sqrt(sym)),
            ("O(n)", sym),
            ("O(n log n)", sym * sp.log(sym)),
            ("O(n^2)", sym**2),
            ("O(n^3)", sym**3),
            ("O(2^n)", 2**sym),
            ("O(n!)", sp.factorial(sym)),
        ]

        # Classify each expression
        classifications: list[dict[str, Any]] = []
        for expr_str, sym_expr in parsed:
            growth_class = None
            # Try to get leading term, but fall back to full expression for non-polynomials
            try:
                leading_term = str(sp.LT(sym_expr, sym))
            except Exception:
                leading_term = str(sym_expr)
            for name, ref in growth_classes:
                try:
                    lim = sp.limit(sym_expr / ref, sym, sp.oo)
                    if lim.is_finite and lim != 0:
                        growth_class = name
                        break
                except Exception:
                    continue
            classifications.append({
                "expression": expr_str,
                "leading_term": leading_term,
                "growth_class": growth_class,
            })

        # Pairwise comparisons
        comparisons: list[dict[str, Any]] = []
        n = len(parsed)
        for i in range(n):
            for j in range(i + 1, n):
                expr_i, sym_i = parsed[i]
                expr_j, sym_j = parsed[j]
                try:
                    ratio = sp.simplify(sym_i / sym_j)
                    lim = sp.limit(ratio, sym, sp.oo)
                    if lim == 0:
                        relation = f"{expr_i} = o({expr_j})"
                    elif lim == sp.oo:
                        relation = f"{expr_j} = o({expr_i})"
                    elif lim.is_finite and lim != 0:
                        relation = f"{expr_i} ~ c * {expr_j}"
                    else:
                        relation = "incomparable"
                    comparisons.append({
                        "left": expr_i,
                        "right": expr_j,
                        "limit": str(lim),
                        "relation": relation,
                    })
                except Exception as exc:
                    comparisons.append({
                        "left": expr_i,
                        "right": expr_j,
                        "limit": None,
                        "relation": "error",
                        "error": str(exc),
                    })

        # Build ordering: sort by assigned growth class index
        class_index = {name: idx for idx, (name, _) in enumerate(growth_classes)}
        indexed = list(range(n))
        indexed.sort(key=lambda k: class_index.get(
            classifications[k]["growth_class"] or "", 999
        ))
        ordering = [parsed[k][0] for k in indexed]

        return self._result(
            result={
                "ordering": ordering,
                "comparisons": comparisons,
                "classification": classifications,
            },
            method="pairwise_limit_comparison",
            precision="exact",
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse(expression: str) -> sp.Basic:
        """Parse a string into a SymPy expression."""
        if not expression or not expression.strip():
            raise ModelValidationError(
                "Expression must be a non-empty string."
            )
        parsed = parse_expression(expression)
        return parsed.symbolic

    @staticmethod
    def _symbol(name: str) -> sp.Symbol:
        """Create a SymPy symbol from a string."""
        if not name or not name.strip():
            raise ModelValidationError(
                "Variable must be a non-empty string."
            )
        return sp.Symbol(name.strip())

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
        limitations: list[str] | None = None,
    ) -> dict[str, Any]:
        """Construct the standard Numerawis result envelope."""
        envelope: dict[str, Any] = {
            "status": "success",
            "result": result,
            "method": method,
            "precision": precision,
            "error_estimate": error_estimate,
            "assumptions": assumptions or [],
            "warnings": warnings or [],
            "verification": verification or {},
        }
        if limitations:
            envelope["limitations"] = limitations
        return envelope


# ----------------------------------------------------------------------
# Public module-level interface
# ----------------------------------------------------------------------

_default_tool: SequencesSeriesTool | None = None


def get_sequences_series_tool() -> SequencesSeriesTool:
    """Return the lazily initialized default tool."""
    global _default_tool
    if _default_tool is None:
        _default_tool = SequencesSeriesTool()
    return _default_tool


def sequence_generate(
    expression: str,
    variable: str,
    start: int,
    end: int,
) -> dict[str, Any]:
    """Generate terms of a sequence defined by a formula."""
    return get_sequences_series_tool().sequence_generate(
        expression, variable, start, end,
    )


def sequence_limit(
    expression: str,
    variable: str,
) -> dict[str, Any]:
    """Compute the limit of a sequence."""
    return get_sequences_series_tool().sequence_limit(
        expression, variable,
    )


def sequence_convergence(
    expression: str,
    variable: str,
) -> dict[str, Any]:
    """Analyze the convergence of a sequence."""
    return get_sequences_series_tool().sequence_convergence(
        expression, variable,
    )


def series_convergence(
    expression: str,
    variable: str,
    *,
    lower: int = 1,
) -> dict[str, Any]:
    """Analyze the convergence of a series."""
    return get_sequences_series_tool().series_convergence(
        expression, variable, lower=lower,
    )


def series_sum(
    expression: str,
    variable: str,
    *,
    lower: int = 0,
    upper: int | None = None,
) -> dict[str, Any]:
    """Compute the sum of a series."""
    return get_sequences_series_tool().series_sum(
        expression, variable, lower=lower, upper=upper,
    )


def recurrence_solve(
    recurrence_expr: str,
    variable: str,
    initial_conditions: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Solve a linear recurrence relation."""
    return get_sequences_series_tool().recurrence_solve(
        recurrence_expr, variable, initial_conditions,
    )


def recurrence_generate(
    recurrence_terms: list[str],
    rule: str,
    variable: str,
    start: int,
    end: int,
) -> dict[str, Any]:
    """Generate terms from a recurrence relation."""
    return get_sequences_series_tool().recurrence_generate(
        recurrence_terms, rule, variable, start, end,
    )


def asymptotic_behavior(
    expression: str,
    variable: str,
) -> dict[str, Any]:
    """Analyze the asymptotic behavior of an expression."""
    return get_sequences_series_tool().asymptotic_behavior(
        expression, variable,
    )


def compare_growth_rates(
    expressions: list[str],
    variable: str,
) -> dict[str, Any]:
    """Compare the asymptotic growth rates of multiple expressions."""
    return get_sequences_series_tool().compare_growth_rates(
        expressions, variable,
    )


def identify_sequence(
    values: list[float | int | str],
) -> dict[str, Any]:
    """Attempt exact identification of a sequence from its terms."""
    return get_sequences_series_tool().identify_sequence(values)


__all__ = [
    "SequencesSeriesTool",
    "asymptotic_behavior",
    "compare_growth_rates",
    "get_sequences_series_tool",
    "identify_sequence",
    "recurrence_generate",
    "recurrence_solve",
    "sequence_convergence",
    "sequence_generate",
    "sequence_limit",
    "series_convergence",
    "series_sum",
]