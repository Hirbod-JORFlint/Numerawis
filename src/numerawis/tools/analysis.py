"""High-level mathematical analysis tools for Numerawis.

This module provides structured, evidence-oriented analysis workflows for
expressions, matrices, functions, distributions, and dynamical systems.

Each tool composes lower-level deterministic primitives into a coherent
mathematical profile. The results are structured dictionaries compatible
with the common Numerawis tool-result convention:

``status``, ``result``, ``method``, ``precision``, ``error_estimate``,
``assumptions``, ``warnings``, and ``verification``.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, TimeoutError as _FutureTimeout
from functools import partial
from typing import Any

import numpy as np
import scipy.stats as sp_stats
import sympy as sp

from numerawis.engines import (
    ScipyEngine,
    StatisticsEngine,
    SympyEngine,
)
from numerawis.models.errors import ModelValidationError
from numerawis.parsing.expressions import parse_expression

# Per-operation timeout (seconds) for expensive symbolic calls.
_SYMBOLIC_TIMEOUT: float = 5.0

# ----------------------------------------------------------------------
# Distribution registry
# ----------------------------------------------------------------------

_DISTRIBUTIONS: dict[str, dict[str, Any]] = {
    "normal": {
        "kind": "continuous",
        "parameters": ["mean", "std"],
        "defaults": {"mean": 0.0, "std": 1.0},
        "support": "(-inf, inf)",
    },
    "uniform": {
        "kind": "continuous",
        "parameters": ["low", "high"],
        "defaults": {"low": 0.0, "high": 1.0},
        "support": "[low, high]",
    },
    "exponential": {
        "kind": "continuous",
        "parameters": ["scale"],
        "defaults": {"scale": 1.0},
        "support": "[0, inf)",
    },
    "gamma": {
        "kind": "continuous",
        "parameters": ["shape", "scale"],
        "defaults": {"shape": 1.0, "scale": 1.0},
        "support": "[0, inf)",
    },
    "beta": {
        "kind": "continuous",
        "parameters": ["a", "b"],
        "defaults": {},
        "support": "[0, 1]",
    },
    "chi_square": {
        "kind": "continuous",
        "parameters": ["df"],
        "defaults": {"df": 1.0},
        "support": "[0, inf)",
    },
    "student_t": {
        "kind": "continuous",
        "parameters": ["df"],
        "defaults": {"df": 1.0},
        "support": "(-inf, inf)",
    },
    "lognormal": {
        "kind": "continuous",
        "parameters": ["s"],
        "defaults": {"s": 1.0},
        "support": "(0, inf)",
    },
    "weibull": {
        "kind": "continuous",
        "parameters": ["c", "scale"],
        "defaults": {"c": 1.0, "scale": 1.0},
        "support": "[0, inf)",
    },
    "binomial": {
        "kind": "discrete",
        "parameters": ["n", "p"],
        "defaults": {},
        "support": "{0, 1, ..., n}",
    },
    "poisson": {
        "kind": "discrete",
        "parameters": ["lam"],
        "defaults": {"lam": 1.0},
        "support": "{0, 1, 2, ...}",
    },
}

_TRIG_FUNCTIONS = (
    sp.sin,
    sp.cos,
    sp.tan,
    sp.cot,
    sp.sec,
    sp.csc,
    sp.asin,
    sp.acos,
    sp.atan,
    sp.acot,
    sp.asec,
    sp.acsc,
)


class AnalysisTool:
    """Reasoning-oriented interface for structured mathematical analysis."""

    name = "analysis"

    def __init__(
        self,
        *,
        sympy_engine: SympyEngine | None = None,
        scipy_engine: ScipyEngine | None = None,
        statistics_engine: StatisticsEngine | None = None,
        symbolic_timeout: float = _SYMBOLIC_TIMEOUT,
    ) -> None:
        """Initialize the analysis tool."""
        self.sympy_engine = sympy_engine or SympyEngine()
        self.scipy_engine = scipy_engine or ScipyEngine()
        self.statistics_engine = statistics_engine or StatisticsEngine()
        self._symbolic_timeout = symbolic_timeout

    # ------------------------------------------------------------------
    # analyze_expression
    # ------------------------------------------------------------------

    def analyze_expression(
        self,
        expression: str,
        *,
        variable: str | None = None,
        numeric: bool = False,
    ) -> dict[str, Any]:
        """Produce a structured mathematical profile of an expression.

        Parameters
        ----------
        expression:
            Expression to analyze, e.g. ``'x**2 - 5*x + 6'``.
        variable:
            Optional primary variable name. If omitted, the primary
            variable is inferred when the expression has exactly one free
            symbol.
        numeric:
            Whether numerical characteristics should be computed.

        Returns
        -------
        dict[str, Any]
            Structured expression profile.
        """
        symbolic = self._parse(expression)
        primary = self._resolve_variable(
            symbolic,
            variable,
        )

        variables = sorted(
            {str(symbol) for symbol in symbolic.free_symbols}
        )

        classification = self._classify(
            symbolic,
            primary,
        )

        domain = self._domain_restrictions(
            symbolic,
            primary,
        )

        warnings: list[str] = []
        profile: dict[str, Any] = {
            "expression": str(symbolic),
            "variables": variables,
            "type": classification["type"],
            "domain": domain,
        }

        if primary is not None:
            profile["variable"] = str(primary)

        if classification["degree"] is not None:
            profile["degree"] = classification["degree"]

        try:
            profile["simplified"] = str(
                self.sympy_engine.simplify(symbolic)
            )
        except Exception as exc:
            warnings.append(f"Simplification failed: {exc}")

        if primary is not None:
            try:
                profile["expanded"] = str(
                    sp.expand(symbolic)
                )
            except Exception as exc:
                warnings.append(f"Expansion failed: {exc}")

            try:
                factorized = sp.factor(symbolic)
                if factorized != symbolic:
                    profile["factorized"] = str(factorized)
            except Exception as exc:
                warnings.append(f"Factorization failed: {exc}")

        zeros = self._roots(
            symbolic,
            primary,
        )
        if zeros is not None:
            profile["zeros"] = zeros

        singularities = self._singularities(
            symbolic,
            primary,
        )
        if singularities:
            profile["singularities"] = singularities

        if primary is not None:
            try:
                derivative = sp.diff(symbolic, primary)
                profile["derivative"] = str(
                    self.sympy_engine.simplify(derivative)
                )
            except Exception as exc:
                warnings.append(f"Derivative computation failed: {exc}")

            try:
                profile["series"] = str(
                    self.sympy_engine.remove_series_order(
                        sp.series(
                            symbolic,
                            primary,
                            0,
                            n=6,
                        )
                    )
                )
            except Exception as exc:
                warnings.append(f"Series expansion failed: {exc}")

            try:
                profile["limit_at_positive_infinity"] = str(
                    sp.limit(symbolic, primary, sp.oo)
                )
            except Exception as exc:
                warnings.append(
                    f"Limit at +infinity failed: {exc}"
                )

            try:
                profile["limit_at_negative_infinity"] = str(
                    sp.limit(symbolic, primary, -sp.oo)
                )
            except Exception as exc:
                warnings.append(
                    f"Limit at -infinity failed: {exc}"
                )

        if numeric:
            characteristics = self._numeric_characteristics(
                symbolic,
                primary,
            )
            if characteristics is not None:
                profile["numeric_characteristics"] = characteristics
            else:
                warnings.append(
                    "Numerical characteristics could not be computed."
                )

        return self._result(
            result=profile,
            method="symbolic_expression_analysis",
            precision="exact",
            warnings=warnings,
            assumptions=[
                "Classification and calculus properties are computed "
                "symbolically over the default complex domain unless "
                "real domain restrictions are reported."
            ],
            verification={
                "symbolic": True,
                "classified": True,
            },
        )

    # ------------------------------------------------------------------
    # analyze_matrix
    # ------------------------------------------------------------------

    def analyze_matrix(
        self,
        matrix: list[list[Any]],
        *,
        variable: str = "lambda",
    ) -> dict[str, Any]:
        """Produce a structured mathematical profile of a matrix.

        Parameters
        ----------
        matrix:
            Matrix given as a list of lists of numbers or expressions.
        variable:
            Symbol name used for the characteristic polynomial.

        Returns
        -------
        dict[str, Any]
            Structured matrix profile.
        """
        self._validate_matrix(matrix)
        symbolic = self.sympy_engine.matrix(matrix)

        rows, columns = self.sympy_engine.matrix_shape(matrix)
        square = rows == columns

        is_numeric = self._is_numeric_matrix(
            symbolic
        )

        warnings: list[str] = []
        profile: dict[str, Any] = {
            "dimensions": [rows, columns],
            "square": square,
            "numeric": is_numeric,
        }

        try:
            profile["rank"] = symbolic.rank()
        except Exception as exc:
            warnings.append(f"Rank computation failed: {exc}")

        if square:
            try:
                profile["determinant"] = str(
                    self.sympy_engine.simplify(
                        symbolic.det()
                    )
                )
            except Exception as exc:
                warnings.append(f"Determinant computation failed: {exc}")

            try:
                profile["trace"] = str(
                    self.sympy_engine.simplify(
                        symbolic.trace()
                    )
                )
            except Exception as exc:
                warnings.append(f"Trace computation failed: {exc}")

            try:
                profile["symmetric"] = bool(
                    symbolic == symbolic.T
                )
            except Exception as exc:
                warnings.append(f"Symmetry check failed: {exc}")

            try:
                determinant = symbolic.det()
                profile["invertible"] = bool(
                    self._is_not_zero(determinant)
                )
                if profile["invertible"]:
                    profile["inverse"] = self._serialize_matrix(
                        symbolic.inv()
                    )
            except Exception as exc:
                warnings.append(f"Invertibility analysis failed: {exc}")

            try:
                eigenvals = symbolic.eigenvals()
                profile["eigenvalues"] = [
                    {
                        "value": str(
                            self.sympy_engine.simplify(value)
                        ),
                        "multiplicity": int(
                            multiplicity
                        ),
                    }
                    for value, multiplicity in eigenvals.items()
                ]
            except Exception as exc:
                warnings.append(f"Eigenvalue computation failed: {exc}")

            try:
                eigenvects = symbolic.eigenvects()
                profile["eigenvectors"] = [
                    {
                        "eigenvalue": str(
                            self.sympy_engine.simplify(value)
                        ),
                        "multiplicity": int(multiplicity),
                        "vectors": [
                            self._serialize_vector(vector)
                            for vector in vectors
                        ],
                    }
                    for value, multiplicity, vectors in eigenvects
                ]
            except Exception as exc:
                warnings.append(f"Eigenvector computation failed: {exc}")

            try:
                variable_symbol = sp.Symbol(variable)
                polynomial = symbolic.charpoly(
                    variable_symbol
                ).as_expr()
                profile["characteristic_polynomial"] = str(
                    self.sympy_engine.simplify(polynomial)
                )
            except Exception as exc:
                warnings.append(
                    f"Characteristic polynomial computation failed: {exc}"
                )

        profile["transpose"] = self._serialize_matrix(
            symbolic.T
        )

        if is_numeric and square:
            numeric_profile = self._numeric_matrix_diagnostics(
                symbolic,
            )
            if numeric_profile is not None:
                profile.update(numeric_profile)
            else:
                warnings.append(
                    "Numerical matrix diagnostics could not be computed."
                )

        return self._result(
            result=profile,
            method="symbolic_matrix_analysis",
            precision="exact" if not is_numeric else "mixed",
            warnings=warnings,
            assumptions=[
                "Symbolic properties are computed exactly.",
                "Condition number, norms, and definiteness are numerical "
                "diagnostics computed in floating point.",
            ],
            verification={
                "symbolic": True,
            },
        )

    # ------------------------------------------------------------------
    # analyze_function
    # ------------------------------------------------------------------

    def analyze_function(
        self,
        expression: str,
        variable: str,
        *,
        start: float | None = None,
        end: float | None = None,
        numeric: bool = False,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Produce a structured profile of a single-variable function.

        Parameters
        ----------
        expression:
            Function expression, e.g. ``'x**3 - 3*x + 2'``.
        variable:
            The independent variable name.
        start:
            Optional lower bound for numerical sampling.
        end:
            Optional upper bound for numerical sampling.
        numeric:
            Whether numerical sampling and monotonicity analysis should be
            performed.
        timeout:
            Per-operation timeout in seconds for expensive symbolic
            computations (``sp.solve``, ``sp.limit``, ``sp.series``).
            ``None`` uses the instance default (5 seconds).

        Returns
        -------
        dict[str, Any]
            Structured function profile.
        """
        symbolic = self._parse(expression)
        var = self._coerce_symbol(variable)

        if var not in symbolic.free_symbols:
            raise ModelValidationError(
                f"Variable {variable!r} does not occur in the expression."
            )

        warnings: list[str] = []
        profile: dict[str, Any] = {
            "expression": str(symbolic),
            "variable": variable,
            "domain": self._domain_restrictions(
                symbolic,
                var,
            ),
        }

        try:
            parity = self._run_with_timeout(
                self._parity, symbolic, var, timeout=timeout
            )
            profile["parity"] = parity
        except _FutureTimeout:
            warnings.append(
                "Parity analysis timed out."
            )
        except Exception as exc:
            warnings.append(f"Parity analysis failed: {exc}")

        derivative = None
        second_derivative = None

        try:
            derivative = sp.diff(symbolic, var)
            profile["derivative"] = str(
                self.sympy_engine.simplify(derivative)
            )
        except Exception as exc:
            warnings.append(f"Derivative computation failed: {exc}")

        if derivative is not None:
            try:
                second_derivative = sp.diff(derivative, var)
                profile["second_derivative"] = str(
                    self.sympy_engine.simplify(second_derivative)
                )
            except Exception as exc:
                warnings.append(
                    f"Second derivative computation failed: {exc}"
                )

        try:
            critical_points = self._run_with_timeout(
                self._critical_points, derivative, var,
                timeout=timeout,
            )
        except _FutureTimeout:
            critical_points = None
            warnings.append(
                "Critical point computation timed out."
            )

        if critical_points is not None:
            profile["critical_points"] = critical_points
        else:
            warnings.append(
                "Critical points could not be determined symbolically."
            )

        if derivative is not None and critical_points:
            try:
                profile["extrema"] = self._classify_extrema(
                    symbolic,
                    derivative,
                    var,
                    critical_points,
                )
            except Exception as exc:
                warnings.append(f"Extrema classification failed: {exc}")

        try:
            singularities = self._run_with_timeout(
                self._singularities, symbolic, var, timeout=timeout
            )
        except _FutureTimeout:
            singularities = []
            warnings.append(
                "Singularity computation timed out."
            )

        if singularities:
            profile["singularities"] = singularities

        try:
            asymptotes = self._run_with_timeout(
                self._asymptotes, symbolic, var, timeout=timeout
            )
        except _FutureTimeout:
            asymptotes = {}
            warnings.append(
                "Asymptote computation timed out."
            )

        if asymptotes:
            profile["asymptotes"] = asymptotes

        try:
            limit_pos = self._run_with_timeout(
                sp.limit, symbolic, var, sp.oo, timeout=timeout
            )
            profile["limit_at_positive_infinity"] = str(
                limit_pos
            )
        except _FutureTimeout:
            warnings.append(
                "Limit at +infinity timed out."
            )
        except Exception as exc:
            warnings.append(
                f"Limit at +infinity failed: {exc}"
            )

        try:
            limit_neg = self._run_with_timeout(
                sp.limit, symbolic, var, -sp.oo, timeout=timeout
            )
            profile["limit_at_negative_infinity"] = str(
                limit_neg
            )
        except _FutureTimeout:
            warnings.append(
                "Limit at -infinity timed out."
            )
        except Exception as exc:
            warnings.append(
                f"Limit at -infinity failed: {exc}"
            )

        try:
            series_result = self._run_with_timeout(
                sp.series, symbolic, var, 0, n=6, timeout=timeout
            )
            profile["series"] = str(
                self.sympy_engine.remove_series_order(
                    series_result
                )
            )
        except _FutureTimeout:
            warnings.append(
                "Series expansion timed out."
            )
        except Exception as exc:
            warnings.append(f"Series expansion failed: {exc}")

        if numeric:
            if derivative is not None:
                monotonicity = self._monotonicity(
                    derivative,
                    var,
                )
                profile["monotonicity"] = monotonicity

            if start is not None and end is not None:
                sampling = self._sample_function(
                    symbolic,
                    var,
                    start,
                    end,
                )
                if sampling is not None:
                    profile["numeric_sampling"] = sampling
                else:
                    warnings.append(
                        "Numerical sampling failed on the requested range."
                    )

        return self._result(
            result=profile,
            method="symbolic_function_analysis",
            precision="exact" if not numeric else "mixed",
            warnings=warnings,
            assumptions=[
                "Critical points and extrema are classified symbolically.",
                "Monotonicity and sampling results are numerical "
                "diagnostics, not formal proofs.",
            ],
            verification={
                "symbolic": True,
            },
        )

    # ------------------------------------------------------------------
    # analyze_distribution
    # ------------------------------------------------------------------

    def analyze_distribution(
        self,
        distribution: str,
        *,
        parameters: dict[str, Any] | None = None,
        observations: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Produce a structured profile of a probability distribution.

        Parameters
        ----------
        distribution:
            Distribution name, e.g. ``'normal'``, ``'binomial'``.
        parameters:
            Distribution-specific parameters.
        observations:
            Optional observed data used to produce descriptive statistics
            and simple moment comparisons.

        Returns
        -------
        dict[str, Any]
            Structured distribution profile.
        """
        normalized = self._normalize_distribution_name(
            distribution
        )

        metadata = _DISTRIBUTIONS[normalized]
        params = self._normalize_distribution_parameters(
            normalized,
            parameters,
        )

        warnings: list[str] = []
        profile: dict[str, Any] = {
            "distribution": normalized,
            "type": metadata["kind"],
            "parameters": params,
            "support": metadata["support"],
        }

        try:
            symbolic_form = self._symbolic_density(
                normalized,
                params,
            )
            profile["density_formula"] = symbolic_form
        except Exception as exc:
            warnings.append(f"Density construction failed: {exc}")

        moments = self._distribution_moments(
            normalized,
            params,
        )
        if moments is not None:
            profile["moments"] = moments
        else:
            warnings.append(
                "Distribution moments could not be computed."
            )

        entropy = self._distribution_entropy(
            normalized,
            params,
        )
        if entropy is not None:
            profile["entropy"] = entropy
        else:
            warnings.append(
                "Distribution entropy is not available for this "
                "parameterization."
            )

        if observations is not None:
            try:
                describe = self.statistics_engine.describe(
                    list(observations)
                )
                profile["observations"] = describe

                comparison = self._moment_comparison(
                    normalized,
                    params,
                    describe,
                )
                if comparison is not None:
                    profile["moment_comparison"] = comparison
            except ModelValidationError:
                raise
            except Exception as exc:
                warnings.append(
                    f"Observation analysis failed: {exc}"
                )

        return self._result(
            result=profile,
            method="distribution_analysis",
            precision="mixed",
            warnings=warnings,
            assumptions=[
                "Moments for supported distributions are computed "
                "symbolically or through SciPy statistics.",
                "Moment comparison with observations is descriptive "
                "evidence, not a formal goodness-of-fit test.",
            ],
            verification={
                "distribution": normalized,
            },
        )

    # ------------------------------------------------------------------
    # analyze_dynamical_system
    # ------------------------------------------------------------------

    def analyze_dynamical_system(
        self,
        equations: list[str],
        variables: list[str],
        *,
        initial_state: Sequence[float] | None = None,
        t_span: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Analyze an autonomous system of ordinary differential equations.

        The system is given as

        .. math::

            \\frac{dx_i}{dt} = f_i(x_1, \\ldots, x_n)

        Parameters
        ----------
        equations:
            Right-hand side expressions ``f_i``, one per state variable.
        variables:
            State variable names.
        initial_state:
            Optional initial state vector for trajectory integration.
        t_span:
            Optional integration interval ``(t_start, t_end)``.

        Returns
        -------
        dict[str, Any]
            Structured dynamical-system analysis.
        """
        if not equations:
            raise ModelValidationError(
                "equations must be a non-empty list."
            )

        if not variables:
            raise ModelValidationError(
                "variables must be a non-empty list."
            )

        if len(equations) != len(variables):
            raise ModelValidationError(
                "equations and variables must have the same length."
            )

        if any(
            not equation.strip()
            for equation in equations
        ):
            raise ModelValidationError(
                "Equation expressions cannot be empty."
            )

        symbols = [
            self._coerce_symbol(variable)
            for variable in variables
        ]

        rhs = [
            self._parse(equation)
            for equation in equations
        ]

        free_parameters = sorted(
            {
                str(symbol)
                for expr in rhs
                for symbol in expr.free_symbols
                if symbol not in symbols
            }
        )

        warnings: list[str] = []
        profile: dict[str, Any] = {
            "dimension": len(variables),
            "variables": list(variables),
            "equations": [
                f"d{name}/dt = {expr}"
                for name, expr in zip(
                    variables,
                    rhs,
                    strict=True,
                )
            ],
            "free_parameters": free_parameters,
        }

        if free_parameters:
            warnings.append(
                "The system contains free parameters not listed as state "
                "variables; equilibria and stability may be parametric."
            )

        equilibria = self._equilibria(
            rhs,
            symbols,
        )
        profile["equilibria"] = equilibria

        jacobian = sp.Matrix(rhs).jacobian(symbols)
        profile["jacobian"] = self._serialize_matrix(
            jacobian
        )

        linearization = self._linearize_at_equilibria(
            jacobian,
            symbols,
            equilibria,
        )
        profile["linearization"] = linearization

        if initial_state is not None and t_span is not None:
            trajectory = self._integrate_system(
                rhs,
                symbols,
                initial_state,
                t_span,
            )
            if trajectory is not None:
                profile["trajectory"] = trajectory
            else:
                warnings.append(
                    "Trajectory integration failed."
                )

        return self._result(
            result=profile,
            method="dynamical_system_analysis",
            precision="mixed",
            warnings=warnings,
            assumptions=[
                "Equilibria and linearization are computed symbolically.",
                "Local stability is inferred from the eigenvalues of the "
                "linearization and is not a global stability statement.",
                "Trajectories are numerical solutions with adaptive "
                "integrator error control.",
            ],
            verification={
                "symbolic": True,
            },
        )

    # ------------------------------------------------------------------
    # Timeout helper
    # ------------------------------------------------------------------

    def _run_with_timeout(
        self,
        func,
        *args,
        timeout: float | None = None,
        **kwargs,
    ):
        """Run *func* in a worker thread with a wall-clock timeout.

        Returns the result of ``func(*args, **kwargs)`` on success.
        Raises ``TimeoutError`` when the timeout is exceeded.
        """
        if timeout is None:
            timeout = self._symbolic_timeout

        # Use a single-thread pool so only one expensive call runs at a
        # time and threads are kept lightweight.
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(func, *args, **kwargs)
            return future.result(timeout=timeout)

    # ------------------------------------------------------------------
    # Expression helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse(expression: str) -> sp.Basic:
        """Parse a string into a SymPy expression."""
        if not expression or not expression.strip():
            raise ModelValidationError(
                "Expression must be a non-empty string."
            )
        return parse_expression(expression).symbolic

    @classmethod
    def _coerce_symbol(cls, name: str) -> sp.Symbol:
        """Create a SymPy symbol from a string."""
        if not name or not name.strip():
            raise ModelValidationError(
                "Variable must be a non-empty string."
            )
        return sp.Symbol(name.strip())

    @classmethod
    def _resolve_variable(
        cls,
        symbolic: sp.Basic,
        variable: str | None,
    ) -> sp.Symbol | None:
        """Resolve the primary variable for an expression."""
        if variable is not None:
            return cls._coerce_symbol(variable)

        free = list(symbolic.free_symbols)

        if len(free) == 1:
            return free[0]

        if free:
            return free[0]

        return None

    @classmethod
    def _classify(
        cls,
        symbolic: sp.Basic,
        variable: sp.Symbol | None,
    ) -> dict[str, Any]:
        """Classify an expression and compute its polynomial degree."""
        if symbolic.is_number:
            return {"type": "constant", "degree": None}

        if variable is not None:
            try:
                if symbolic.is_polynomial(variable):
                    return {
                        "type": "polynomial",
                        "degree": int(
                            sp.degree(
                                symbolic,
                                variable
                            )
                        ),
                    }
            except (TypeError, ValueError):
                pass

            try:
                numerator, denominator = sp.fraction(
                    sp.together(symbolic)
                )
                if (
                    denominator != 1
                    and numerator.is_polynomial(variable)
                    and denominator.is_polynomial(variable)
                ):
                    return {
                        "type": "rational",
                        "degree": None,
                    }
            except (TypeError, ValueError):
                pass

        functions = symbolic.atoms(sp.Function)

        has_trig = any(
            isinstance(function, _TRIG_FUNCTIONS)
            for function in functions
        )
        has_exp = symbolic.has(sp.exp)
        has_log = symbolic.has(sp.log)
        has_radical = any(
            isinstance(
                power,
                sp.Pow,
            )
            and isinstance(
                power.exp,
                sp.Rational,
            )
            and not power.exp.is_integer
            for power in symbolic.atoms(sp.Pow)
        )

        if has_trig and not (has_exp or has_log or has_radical):
            return {"type": "trigonometric", "degree": None}

        if has_exp and not (has_log or has_radical):
            return {"type": "exponential", "degree": None}

        if has_log and not has_radical:
            return {"type": "logarithmic", "degree": None}

        if has_radical:
            return {"type": "algebraic", "degree": None}

        kinds = []
        if has_trig:
            kinds.append("trigonometric")
        if has_exp:
            kinds.append("exponential")
        if has_log:
            kinds.append("logarithmic")
        if has_radical:
            kinds.append("algebraic")

        if kinds:
            return {
                "type": "mixed",
                "degree": None,
            }

        return {"type": "other", "degree": None}

    @classmethod
    def _domain_restrictions(
        cls,
        symbolic: sp.Basic,
        variable: sp.Symbol | None,
    ) -> list[str]:
        """Return real-domain restrictions implied by an expression."""
        restrictions: list[str] = []

        try:
            denominator = sp.denom(
                sp.together(symbolic)
            )
            if denominator != 1:
                restrictions.append(
                    f"{denominator} != 0"
                )
        except Exception:
            pass

        for subexpr in sp.preorder_traversal(symbolic):
            if isinstance(
                subexpr,
                sp.Pow,
            ) and isinstance(
                subexpr.exp,
                sp.Rational,
            ) and not subexpr.exp.is_integer:
                if subexpr.exp.q % 2 == 0:
                    restrictions.append(
                        f"{subexpr.base} >= 0"
                    )

            if isinstance(
                subexpr,
                sp.log,
            ):
                restrictions.append(
                    f"{subexpr.args[0]} > 0"
                )

            if isinstance(
                subexpr,
                sp.asin,
            ) or isinstance(
                subexpr,
                sp.acos,
            ):
                restrictions.append(
                    f"-1 <= {subexpr.args[0]} <= 1"
                )

        return list(
            dict.fromkeys(restrictions)
        )

    @classmethod
    def _roots(
        cls,
        symbolic: sp.Basic,
        variable: sp.Symbol | None,
    ) -> list[dict[str, str]] | None:
        """Solve ``expression = 0`` for the primary variable."""
        if variable is None:
            return None

        try:
            roots = sp.solve(
                symbolic,
                variable,
            )
        except Exception:
            return None

        return [
            {
                "root": str(root),
                "numeric": str(
                    sp.N(root)
                ),
            }
            for root in roots
        ]

    @classmethod
    def _singularities(
        cls,
        symbolic: sp.Basic,
        variable: sp.Symbol | None,
    ) -> list[str]:
        """Return real singularities from denominator zeros."""
        if variable is None:
            return []

        try:
            denominator = sp.denom(
                sp.together(symbolic)
            )
            if denominator == 1:
                return []
            roots = sp.solve(
                denominator,
                variable,
            )
        except Exception:
            return []

        singularities: list[str] = []

        for root in roots:
            if root.is_real:
                singularities.append(
                    str(root)
                )

        return singularities

    @classmethod
    def _numeric_characteristics(
        cls,
        symbolic: sp.Basic,
        variable: sp.Symbol | None,
    ) -> list[dict[str, str]] | None:
        """Evaluate an expression at a small set of sample points."""
        if variable is None:
            try:
                value = sp.N(symbolic)
                if not value.is_real:
                    return None
                return [{"value": str(value)}]
            except Exception:
                return None

        samples: list[dict[str, str]] = []

        for point in (-2, -1, 0, 1, 2):
            try:
                value = sp.N(
                    symbolic.subs(
                        {variable: point}
                    )
                )
                samples.append(
                    {
                        "x": str(point),
                        "value": str(value),
                    }
                )
            except Exception:
                samples.append(
                    {
                        "x": str(point),
                        "value": "undefined",
                    }
                )

        return samples

    # ------------------------------------------------------------------
    # Function helpers
    # ------------------------------------------------------------------

    @classmethod
    def _parity(
        cls,
        symbolic: sp.Basic,
        variable: sp.Symbol,
    ) -> str:
        """Classify a function as even, odd, or neither."""
        if sp.simplify(
            symbolic.subs(
                {variable: -variable}
            )
            - symbolic
        ) == 0:
            return "even"

        if sp.simplify(
            symbolic.subs(
                {variable: -variable}
            )
            + symbolic
        ) == 0:
            return "odd"

        return "neither"

    @classmethod
    def _critical_points(
        cls,
        derivative: sp.Basic | None,
        variable: sp.Symbol,
    ) -> list[dict[str, str]] | None:
        """Return real critical points where the derivative vanishes."""
        if derivative is None:
            return None

        try:
            solutions = sp.solve(
                derivative,
                variable,
            )
        except Exception:
            return None

        points: list[dict[str, str]] = []

        for solution in solutions:
            try:
                numeric = sp.N(solution)
            except Exception:
                continue

            if not numeric.is_real:
                continue

            points.append(
                {
                    "point": str(solution),
                    "numeric": str(numeric),
                }
            )

        return points

    @classmethod
    def _classify_extrema(
        cls,
        symbolic: sp.Basic,
        derivative: sp.Basic,
        variable: sp.Symbol,
        critical_points: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        """Classify critical points using the second derivative test."""
        second_derivative = sp.diff(
            derivative,
            variable
        )

        classified: list[dict[str, str]] = []

        for entry in critical_points:
            point = sp.sympify(
                entry["point"]
            )

            try:
                curvature = sp.N(
                    second_derivative.subs(
                        {variable: point}
                    )
                )
            except Exception:
                curvature = None

            if curvature is None or not curvature.is_real:
                classification = "inconclusive"
            elif curvature > 0:
                classification = "local_minimum"
            elif curvature < 0:
                classification = "local_maximum"
            else:
                classification = "inconclusive"

            classified.append(
                {
                    "point": str(point),
                    "f(point)": str(
                        sp.simplify(
                            symbolic.subs(
                                {variable: point}
                            )
                        )
                    ),
                    "classification": classification,
                }
            )

        return classified

    @classmethod
    def _asymptotes(
        cls,
        symbolic: sp.Basic,
        variable: sp.Symbol,
    ) -> dict[str, list[dict[str, str]]]:
        """Return vertical, horizontal, and oblique asymptotes."""
        asymptotes: dict[str, list[dict[str, str]]] = {}

        try:
            denominator = sp.denom(
                sp.together(symbolic)
            )
            poles = sp.solve(
                denominator,
                variable,
            )
            vertical = [
                {
                    "location": str(pole),
                }
                for pole in poles
                if pole.is_real
            ]
            if vertical:
                asymptotes["vertical"] = vertical
        except Exception:
            pass

        horizontal: list[dict[str, str]] = []

        for direction, label in [
            (sp.oo, "+infinity"),
            (-sp.oo, "-infinity"),
        ]:
            try:
                limit_value = sp.limit(
                    symbolic,
                    variable,
                    direction,
                )
                if limit_value.is_finite:
                    horizontal.append(
                        {
                            "equation": f"y = {limit_value}",
                            "direction": label,
                        }
                    )
            except Exception:
                continue

        if horizontal:
            asymptotes["horizontal"] = horizontal

        try:
            slope = sp.limit(
                symbolic / variable,
                variable,
                sp.oo,
            )
            if (
                slope.is_finite
                and slope != 0
            ):
                intercept = sp.limit(
                    symbolic - slope * variable,
                    variable,
                    sp.oo,
                )
                if intercept.is_finite:
                    asymptotes["oblique"] = [
                        {
                            "equation": (
                                f"y = {slope}*{variable} + {intercept}"
                            ),
                            "slope": str(slope),
                            "intercept": str(intercept),
                        }
                    ]
        except Exception:
            pass

        return asymptotes

    @classmethod
    def _monotonicity(
        cls,
        derivative: sp.Basic,
        variable: sp.Symbol,
    ) -> list[dict[str, str]]:
        """Determine increase/decrease intervals numerically."""
        try:
            roots = sp.solve(
                derivative,
                variable,
            )
        except Exception:
            roots = []

        try:
            denominator = sp.denom(
                sp.together(derivative)
            )
            singularities = sp.solve(
                denominator,
                variable,
            )
        except Exception:
            singularities = []

        numeric_points: list[float] = []

        for root in roots + singularities:
            try:
                numeric = float(sp.N(root))
            except Exception:
                continue
            if (
                np.isfinite(numeric)
                and numeric not in numeric_points
            ):
                numeric_points.append(numeric)

        numeric_points.sort()

        boundaries = [-np.inf, *numeric_points, np.inf]
        intervals: list[dict[str, str]] = []

        for index in range(len(boundaries) - 1):
            lower = boundaries[index]
            upper = boundaries[index + 1]

            midpoint = (
                (lower + upper) / 2
                if np.isfinite(lower) and np.isfinite(upper)
                else lower + 1
                if np.isinf(upper)
                else upper - 1
                if np.isinf(lower)
                else 0.0
            )

            try:
                sign_value = float(
                    sp.N(
                        derivative.subs(
                            {variable: midpoint}
                        )
                    )
                )
            except Exception:
                sign_value = 0.0

            if not np.isfinite(sign_value):
                behavior = "undefined"
            elif sign_value > 0:
                behavior = "increasing"
            elif sign_value < 0:
                behavior = "decreasing"
            else:
                behavior = "stationary"

            lower_label = (
                "-infinity" if np.isinf(lower) else str(lower)
            )
            upper_label = (
                "+infinity" if np.isinf(upper) else str(upper)
            )

            intervals.append(
                {
                    "interval": (
                        f"({lower_label}, {upper_label})"
                    ),
                    "behavior": behavior,
                }
            )

        return intervals

    @classmethod
    def _sample_function(
        cls,
        symbolic: sp.Basic,
        variable: sp.Symbol,
        start: float,
        end: float,
    ) -> dict[str, Any] | None:
        """Sample a function over an interval and report statistics."""
        if not np.isfinite(start) or not np.isfinite(end):
            return None

        if start >= end:
            return None

        points = np.linspace(
            start,
            end,
            num=100,
        )

        values: list[float] = []
        undefined = 0

        for point in points:
            try:
                value = float(
                    sp.N(
                        symbolic.subs(
                            {variable: float(point)}
                        )
                    )
                )
            except Exception:
                undefined += 1
                continue

            if np.isfinite(value):
                values.append(value)
            else:
                undefined += 1

        if not values:
            return {
                "start": start,
                "end": end,
                "samples": 100,
                "finite_values": 0,
                "undefined": undefined,
                "minimum": None,
                "maximum": None,
                "mean": None,
            }

        return {
            "start": start,
            "end": end,
            "samples": len(points),
            "finite_values": len(values),
            "undefined": undefined,
            "minimum": float(np.min(values)),
            "maximum": float(np.max(values)),
            "mean": float(np.mean(values)),
        }

    # ------------------------------------------------------------------
    # Distribution helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_distribution_name(
        distribution: str,
    ) -> str:
        """Validate and normalize a distribution name."""
        if not isinstance(
            distribution,
            str,
        ) or not distribution.strip():
            raise ModelValidationError(
                "distribution must be a non-empty string."
            )

        normalized = distribution.strip().lower()
        aliases = {
            "norm": "normal",
            "gaussian": "normal",
            "exp": "exponential",
            "expon": "exponential",
            "chi2": "chi_square",
            "student-t": "student_t",
            "t": "student_t",
            "binom": "binomial",
        }

        normalized = aliases.get(
            normalized,
            normalized,
        )

        if normalized not in _DISTRIBUTIONS:
            supported = ", ".join(
                sorted(_DISTRIBUTIONS)
            )
            raise ModelValidationError(
                f"Unsupported distribution {distribution!r}. "
                f"Supported: {supported}."
            )

        return normalized

    @classmethod
    def _normalize_distribution_parameters(
        cls,
        distribution: str,
        parameters: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Validate and complete distribution parameters."""
        metadata = _DISTRIBUTIONS[distribution]
        defaults = dict(
            metadata["defaults"]
        )

        supplied = dict(
            parameters or {}
        )

        aliases: dict[str, dict[str, str]] = {
            "normal": {"mu": "mean", "sigma": "std"},
            "uniform": {"a": "low", "b": "high"},
            "exponential": {"rate": "scale"},
            "gamma": {"alpha": "shape", "beta": "scale"},
            "poisson": {"mu": "lam"},
        }

        for alias, canonical in aliases.get(
            distribution,
            {},
        ).items():
            if (
                alias in supplied
                and canonical not in supplied
            ):
                supplied[canonical] = supplied.pop(
                    alias
                )

        for name, value in supplied.items():
            try:
                numeric = float(value)
            except (TypeError, ValueError) as exc:
                raise ModelValidationError(
                    f"Parameter {name!r} must be numeric."
                ) from exc

            if not np.isfinite(numeric):
                raise ModelValidationError(
                    f"Parameter {name!r} must be finite."
                )

            supplied[name] = numeric

        if distribution == "normal":
            if "std" in supplied and supplied["std"] <= 0:
                raise ModelValidationError(
                    "Normal std must be positive."
                )
        elif distribution == "uniform":
            if (
                "low" in supplied
                and "high" in supplied
                and supplied["low"] >= supplied["high"]
            ):
                raise ModelValidationError(
                    "Uniform low must be strictly less than high."
                )
        elif distribution in {"exponential", "gamma", "lognormal", "weibull"}:
            for scale_name in ("scale", "s", "c", "shape"):
                if (
                    scale_name in supplied
                    and supplied[scale_name] <= 0
                ):
                    raise ModelValidationError(
                        f"{distribution} parameter {scale_name!r} "
                        "must be positive."
                    )
        elif distribution == "beta":
            if "a" in supplied and supplied["a"] <= 0:
                raise ModelValidationError(
                    "Beta a must be positive."
                )
            if "b" in supplied and supplied["b"] <= 0:
                raise ModelValidationError(
                    "Beta b must be positive."
                )
        elif distribution in {"chi_square", "student_t"}:
            if "df" in supplied and supplied["df"] <= 0:
                raise ModelValidationError(
                    f"{distribution} df must be positive."
                )
        elif distribution == "binomial":
            if "n" in supplied:
                if (
                    supplied["n"] != int(supplied["n"])
                    or supplied["n"] < 0
                ):
                    raise ModelValidationError(
                        "Binomial n must be a non-negative integer."
                    )
                supplied["n"] = int(
                    supplied["n"]
                )
            if "p" in supplied and not (
                0 <= supplied["p"] <= 1
            ):
                raise ModelValidationError(
                    "Binomial p must satisfy 0 <= p <= 1."
                )
        elif distribution == "poisson":
            if "lam" in supplied and supplied["lam"] <= 0:
                raise ModelValidationError(
                    "Poisson lam must be positive."
                )

        params = {**defaults, **supplied}

        missing = [
            name
            for name in metadata["parameters"]
            if name not in params
        ]

        if missing:
            raise ModelValidationError(
                f"Missing required parameter(s) for {distribution}: "
                f"{', '.join(missing)}."
            )

        return params

    @classmethod
    def _scipy_distribution(
        cls,
        distribution: str,
        parameters: dict[str, Any],
    ) -> Any:
        """Build a frozen SciPy distribution for numerical evaluation."""
        if distribution == "normal":
            return sp_stats.norm(
                loc=parameters["mean"],
                scale=parameters["std"],
            )
        if distribution == "uniform":
            low = parameters["low"]
            high = parameters["high"]
            return sp_stats.uniform(
                loc=low,
                scale=high - low,
            )
        if distribution == "exponential":
            return sp_stats.expon(
                scale=parameters["scale"],
            )
        if distribution == "gamma":
            return sp_stats.gamma(
                a=parameters["shape"],
                scale=parameters["scale"],
            )
        if distribution == "beta":
            return sp_stats.beta(
                a=parameters["a"],
                b=parameters["b"],
            )
        if distribution == "chi_square":
            return sp_stats.chi2(
                df=parameters["df"],
            )
        if distribution == "student_t":
            return sp_stats.t(
                df=parameters["df"],
            )
        if distribution == "lognormal":
            return sp_stats.lognorm(
                s=parameters["s"],
            )
        if distribution == "weibull":
            return sp_stats.weibull_min(
                c=parameters["c"],
                scale=parameters["scale"],
            )
        if distribution == "binomial":
            return sp_stats.binom(
                n=int(parameters["n"]),
                p=parameters["p"],
            )
        if distribution == "poisson":
            return sp_stats.poisson(
                mu=parameters["lam"],
            )
        raise ModelValidationError(
            f"Unsupported distribution {distribution!r}."
        )

    @classmethod
    def _distribution_moments(
        cls,
        distribution: str,
        parameters: dict[str, Any],
    ) -> dict[str, float | None] | None:
        """Compute mean, variance, skewness, and kurtosis."""
        try:
            frozen = cls._scipy_distribution(
                distribution,
                parameters,
            )
            mean, variance, skewness, kurtosis = frozen.stats(
                moments="mvsk"
            )
            return {
                "mean": cls._finite_or_none(mean),
                "variance": cls._finite_or_none(variance),
                "skewness": cls._finite_or_none(skewness),
                "kurtosis": cls._finite_or_none(kurtosis),
            }
        except Exception:
            return None

    @classmethod
    def _distribution_entropy(
        cls,
        distribution: str,
        parameters: dict[str, Any],
    ) -> float | None:
        """Compute differential entropy where SciPy supports it."""
        if _DISTRIBUTIONS[distribution]["kind"] == "discrete":
            return None

        try:
            frozen = cls._scipy_distribution(
                distribution,
                parameters,
            )
            entropy = float(frozen.entropy())
            if not np.isfinite(entropy):
                return None
            return entropy
        except Exception:
            return None

    @classmethod
    def _symbolic_density(
        cls,
        distribution: str,
        parameters: dict[str, Any],
    ) -> str:
        """Return a symbolic PDF/PMF formula for common distributions."""
        x = sp.Symbol("x")

        if distribution == "normal":
            mu = parameters["mean"]
            sigma = parameters["std"]
            formula = (
                sp.exp(-(x - mu) ** 2 / (2 * sigma ** 2))
                / (sp.sqrt(2 * sp.pi) * sigma)
            )
        elif distribution == "uniform":
            low = parameters["low"]
            high = parameters["high"]
            formula = sp.Piecewise(
                (
                    sp.Rational(1, 1) / (high - low),
                    sp.And(low <= x, x <= high),
                ),
                (0, True),
            )
        elif distribution == "exponential":
            scale = parameters["scale"]
            formula = (
                sp.exp(-x / scale)
                / scale
            )
        elif distribution == "gamma":
            shape = parameters["shape"]
            scale = parameters["scale"]
            formula = (
                x ** (shape - 1)
                * sp.exp(-x / scale)
                / (
                    sp.gamma(shape)
                    * scale ** shape
                )
            )
        elif distribution == "beta":
            a = parameters["a"]
            b = parameters["b"]
            formula = (
                x ** (a - 1)
                * (1 - x) ** (b - 1)
                / sp.beta(a, b)
            )
        elif distribution == "chi_square":
            df = parameters["df"]
            formula = (
                x ** (df / 2 - 1)
                * sp.exp(-x / 2)
                / (
                    2 ** (df / 2)
                    * sp.gamma(df / 2)
                )
            )
        elif distribution == "student_t":
            df = parameters["df"]
            formula = (
                sp.gamma((df + 1) / 2)
                / (
                    sp.sqrt(df * sp.pi)
                    * sp.gamma(df / 2)
                )
                * (1 + x ** 2 / df) ** (-(df + 1) / 2)
            )
        elif distribution == "lognormal":
            s = parameters["s"]
            formula = (
                sp.exp(-(sp.log(x) ** 2) / (2 * s ** 2))
                / (x * s * sp.sqrt(2 * sp.pi))
            )
        elif distribution == "weibull":
            c = parameters["c"]
            scale = parameters["scale"]
            formula = (
                (c / scale)
                * (x / scale) ** (c - 1)
                * sp.exp(-((x / scale) ** c))
            )
        elif distribution == "binomial":
            n = int(parameters["n"])
            p = parameters["p"]
            formula = (
                sp.binomial(n, x)
                * p ** x
                * (1 - p) ** (n - x)
            )
        elif distribution == "poisson":
            lam = parameters["lam"]
            formula = (
                lam ** x
                * sp.exp(-lam)
                / sp.factorial(x)
            )
        else:
            raise ModelValidationError(
                f"No symbolic density available for {distribution!r}."
            )

        return str(
            sp.simplify(formula)
        )

    @classmethod
    def _moment_comparison(
        cls,
        distribution: str,
        parameters: dict[str, Any],
        describe: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Compare observed sample moments with theoretical moments."""
        theoretical = cls._distribution_moments(
            distribution,
            parameters,
        )

        if theoretical is None:
            return None

        sample_mean = describe.get("mean")
        sample_variance = describe.get("variance")
        sample_skewness = describe.get("skewness")
        sample_kurtosis = describe.get("kurtosis")

        return {
            "mean_difference": (
                cls._finite_or_none(
                    sample_mean - theoretical["mean"]
                )
                if sample_mean is not None
                and theoretical["mean"] is not None
                else None
            ),
            "variance_difference": (
                cls._finite_or_none(
                    sample_variance
                    - theoretical["variance"]
                )
                if sample_variance is not None
                and theoretical["variance"] is not None
                else None
            ),
            "skewness_difference": (
                cls._finite_or_none(
                    sample_skewness
                    - theoretical["skewness"]
                )
                if sample_skewness is not None
                and theoretical["skewness"] is not None
                else None
            ),
            "kurtosis_difference": (
                cls._finite_or_none(
                    sample_kurtosis
                    - theoretical["kurtosis"]
                )
                if sample_kurtosis is not None
                and theoretical["kurtosis"] is not None
                else None
            ),
        }

    @staticmethod
    def _finite_or_none(
        value: Any,
    ) -> float | None:
        """Convert a numeric value to float or None when non-finite."""
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return None

        if not np.isfinite(numeric):
            return None

        return numeric

    # ------------------------------------------------------------------
    # Dynamical-system helpers
    # ------------------------------------------------------------------

    @classmethod
    def _equilibria(
        cls,
        rhs: list[sp.Basic],
        symbols: list[sp.Symbol],
    ) -> list[dict[str, str]]:
        """Return fixed points solving the RHS system to zero."""
        try:
            solutions = sp.solve(
                rhs,
                symbols,
                dict=True,
            )
        except Exception:
            return []

        equilibria: list[dict[str, str]] = []

        for solution in solutions:
            equilibria.append(
                {
                    str(symbol): str(
                        cls._simplify_expr(
                            solution.get(
                                symbol,
                                sp.S.Zero,
                            )
                        )
                    )
                    for symbol in symbols
                }
            )

        return equilibria

    @classmethod
    def _linearize_at_equilibria(
        cls,
        jacobian: sp.Matrix,
        symbols: list[sp.Symbol],
        equilibria: list[dict[str, str]],
    ) -> list[dict[str, Any]]:
        """Compute eigenvalues and stability at each equilibrium."""
        if not equilibria:
            return []

        linearization: list[dict[str, Any]] = []

        for equilibrium in equilibria:
            substitution = {
                symbol: sp.sympify(
                    equilibrium[
                        str(symbol)
                    ]
                )
                for symbol in symbols
            }

            try:
                jacobian_at = jacobian.subs(
                    substitution
                )
                eigenvalues = list(
                    jacobian_at.eigenvals().keys()
                )
            except Exception:
                eigenvalues = []

            numeric_eigenvalues = []
            for eigenvalue in eigenvalues:
                try:
                    numeric = complex(
                        sp.N(eigenvalue)
                    )
                except Exception:
                    continue
                numeric_eigenvalues.append(numeric)

            stability = cls._stability_label(
                numeric_eigenvalues,
            )

            entry: dict[str, Any] = {
                "equilibrium": equilibrium,
                "stability": stability,
                "eigenvalues": [
                    {
                        "symbolic": str(eigenvalue),
                        "numeric": (
                            str(complex(sp.N(eigenvalue)))
                            if eigenvalue is not None
                            else None
                        ),
                    }
                    for eigenvalue in eigenvalues
                ],
            }

            linearization.append(entry)

        return linearization

    @staticmethod
    def _stability_label(
        eigenvalues: list[complex],
    ) -> str:
        """Classify local stability from linearization eigenvalues."""
        if not eigenvalues:
            return "unknown"

        real_parts = [
            eigenvalue.real
            for eigenvalue in eigenvalues
        ]

        if all(
            part < 0
            for part in real_parts
        ):
            return "asymptotically_stable"

        if any(
            part > 0
            for part in real_parts
        ):
            return "unstable"

        return "linearly_stable_nonhyperbolic"

    def _integrate_system(
        self,
        rhs: list[sp.Basic],
        symbols: list[sp.Symbol],
        initial_state: Sequence[float],
        t_span: Sequence[float],
    ) -> dict[str, Any] | None:
        """Numerically integrate the system and return a trajectory."""
        if len(initial_state) != len(symbols):
            raise ModelValidationError(
                "initial_state must have one entry per state variable."
            )

        if len(t_span) != 2:
            raise ModelValidationError(
                "t_span must contain exactly two values."
            )

        state = np.asarray(
            initial_state,
            dtype=float,
        )

        if not np.all(np.isfinite(state)):
            raise ModelValidationError(
                "initial_state must contain only finite values."
            )

        start, end = map(float, t_span)

        if (
            not np.isfinite(start)
            or not np.isfinite(end)
            or start == end
        ):
            raise ModelValidationError(
                "t_span must contain two distinct finite values."
            )

        function = sp.lambdify(
            symbols,
            rhs,
            "numpy",
        )

        def ode_function(
            t: float,
            y: np.ndarray,
        ) -> np.ndarray:
            arguments = [
                float(value)
                for value in y
            ]
            return np.asarray(
                function(*arguments),
                dtype=float,
            )

        try:
            result = self.scipy_engine.solve_ivp(
                ode_function,
                (start, end),
                state,
                method="RK45",
                rtol=1e-6,
                atol=1e-9,
            )
        except Exception:
            return None

        if not result.get("success", False):
            return None

        return {
            "t_span": [start, end],
            "initial_state": list(
                state.tolist()
            ),
            "final_state": [
                self._finite_or_none(
                    value
                )
                for value in np.asarray(
                    result["y"],
                    dtype=float,
                )[:, -1]
            ],
            "success": True,
            "solver_status": result.get(
                "status"
            ),
        }

    # ------------------------------------------------------------------
    # Matrix helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_matrix(
        matrix: list[list[Any]],
    ) -> None:
        """Validate a rectangular matrix input."""
        if not isinstance(
            matrix,
            list,
        ) or not matrix:
            raise ModelValidationError(
                "matrix must be a non-empty list of lists."
            )

        if not all(
            isinstance(row, list)
            for row in matrix
        ):
            raise ModelValidationError(
                "matrix rows must be lists."
            )

        width = len(matrix[0])

        if width == 0:
            raise ModelValidationError(
                "matrix rows cannot be empty."
            )

        if not all(
            len(row) == width
            for row in matrix
        ):
            raise ModelValidationError(
                "matrix rows must have equal length."
            )

    @staticmethod
    def _is_numeric_matrix(
        symbolic: sp.Matrix,
    ) -> bool:
        """Return whether every matrix entry is a plain number."""
        return all(
            entry.is_number
            for entry in symbolic
        )

    @classmethod
    def _is_not_zero(
        cls,
        value: sp.Basic,
    ) -> bool:
        """Return whether a symbolic value is provably nonzero."""
        if value == 0:
            return False

        try:
            numeric = complex(
                sp.N(value)
            )
            return abs(numeric) > 0
        except Exception:
            return True

    @classmethod
    def _numeric_matrix_diagnostics(
        cls,
        symbolic: sp.Matrix,
    ) -> dict[str, Any] | None:
        """Compute floating-point matrix diagnostics."""
        try:
            numeric = np.asarray(
                symbolic.tolist(),
                dtype=float,
            )
        except (TypeError, ValueError):
            return None

        if not np.all(np.isfinite(numeric)):
            return None

        diagnostics: dict[str, Any] = {}

        try:
            diagnostics["condition_number"] = float(
                np.linalg.cond(numeric)
            )
        except np.linalg.LinAlgError:
            pass

        try:
            diagnostics["frobenius_norm"] = float(
                np.linalg.norm(numeric, "fro")
            )
        except np.linalg.LinAlgError:
            pass

        try:
            eigenvals = np.linalg.eigvals(numeric)
            if numeric.shape[0] == numeric.shape[1]:
                positive_definite = (
                    eigenvals.real.min() > 0
                )
                diagnostics["positive_definite"] = bool(
                    positive_definite
                )
                diagnostics["eigenvalue_real_parts"] = [
                    float(value.real)
                    for value in eigenvals
                ]
        except np.linalg.LinAlgError:
            pass

        return diagnostics

    @staticmethod
    def _serialize_matrix(
        matrix: sp.Matrix,
    ) -> list[list[str]]:
        """Serialize a symbolic matrix into nested string lists."""
        return [
            [str(value) for value in row]
            for row in matrix.tolist()
        ]

    @staticmethod
    def _serialize_vector(
        vector: sp.Matrix,
    ) -> list[str]:
        """Serialize a symbolic vector into a string list."""
        return [
            str(value)
            for value in vector
        ]

    @classmethod
    def _simplify_expr(
        cls,
        expression: sp.Basic,
    ) -> sp.Basic:
        """Simplify an expression for display."""
        return sp.simplify(expression)

    # ------------------------------------------------------------------
    # Result envelope
    # ------------------------------------------------------------------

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

_default_tool: AnalysisTool | None = None


def get_analysis_tool() -> AnalysisTool:
    """Return the lazily initialized default analysis tool."""
    global _default_tool

    if _default_tool is None:
        _default_tool = AnalysisTool()

    return _default_tool


def analyze_expression(
    expression: str,
    *,
    variable: str | None = None,
    numeric: bool = False,
) -> dict[str, Any]:
    """Produce a structured mathematical profile of an expression."""
    return get_analysis_tool().analyze_expression(
        expression,
        variable=variable,
        numeric=numeric,
    )


def analyze_matrix(
    matrix: list[list[Any]],
    *,
    variable: str = "lambda",
) -> dict[str, Any]:
    """Produce a structured mathematical profile of a matrix."""
    return get_analysis_tool().analyze_matrix(
        matrix,
        variable=variable,
    )


def analyze_function(
    expression: str,
    variable: str,
    *,
    start: float | None = None,
    end: float | None = None,
    numeric: bool = False,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Produce a structured profile of a single-variable function.

    Parameters
    ----------
    expression:
        Function expression, e.g. ``'x**3 - 3*x + 2'``.
    variable:
        The independent variable name.
    start:
        Optional lower bound for numerical sampling.
    end:
        Optional upper bound for numerical sampling.
    numeric:
        Whether numerical sampling and monotonicity analysis should be
        performed.
    timeout:
        Per-operation timeout in seconds for expensive symbolic
        computations. ``None`` uses the default (5 seconds).
    """
    return get_analysis_tool().analyze_function(
        expression,
        variable,
        start=start,
        end=end,
        numeric=numeric,
        timeout=timeout,
    )


def analyze_distribution(
    distribution: str,
    *,
    parameters: dict[str, Any] | None = None,
    observations: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Produce a structured profile of a probability distribution."""
    return get_analysis_tool().analyze_distribution(
        distribution,
        parameters=parameters,
        observations=observations,
    )


def analyze_dynamical_system(
    equations: list[str],
    variables: list[str],
    *,
    initial_state: Sequence[float] | None = None,
    t_span: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Analyze an autonomous system of ordinary differential equations."""
    return get_analysis_tool().analyze_dynamical_system(
        equations,
        variables,
        initial_state=initial_state,
        t_span=t_span,
    )


__all__ = [
    "AnalysisTool",
    "analyze_distribution",
    "analyze_dynamical_system",
    "analyze_expression",
    "analyze_function",
    "analyze_matrix",
    "get_analysis_tool",
]
