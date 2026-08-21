"""Automatic-differentiation backend adapter (dependency-free).

The autodiff engine computes exact first- and second-order derivatives of
expression trees using forward-mode truncated Taylor arithmetic.  The
carrier algebra is implemented directly in this module; no external
automatic-differentiation library (e.g. JAX) is required.

Expressions are supplied as SymPy objects and evaluated by walking the
expression tree with derivative-carrying numbers:

* first order:  value + gradient vector (n partial derivatives),
* second order: value + gradient + Hessian (n x n, symmetric).

Because the carrier arithmetic propagates derivatives exactly (up to
floating-point rounding), results are exact to machine precision rather
than finite-difference approximations.  This makes the engine useful as
an independent cross-check against symbolic differentiation and finite
differences.

This module depends on the model layer but never on the higher-level
tools or verification layers.
"""

from __future__ import annotations

import math
from typing import Any

import sympy as sp

from numerawis.models.errors import (
    ModelValidationError,
    NumericalError,
    UnsupportedOperationError,
)

# ----------------------------------------------------------------------
# Carrier arithmetic
# ----------------------------------------------------------------------


class _Carrier:
    """Truncated multivariate Taylor number.

    Attributes
    ----------
    value:
        Function value at the expansion point.
    grad:
        First-order coefficients (partial derivatives), length ``n``.
    hess:
        Second-order coefficients as a symmetric ``n x n`` matrix
        (list of rows), or ``None`` for first-order evaluation.
    """

    __slots__ = ("value", "grad", "hess")

    def __init__(
        self,
        value: float,
        grad: list[float],
        hess: list[list[float]] | None = None,
    ) -> None:
        self.value = value
        self.grad = grad
        self.hess = hess

    @staticmethod
    def constant(value: float, n: int, second_order: bool) -> _Carrier:
        hess = [[0.0] * n for _ in range(n)] if second_order else None
        return _Carrier(float(value), [0.0] * n, hess)


def _paired_hess(
    u: _Carrier, v: _Carrier,
) -> tuple[list[list[float]], list[list[float]]]:
    """Return both Hessians, enforcing the second-order invariant.

    All carriers within one propagation must agree on whether
    second-order coefficients are tracked.
    """
    if u.hess is None or v.hess is None:
        raise ModelValidationError(
            "Inconsistent carrier order in second-order propagation."
        )
    return u.hess, v.hess


def _add(u: _Carrier, v: _Carrier) -> _Carrier:
    n = len(u.grad)
    hess = None
    if u.hess is not None or v.hess is not None:
        uh, vh = _paired_hess(u, v)
        hess = [
            [uh[i][j] + vh[i][j] for j in range(n)]
            for i in range(n)
        ]
    return _Carrier(
        u.value + v.value,
        [a + b for a, b in zip(u.grad, v.grad, strict=False)],
        hess,
    )


def _mul(u: _Carrier, v: _Carrier) -> _Carrier:
    n = len(u.grad)
    u0, v0 = u.value, v.value
    grad = [u0 * vb + ua * v0 for ua, vb in zip(u.grad, v.grad, strict=False)]
    hess = None
    if u.hess is not None or v.hess is not None:
        uh, vh = _paired_hess(u, v)
        hess = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i, n):
                # z_ij = u0*v_ij + v0*u_ij + u_i*v_j + u_j*v_i
                hess[i][j] = hess[j][i] = (
                    u0 * vh[i][j]
                    + v0 * uh[i][j]
                    + u.grad[i] * v.grad[j]
                    + u.grad[j] * v.grad[i]
                )
    return _Carrier(u0 * v0, grad, hess)


def _div(u: _Carrier, v: _Carrier) -> _Carrier:
    """Quotient rule with F(u, v) = u / v."""
    n = len(u.grad)
    u0, v0 = u.value, v.value
    inv = 1.0 / v0
    fu = inv
    fv = -u0 * inv * inv
    grad = [fu * ua + fv * vb for ua, vb in zip(u.grad, v.grad, strict=False)]
    hess = None
    if u.hess is not None or v.hess is not None:
        uh, vh = _paired_hess(u, v)
        fuv = -inv * inv
        fvv = 2.0 * u0 * inv * inv * inv
        hess = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i, n):
                hess[i][j] = hess[j][i] = (
                    fuv * (u.grad[i] * v.grad[j] + u.grad[j] * v.grad[i])
                    + fvv * v.grad[i] * v.grad[j]
                    + fu * uh[i][j]
                    + fv * vh[i][j]
                )
    return _Carrier(u0 / v0, grad, hess)


def _apply_unary(
    g0: float,
    dg: float,
    ddg: float | None,
    u: _Carrier,
) -> _Carrier:
    """Chain rule for a scalar function g evaluated at carrier u."""
    grad = [dg * a for a in u.grad]
    hess = None
    if u.hess is not None and ddg is not None:
        n = len(u.grad)
        hess = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i, n):
                hess[i][j] = hess[j][i] = (
                    ddg * u.grad[i] * u.grad[j] + dg * u.hess[i][j]
                )
    return _Carrier(g0, grad, hess)


# ----------------------------------------------------------------------
# Unary function derivative machinery
# ----------------------------------------------------------------------

_UNARY_FUNCTIONS: dict[str, Any] = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "exp": sp.exp,
    "log": sp.log,
    "sqrt": sp.sqrt,
}

_derivative_cache: dict[
    str, tuple[Any, Any, Any]
] = {}


def _function_value_derivatives(
    name: str,
) -> tuple[Any, Any, Any]:
    """Return lambdas computing g(x), g'(x), and g''(x)."""
    if name not in _derivative_cache:
        func = _UNARY_FUNCTIONS[name]
        t = sp.Symbol("_numerawis_ad_t")
        value_f = sp.lambdify(t, func(t), modules="math")
        first_f = sp.lambdify(t, sp.diff(func(t), t), modules="math")
        second_f = sp.lambdify(
            t, sp.diff(func(t), t, 2), modules="math"
        )
        _derivative_cache[name] = (value_f, first_f, second_f)
    return _derivative_cache[name]


class _UnsupportedFunctionError(Exception):
    """Internal signal for expression features AD cannot carry."""

    def __init__(self, feature: str) -> None:
        self.feature = feature
        super().__init__(feature)


# ----------------------------------------------------------------------
# Engine
# ----------------------------------------------------------------------


class AutodiffEngine:
    """Forward-mode automatic differentiation on SymPy expressions.

    Attributes
    ----------
    name:
        Stable backend identifier.
    """

    name = "autodiff"

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_variables(variables: list[str]) -> list[sp.Symbol]:
        if not variables:
            raise ModelValidationError(
                "At least one variable is required."
            )
        symbols: list[sp.Symbol] = []
        seen: set[str] = set()
        for name in variables:
            if not isinstance(name, str) or not name.isidentifier():
                raise ModelValidationError(
                    f"Variable name {name!r} is not a valid identifier."
                )
            if name in seen:
                raise ModelValidationError(
                    f"Duplicate variable name: {name!r}."
                )
            seen.add(name)
            symbols.append(sp.Symbol(name))
        return symbols

    @staticmethod
    def _validate_coordinates(
        values: list[float],
        variables: list[str],
        label: str,
    ) -> list[float]:
        if len(values) != len(variables):
            raise ModelValidationError(
                f"{label} must provide one coordinate per variable "
                f"({len(variables)} expected, {len(values)} given)."
            )
        result: list[float] = []
        for name, raw in zip(variables, values, strict=False):
            try:
                value = float(raw)
            except (TypeError, ValueError) as exc:
                raise ModelValidationError(
                    f"{label} coordinate for {name!r} is not a number."
                ) from exc
            if not math.isfinite(value):
                raise ModelValidationError(
                    f"{label} coordinate for {name!r} must be finite."
                )
            result.append(value)
        return result

    @staticmethod
    def _check_expression_variables(
        expression: sp.Expr,
        symbols: list[sp.Symbol],
        label: str,
    ) -> None:
        allowed = set(symbols)
        unknown = {
            str(s) for s in expression.free_symbols if s not in allowed
        }
        if unknown:
            raise ModelValidationError(
                f"{label} references variables outside the declared "
                f"variable list: {sorted(unknown)}."
            )

    @staticmethod
    def _ensure_finite(value: float, label: str) -> float:
        if not math.isfinite(value):
            raise NumericalError(
                f"Automatic differentiation produced a non-finite "
                f"{label}; the expression may be undefined at the "
                f"evaluation point."
            )
        return value

    # ------------------------------------------------------------------
    # Tree evaluation
    # ------------------------------------------------------------------

    def _evaluate(
        self,
        node: Any,
        env: dict[sp.Symbol, _Carrier],
        n: int,
        second_order: bool,
    ) -> _Carrier:
        """Walk a SymPy node with derivative-carrying arithmetic."""
        if isinstance(node, sp.Symbol):
            if node in env:
                return env[node]
            raise ModelValidationError(
                f"Unbound symbol in expression: {node}."
            )

        if isinstance(node, (sp.Integer, sp.Rational, sp.Float)):
            return _Carrier.constant(float(node), n, second_order)

        if isinstance(node, sp.Add):
            result = self._evaluate(node.args[0], env, n, second_order)
            for term in node.args[1:]:
                result = _add(
                    result, self._evaluate(term, env, n, second_order)
                )
            return result

        if isinstance(node, sp.Mul):
            result = self._evaluate(node.args[0], env, n, second_order)
            for factor in node.args[1:]:
                result = _mul(
                    result, self._evaluate(factor, env, n, second_order)
                )
            return result

        if isinstance(node, sp.Pow):
            return self._evaluate_pow(node, env, n, second_order)

        if isinstance(node, sp.exp):
            arg = self._evaluate(node.args[0], env, n, second_order)
            return self._apply_function("exp", arg)

        if isinstance(node, sp.log):
            arg = self._evaluate(node.args[0], env, n, second_order)
            return self._apply_function("log", arg)

        func_name = getattr(getattr(node, "func", None), "__name__", None)
        if (
            func_name in _UNARY_FUNCTIONS
            and hasattr(node, "args")
            and len(node.args) == 1
        ):
            arg = self._evaluate(node.args[0], env, n, second_order)
            return self._apply_function(func_name, arg)

        raise _UnsupportedFunctionError(
            f"node type {type(node).__name__}"
        )

    def _evaluate_pow(
        self,
        node: sp.Pow,
        env: dict[sp.Symbol, _Carrier],
        n: int,
        second_order: bool,
    ) -> _Carrier:
        base = self._evaluate(node.base, env, n, second_order)
        exponent = node.exp

        if isinstance(exponent, (sp.Integer, sp.Rational, sp.Float)):
            c = float(exponent)
            b = base.value
            if b < 0.0 and c != int(c):
                raise NumericalError(
                    "Automatic differentiation encountered a negative "
                    f"base ({b}) with a fractional exponent ({c}); the "
                    f"real-valued result is undefined."
                )
            try:
                g0 = b**c
                dg = c * b ** (c - 1.0)
                ddg = (
                    c * (c - 1.0) * b ** (c - 2.0)
                    if base.hess is not None
                    else None
                )
            except (ValueError, ZeroDivisionError, OverflowError) as exc:
                raise NumericalError(
                    f"Power evaluation failed at base {b}, exponent "
                    f"{c}: {exc}"
                ) from exc
            return _apply_unary(g0, dg, ddg, base)

        # General exponent: b**e == exp(e * log(b)).
        exp_carrier = self._evaluate(exponent, env, n, second_order)
        log_base = self._apply_function("log", base)
        product = _mul(exp_carrier, log_base)
        return self._apply_function("exp", product)

    def _apply_function(self, name: str, u: _Carrier) -> _Carrier:
        value_f, first_f, second_f = _function_value_derivatives(name)
        try:
            g0 = float(value_f(u.value))
            dg = float(first_f(u.value))
            ddg = (
                float(second_f(u.value)) if u.hess is not None else None
            )
        except (ValueError, ZeroDivisionError, OverflowError) as exc:
            raise NumericalError(
                f"Function {name!r} is not defined at argument "
                f"{u.value}: {exc}"
            ) from exc
        return _apply_unary(g0, dg, ddg, u)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def gradient(
        self,
        expression: sp.Expr,
        variables: list[str],
        point: list[float],
    ) -> dict[str, Any]:
        """Compute the exact gradient via forward-mode AD."""
        symbols = self._validate_variables(variables)
        values = self._validate_coordinates(
            point, variables, "Point"
        )
        self._check_expression_variables(expression, symbols, "Expression")

        n = len(symbols)
        env: dict[sp.Symbol, _Carrier] = {}
        for i, (sym, val) in enumerate(zip(symbols, values, strict=False)):
            seed = [0.0] * n
            seed[i] = 1.0
            env[sym] = _Carrier(val, seed)

        try:
            result = self._evaluate(
                expression, env, n, second_order=False
            )
        except _UnsupportedFunctionError as exc:
            raise UnsupportedOperationError(
                f"Automatic differentiation does not support this "
                f"expression feature: {exc.feature}."
            ) from exc
        return {
            "value": self._ensure_finite(result.value, "function value"),
            "gradient": [
                self._ensure_finite(g, "gradient component")
                for g in result.grad
            ],
        }

    def hessian(
        self,
        expression: sp.Expr,
        variables: list[str],
        point: list[float],
    ) -> dict[str, Any]:
        """Compute value, gradient, and exact Hessian via forward AD."""
        symbols = self._validate_variables(variables)
        values = self._validate_coordinates(
            point, variables, "Point"
        )
        self._check_expression_variables(expression, symbols, "Expression")

        n = len(symbols)
        env: dict[sp.Symbol, _Carrier] = {}
        for i, (sym, val) in enumerate(zip(symbols, values, strict=False)):
            seed = [0.0] * n
            seed[i] = 1.0
            env[sym] = _Carrier(val, seed, [[0.0] * n for _ in range(n)])

        try:
            result = self._evaluate(
                expression, env, n, second_order=True
            )
        except _UnsupportedFunctionError as exc:
            raise UnsupportedOperationError(
                f"Automatic differentiation does not support this "
                f"expression feature: {exc.feature}."
            ) from exc
        return {
            "value": self._ensure_finite(result.value, "function value"),
            "gradient": [
                self._ensure_finite(g, "gradient component")
                for g in result.grad
            ],
            "hessian": [
                [
                    self._ensure_finite(entry, "Hessian entry")
                    for entry in row
                ]
                for row in self._require_hess(result)
            ],
        }

    @staticmethod
    def _require_hess(carrier: _Carrier) -> list[list[float]]:
        """Return the carrier Hessian, enforcing second-order invariant."""
        if carrier.hess is None:
            raise ModelValidationError(
                "Second-order evaluation did not produce a Hessian."
            )
        return carrier.hess

    def jacobian(
        self,
        expressions: list[sp.Expr],
        variables: list[str],
        point: list[float],
    ) -> dict[str, Any]:
        """Compute the Jacobian matrix of vector-valued output."""
        if not expressions:
            raise ModelValidationError(
                "At least one output expression is required."
            )
        symbols = self._validate_variables(variables)
        self._validate_coordinates(point, variables, "Point")

        rows: list[list[float]] = []
        outputs: list[float] = []
        for index, expression in enumerate(expressions):
            self._check_expression_variables(
                expression, symbols, f"Output expression {index}"
            )
            single = self.gradient(expression, variables, point)
            outputs.append(single["value"])
            rows.append(single["gradient"])
        return {"values": outputs, "jacobian": rows}

    def jacobian_vector_product(
        self,
        expressions: list[sp.Expr],
        variables: list[str],
        point: list[float],
        direction: list[float],
    ) -> dict[str, Any]:
        """Compute the Jacobian-vector product J @ v exactly.

        Each input is seeded with the scalar velocity ``v_j`` carried in
        the first derivative slot; the output's first slot then holds
        the exact directional derivative ``J @ v``.
        """
        if not expressions:
            raise ModelValidationError(
                "At least one output expression is required."
            )
        symbols = self._validate_variables(variables)
        values = self._validate_coordinates(point, variables, "Point")
        direction_values = self._validate_coordinates(
            direction, variables, "Direction"
        )

        products: list[float] = []
        for index, expression in enumerate(expressions):
            self._check_expression_variables(
                expression, symbols, f"Output expression {index}"
            )
            n = len(symbols)
            env: dict[sp.Symbol, _Carrier] = {}
            for sym, val, velocity in zip(
                symbols, values, direction_values, strict=False
            ):
                seed = [0.0] * n
                seed[0] = velocity
                env[sym] = _Carrier(val, seed)
            try:
                result = self._evaluate(
                    expression, env, n, second_order=False
                )
            except _UnsupportedFunctionError as exc:
                raise UnsupportedOperationError(
                    f"Automatic differentiation does not support this "
                    f"expression feature: {exc.feature}."
                ) from exc
            products.append(
                self._ensure_finite(
                    result.grad[0], f"JVP component {index}"
                )
            )
        return {"product": products}

    def vector_jacobian_product(
        self,
        expressions: list[sp.Expr],
        variables: list[str],
        point: list[float],
        vector: list[float],
    ) -> dict[str, Any]:
        """Compute the vector-Jacobian product v^T @ J exactly.

        Because ``v^T J`` equals the gradient of the scalar combination
        ``sum_k v_k * f_k``, one forward pass over the combined
        expression yields the product with exact derivative carriers.
        """
        if not expressions:
            raise ModelValidationError(
                "At least one output expression is required."
            )
        if len(vector) != len(expressions):
            raise ModelValidationError(
                "Vector length must match the number of output "
                "expressions."
            )
        symbols = self._validate_variables(variables)
        self._validate_coordinates(point, variables, "Point")

        weights: list[float] = []
        for raw in vector:
            try:
                weight = float(raw)
            except (TypeError, ValueError) as exc:
                raise ModelValidationError(
                    "Vector components must be numbers."
                ) from exc
            if not math.isfinite(weight):
                raise ModelValidationError(
                    "Vector components must be finite."
                )
            weights.append(weight)

        combination = sp.Add(
            *[
                sp.Float(weight, 17) * expression
                for weight, expression in zip(weights, expressions, strict=False)
            ]
        )
        self._check_expression_variables(
            combination, symbols, "Combined expression"
        )
        single = self.gradient(combination, variables, point)
        return {"product": single["gradient"]}


__all__ = ["AutodiffEngine"]
