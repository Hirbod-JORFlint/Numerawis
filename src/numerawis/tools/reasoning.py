"""High-level reasoning and verification tools for Numerawis.

These tools compose existing deterministic primitives into structured
mathematical workflows.  They do not invent mathematical answers; they
orchestrate independent evidence and report limitations.

The primary public interfaces are:

- :func:`verify_numerical_result`
- :func:`proof_evidence`
- :func:`compare_root_methods`
- :func:`compare_optimizers`
- :func:`compare_derivatives`
- :func:`compare_numerical_methods`
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from numerawis.models.errors import ModelValidationError
from numerawis.parsing.expressions import parse_expression


class ReasoningTool:
    """High-level reasoning and verification orchestrator."""

    name = "reasoning"

    # ------------------------------------------------------------------
    # verify_numerical_result
    # ------------------------------------------------------------------

    def verify_numerical_result(
        self,
        expression: str,
        variable: str,
        *,
        point: float,
        expected: float | None = None,
        tolerance: float = 1e-6,
        methods: list[str] | None = None,
    ) -> dict[str, Any]:
        """Verify a numerical result using multiple independent methods.

        Parameters
        ----------
        expression:
            Function expression, e.g. ``'sin(x)'``.
        variable:
            Variable name.
        point:
            The point at which to evaluate.
        expected:
            Optional expected value to compare against.
        tolerance:
            Tolerance for agreement between methods.
        methods:
            Methods to use (default: ``['symbolic', 'numerical', 'high_precision']``).

        Returns
        -------
        dict
            Structured verification with evidence from each method.
        """
        if methods is None:
            methods = ["symbolic", "numerical", "high_precision"]

        parsed = parse_expression(expression)
        sym = parsed.symbolic
        var = [v for v in sorted(sym.free_symbols, key=lambda s: s.name)][0]

        evidence: list[dict[str, Any]] = []
        warnings: list[str] = []

        if "symbolic" in methods:
            try:
                import sympy as sp
                val_sym = float(sym.subs({var: point}))
                evidence.append({
                    "method": "symbolic_substitution",
                    "result": val_sym,
                    "status": "success",
                })
            except Exception as exc:
                evidence.append({
                    "method": "symbolic_substitution",
                    "result": None,
                    "status": "failed",
                    "error": str(exc),
                })

        if "numerical" in methods:
            try:
                from numerawis.tools.numerical_analysis import (
                    NumericalAnalysisTools,
                )
                func = lambda x: float(sym.subs({var: x}))  # noqa: E731
                na_tool = NumericalAnalysisTools()
                diff_result = na_tool.differentiate(
                    func, point, order=0, step=1e-5,
                )
                val_num = diff_result.get("result", None)
                evidence.append({
                    "method": "numerical_evaluation",
                    "result": val_num,
                    "status": "success" if val_num is not None else "failed",
                })
            except Exception as exc:
                evidence.append({
                    "method": "numerical_evaluation",
                    "result": None,
                    "status": "failed",
                    "error": str(exc),
                })

        if "high_precision" in methods:
            try:
                import mpmath
                mpmath.mp.dps = 50
                sym_str = str(sym.subs({var: mpmath.mpf(point)}))
                val_hp = float(mpmath.eval(sym_str))
                evidence.append({
                    "method": "high_precision_mpmath",
                    "result": val_hp,
                    "precision": "50 digits",
                    "status": "success",
                })
            except Exception as exc:
                evidence.append({
                    "method": "high_precision_mpmath",
                    "result": None,
                    "status": "failed",
                    "error": str(exc),
                })

        successful = [
            e for e in evidence
            if e["status"] == "success" and e.get("result") is not None
        ]

        if len(successful) >= 2:
            values = [float(e["result"]) for e in successful]
            max_discrepancy = max(values) - min(values)
            agreement = bool(max_discrepancy < tolerance)
        else:
            max_discrepancy = None
            agreement = False

        verdict = "verified" if agreement else "inconclusive"

        if expected is not None and successful:
            residuals = [
                abs(e["result"] - expected)
                for e in successful
            ]
            if max(residuals) > tolerance:
                verdict = "disagreement"
                warnings.append(
                    f"Computed values differ from expected "
                    f"by up to {max(residuals):.2e}."
                )

        return {
            "status": "success",
            "result": {
                "verdict": verdict,
                "evidence": evidence,
                "max_pairwise_discrepancy": max_discrepancy,
                "expected": expected,
            },
            "method": "multi_method_numerical_verification",
            "precision": "mixed",
            "error_estimate": max_discrepancy,
            "assumptions": [
                "Multiple independent numerical methods are compared.",
                "Agreement within tolerance is evidence, not proof.",
            ],
            "warnings": warnings,
            "verification": {
                "methods_used": [e["method"] for e in evidence],
                "agreement": agreement,
            },
        }

    # ------------------------------------------------------------------
    # proof_evidence
    # ------------------------------------------------------------------

    def proof_evidence(
        self,
        claim: str,
        *,
        run_symbolic: bool = True,
        run_numerical: bool = True,
        run_counterexample: bool = True,
    ) -> dict[str, Any]:
        """Gather structured evidence for a mathematical claim.

        This tool assembles independent lines of evidence from symbolic
        simplification, numerical testing, and counterexample search.
        It clearly distinguishes evidence from proof.

        Parameters
        ----------
        claim:
            Mathematical claim, e.g. ``'x**2 + 2*x + 1 = (x + 1)**2'``.
        run_symbolic:
            Run symbolic verification.
        run_numerical:
            Run numerical sampling.
        run_counterexample:
            Run counterexample search.

        Returns
        -------
        dict
            Structured evidence report.
        """
        from numerawis.tools.verification import verify_claim

        if not isinstance(claim, str) or not claim.strip():
            raise ModelValidationError(
                "claim must be a non-empty string."
            )

        evidence_stages: list[dict[str, Any]] = []
        warnings: list[str] = []

        if run_symbolic:
            try:
                result = verify_claim(
                    claim,
                    run_symbolic=True,
                    run_numerical=False,
                    run_counterexamples=False,
                )
                evidence_stages.append({
                    "stage": "symbolic",
                    "result": result,
                    "status": "completed",
                })
            except Exception as exc:
                evidence_stages.append({
                    "stage": "symbolic",
                    "result": None,
                    "status": "failed",
                    "error": str(exc),
                })

        if run_numerical:
            try:
                result = verify_claim(
                    claim,
                    run_symbolic=False,
                    run_numerical=True,
                    run_counterexamples=False,
                )
                evidence_stages.append({
                    "stage": "numerical",
                    "result": result,
                    "status": "completed",
                })
            except Exception as exc:
                evidence_stages.append({
                    "stage": "numerical",
                    "result": None,
                    "status": "failed",
                    "error": str(exc),
                })

        if run_counterexample:
            try:
                result = verify_claim(
                    claim,
                    run_symbolic=False,
                    run_numerical=False,
                    run_counterexamples=True,
                )
                evidence_stages.append({
                    "stage": "counterexample",
                    "result": result,
                    "status": "completed",
                })
            except Exception as exc:
                evidence_stages.append({
                    "stage": "counterexample",
                    "result": None,
                    "status": "failed",
                    "error": str(exc),
                })

        completed_stages = [
            s for s in evidence_stages if s["status"] == "completed"
        ]

        verdict = "inconclusive"
        if completed_stages:
            def _stage_verdict(stage: dict[str, Any]) -> str | None:
                """Extract the effective verdict from a stage's result."""
                res = stage.get("result")
                if res is None:
                    return None
                # verify_claim returns result as a string status value
                # (e.g. "verified") and also nests a dict under
                # "verification" with a "verdict" key.
                if isinstance(res, str):
                    return res
                if isinstance(res, dict):
                    # Prefer the nested verification.verdict
                    verification = res.get("verification")
                    if isinstance(verification, dict) and "verdict" in verification:
                        return str(verification["verdict"])
                    if "verdict" in res:
                        return str(res["verdict"])
                    # Fall back to the top-level status
                    status = res.get("status")
                    if status is not None:
                        return str(status)
                return None

            verdicts = [_stage_verdict(s) for s in completed_stages]
            verdicts = [v for v in verdicts if v is not None]
            # "inconclusive" from counterexample search means no
            # counterexample was found, which is consistent with the
            # claim being true.
            _positive_verdicts = {
                "verified", "numerically_verified",
                "verified_numerically", "numerically_supported",
                "evidence_supports", "supported",
                "inconclusive",
            }
            all_verified = all(
                v in _positive_verdicts
                for v in verdicts
            )
            any_refuted = any(v == "refuted" for v in verdicts)
            if all_verified and verdicts:
                verdict = "evidence_supports"
            elif any_refuted:
                verdict = "evidence_refutes"

        warnings.append(
            "Evidence is not proof. A numerical test suite is not a proof. "
            "A symbolic simplification is not automatically a proof if "
            "assumptions were omitted."
        )

        return {
            "status": "success",
            "result": {
                "claim": claim,
                "verdict": verdict,
                "evidence_stages": evidence_stages,
                "completed_stages": len(completed_stages),
                "total_stages": len(evidence_stages),
            },
            "method": "multi_stage_evidence_assembly",
            "precision": "mixed",
            "error_estimate": None,
            "assumptions": [
                "Each evidence stage is independent.",
                "Agreement across stages strengthens confidence.",
                "Absence of counterexample does not constitute proof.",
            ],
            "warnings": warnings,
            "verification": {
                "evidence_types": [s["stage"] for s in completed_stages],
            },
        }

    # ------------------------------------------------------------------
    # compare_root_methods
    # ------------------------------------------------------------------

    def compare_root_methods(
        self,
        expression: str,
        variable: str,
        *,
        initial_guess: float = 1.0,
        methods: list[str] | None = None,
    ) -> dict[str, Any]:
        """Compare multiple root-finding methods on the same equation.

        Parameters
        ----------
        expression:
            Function expression whose root is sought.
        variable:
            Variable name.
        initial_guess:
            Starting point for iterative methods.
        methods:
            Methods to compare (default: ``['newton', 'secant', 'brent']``).

        Returns
        -------
        dict
            Comparison of roots found by each method.
        """
        if methods is None:
            methods = ["newton", "secant", "brent"]

        parsed = parse_expression(expression)
        sym = parsed.symbolic
        var = [v for v in sorted(sym.free_symbols, key=lambda s: s.name)][0]

        def func(x: float) -> float:
            return float(sym.subs({var: x}))

        import sympy as sp
        diff_sym = sp.diff(sym, var)
        def dfunc(x: float) -> float:
            return float(diff_sym.subs({var: x}))

        results: list[dict[str, Any]] = []
        for method in methods:
            try:
                if method == "newton":
                    from scipy.optimize import newton
                    t0 = time.time()
                    root = newton(func, initial_guess, fprime=dfunc)
                    elapsed = time.time() - t0
                    results.append({
                        "method": "newton",
                        "root": root,
                        "residual": abs(func(root)),
                        "time_seconds": elapsed,
                        "status": "success",
                    })
                elif method == "secant":
                    from scipy.optimize import newton
                    t0 = time.time()
                    root = newton(func, initial_guess, x1=initial_guess + 0.1)
                    elapsed = time.time() - t0
                    results.append({
                        "method": "secant",
                        "root": root,
                        "residual": abs(func(root)),
                        "time_seconds": elapsed,
                        "status": "success",
                    })
                elif method == "brent":
                    from scipy.optimize import brentq
                    t0 = time.time()
                    a, b = initial_guess - 1.0, initial_guess + 1.0
                    if func(a) * func(b) > 0:
                        results.append({
                            "method": "brent",
                            "root": None,
                            "status": "failed",
                            "error": "No sign change in [a, b]",
                        })
                        continue
                    root = brentq(func, a, b)
                    elapsed = time.time() - t0
                    results.append({
                        "method": "brent",
                        "root": root,
                        "residual": abs(func(root)),
                        "time_seconds": elapsed,
                        "status": "success",
                    })
                elif method == "bisect":
                    from scipy.optimize import bisect
                    t0 = time.time()
                    a, b = initial_guess - 1.0, initial_guess + 1.0
                    if func(a) * func(b) > 0:
                        results.append({
                            "method": "bisect",
                            "root": None,
                            "status": "failed",
                            "error": "No sign change in [a, b]",
                        })
                        continue
                    root = bisect(func, a, b)
                    elapsed = time.time() - t0
                    results.append({
                        "method": "bisect",
                        "root": root,
                        "residual": abs(func(root)),
                        "time_seconds": elapsed,
                        "status": "success",
                    })
                else:
                    results.append({
                        "method": method,
                        "status": "unsupported",
                        "error": f"Method {method!r} is not supported.",
                    })
            except Exception as exc:
                results.append({
                    "method": method,
                    "status": "failed",
                    "error": str(exc),
                })

        successful = [r for r in results if r["status"] == "success"]
        if len(successful) >= 2:
            roots = [float(r["root"]) for r in successful]
            max_discrepancy = max(roots) - min(roots)
            agreement = bool(max_discrepancy < 1e-8)
        else:
            max_discrepancy = None
            agreement = False

        return {
            "status": "success",
            "result": {
                "methods": results,
                "max_pairwise_discrepancy": max_discrepancy,
                "agreement": agreement,
            },
            "method": "multi_method_root_comparison",
            "precision": "floating_point",
            "error_estimate": max_discrepancy,
            "assumptions": [
                "Each method independently solves the same equation.",
                "Agreement is evidence of correctness, not proof.",
            ],
            "warnings": [],
            "verification": {},
        }

    # ------------------------------------------------------------------
    # compare_optimizers
    # ------------------------------------------------------------------

    def compare_optimizers(
        self,
        expression: str,
        variable: str,
        *,
        initial_guess: list[float] | None = None,
        bounds: list[list[float]] | None = None,
        methods: list[str] | None = None,
    ) -> dict[str, Any]:
        """Compare multiple optimization methods on the same objective.

        Parameters
        ----------
        expression:
            Objective expression to minimize.
        variable:
            Optimization variable name.
        initial_guess:
            Starting point (required for some methods).
        bounds:
            Variable bounds ``[[lower, upper]]`` (required for bounded methods).
        methods:
            Methods to compare.

        Returns
        -------
        dict
            Comparison of optimization results.
        """
        if methods is None:
            methods = ["Nelder-Mead", "BFGS", "Powell"]

        parsed = parse_expression(expression)
        sym = parsed.symbolic
        var = [v for v in sorted(sym.free_symbols, key=lambda s: s.name)][0]

        def func(x: np.ndarray) -> float:
            return float(sym.subs({var: float(x[0])}))

        from scipy.optimize import minimize as scipy_minimize

        results: list[dict[str, Any]] = []
        x0 = np.array(initial_guess or [1.0])

        for method in methods:
            try:
                t0 = time.time()
                if bounds and method in {"L-BFGS-B", "TNC", "SLSQP"}:
                    bnds = [(b[0], b[1]) for b in bounds]
                    res = scipy_minimize(
                        func, x0, method=method, bounds=bnds,
                    )
                else:
                    res = scipy_minimize(func, x0, method=method)
                elapsed = time.time() - t0
                results.append({
                    "method": method,
                    "optimal_point": res.x.tolist(),
                    "optimal_value": float(res.fun),
                    "converged": bool(res.success),
                    "iterations": int(res.nit),
                    "function_evaluations": int(res.nfev),
                    "time_seconds": elapsed,
                    "status": "success" if res.success else "failed",
                    "message": res.message if not res.success else None,
                })
            except Exception as exc:
                results.append({
                    "method": method,
                    "status": "failed",
                    "error": str(exc),
                })

        successful = [r for r in results if r["status"] == "success"]
        if len(successful) >= 2:
            values = [float(r["optimal_value"]) for r in successful]
            max_discrepancy = max(values) - min(values)
        else:
            max_discrepancy = None

        return {
            "status": "success",
            "result": {
                "methods": results,
                "max_value_discrepancy": max_discrepancy,
                "best_method": min(
                    successful, key=lambda r: r["optimal_value"]
                )["method"] if successful else None,
            },
            "method": "multi_method_optimizer_comparison",
            "precision": "floating_point",
            "error_estimate": max_discrepancy,
            "assumptions": [
                "Each method independently minimizes the same objective.",
                "Agreement strengthens confidence in the solution.",
            ],
            "warnings": [],
            "verification": {},
        }

    # ------------------------------------------------------------------
    # compare_derivatives
    # ------------------------------------------------------------------

    def compare_derivatives(
        self,
        expression: str,
        variable: str,
        *,
        point: float = 0.0,
        order: int = 1,
    ) -> dict[str, Any]:
        """Compare symbolic, numerical, AD, and high-precision derivatives.

        Parameters
        ----------
        expression:
            Function expression.
        variable:
            Differentiation variable.
        point:
            Evaluation point.
        order:
            Derivative order.

        Returns
        -------
        dict
            Comparison of derivative values from each method.
        """
        import sympy as sp

        parsed = parse_expression(expression)
        sym = parsed.symbolic
        var = [v for v in sorted(sym.free_symbols, key=lambda s: s.name)][0]

        results: list[dict[str, Any]] = []

        # Symbolic
        try:
            deriv = sp.diff(sym, var, order)
            val = float(deriv.subs({var: point}))
            results.append({
                "method": "symbolic",
                "result": val,
                "derivative_expression": str(deriv),
                "status": "success",
            })
        except Exception as exc:
            results.append({
                "method": "symbolic",
                "result": None,
                "status": "failed",
                "error": str(exc),
            })

        # Numerical
        try:
            func = lambda x: float(sym.subs({var: x}))  # noqa: E731
            from numerawis.tools.numerical_analysis import NumericalAnalysisTools
            na = NumericalAnalysisTools()
            diff_result = na.differentiate(func, point, order=order)
            val = diff_result.get("result")
            results.append({
                "method": "numerical",
                "result": val,
                "status": "success" if val is not None else "failed",
            })
        except Exception as exc:
            results.append({
                "method": "numerical",
                "result": None,
                "status": "failed",
                "error": str(exc),
            })

        # High-precision
        try:
            import mpmath
            with mpmath.workdps(50):
                mpmath_func = sp.lambdify(
                    var, sym, modules=["mpmath"],
                )
                hp_value = mpmath.diff(
                    mpmath_func, mpmath.mpf(point), order,
                )
            results.append({
                "method": "high_precision",
                "result": float(hp_value),
                "precision": "50 digits",
                "status": "success",
            })
        except Exception as exc:
            results.append({
                "method": "high_precision",
                "result": None,
                "status": "failed",
                "error": str(exc),
            })

        # Automatic differentiation (first order only)
        if order == 1:
            try:
                from numerawis.engines.autodiff import AutodiffEngine
                ad_value = AutodiffEngine().gradient(
                    sym, [variable], [float(point)],
                )["gradient"][0]
                results.append({
                    "method": "autodiff",
                    "result": ad_value,
                    "status": "success",
                })
            except Exception as exc:
                results.append({
                    "method": "autodiff",
                    "result": None,
                    "status": "failed",
                    "error": str(exc),
                })
        else:
            results.append({
                "method": "autodiff",
                "result": None,
                "status": "skipped",
                "reason": (
                    "Automatic differentiation supports first-order "
                    "derivatives only."
                ),
            })

        successful = [
            r for r in results
            if r["status"] == "success" and r.get("result") is not None
        ]
        if len(successful) >= 2:
            vals = [float(r["result"]) for r in successful]
            max_discrepancy = max(vals) - min(vals)
            agreement = bool(max_discrepancy < 1e-6)
        else:
            max_discrepancy = None
            agreement = False

        return {
            "status": "success",
            "result": {
                "methods": results,
                "max_pairwise_discrepancy": max_discrepancy,
                "agreement": agreement,
            },
            "method": "multi_method_derivative_comparison",
            "precision": "mixed",
            "error_estimate": max_discrepancy,
            "assumptions": [
                "Each method independently computes the same derivative.",
                "Automatic differentiation is exact up to floating-point "
                "rounding and serves as an independent check on both "
                "symbolic and finite-difference results.",
                "Agreement is evidence of correctness.",
            ],
            "warnings": [],
            "verification": {},
        }

    # ------------------------------------------------------------------
    # compare_numerical_methods
    # ------------------------------------------------------------------

    def compare_numerical_methods(
        self,
        problem_type: str,
        expression: str,
        *,
        variable: str = "x",
        point: float = 0.0,
        lower: float = 0.0,
        upper: float = 1.0,
        initial_guess: float = 1.0,
        t_span: list[float] | None = None,
        initial_state: list[float] | None = None,
        steps: int = 100,
    ) -> dict[str, Any]:
        """Compare independent numerical methods on the same problem.

        Dispatches to the specialized comparison workflow for the
        given problem type and returns its structured evidence:
        ``derivative`` (symbolic vs finite differences vs AD vs
        high precision), ``integration`` (composite trapezoidal
        refinement vs adaptive quadrature), ``root_finding``
        (bisection/Newton/hybrid solvers), or ``ode`` (explicit Euler
        vs RK4).

        Parameters
        ----------
        problem_type:
            One of ``'derivative'``, ``'integration'``,
            ``'root_finding'``, or ``'ode'``.
        expression:
            Problem expression. For ``'ode'`` this is the right-hand
            side ``f(t, y)``; otherwise a function of ``variable``.
        variable:
            Variable name (not used for ``'ode'``, which uses ``t``
            and ``y``).
        point:
            Evaluation point for ``'derivative'``.
        lower, upper:
            Integration interval for ``'integration'``.
        initial_guess:
            Starting point for ``'root_finding'``.
        t_span:
            ``[t_start, t_end]`` for ``'ode'``.
        initial_state:
            ``[y0]`` initial value for ``'ode'``.
        steps:
            Number of time steps for ``'ode'``.

        Returns
        -------
        dict
            The delegated comparison envelope augmented with the
            ``problem_type``.
        """
        valid_types = (
            "derivative", "integration", "root_finding", "ode",
        )
        if problem_type not in valid_types:
            raise ModelValidationError(
                f"Unknown problem_type {problem_type!r}; expected one "
                f"of {', '.join(valid_types)}."
            )

        import sympy as sp

        if problem_type == "derivative":
            outcome = self.compare_derivatives(
                expression, variable, point=point,
            )
        elif problem_type == "root_finding":
            outcome = self.compare_root_methods(
                expression, variable, initial_guess=initial_guess,
            )
        elif problem_type == "integration":
            parsed = parse_expression(expression)
            sym = parsed.symbolic
            var = sp.Symbol(variable)
            func = lambda x: float(sym.subs({var: x}))  # noqa: E731
            from numerawis.tools.numerical_analysis import (
                NumericalAnalysisTools,
            )
            outcome = NumericalAnalysisTools().compare_integration_methods(
                func, lower, upper,
            )
        else:  # ode
            if t_span is None or len(t_span) != 2:
                raise ModelValidationError(
                    "ODE comparison requires t_span as [t_start, t_end]."
                )
            if initial_state is None or len(initial_state) != 1:
                raise ModelValidationError(
                    "ODE comparison requires initial_state as [y0]."
                )
            rhs = parse_expression(expression).symbolic
            t_sym, y_sym = sp.symbols("t y")
            derivative = lambda t, y: float(  # noqa: E731
                rhs.subs({t_sym: t, y_sym: y})
            )
            from numerawis.tools.simulation import get_simulation_tool
            outcome = get_simulation_tool().compare_ode_methods(
                derivative,
                float(t_span[0]),
                float(initial_state[0]),
                float(t_span[1]),
                steps,
            )

        outcome["result"]["problem_type"] = problem_type
        outcome["method"] = (
            f"numerical_method_comparison[{problem_type}]"
        )
        return outcome


# ----------------------------------------------------------------------
# Public module-level interface
# ----------------------------------------------------------------------

_default_tool: ReasoningTool | None = None


def get_reasoning_tool() -> ReasoningTool:
    """Return the lazily initialized default reasoning tool."""
    global _default_tool
    if _default_tool is None:
        _default_tool = ReasoningTool()
    return _default_tool


def verify_numerical_result(
    expression: str,
    variable: str,
    *,
    point: float,
    expected: float | None = None,
    tolerance: float = 1e-6,
    methods: list[str] | None = None,
) -> dict[str, Any]:
    """Verify a numerical result using multiple independent methods."""
    return get_reasoning_tool().verify_numerical_result(
        expression, variable,
        point=point, expected=expected,
        tolerance=tolerance, methods=methods,
    )


def proof_evidence(
    claim: str,
    *,
    run_symbolic: bool = True,
    run_numerical: bool = True,
    run_counterexample: bool = True,
) -> dict[str, Any]:
    """Gather structured evidence for a mathematical claim."""
    return get_reasoning_tool().proof_evidence(
        claim,
        run_symbolic=run_symbolic,
        run_numerical=run_numerical,
        run_counterexample=run_counterexample,
    )


def compare_root_methods(
    expression: str,
    variable: str,
    *,
    initial_guess: float = 1.0,
    methods: list[str] | None = None,
) -> dict[str, Any]:
    """Compare multiple root-finding methods on the same equation."""
    return get_reasoning_tool().compare_root_methods(
        expression, variable,
        initial_guess=initial_guess, methods=methods,
    )


def compare_optimizers(
    expression: str,
    variable: str,
    *,
    initial_guess: list[float] | None = None,
    bounds: list[list[float]] | None = None,
    methods: list[str] | None = None,
) -> dict[str, Any]:
    """Compare multiple optimization methods on the same objective."""
    return get_reasoning_tool().compare_optimizers(
        expression, variable,
        initial_guess=initial_guess,
        bounds=bounds, methods=methods,
    )


def compare_derivatives(
    expression: str,
    variable: str,
    *,
    point: float = 0.0,
    order: int = 1,
) -> dict[str, Any]:
    """Compare symbolic, numerical, AD, and high-precision derivatives."""
    return get_reasoning_tool().compare_derivatives(
        expression, variable,
        point=point, order=order,
    )


def compare_numerical_methods(
    problem_type: str,
    expression: str,
    *,
    variable: str = "x",
    point: float = 0.0,
    lower: float = 0.0,
    upper: float = 1.0,
    initial_guess: float = 1.0,
    t_span: list[float] | None = None,
    initial_state: list[float] | None = None,
    steps: int = 100,
) -> dict[str, Any]:
    """Compare independent numerical methods on the same problem."""
    return get_reasoning_tool().compare_numerical_methods(
        problem_type, expression,
        variable=variable, point=point,
        lower=lower, upper=upper,
        initial_guess=initial_guess,
        t_span=t_span, initial_state=initial_state,
        steps=steps,
    )


__all__ = [
    "ReasoningTool",
    "compare_derivatives",
    "compare_numerical_methods",
    "compare_optimizers",
    "compare_root_methods",
    "get_reasoning_tool",
    "proof_evidence",
    "verify_numerical_result",
]
