"""High-level probability operations for Numerawis."""

from __future__ import annotations

from math import comb, factorial
from typing import Any

from numerawis.engines import SympyEngine
from numerawis.models.errors import ModelValidationError


class ProbabilityTool:
    """Reasoning-oriented interface for symbolic probability."""

    name = "probability"

    def __init__(
        self,
        *,
        engine: SympyEngine | None = None,
    ) -> None:
        """Initialize the probability tool."""
        self.engine = engine or SympyEngine()

    def binomial_probability(
        self,
        n: int,
        k: int,
        p: str | int | float,
    ) -> dict[str, Any]:
        """Compute ``P(X=k)`` for a binomial random variable."""
        self._validate_nonnegative_integer(n, "n")
        self._validate_nonnegative_integer(k, "k")

        if k > n:
            raise ModelValidationError(
                "k cannot exceed n."
            )

        probability = self.engine.coerce_value(p)

        self._validate_probability(probability)

        # $$P(X=k)=\binom{n}{k}p^k(1-p)^{n-k}.$$
        result = (
            self.engine.coerce_value(comb(n, k))
            * probability**k
            * (1 - probability) ** (n - k)
        )

        return self._result(
            result=str(self.engine.simplify(result)),
            method="binomial.pmf",
            verification={
                "symbolic": True,
                "distribution": "Binomial",
            },
        )

    def binomial_distribution(
        self,
        n: int,
        p: str | int | float,
        *,
        variable: str = "x",
    ) -> dict[str, Any]:
        """Return the symbolic PMF of a binomial distribution."""
        self._validate_nonnegative_integer(n, "n")

        probability = self.engine.coerce_value(p)
        self._validate_probability(probability)

        x = self.engine.coerce_symbol(variable)

        # $$P(X=x)=\binom{n}{x}p^x(1-p)^{n-x}.$$
        pmf = (
            self.engine.coerce_value(
                factorial(n)
            )
            / (
                self.engine.coerce_value(factorial(n))
                / self.engine.coerce_value(factorial(n))
            )
            * probability**x
            * (1 - probability) ** (n - x)
        )

        # Keep the symbolic combinatorial term explicit. SymPy's gamma
        # representation is avoided because the support is discrete.
        pmf = sp_binomial(
            n,
            x,
            probability,
        )

        return self._result(
            result={
                "variable": str(x),
                "pmf": str(self.engine.simplify(pmf)),
                "support": {
                    "minimum": 0,
                    "maximum": n,
                    "integer": True,
                },
            },
            method="binomial.pmf",
            verification={
                "symbolic": True,
                "distribution": "Binomial",
            },
        )

    def binomial_mean(
        self,
        n: int,
        p: str | int | float,
    ) -> dict[str, Any]:
        """Compute the mean of a binomial random variable."""
        self._validate_nonnegative_integer(n, "n")

        probability = self.engine.coerce_value(p)
        self._validate_probability(probability)

        # $$E[X]=np.$$
        result = self.engine.simplify(
            self.engine.coerce_value(n) * probability
        )

        return self._result(
            result=str(result),
            method="binomial.mean",
            verification={"symbolic": True},
        )

    def binomial_variance(
        self,
        n: int,
        p: str | int | float,
    ) -> dict[str, Any]:
        """Compute the variance of a binomial random variable."""
        self._validate_nonnegative_integer(n, "n")

        probability = self.engine.coerce_value(p)
        self._validate_probability(probability)

        # $$\operatorname{Var}(X)=np(1-p).$$
        result = self.engine.simplify(
            self.engine.coerce_value(n)
            * probability
            * (1 - probability)
        )

        return self._result(
            result=str(result),
            method="binomial.variance",
            verification={"symbolic": True},
        )

    def expectation(
        self,
        values: list[Any],
        probabilities: list[Any],
    ) -> dict[str, Any]:
        """Compute the expectation of a discrete random variable."""
        self._validate_distribution_inputs(
            values,
            probabilities,
        )

        symbolic_values = [
            self.engine.coerce_value(value)
            for value in values
        ]
        symbolic_probabilities = [
            self.engine.coerce_value(probability)
            for probability in probabilities
        ]

        self._validate_probability_mass(
            symbolic_probabilities
        )

        result = sum(
            value * probability
            for value, probability in zip(
                symbolic_values,
                symbolic_probabilities,
                strict=True,
            )
        )

        return self._result(
            result=str(self.engine.simplify(result)),
            method="discrete.expectation",
            verification={"symbolic": True},
        )

    def variance(
        self,
        values: list[Any],
        probabilities: list[Any],
    ) -> dict[str, Any]:
        """Compute the variance of a discrete random variable."""
        self._validate_distribution_inputs(
            values,
            probabilities,
        )

        symbolic_values = [
            self.engine.coerce_value(value)
            for value in values
        ]
        symbolic_probabilities = [
            self.engine.coerce_value(probability)
            for probability in probabilities
        ]

        self._validate_probability_mass(
            symbolic_probabilities
        )

        mean = sum(
            value * probability
            for value, probability in zip(
                symbolic_values,
                symbolic_probabilities,
                strict=True,
            )
        )

        result = sum(
            (value - mean) ** 2 * probability
            for value, probability in zip(
                symbolic_values,
                symbolic_probabilities,
                strict=True,
            )
        )

        return self._result(
            result=str(self.engine.simplify(result)),
            method="discrete.variance",
            verification={
                "symbolic": True,
                "formula": "E[(X-E[X])^2]",
            },
        )

    def covariance(
        self,
        x_values: list[Any],
        y_values: list[Any],
        probabilities: list[Any],
    ) -> dict[str, Any]:
        """Compute covariance of two discrete random variables."""
        self._validate_matching_lengths(
            x_values,
            y_values,
        )
        self._validate_matching_lengths(
            x_values,
            probabilities,
        )

        if not x_values:
            raise ModelValidationError(
                "Input sequences cannot be empty."
            )

        x = [
            self.engine.coerce_value(value)
            for value in x_values
        ]
        y = [
            self.engine.coerce_value(value)
            for value in y_values
        ]
        weights = [
            self.engine.coerce_value(probability)
            for probability in probabilities
        ]

        self._validate_probability_mass(weights)

        mean_x = sum(
            value * probability
            for value, probability in zip(
                x,
                weights,
                strict=True,
            )
        )

        mean_y = sum(
            value * probability
            for value, probability in zip(
                y,
                weights,
                strict=True,
            )
        )

        # $$\operatorname{Cov}(X,Y)
        # =E[(X-E[X])(Y-E[Y])].$$
        result = sum(
            (x_value - mean_x)
            * (y_value - mean_y)
            * probability
            for x_value, y_value, probability in zip(
                x,
                y,
                weights,
                strict=True,
            )
        )

        return self._result(
            result=str(self.engine.simplify(result)),
            method="discrete.covariance",
            verification={"symbolic": True},
        )

    def conditional_probability(
        self,
        intersection: str | int | float,
        conditioning_event: str | int | float,
    ) -> dict[str, Any]:
        """Compute ``P(A|B) = P(A∩B)/P(B)`` symbolically."""
        intersection_value = self.engine.coerce_value(
            intersection
        )
        conditioning_value = self.engine.coerce_value(
            conditioning_event
        )

        if conditioning_value == 0:
            raise ModelValidationError(
                "The conditioning event must have nonzero probability."
            )

        # $$P(A\mid B)=\frac{P(A\cap B)}{P(B)}.$$
        result = self.engine.simplify(
            intersection_value / conditioning_value
        )

        return self._result(
            result=str(result),
            method="conditional_probability",
            verification={
                "symbolic": True,
                "formula": "P(A|B) = P(A∩B) / P(B)",
            },
        )

    def bayes_theorem(
        self,
        prior: str | int | float,
        likelihood: str | int | float,
        evidence: str | int | float,
    ) -> dict[str, Any]:
        """Compute a posterior probability using Bayes' theorem."""
        prior_value = self.engine.coerce_value(prior)
        likelihood_value = self.engine.coerce_value(likelihood)
        evidence_value = self.engine.coerce_value(evidence)

        if evidence_value == 0:
            raise ModelValidationError(
                "Evidence probability must be nonzero."
            )

        self._validate_probability(prior_value)
        self._validate_probability(likelihood_value)
        self._validate_probability(evidence_value)

        # $$P(A\mid B)=\frac{P(B\mid A)P(A)}{P(B)}.$$
        posterior = self.engine.simplify(
            likelihood_value
            * prior_value
            / evidence_value
        )

        return self._result(
            result=str(posterior),
            method="bayes_theorem",
            verification={
                "symbolic": True,
                "formula": "P(A|B) = P(B|A)P(A) / P(B)",
            },
        )

    def combinations(
        self,
        n: int,
        k: int,
    ) -> dict[str, Any]:
        """Compute the binomial coefficient ``n choose k``."""
        self._validate_nonnegative_integer(n, "n")
        self._validate_nonnegative_integer(k, "k")

        if k > n:
            raise ModelValidationError(
                "k cannot exceed n."
            )

        return self._result(
            result=comb(n, k),
            method="combinations",
            verification={"exact": True},
        )

    def permutations(
        self,
        n: int,
        k: int,
    ) -> dict[str, Any]:
        """Compute the number of ordered k-permutations."""
        self._validate_nonnegative_integer(n, "n")
        self._validate_nonnegative_integer(k, "k")

        if k > n:
            raise ModelValidationError(
                "k cannot exceed n."
            )

        result = factorial(n) // factorial(n - k)

        return self._result(
            result=result,
            method="permutations",
            verification={"exact": True},
        )

    def probability_mass_check(
        self,
        probabilities: list[Any],
    ) -> dict[str, Any]:
        """Check whether a finite probability mass sums to one."""
        if not probabilities:
            raise ModelValidationError(
                "probabilities cannot be empty."
            )

        symbolic_probabilities = [
            self.engine.coerce_value(probability)
            for probability in probabilities
        ]

        self._validate_probability_mass(
            symbolic_probabilities
        )

        total = self.engine.simplify(
            sum(symbolic_probabilities)
        )

        return self._result(
            result={
                "valid": True,
                "sum": str(total),
            },
            method="discrete.probability_mass_check",
            verification={"symbolic": True},
        )

    def _validate_distribution_inputs(
        self,
        values: list[Any],
        probabilities: list[Any],
    ) -> None:
        """Validate the inputs to a discrete distribution."""
        if not values:
            raise ModelValidationError(
                "values cannot be empty."
            )

        self._validate_matching_lengths(
            values,
            probabilities,
        )

    def _validate_probability_mass(
        self,
        probabilities: list[Any],
    ) -> None:
        """Validate non-negative probabilities summing to one."""
        for probability in probabilities:
            self._validate_probability(probability)

        total = self.engine.simplify(
            sum(probabilities)
        )

        if total != 1:
            raise ModelValidationError(
                "Probabilities must sum to 1."
            )

    def _validate_probability(
        self,
        probability: Any,
    ) -> None:
        """Validate that a probability is symbolically admissible."""
        value = self.engine.simplify(probability)

        if value.is_real is False:
            raise ModelValidationError(
                "Probability must be real."
            )

        lower = self.engine.simplify(value >= 0)
        upper = self.engine.simplify(value <= 1)

        if lower is False or upper is False:
            raise ModelValidationError(
                "Probability must satisfy 0 <= p <= 1."
            )

        if lower is not True or upper is not True:
            raise ModelValidationError(
                "Probability bounds must be provable symbolically."
            )

    @staticmethod
    def _validate_nonnegative_integer(
        value: int,
        name: str,
    ) -> None:
        """Validate a non-negative integer."""
        if not isinstance(value, int) or isinstance(value, bool):
            raise ModelValidationError(
                f"{name} must be an integer."
            )

        if value < 0:
            raise ModelValidationError(
                f"{name} must be non-negative."
            )

    @staticmethod
    def _validate_matching_lengths(
        first: list[Any],
        second: list[Any],
    ) -> None:
        """Validate that two sequences have equal lengths."""
        if len(first) != len(second):
            raise ModelValidationError(
                "Input sequences must have the same length."
            )

    @staticmethod
    def _result(
        *,
        result: Any,
        method: str,
        precision: str = "exact",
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


def sp_binomial(
    n: int,
    symbol: Any,
    probability: Any,
) -> Any:
    """Construct a symbolic binomial PMF.

    This helper deliberately uses the engine-independent symbolic
    representation returned by SymPy through the supplied probability
    expression.
    """
    import sympy as sp

    return (
        sp.binomial(n, symbol)
        * probability**symbol
        * (1 - probability) ** (n - symbol)
    )
