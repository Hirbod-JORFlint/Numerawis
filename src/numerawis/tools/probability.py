"""High-level probability operations for Numerawis."""

from __future__ import annotations

from math import comb, factorial
from typing import Any

from numerawis.engines import SympyEngine
from numerawis.models.errors import ModelValidationError
from numerawis.utils.random import create_rng

_DISTRIBUTION_SAMPLERS: dict[str, str] = {
    "normal": "normal",
    "gaussian": "normal",
    "uniform": "uniform",
    "binomial": "binomial",
    "poisson": "poisson",
    "exponential": "exponential",
    "beta": "beta",
    "gamma": "gamma",
}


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
        """Compute ``P(X=k)`` for a binomial random variable.

        $$P(X=k)=\binom{n}{k}p^k(1-p)^{n-k}.$$
        """
        self._validate_nonnegative_integer(n, "n")
        self._validate_nonnegative_integer(k, "k")

        if k > n:
            raise ModelValidationError(
                "k cannot exceed n."
            )

        probability = self.engine.coerce_value(p)
        self._validate_probability(probability)

        result = (
            self.engine.coerce_value(comb(n, k))
            * probability**k
            * (1 - probability)**(n - k)
        )

        return self._result(
            result=str(
                self.engine.simplify(result)
            ),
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

        self.engine.coerce_symbol(variable)

        pmf = self.engine.binomial_pmf(
            n,
            variable,
            probability,
        )

        return self._result(
            result={
                "variable": variable,
                "pmf": str(
                    self.engine.simplify(pmf)
                ),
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
        """Compute the mean of a binomial random variable.

        $$E[X]=np.$$
        """
        self._validate_nonnegative_integer(n, "n")

        probability = self.engine.coerce_value(p)
        self._validate_probability(probability)

        result = self.engine.simplify(
            self.engine.coerce_value(n)
            * probability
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
        """Compute binomial variance.

        $$\\operatorname{Var}(X)=np(1-p).$$
        """
        self._validate_nonnegative_integer(n, "n")

        probability = self.engine.coerce_value(p)
        self._validate_probability(probability)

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
        """Compute the expectation of a discrete variable."""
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
            result=str(
                self.engine.simplify(result)
            ),
            method="discrete.expectation",
            verification={"symbolic": True},
        )

    def variance(
        self,
        values: list[Any],
        probabilities: list[Any],
    ) -> dict[str, Any]:
        """Compute the variance of a discrete variable."""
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
            result=str(
                self.engine.simplify(result)
            ),
            method="discrete.variance",
            verification={"symbolic": True},
        )

    def covariance(
        self,
        x_values: list[Any],
        y_values: list[Any],
        probabilities: list[Any],
    ) -> dict[str, Any]:
        """Compute covariance of two discrete random variables.

        $$\\operatorname{Cov}(X,Y)
        =E[(X-E[X])(Y-E[Y])].$$
        """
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
            result=str(
                self.engine.simplify(result)
            ),
            method="discrete.covariance",
            verification={"symbolic": True},
        )

    def conditional_probability(
        self,
        intersection: str | int | float,
        conditioning_event: str | int | float,
    ) -> dict[str, Any]:
        """Compute conditional probability.

        $$P(A\\mid B)=\\frac{P(A\\cap B)}{P(B)}.$$
        """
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
        """Compute the binomial coefficient."""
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

        return self._result(
            result=factorial(n) // factorial(n - k),
            method="permutations",
            verification={"exact": True},
        )

    def probability_mass_check(
        self,
        probabilities: list[Any],
    ) -> dict[str, Any]:
        """Check whether probabilities form a valid mass function."""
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

    def sample_distribution(
        self,
        distribution: str,
        *,
        size: int = 100,
        seed: int | None = None,
        **parameters: Any,
    ) -> dict[str, Any]:
        """Draw reproducible samples from a named distribution.

        Parameters
        ----------
        distribution:
            Distribution name. Supported: ``normal``, ``uniform``,
            ``binomial``, ``poisson``, ``exponential``, ``beta``,
            ``gamma``.
        size:
            Number of samples to draw.
        seed:
            Optional integer seed for reproducibility.
        parameters:
            Distribution-specific parameters such as ``mean``, ``std``,
            ``n``/``p``, ``lam``, ``scale``, ``a``/``b``, or ``shape``.

        Returns
        -------
        dict[str, Any]
            Structured sampling result.
        """
        if not isinstance(distribution, str) or not distribution.strip():
            raise ModelValidationError(
                "distribution must be a non-empty string."
            )

        normalized = distribution.strip().lower()

        sampler = _DISTRIBUTION_SAMPLERS.get(
            normalized
        )

        if sampler is None:
            raise ModelValidationError(
                f"Unsupported distribution: {distribution!r}."
            )

        if (
            isinstance(size, bool)
            or not isinstance(size, int)
            or size < 1
        ):
            raise ModelValidationError(
                "size must be a positive integer."
            )

        rng = create_rng(
            seed
        )

        if sampler == "normal":
            samples = rng.normal(
                loc=parameters.get("mean", 0.0),
                scale=parameters.get("std", 1.0),
                size=size,
            )
        elif sampler == "uniform":
            samples = rng.uniform(
                low=parameters.get("low", 0.0),
                high=parameters.get("high", 1.0),
                size=size,
            )
        elif sampler == "binomial":
            samples = rng.binomial(
                n=parameters["n"],
                p=parameters["p"],
                size=size,
            )
        elif sampler == "poisson":
            samples = rng.poisson(
                lam=parameters["lam"],
                size=size,
            )
        elif sampler == "exponential":
            samples = rng.exponential(
                scale=parameters.get("scale", 1.0),
                size=size,
            )
        elif sampler == "beta":
            samples = rng.beta(
                a=parameters["a"],
                b=parameters["b"],
                size=size,
            )
        else:
            samples = rng.gamma(
                shape=parameters.get("shape", 1.0),
                scale=parameters.get("scale", 1.0),
                size=size,
            )

        return self._result(
            result={
                "distribution": normalized,
                "size": size,
                "seed": seed,
                "samples": [
                    float(value)
                    for value in samples
                ],
            },
            method=f"numpy.random.{sampler}",
            precision="floating-point",
            verification={
                "numerical": True,
            },
        )

    def _validate_distribution_inputs(
        self,
        values: list[Any],
        probabilities: list[Any],
    ) -> None:
        """Validate discrete-distribution inputs."""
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
        """Validate a probability value."""
        value = self.engine.simplify(probability)

        if value.is_real is False:
            raise ModelValidationError(
                "Probability must be real."
            )

        if self.engine.simplify(value >= 0) is False:
            raise ModelValidationError(
                "Probability must satisfy p >= 0."
            )

        if self.engine.simplify(value <= 1) is False:
            raise ModelValidationError(
                "Probability must satisfy p <= 1."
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
        """Validate equal sequence lengths."""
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


# ----------------------------------------------------------------------
# Public module-level interface
# ----------------------------------------------------------------------


_default_tool: ProbabilityTool | None = None


def get_probability_tool() -> ProbabilityTool:
    """Return the lazily initialized default probability tool."""
    global _default_tool

    if _default_tool is None:
        _default_tool = ProbabilityTool()

    return _default_tool


def bayes_theorem(
    prior: Any,
    likelihood: Any,
    evidence: Any,
) -> dict[str, Any]:
    """Apply Bayes' theorem: P(A|B) = P(B|A)*P(A) / P(B).

    Parameters
    ----------
    prior:
        Prior probability P(A). Can be a float or a symbolic expression.
    likelihood:
        Likelihood P(B|A). Can be a float or a symbolic expression.
    evidence:
        Marginal evidence P(B). Must be nonzero. Can be a float or a
        symbolic expression.

    Returns
    -------
    dict[str, Any]
        Structured posterior probability result.
    """
    return get_probability_tool().bayes_theorem(
        prior,
        likelihood,
        evidence,
    )


def sample_distribution(
    distribution: str,
    *,
    size: int = 100,
    seed: int | None = None,
    **parameters: Any,
) -> dict[str, Any]:
    """Draw reproducible samples from a named distribution."""
    return get_probability_tool().sample_distribution(
        distribution,
        size=size,
        seed=seed,
        **parameters,
    )


def binomial_probability(
    n: int,
    k: int,
    p: Any,
) -> dict[str, Any]:
    """Compute P(X=k) for a binomial random variable."""
    return get_probability_tool().binomial_probability(n, k, p)


def binomial_distribution(
    n: int,
    p: Any,
    *,
    variable: str = "x",
) -> dict[str, Any]:
    """Return the symbolic PMF of a binomial distribution."""
    return get_probability_tool().binomial_distribution(
        n, p, variable=variable
    )


def binomial_mean(n: int, p: Any) -> dict[str, Any]:
    """Compute the mean of a binomial random variable."""
    return get_probability_tool().binomial_mean(n, p)


def binomial_variance(n: int, p: Any) -> dict[str, Any]:
    """Compute binomial variance."""
    return get_probability_tool().binomial_variance(n, p)


def expectation(
    values: list[Any],
    probabilities: list[Any],
) -> dict[str, Any]:
    """Compute the expectation of a discrete variable."""
    return get_probability_tool().expectation(values, probabilities)


def discrete_variance(
    values: list[Any],
    probabilities: list[Any],
) -> dict[str, Any]:
    """Compute the variance of a discrete variable."""
    return get_probability_tool().variance(values, probabilities)


def covariance(
    x_values: list[Any],
    y_values: list[Any],
    probabilities: list[Any],
) -> dict[str, Any]:
    """Compute covariance of two discrete random variables."""
    return get_probability_tool().covariance(
        x_values, y_values, probabilities
    )


def conditional_probability(
    intersection: Any,
    conditioning_event: Any,
) -> dict[str, Any]:
    """Compute conditional probability P(A|B) = P(A∩B) / P(B)."""
    return get_probability_tool().conditional_probability(
        intersection, conditioning_event
    )


def probability_mass_check(
    probabilities: list[Any],
) -> dict[str, Any]:
    """Check whether probabilities form a valid mass function."""
    return get_probability_tool().probability_mass_check(probabilities)


__all__ = [
    "ProbabilityTool",
    "bayes_theorem",
    "binomial_distribution",
    "binomial_mean",
    "binomial_probability",
    "binomial_variance",
    "conditional_probability",
    "covariance",
    "discrete_variance",
    "expectation",
    "get_probability_tool",
    "probability_mass_check",
    "sample_distribution",
]
