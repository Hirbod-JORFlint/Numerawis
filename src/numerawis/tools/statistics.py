"""High-level statistical operations for Numerawis."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from numerawis.engines.statistics import StatisticsEngine
from numerawis.models.errors import ModelValidationError


class StatisticsTool:
    """Reasoning-oriented interface for descriptive and inferential statistics."""

    name = "statistics"

    def __init__(
        self,
        *,
        engine: StatisticsEngine | None = None,
    ) -> None:
        """Initialize the statistics tool."""
        self.engine = engine or StatisticsEngine()

    def mean(
        self,
        values: Sequence[float],
    ) -> dict[str, Any]:
        """Compute the arithmetic mean."""
        return self._result(
            result=self.engine.mean(values),
            method="scipy.stats.mean",
            verification={"numerical": True},
        )

    def median(
        self,
        values: Sequence[float],
    ) -> dict[str, Any]:
        """Compute the median."""
        return self._result(
            result=self.engine.median(values),
            method="scipy.stats.median",
            verification={"numerical": True},
        )

    def mode(
        self,
        values: Sequence[float],
    ) -> dict[str, Any]:
        """Compute the statistical mode."""
        return self._result(
            result=self.engine.mode(values),
            method="scipy.stats.mode",
            verification={"numerical": True},
        )

    def variance(
        self,
        values: Sequence[float],
        *,
        sample: bool = True,
    ) -> dict[str, Any]:
        """Compute population or sample variance."""
        return self._result(
            result=self.engine.variance(
                values,
                sample=sample,
            ),
            method="numpy.var",
            assumptions=[
                "sample=True uses Bessel correction (ddof=1)."
                if sample
                else "Population variance uses ddof=0."
            ],
            verification={"numerical": True},
        )

    def standard_deviation(
        self,
        values: Sequence[float],
        *,
        sample: bool = True,
    ) -> dict[str, Any]:
        """Compute population or sample standard deviation."""
        import numpy as np

        ddof = 1 if sample else 0
        result = float(np.std(values, ddof=ddof))
        return self._result(
            result=result,
            method="numpy.std",
            assumptions=[
                "sample=True uses Bessel correction."
                if sample
                else "Population standard deviation is requested."
            ],
            verification={"numerical": True},
        )

    def quantile(
        self,
        values: Sequence[float],
        probability: float,
    ) -> dict[str, Any]:
        """Compute a quantile."""
        return self._result(
            result=self.engine.quantile(
                values,
                probability,
            ),
            method="numpy.quantile",
            verification={"numerical": True},
        )

    def percentile(
        self,
        values: Sequence[float],
        percentile: float,
    ) -> dict[str, Any]:
        """Compute a percentile."""
        return self._result(
            result=self.engine.percentile(
                values,
                percentile,
            ),
            method="numpy.percentile",
            verification={"numerical": True},
        )

    def covariance(
        self,
        x: Sequence[float],
        y: Sequence[float],
        *,
        sample: bool = True,
    ) -> dict[str, Any]:
        """Compute covariance between two variables."""
        return self._result(
            result=self.engine.covariance(
                x,
                y,
                sample=sample,
            ),
            method="numpy.cov",
            verification={"numerical": True},
        )

    def correlation(
        self,
        x: Sequence[float],
        y: Sequence[float],
    ) -> dict[str, Any]:
        """Compute Pearson correlation."""
        return self._result(
            result=self.engine.correlation(x, y),
            method="scipy.stats.pearsonr",
            verification={"numerical": True},
        )

    def spearman_correlation(
        self,
        x: Sequence[float],
        y: Sequence[float],
    ) -> dict[str, Any]:
        """Compute Spearman rank correlation."""
        return self._result(
            result=self.engine.spearman_correlation(
                x,
                y,
            ),
            method="scipy.stats.spearmanr",
            verification={"numerical": True},
        )

    def z_scores(
        self,
        values: Sequence[float],
        *,
        ddof: int = 0,
    ) -> dict[str, Any]:
        """Standardize observations into z-scores."""
        if ddof < 0:
            raise ModelValidationError(
                "ddof must be non-negative."
            )

        import scipy.stats

        result = scipy.stats.zscore(values, ddof=ddof).tolist()
        return self._result(
            result=result,
            method="scipy.stats.zscore",
            verification={
                "numerical": True,
                "standardized": True,
            },
        )

    def confidence_interval_mean(
        self,
        values: Sequence[float],
        *,
        confidence: float = 0.95,
    ) -> dict[str, Any]:
        """Compute a Student-t confidence interval for a mean."""
        if not 0.0 < confidence < 1.0:
            raise ModelValidationError(
                "confidence must lie strictly between 0 and 1."
            )

        return self._result(
            result=self.engine.mean_confidence_interval(
                values,
                confidence=confidence,
            ),
            method="scipy.stats.t.interval",
            assumptions=[
                "Observations are treated as independent.",
                "The population variance is estimated from the sample.",
                "The interval uses the Student-t distribution.",
            ],
            verification={"numerical": True},
        )

    def one_sample_t_test(
        self,
        values: Sequence[float],
        population_mean: float,
    ) -> dict[str, Any]:
        """Perform a two-sided one-sample t-test."""
        return self._result(
            result=self.engine.one_sample_ttest(
                values,
                population_mean,
            ),
            method="scipy.stats.ttest_1samp",
            assumptions=[
                "Observations are independent.",
                "The test is two-sided.",
            ],
            verification={"numerical": True},
        )

    def independent_t_test(
        self,
        first: Sequence[float],
        second: Sequence[float],
        *,
        equal_variance: bool = False,
    ) -> dict[str, Any]:
        """Perform a two-sided independent-samples t-test."""
        return self._result(
            result=self.engine.independent_ttest(
                first,
                second,
                equal_var=equal_variance,
            ),
            method="scipy.stats.ttest_ind",
            assumptions=[
                (
                    "Welch's t-test is used."
                    if not equal_variance
                    else "Equal population variances are assumed."
                ),
                "The two samples are treated as independent.",
                "The test is two-sided.",
            ],
            verification={"numerical": True},
        )

    def normality_test(
        self,
        values: Sequence[float],
    ) -> dict[str, Any]:
        """Perform a Shapiro-Wilk normality test."""
        return self._result(
            result=self.engine.normality_test(values),
            method="scipy.stats.shapiro",
            assumptions=[
                "The Shapiro-Wilk test assesses compatibility with normality."
            ],
            verification={"numerical": True},
        )

    def skewness(
        self,
        values: Sequence[float],
        *,
        bias: bool = True,
    ) -> dict[str, Any]:
        """Compute skewness."""
        import scipy.stats

        result = float(scipy.stats.skew(values, bias=bias))
        return self._result(
            result=result,
            method="scipy.stats.skew",
            verification={"numerical": True},
        )

    def kurtosis(
        self,
        values: Sequence[float],
        *,
        fisher: bool = True,
        bias: bool = True,
    ) -> dict[str, Any]:
        """Compute kurtosis."""
        import scipy.stats

        result = float(scipy.stats.kurtosis(values, fisher=fisher, bias=bias))
        return self._result(
            result=result,
            method="scipy.stats.kurtosis",
            assumptions=[
                (
                    "Fisher definition is used; normal data have kurtosis 0."
                    if fisher
                    else "Pearson definition is used; normal data have kurtosis 3."
                )
            ],
            verification={"numerical": True},
        )

    def entropy(
        self,
        probabilities: Sequence[float],
    ) -> dict[str, Any]:
        """Compute Shannon entropy of a discrete PMF."""
        import numpy as np
        import scipy.stats

        result = float(scipy.stats.entropy(probabilities))
        return self._result(
            result=result,
            method="scipy.stats.entropy",
            assumptions=[
                "Probabilities are non-negative and sum to 1."
            ],
            verification={"numerical": True},
        )

    def summary(
        self,
        values: Sequence[float],
    ) -> dict[str, Any]:
        """Compute a compact descriptive-statistics summary."""
        return self._result(
            result={
                "count": len(values),
                "mean": self.engine.mean(values),
                "median": self.engine.median(values),
                "mode": self.engine.mode(values),
                "variance": self.engine.variance(
                    values,
                    sample=True,
                ),
                "standard_deviation": (
                    self.engine.standard_deviation(
                        values,
                        sample=True,
                    )
                ),
                "minimum": min(values),
                "maximum": max(values),
                "skewness": self.engine.skewness(values),
                "kurtosis": self.engine.kurtosis(values),
            },
            method="statistics.summary",
            verification={"numerical": True},
        )

    @staticmethod
    def _result(
        *,
        result: Any,
        method: str,
        precision: str = "numerical",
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


_default_tool: StatisticsTool | None = None


def get_statistics_tool() -> StatisticsTool:
    """Return the lazily initialized default statistics tool."""
    global _default_tool

    if _default_tool is None:
        _default_tool = StatisticsTool()

    return _default_tool


def mean(values: Sequence[float]) -> dict[str, Any]:
    """Compute the arithmetic mean."""
    return get_statistics_tool().mean(values)


def variance(
    values: Sequence[float],
    *,
    sample: bool = True,
) -> dict[str, Any]:
    """Compute population or sample variance."""
    return get_statistics_tool().variance(values, sample=sample)


def correlation(
    x: Sequence[float],
    y: Sequence[float],
) -> dict[str, Any]:
    """Compute Pearson correlation."""
    return get_statistics_tool().correlation(x, y)


def summary(values: Sequence[float]) -> dict[str, Any]:
    """Compute a compact descriptive-statistics summary."""
    return get_statistics_tool().summary(values)


def confidence_interval_mean(
    values: Sequence[float],
    *,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Compute the confidence interval for the population mean."""
    return get_statistics_tool().confidence_interval_mean(
        values, confidence=confidence
    )


def entropy(probabilities: Sequence[float]) -> dict[str, Any]:
    """Compute Shannon entropy of a discrete probability distribution."""
    return get_statistics_tool().entropy(probabilities)


def independent_t_test(
    first: Sequence[float],
    second: Sequence[float],
    *,
    equal_variance: bool = False,
) -> dict[str, Any]:
    """Perform an independent two-sample t-test."""
    return get_statistics_tool().independent_t_test(
        first, second, equal_variance=equal_variance
    )


def kurtosis(
    values: Sequence[float],
    *,
    fisher: bool = True,
    bias: bool = True,
) -> dict[str, Any]:
    """Compute kurtosis of a dataset."""
    return get_statistics_tool().kurtosis(values, fisher=fisher, bias=bias)


def normality_test(values: Sequence[float]) -> dict[str, Any]:
    """Perform a Shapiro-Wilk normality test."""
    return get_statistics_tool().normality_test(values)


def one_sample_t_test(
    values: Sequence[float],
    population_mean: float,
) -> dict[str, Any]:
    """Perform a one-sample t-test against a population mean."""
    return get_statistics_tool().one_sample_t_test(values, population_mean)


def skewness(
    values: Sequence[float],
    *,
    bias: bool = True,
) -> dict[str, Any]:
    """Compute skewness of a dataset."""
    return get_statistics_tool().skewness(values, bias=bias)


def spearman_correlation(
    x: Sequence[float],
    y: Sequence[float],
) -> dict[str, Any]:
    """Compute Spearman rank-order correlation."""
    return get_statistics_tool().spearman_correlation(x, y)


def standard_deviation(
    values: Sequence[float],
    *,
    sample: bool = True,
) -> dict[str, Any]:
    """Compute population or sample standard deviation."""
    return get_statistics_tool().standard_deviation(values, sample=sample)


def z_scores(
    values: Sequence[float],
    *,
    ddof: int = 0,
) -> dict[str, Any]:
    """Compute z-scores for a dataset."""
    return get_statistics_tool().z_scores(values, ddof=ddof)


def linear_regression(
    x: list[float] | list[list[float]],
    y: list[float],
    *,
    add_intercept: bool = True,
) -> dict[str, Any]:
    """Fit an OLS linear regression model (simple or multiple).

    Parameters
    ----------
    x:
        Predictor(s). A 1-D list for simple regression, or a 2-D list
        of columns for multiple regression.
    y:
        Response variable (1-D list of same length as x).
    add_intercept:
        Whether to include an intercept term (default True).

    Returns
    -------
    dict
        Full regression diagnostics: coefficients, standard errors,
        p-values, R-squared, AIC, BIC, F-statistic, etc.
    """
    engine = StatisticsEngine()
    return engine.linear_regression(
        x, y, add_intercept=add_intercept,
    )


def polynomial_regression(
    x: list[float],
    y: list[float],
    *,
    degree: int = 2,
    add_intercept: bool = True,
) -> dict[str, Any]:
    """Fit a polynomial regression of specified degree.

    Parameters
    ----------
    x:
        1-D predictor values.
    y:
        Response variable (same length as x).
    degree:
        Polynomial degree (default 2).
    add_intercept:
        Whether to include an intercept (default True).

    Returns
    -------
    dict
        Regression diagnostics including fitted polynomial coefficients.
    """
    import numpy as np

    x_arr = np.array(x, dtype=float)
    y_arr = np.array(y, dtype=float)
    if x_arr.ndim != 1:
        raise ModelValidationError("x must be 1-D for polynomial regression.")
    if x_arr.size != y_arr.size:
        raise ModelValidationError("x and y must have the same length.")
    if degree < 1:
        raise ModelValidationError("degree must be at least 1.")

    columns = np.column_stack([x_arr ** d for d in range(1, degree + 1)])
    engine = StatisticsEngine()
    result = engine.linear_regression(
        columns.tolist(),
        y_arr.tolist(),
        add_intercept=add_intercept,
    )

    poly_names = [f"x^{d}" if d > 1 else "x" for d in range(1, degree + 1)]
    if add_intercept:
        poly_names = ["intercept"] + poly_names
    result["polynomial_degree"] = degree
    result["polynomial_terms"] = poly_names
    return result


def fit_distribution(
    values: list[float],
    *,
    distributions: list[str] | None = None,
) -> dict[str, Any]:
    """Fit candidate probability distributions to observed data.

    Uses maximum-likelihood estimation via scipy.stats.

    Parameters
    ----------
    values:
        Observed data points.
    distributions:
        Candidate distribution names (default: ``['norm', 'expon', 'gamma',
        'lognorm', 'beta', 'uniform']``).

    Returns
    -------
    dict
        For each distribution: fitted parameters, log-likelihood, AIC, BIC.
        Best fit is reported by AIC.
    """
    import scipy.stats as st

    if distributions is None:
        distributions = ["norm", "expon", "gamma", "lognorm", "beta", "uniform"]

    data = np.array(values, dtype=float)
    n = len(data)

    results: list[dict[str, Any]] = []
    for dist_name in distributions:
        try:
            dist = getattr(st, dist_name)
            params = dist.fit(data)
            loglik = float(np.sum(dist.logpdf(data, *params)))
            k = len(params)
            aic = 2 * k - 2 * loglik
            bic = k * np.log(n) - 2 * loglik
            results.append({
                "distribution": dist_name,
                "parameters": {f"param_{i}": float(p) for i, p in enumerate(params)},
                "log_likelihood": loglik,
                "aic": float(aic),
                "bic": float(bic),
                "n_parameters": k,
                "status": "success",
            })
        except Exception as exc:
            results.append({
                "distribution": dist_name,
                "status": "failed",
                "error": str(exc),
            })

    successful = [r for r in results if r["status"] == "success"]
    best = min(successful, key=lambda r: r["aic"]) if successful else None

    return {
        "status": "success",
        "result": {
            "fits": results,
            "best_fit": best["distribution"] if best else None,
            "best_aic": best["aic"] if best else None,
            "n_observations": n,
        },
        "method": "scipy.stats.fit (MLE)",
        "precision": "floating_point",
        "assumptions": [
            "Each candidate distribution is fitted by maximum likelihood.",
            "AIC is used to rank distributions (lower is better).",
            "Goodness-of-fit should be validated visually and statistically.",
        ],
        "warnings": [],
        "verification": {},
    }


__all__ = [
    "StatisticsTool",
    "confidence_interval_mean",
    "correlation",
    "entropy",
    "fit_distribution",
    "get_statistics_tool",
    "independent_t_test",
    "kurtosis",
    "linear_regression",
    "mean",
    "normality_test",
    "one_sample_t_test",
    "polynomial_regression",
    "skewness",
    "spearman_correlation",
    "standard_deviation",
    "summary",
    "variance",
    "z_scores",
]
