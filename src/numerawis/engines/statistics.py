"""Statistical backend adapter for Numerawis.

This module provides a stable interface over Python's standard statistical
operations, SciPy's statistical distributions/tests, and statsmodels'
inference-oriented models.

The adapter intentionally exposes statistical concepts rather than exposing
the underlying libraries directly to higher-level Numerawis components.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import stats


class StatisticsEngine:
    """Backend adapter for numerical statistical computation."""

    name = "scipy.statistics"

    @staticmethod
    def _array(
        values: Sequence[float],
    ) -> np.ndarray:
        """Convert values into a one-dimensional floating array."""
        array = np.asarray(values, dtype=float)

        if array.ndim != 1:
            raise ValueError(
                "Statistical observations must be one-dimensional."
            )

        if array.size == 0:
            raise ValueError(
                "Statistical observations cannot be empty."
            )

        if not np.all(np.isfinite(array)):
            raise ValueError(
                "Statistical observations must be finite."
            )

        return array

    def mean(
        self,
        values: Sequence[float],
    ) -> float:
        """Compute the arithmetic mean."""
        return float(
            np.mean(self._array(values))
        )

    def median(
        self,
        values: Sequence[float],
    ) -> float:
        """Compute the median."""
        return float(
            np.median(self._array(values))
        )

    def mode(
        self,
        values: Sequence[float],
    ) -> dict[str, Any]:
        """Compute the statistical mode."""
        result = stats.mode(
            self._array(values),
            keepdims=False,
        )

        return {
            "value": float(result.mode),
            "count": int(result.count),
        }

    def variance(
        self,
        values: Sequence[float],
        *,
        sample: bool = True,
    ) -> float:
        """Compute population or sample variance."""
        array = self._array(values)

        if sample and array.size < 2:
            raise ValueError(
                "At least two observations are required for sample variance."
            )

        degrees_of_freedom = 1 if sample else 0

        return float(
            np.var(
                array,
                ddof=degrees_of_freedom,
            )
        )

    def standard_deviation(
        self,
        values: Sequence[float],
        *,
        sample: bool = True,
    ) -> float:
        """Compute population or sample standard deviation."""
        return float(
            np.sqrt(
                self.variance(
                    values,
                    sample=sample,
                )
            )
        )

    def quantile(
        self,
        values: Sequence[float],
        probability: float,
    ) -> float:
        """Compute a quantile."""
        if not 0.0 <= probability <= 1.0:
            raise ValueError(
                "probability must lie in [0, 1]."
            )

        return float(
            np.quantile(
                self._array(values),
                probability,
            )
        )

    def percentile(
        self,
        values: Sequence[float],
        percentile: float,
    ) -> float:
        """Compute a percentile."""
        if not 0.0 <= percentile <= 100.0:
            raise ValueError(
                "percentile must lie in [0, 100]."
            )

        return float(
            np.percentile(
                self._array(values),
                percentile,
            )
        )

    def covariance(
        self,
        x: Sequence[float],
        y: Sequence[float],
        *,
        sample: bool = True,
    ) -> float:
        """Compute covariance between two variables."""
        x_array = self._array(x)
        y_array = self._array(y)

        if x_array.size != y_array.size:
            raise ValueError(
                "x and y must have the same number of observations."
            )

        if sample and x_array.size < 2:
            raise ValueError(
                "At least two observations are required for sample covariance."
            )

        return float(
            np.cov(
                x_array,
                y_array,
                ddof=1 if sample else 0,
            )[0, 1]
        )

    def correlation(
        self,
        x: Sequence[float],
        y: Sequence[float],
    ) -> float:
        """Compute Pearson correlation."""
        x_array = self._array(x)
        y_array = self._array(y)

        if x_array.size != y_array.size:
            raise ValueError(
                "x and y must have the same number of observations."
            )

        if x_array.size < 2:
            raise ValueError(
                "At least two observations are required."
            )

        result = stats.pearsonr(
            x_array,
            y_array,
        )

        return float(result.statistic)

    def spearman_correlation(
        self,
        x: Sequence[float],
        y: Sequence[float],
    ) -> float:
        """Compute Spearman rank correlation."""
        x_array = self._array(x)
        y_array = self._array(y)

        if x_array.size != y_array.size:
            raise ValueError(
                "x and y must have the same number of observations."
            )

        result = stats.spearmanr(
            x_array,
            y_array,
        )

        return float(result.statistic)

    def z_scores(
        self,
        values: Sequence[float],
        *,
        ddof: int = 0,
    ) -> list[float]:
        """Standardize observations into z-scores."""
        if ddof < 0:
            raise ValueError(
                "ddof must be non-negative."
            )

        array = self._array(values)

        if array.size <= ddof:
            raise ValueError(
                "Insufficient observations for the requested ddof."
            )

        result = stats.zscore(
            array,
            ddof=ddof,
        )

        return [
            float(value)
            for value in result
        ]

    def confidence_interval_mean(
        self,
        values: Sequence[float],
        *,
        confidence: float = 0.95,
    ) -> dict[str, float]:
        """Compute a Student-t confidence interval for the mean."""
        if not 0.0 < confidence < 1.0:
            raise ValueError(
                "confidence must lie strictly between 0 and 1."
            )

        array = self._array(values)

        if array.size < 2:
            raise ValueError(
                "At least two observations are required."
            )

        result = stats.t.interval(
            confidence,
            df=array.size - 1,
            loc=float(np.mean(array)),
            scale=stats.sem(array),
        )

        return {
            "lower": float(result[0]),
            "upper": float(result[1]),
            "confidence": confidence,
            "degrees_of_freedom": array.size - 1,
        }

    def one_sample_t_test(
        self,
        values: Sequence[float],
        population_mean: float,
    ) -> dict[str, float]:
        """Perform a two-sided one-sample Student t-test."""
        array = self._array(values)

        result = stats.ttest_1samp(
            array,
            population_mean,
        )

        return {
            "statistic": float(result.statistic),
            "p_value": float(result.pvalue),
            "degrees_of_freedom": float(array.size - 1),
        }

    def independent_t_test(
        self,
        first: Sequence[float],
        second: Sequence[float],
        *,
        equal_variance: bool = False,
    ) -> dict[str, float]:
        """Perform a two-sided independent-samples t-test."""
        first_array = self._array(first)
        second_array = self._array(second)

        result = stats.ttest_ind(
            first_array,
            second_array,
            equal_var=equal_variance,
        )

        return {
            "statistic": float(result.statistic),
            "p_value": float(result.pvalue),
            "degrees_of_freedom": float(
                first_array.size
                + second_array.size
                - 2
            ) if equal_variance else float("nan"),
        }

    def normality_test(
        self,
        values: Sequence[float],
    ) -> dict[str, float]:
        """Perform the Shapiro-Wilk normality test."""
        array = self._array(values)

        if array.size < 3:
            raise ValueError(
                "At least three observations are required."
            )

        result = stats.shapiro(array)

        return {
            "statistic": float(result.statistic),
            "p_value": float(result.pvalue),
        }

    def skewness(
        self,
        values: Sequence[float],
        *,
        bias: bool = True,
    ) -> float:
        """Compute sample skewness."""
        return float(
            stats.skew(
                self._array(values),
                bias=bias,
            )
        )

    def kurtosis(
        self,
        values: Sequence[float],
        *,
        fisher: bool = True,
        bias: bool = True,
    ) -> float:
        """Compute sample kurtosis."""
        return float(
            stats.kurtosis(
                self._array(values),
                fisher=fisher,
                bias=bias,
            )
        )

    def entropy(
        self,
        probabilities: Sequence[float],
    ) -> float:
        """Compute Shannon entropy from a discrete PMF."""
        array = self._array(probabilities)

        if np.any(array < 0.0):
            raise ValueError(
                "Probabilities must be non-negative."
            )

        total = float(np.sum(array))

        if not np.isclose(total, 1.0):
            raise ValueError(
                "Probabilities must sum to 1."
            )

        return float(
            stats.entropy(array)
        )
