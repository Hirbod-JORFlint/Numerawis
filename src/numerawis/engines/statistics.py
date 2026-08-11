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
from scipy.stats import bootstrap
import statsmodels.api as sm
import statsmodels.stats.api as sms

from numerawis.models.errors import ModelValidationError


class StatisticsEngine:
    """Backend adapter for statistical computation."""

    name = "statistics"

    def descriptive_statistics(
        self,
        values: Sequence[float] | np.ndarray,
        *,
        ddof: int = 1,
    ) -> dict[str, float]:
        """Compute common descriptive statistics.

        Parameters
        ----------
        values:
            One-dimensional observations.
        ddof:
            Delta degrees of freedom used for variance and standard deviation.

        Returns
        -------
        dict[str, float]
            Count, mean, variance, standard deviation, minimum, maximum,
            median, and standard error.

        Raises
        ------
        ModelValidationError
            If the observations are invalid or insufficient.
        """
        data = self._as_1d_array(values)

        if data.size < 2:
            raise ModelValidationError(
                "At least two observations are required."
            )

        if ddof < 0 or ddof >= data.size:
            raise ModelValidationError(
                "ddof must satisfy 0 <= ddof < number of observations."
            )

        mean = float(np.mean(data))
        variance = float(np.var(data, ddof=ddof))
        standard_deviation = float(np.sqrt(variance))

        return {
            "count": float(data.size),
            "mean": mean,
            "variance": variance,
            "standard_deviation": standard_deviation,
            "standard_error": float(
                standard_deviation / np.sqrt(data.size)
            ),
            "minimum": float(np.min(data)),
            "maximum": float(np.max(data)),
            "median": float(np.median(data)),
        }

    def quantiles(
        self,
        values: Sequence[float] | np.ndarray,
        probabilities: Sequence[float] | np.ndarray,
    ) -> np.ndarray:
        """Compute empirical quantiles.

        Parameters
        ----------
        values:
            Observations.
        probabilities:
            Quantile probabilities in ``[0, 1]``.

        Returns
        -------
        numpy.ndarray
            Quantile values.
        """
        data = self._as_1d_array(values)
        probabilities_array = np.asarray(probabilities, dtype=float)

        if probabilities_array.ndim == 0:
            probabilities_array = probabilities_array.reshape(1)

        if probabilities_array.ndim != 1:
            raise ModelValidationError(
                "probabilities must be one-dimensional."
            )

        if np.any(~np.isfinite(probabilities_array)):
            raise ModelValidationError(
                "Quantile probabilities must be finite."
            )

        if np.any((probabilities_array < 0) | (probabilities_array > 1)):
            raise ModelValidationError(
                "Quantile probabilities must lie in [0, 1]."
            )

        return np.asarray(
            np.quantile(data, probabilities_array),
            dtype=float,
        )

    def correlation(
        self,
        left: Sequence[float] | np.ndarray,
        right: Sequence[float] | np.ndarray,
    ) -> float:
        """Compute Pearson correlation.

        Parameters
        ----------
        left:
            First observation vector.
        right:
            Second observation vector.

        Returns
        -------
        float
            Pearson correlation coefficient.
        """
        x = self._as_1d_array(left)
        y = self._as_1d_array(right)

        self._validate_same_length(x, y)

        if x.size < 2:
            raise ModelValidationError(
                "At least two paired observations are required."
            )

        result = stats.pearsonr(x, y)

        return float(result.statistic)

    def covariance(
        self,
        values: Sequence[Sequence[float]] | np.ndarray,
        *,
        ddof: int = 1,
    ) -> np.ndarray:
        """Compute a covariance matrix.

        Parameters
        ----------
        values:
            Observations arranged as rows.
        ddof:
            Delta degrees of freedom.

        Returns
        -------
        numpy.ndarray
            Covariance matrix.
        """
        data = np.asarray(values, dtype=float)

        if data.ndim != 2:
            raise ModelValidationError(
                "values must be a two-dimensional observation matrix."
            )

        if data.shape[0] <= ddof:
            raise ModelValidationError(
                "Insufficient observations for the requested ddof."
            )

        return np.asarray(
            np.cov(
                data,
                rowvar=False,
                ddof=ddof,
            ),
            dtype=float,
        )

    def one_sample_t_test(
        self,
        values: Sequence[float] | np.ndarray,
        population_mean: float = 0.0,
    ) -> dict[str, float]:
        """Perform a one-sample Student's t-test.

        Parameters
        ----------
        values:
            Observed sample.
        population_mean:
            Null-hypothesis population mean.

        Returns
        -------
        dict[str, float]
            Test statistic and two-sided p-value.
        """
        data = self._as_1d_array(values)

        if data.size < 2:
            raise ModelValidationError(
                "At least two observations are required for a t-test."
            )

        result = stats.ttest_1samp(
            data,
            popmean=population_mean,
        )

        return {
            "statistic": float(result.statistic),
            "p_value": float(result.pvalue),
        }

    def two_sample_t_test(
        self,
        left: Sequence[float] | np.ndarray,
        right: Sequence[float] | np.ndarray,
        *,
        equal_variance: bool = True,
    ) -> dict[str, float]:
        """Perform an independent two-sample t-test.

        Parameters
        ----------
        left:
            First sample.
        right:
            Second sample.
        equal_variance:
            Whether to assume equal population variances.

        Returns
        -------
        dict[str, float]
            Test statistic and p-value.
        """
        x = self._as_1d_array(left)
        y = self._as_1d_array(right)

        if x.size < 2 or y.size < 2:
            raise ModelValidationError(
                "Each sample must contain at least two observations."
            )

        result = stats.ttest_ind(
            x,
            y,
            equal_var=equal_variance,
        )

        return {
            "statistic": float(result.statistic),
            "p_value": float(result.pvalue),
        }

    def paired_t_test(
        self,
        left: Sequence[float] | np.ndarray,
        right: Sequence[float] | np.ndarray,
    ) -> dict[str, float]:
        """Perform a paired Student's t-test."""
        x = self._as_1d_array(left)
        y = self._as_1d_array(right)

        self._validate_same_length(x, y)

        if x.size < 2:
            raise ModelValidationError(
                "At least two paired observations are required."
            )

        result = stats.ttest_rel(x, y)

        return {
            "statistic": float(result.statistic),
            "p_value": float(result.pvalue),
        }

    def normality_test(
        self,
        values: Sequence[float] | np.ndarray,
    ) -> dict[str, float]:
        """Perform a normality test using D'Agostino-Pearson's test.

        Parameters
        ----------
        values:
            Observations.

        Returns
        -------
        dict[str, float]
            Test statistic and p-value.
        """
        data = self._as_1d_array(values)

        if data.size < 8:
            raise ModelValidationError(
                "D'Agostino-Pearson normality testing requires "
                "at least eight observations."
            )

        result = stats.normaltest(data)

        return {
            "statistic": float(result.statistic),
            "p_value": float(result.pvalue),
        }

    def shapiro_test(
        self,
        values: Sequence[float] | np.ndarray,
    ) -> dict[str, float]:
        """Perform the Shapiro-Wilk normality test.

        Parameters
        ----------
        values:
            Observations.

        Returns
        -------
        dict[str, float]
            Test statistic and p-value.
        """
        data = self._as_1d_array(values)

        if data.size < 3:
            raise ModelValidationError(
                "Shapiro-Wilk testing requires at least three observations."
            )

        result = stats.shapiro(data)

        return {
            "statistic": float(result.statistic),
            "p_value": float(result.pvalue),
        }

    def chi_square_test(
        self,
        observed: Sequence[float] | np.ndarray,
        expected: Sequence[float] | np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Perform a chi-square goodness-of-fit test.

        Parameters
        ----------
        observed:
            Observed category counts.
        expected:
            Optional expected category counts.

        Returns
        -------
        dict[str, Any]
            Chi-square statistic, p-value, and degrees of freedom.
        """
        observed_array = self._as_1d_array(observed)

        if np.any(observed_array < 0):
            raise ModelValidationError(
                "Observed counts cannot be negative."
            )

        expected_array = None

        if expected is not None:
            expected_array = self._as_1d_array(expected)

            self._validate_same_length(
                observed_array,
                expected_array,
            )

            if np.any(expected_array <= 0):
                raise ModelValidationError(
                    "Expected counts must be strictly positive."
                )

        result = stats.chisquare(
            observed_array,
            f_exp=expected_array,
        )

        return {
            "statistic": float(result.statistic),
            "p_value": float(result.pvalue),
            "degrees_of_freedom": int(observed_array.size - 1),
        }

    def pearson_chi_square_independence(
        self,
        contingency_table: Sequence[Sequence[float]] | np.ndarray,
    ) -> dict[str, Any]:
        """Test independence in a contingency table.

        Parameters
        ----------
        contingency_table:
            Two-dimensional contingency table.

        Returns
        -------
        dict[str, Any]
            Chi-square statistic, p-value, degrees of freedom, and expected
            frequencies.
        """
        table = np.asarray(contingency_table, dtype=float)

        if table.ndim != 2:
            raise ModelValidationError(
                "contingency_table must be two-dimensional."
            )

        if table.shape[0] < 2 or table.shape[1] < 2:
            raise ModelValidationError(
                "Contingency table must have at least two rows and columns."
            )

        if np.any(table < 0):
            raise ModelValidationError(
                "Contingency counts cannot be negative."
            )

        statistic, p_value, degrees_of_freedom, expected = (
            stats.chi2_contingency(table)
        )

        return {
            "statistic": float(statistic),
            "p_value": float(p_value),
            "degrees_of_freedom": int(degrees_of_freedom),
            "expected": np.asarray(expected, dtype=float),
        }

    def confidence_interval_mean(
        self,
        values: Sequence[float] | np.ndarray,
        *,
        confidence_level: float = 0.95,
    ) -> tuple[float, float]:
        """Compute a Student-t confidence interval for a population mean.

        Parameters
        ----------
        values:
            Observations.
        confidence_level:
            Confidence level in ``(0, 1)``.

        Returns
        -------
        tuple[float, float]
            Lower and upper confidence limits.
        """
        self._validate_confidence_level(confidence_level)

        data = self._as_1d_array(values)

        if data.size < 2:
            raise ModelValidationError(
                "At least two observations are required."
            )

        mean = np.mean(data)
        standard_error = stats.sem(data)

        interval = stats.t.interval(
            confidence_level,
            df=data.size - 1,
            loc=mean,
            scale=standard_error,
        )

        return float(interval[0]), float(interval[1])

    def bootstrap_mean(
        self,
        values: Sequence[float] | np.ndarray,
        *,
        confidence_level: float = 0.95,
        resamples: int = 9999,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Estimate a bootstrap confidence interval for the sample mean.

        Parameters
        ----------
        values:
            Observations.
        confidence_level:
            Confidence level in ``(0, 1)``.
        resamples:
            Number of bootstrap resamples.
        seed:
            Optional random seed.

        Returns
        -------
        dict[str, Any]
            Bootstrap estimate and confidence interval.
        """
        self._validate_confidence_level(confidence_level)

        if resamples < 1:
            raise ModelValidationError(
                "resamples must be at least one."
            )

        data = self._as_1d_array(values)

        if data.size < 2:
            raise ModelValidationError(
                "At least two observations are required."
            )

        def statistic(sample: np.ndarray, axis: int) -> np.ndarray:
            return np.mean(sample, axis=axis)

        result = bootstrap(
            (data,),
            statistic,
            confidence_level=confidence_level,
            n_resamples=resamples,
            random_state=seed,
            vectorized=True,
        )

        return {
            "estimate": float(np.mean(data)),
            "confidence_interval": {
                "low": float(result.confidence_interval.low),
                "high": float(result.confidence_interval.high),
            },
            "standard_error": float(result.standard_error),
            "resamples": resamples,
        }

    def linear_regression(
        self,
        predictors: Sequence[Sequence[float]] | np.ndarray,
        response: Sequence[float] | np.ndarray,
        *,
        add_intercept: bool = True,
    ) -> dict[str, Any]:
        """Fit an ordinary least-squares linear regression.

        Parameters
        ----------
        predictors:
            Predictor matrix with observations in rows.
        response:
            Response vector.
        add_intercept:
            Whether to prepend an intercept column.

        Returns
        -------
        dict[str, Any]
            Regression coefficients, standard errors, t-statistics, p-values,
            R-squared, adjusted R-squared, and residual diagnostics.
        """
        x = np.asarray(predictors, dtype=float)
        y = self._as_1d_array(response)

        if x.ndim == 1:
            x = x.reshape(-1, 1)

        if x.ndim != 2:
            raise ModelValidationError(
                "predictors must be a one- or two-dimensional array."
            )

        if x.shape[0] != y.size:
            raise ModelValidationError(
                "predictors and response must contain the same number "
                "of observations."
            )

        if x.shape[0] <= x.shape[1]:
            raise ModelValidationError(
                "Regression requires more observations than predictors."
            )

        design = sm.add_constant(x, has_constant="add") if add_intercept else x

        try:
            model = sm.OLS(y, design)
            fitted = model.fit()
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise ModelValidationError(
                "Linear regression could not be fitted."
            ) from exc

        return {
            "coefficients": np.asarray(fitted.params, dtype=float),
            "standard_errors": np.asarray(
                fitted.bse,
                dtype=float,
            ),
            "t_statistics": np.asarray(
                fitted.tvalues,
                dtype=float,
            ),
            "p_values": np.asarray(
                fitted.pvalues,
                dtype=float,
            ),
            "r_squared": float(fitted.rsquared),
            "adjusted_r_squared": float(fitted.rsquared_adj),
            "residual_sum_of_squares": float(
                np.sum(np.square(fitted.resid))
            ),
            "aic": float(fitted.aic),
            "bic": float(fitted.bic),
        }

    def robust_mean_test(
        self,
        values: Sequence[float] | np.ndarray,
        population_mean: float = 0.0,
    ) -> dict[str, float]:
        """Compute a robust mean-based inference statistic.

        This uses statsmodels' robust covariance machinery on an intercept-only
        regression rather than assuming homoscedastic residuals.
        """
        data = self._as_1d_array(values)

        if data.size < 2:
            raise ModelValidationError(
                "At least two observations are required."
            )

        design = np.ones((data.size, 1), dtype=float)
        model = sm.OLS(data - population_mean, design)
        fitted = model.fit(cov_type="HC3")

        return {
            "estimate": float(fitted.params[0]),
            "standard_error": float(fitted.bse[0]),
            "t_statistic": float(fitted.tvalues[0]),
            "p_value": float(fitted.pvalues[0]),
        }

    def multiple_testing_bh(
        self,
        p_values: Sequence[float] | np.ndarray,
        *,
        alpha: float = 0.05,
    ) -> dict[str, Any]:
        """Apply Benjamini-Hochberg false-discovery-rate correction.

        Parameters
        ----------
        p_values:
            Collection of raw p-values.
        alpha:
            Target false-discovery rate.

        Returns
        -------
        dict[str, Any]
            Rejected hypotheses and adjusted p-values.
        """
        if not 0 < alpha < 1:
            raise ModelValidationError(
                "alpha must lie strictly between zero and one."
            )

        values = self._as_1d_array(p_values)

        if np.any((values < 0) | (values > 1)):
            raise ModelValidationError(
                "p-values must lie in [0, 1]."
            )

        rejected, adjusted, _, _ = sms.multipletests(
            values,
            alpha=alpha,
            method="fdr_bh",
        )

        return {
            "rejected": np.asarray(rejected, dtype=bool),
            "adjusted_p_values": np.asarray(
                adjusted,
                dtype=float,
            ),
            "alpha": alpha,
        }

    @staticmethod
    def _as_1d_array(
        values: Sequence[float] | np.ndarray,
    ) -> np.ndarray:
        """Convert observations to a validated one-dimensional array."""
        try:
            data = np.asarray(values, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ModelValidationError(
                "Values must be numeric."
            ) from exc

        if data.ndim != 1:
            raise ModelValidationError(
                "Observations must be one-dimensional."
            )

        if data.size == 0:
            raise ModelValidationError(
                "Observations cannot be empty."
            )

        if np.any(~np.isfinite(data)):
            raise ModelValidationError(
                "Observations must be finite."
            )

        return data

    @staticmethod
    def _validate_same_length(
        left: np.ndarray,
        right: np.ndarray,
    ) -> None:
        """Validate paired observation lengths."""
        if left.size != right.size:
            raise ModelValidationError(
                "Paired observations must have the same length."
            )

    @staticmethod
    def _validate_confidence_level(
        confidence_level: float,
    ) -> None:
        """Validate a confidence level."""
        if not 0 < confidence_level < 1:
            raise ModelValidationError(
                "confidence_level must lie strictly between zero and one."
            )
