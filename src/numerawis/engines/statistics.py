"""Statistical backend adapter for Numerawis.

This module provides a stable interface over Python's standard statistical
operations, SciPy's statistical distributions/tests, and statsmodels'
inference-oriented models.

The adapter intentionally exposes statistical concepts rather than exposing
the underlying libraries directly to higher-level Numerawis components.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from numerawis.models.errors import ModelValidationError


class StatisticsEngine:
    """Backend adapter for statistical computation.

    The engine exposes statistical operations through stable methods while
    keeping ``statsmodels`` and SciPy implementation details inside the
    engine layer.

    Notes
    -----
    ``statsmodels`` is used for model-based inference, while SciPy provides
    distributional and classical statistical procedures. Results are normalized
    into dictionaries suitable for serialization by higher Numerawis layers.
    """

    name = "statistics"

    # ------------------------------------------------------------------
    # Descriptive statistics
    # ------------------------------------------------------------------

    def describe(
        self,
        data: Sequence[float] | np.ndarray,
        *,
        ddof: int = 1,
        quantiles: Sequence[float] = (0.25, 0.5, 0.75),
    ) -> dict[str, Any]:
        """Compute descriptive statistics for a one-dimensional sample.

        Parameters
        ----------
        data:
            Numeric observations.
        ddof:
            Delta degrees of freedom used for variance and standard
            deviation.
        quantiles:
            Quantile probabilities in the closed interval ``[0, 1]``.

        Returns
        -------
        dict[str, Any]
            Descriptive statistics including count, mean, variance,
            standard deviation, minimum, maximum, median, skewness,
            kurtosis, and requested quantiles.

        Raises
        ------
        ModelValidationError
            If the sample or parameters are invalid.
        """
        values = self._as_1d_array(data)

        if ddof < 0 or ddof >= values.size:
            raise ModelValidationError(
                "ddof must satisfy 0 <= ddof < number of observations."
            )

        normalized_quantiles = self._validate_quantiles(
            quantiles
        )

        variance = float(
            np.var(
                values,
                ddof=ddof,
            )
        )

        standard_deviation = float(
            np.std(
                values,
                ddof=ddof,
            )
        )

        return {
            "count": int(values.size),
            "mean": float(np.mean(values)),
            "variance": variance,
            "standard_deviation": standard_deviation,
            "minimum": float(np.min(values)),
            "maximum": float(np.max(values)),
            "median": float(np.median(values)),
            "skewness": float(stats.skew(values)),
            "kurtosis": float(
                stats.kurtosis(
                    values,
                    fisher=True,
                )
            ),
            "quantiles": {
                str(probability): float(
                    np.quantile(
                        values,
                        probability,
                    )
                )
                for probability in normalized_quantiles
            },
        }

    # ------------------------------------------------------------------
    # Correlation and covariance
    # ------------------------------------------------------------------

    def covariance(
        self,
        data: Sequence[Sequence[float]] | np.ndarray,
        *,
        ddof: int = 1,
    ) -> np.ndarray:
        """Compute the sample covariance matrix.

        Parameters
        ----------
        data:
            Two-dimensional observations. Rows represent observations and
            columns represent variables.
        ddof:
            Delta degrees of freedom.

        Returns
        -------
        numpy.ndarray
            Covariance matrix.
        """
        values = self._as_2d_array(data)

        if ddof < 0 or ddof >= values.shape[0]:
            raise ModelValidationError(
                "ddof must satisfy 0 <= ddof < number of observations."
            )

        return np.asarray(
            np.cov(
                values,
                rowvar=False,
                ddof=ddof,
            )
        )

    def correlation(
        self,
        data: Sequence[Sequence[float]] | np.ndarray,
    ) -> np.ndarray:
        """Compute the Pearson correlation matrix.

        Parameters
        ----------
        data:
            Two-dimensional observations with rows as observations.

        Returns
        -------
        numpy.ndarray
            Pearson correlation matrix.
        """
        values = self._as_2d_array(data)

        return np.asarray(
            np.corrcoef(
                values,
                rowvar=False,
            )
        )

    def pearson_correlation(
        self,
        x: Sequence[float] | np.ndarray,
        y: Sequence[float] | np.ndarray,
    ) -> dict[str, Any]:
        """Compute Pearson correlation and its significance test."""
        x_values, y_values = self._paired_samples(
            x,
            y,
        )

        result = stats.pearsonr(
            x_values,
            y_values,
        )

        return {
            "statistic": float(result.statistic),
            "p_value": float(result.pvalue),
            "confidence_interval": self._confidence_interval_from_result(
                result
            ),
            "method": "pearson",
            "n": int(x_values.size),
        }

    def spearman_correlation(
        self,
        x: Sequence[float] | np.ndarray,
        y: Sequence[float] | np.ndarray,
    ) -> dict[str, Any]:
        """Compute Spearman rank correlation and its significance test."""
        x_values, y_values = self._paired_samples(
            x,
            y,
        )

        result = stats.spearmanr(
            x_values,
            y_values,
        )

        return {
            "statistic": float(result.statistic),
            "p_value": float(result.pvalue),
            "method": "spearman",
            "n": int(x_values.size),
        }

    # ------------------------------------------------------------------
    # Probability distributions and normality
    # ------------------------------------------------------------------

    def normality_test(
        self,
        data: Sequence[float] | np.ndarray,
        *,
        method: str = "shapiro",
    ) -> dict[str, Any]:
        """Test whether observations are consistent with normality.

        Parameters
        ----------
        data:
            One-dimensional sample.
        method:
            ``"shapiro"``, ``"normaltest"``, or ``"jarque_bera"``.

        Returns
        -------
        dict[str, Any]
            Test statistic, p-value, and method metadata.
        """
        values = self._as_1d_array(data)

        normalized_method = method.strip().lower()

        if normalized_method == "shapiro":
            if values.size < 3:
                raise ModelValidationError(
                    "Shapiro-Wilk testing requires at least 3 observations."
                )

            statistic, p_value = stats.shapiro(values)

        elif normalized_method == "normaltest":
            if values.size < 8:
                raise ModelValidationError(
                    "D'Agostino normality testing requires at least "
                    "8 observations."
                )

            statistic, p_value = stats.normaltest(values)

        elif normalized_method in {
            "jarque_bera",
            "jarque-bera",
            "jb",
        }:
            statistic, p_value = stats.jarque_bera(values)

        else:
            raise ModelValidationError(
                "Unknown normality test. Supported methods are "
                "'shapiro', 'normaltest', and 'jarque_bera'."
            )

        return {
            "statistic": float(statistic),
            "p_value": float(p_value),
            "method": normalized_method,
            "n": int(values.size),
        }

    # ------------------------------------------------------------------
    # Hypothesis tests
    # ------------------------------------------------------------------

    def one_sample_ttest(
        self,
        data: Sequence[float] | np.ndarray,
        population_mean: float = 0.0,
        *,
        alternative: str = "two-sided",
    ) -> dict[str, Any]:
        """Perform a one-sample Student t-test."""
        values = self._as_1d_array(data)
        normalized_alternative = self._validate_alternative(
            alternative
        )

        result = stats.ttest_1samp(
            values,
            popmean=population_mean,
            alternative=normalized_alternative,
        )

        return {
            "statistic": float(result.statistic),
            "p_value": float(result.pvalue),
            "degrees_of_freedom": int(values.size - 1),
            "sample_mean": float(np.mean(values)),
            "population_mean": float(population_mean),
            "alternative": normalized_alternative,
            "method": "one_sample_t_test",
        }

    def independent_ttest(
        self,
        first: Sequence[float] | np.ndarray,
        second: Sequence[float] | np.ndarray,
        *,
        equal_var: bool = True,
        alternative: str = "two-sided",
    ) -> dict[str, Any]:
        """Perform an independent two-sample t-test."""
        first_values, second_values = self._paired_independent_samples(
            first,
            second,
        )

        normalized_alternative = self._validate_alternative(
            alternative
        )

        result = stats.ttest_ind(
            first_values,
            second_values,
            equal_var=equal_var,
            alternative=normalized_alternative,
        )

        if equal_var:
            degrees_of_freedom = (
                first_values.size
                + second_values.size
                - 2
            )
        else:
            degrees_of_freedom = self._welch_degrees_of_freedom(
                first_values,
                second_values,
            )

        return {
            "statistic": float(result.statistic),
            "p_value": float(result.pvalue),
            "degrees_of_freedom": float(degrees_of_freedom),
            "alternative": normalized_alternative,
            "equal_variance_assumption": equal_var,
            "method": (
                "independent_t_test"
                if equal_var
                else "welch_t_test"
            ),
        }

    def paired_ttest(
        self,
        first: Sequence[float] | np.ndarray,
        second: Sequence[float] | np.ndarray,
        *,
        alternative: str = "two-sided",
    ) -> dict[str, Any]:
        """Perform a paired Student t-test."""
        first_values, second_values = self._paired_samples(
            first,
            second,
        )

        normalized_alternative = self._validate_alternative(
            alternative
        )

        result = stats.ttest_rel(
            first_values,
            second_values,
            alternative=normalized_alternative,
        )

        return {
            "statistic": float(result.statistic),
            "p_value": float(result.pvalue),
            "degrees_of_freedom": int(first_values.size - 1),
            "mean_difference": float(
                np.mean(first_values - second_values)
            ),
            "alternative": normalized_alternative,
            "method": "paired_t_test",
        }

    def mann_whitney(
        self,
        first: Sequence[float] | np.ndarray,
        second: Sequence[float] | np.ndarray,
        *,
        alternative: str = "two-sided",
    ) -> dict[str, Any]:
        """Perform the Mann-Whitney U test."""
        first_values, second_values = self._paired_independent_samples(
            first,
            second,
        )

        normalized_alternative = self._validate_alternative(
            alternative
        )

        result = stats.mannwhitneyu(
            first_values,
            second_values,
            alternative=normalized_alternative,
        )

        return {
            "statistic": float(result.statistic),
            "p_value": float(result.pvalue),
            "alternative": normalized_alternative,
            "method": "mann_whitney_u",
        }

    def wilcoxon(
        self,
        first: Sequence[float] | np.ndarray,
        second: Sequence[float] | np.ndarray,
        *,
        alternative: str = "two-sided",
    ) -> dict[str, Any]:
        """Perform the Wilcoxon signed-rank test."""
        first_values, second_values = self._paired_samples(
            first,
            second,
        )

        normalized_alternative = self._validate_alternative(
            alternative
        )

        result = stats.wilcoxon(
            first_values,
            second_values,
            alternative=normalized_alternative,
        )

        return {
            "statistic": float(result.statistic),
            "p_value": float(result.pvalue),
            "alternative": normalized_alternative,
            "method": "wilcoxon_signed_rank",
        }

    def chi_square(
        self,
        observed: Sequence[float] | np.ndarray,
        expected: Sequence[float] | np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Perform a chi-square goodness-of-fit test."""
        observed_values = self._as_1d_array(
            observed,
        )

        if np.any(observed_values < 0):
            raise ModelValidationError(
                "Observed frequencies must be non-negative."
            )

        expected_values = (
            None
            if expected is None
            else self._as_1d_array(expected)
        )

        if expected_values is not None:
            if expected_values.shape != observed_values.shape:
                raise ModelValidationError(
                    "Observed and expected frequencies must have "
                    "the same shape."
                )

            if np.any(expected_values <= 0):
                raise ModelValidationError(
                    "Expected frequencies must be strictly positive."
                )

        statistic, p_value = stats.chisquare(
            observed_values,
            f_exp=expected_values,
        )

        return {
            "statistic": float(statistic),
            "p_value": float(p_value),
            "degrees_of_freedom": int(
                observed_values.size - 1
            ),
            "method": "chi_square_goodness_of_fit",
        }

    def fisher_exact(
        self,
        table: Sequence[Sequence[float]] | np.ndarray,
        *,
        alternative: str = "two-sided",
    ) -> dict[str, Any]:
        """Perform Fisher's exact test on a 2x2 contingency table."""
        values = np.asarray(
            table,
            dtype=float,
        )

        if values.shape != (2, 2):
            raise ModelValidationError(
                "Fisher's exact test requires a 2x2 table."
            )

        if np.any(values < 0):
            raise ModelValidationError(
                "Contingency-table counts must be non-negative."
            )

        if not np.all(
            np.equal(
                values,
                np.floor(values),
            )
        ):
            raise ModelValidationError(
                "Contingency-table counts must be integers."
            )

        normalized_alternative = self._validate_alternative(
            alternative
        )

        odds_ratio, p_value = stats.fisher_exact(
            values.astype(int),
            alternative=normalized_alternative,
        )

        return {
            "odds_ratio": float(odds_ratio),
            "p_value": float(p_value),
            "alternative": normalized_alternative,
            "method": "fisher_exact",
        }

    # ------------------------------------------------------------------
    # Regression
    # ------------------------------------------------------------------

    def linear_regression(
        self,
        x: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
        y: Sequence[float] | np.ndarray,
        *,
        add_intercept: bool = True,
        robust_covariance: str | None = None,
    ) -> dict[str, Any]:
        """Fit an ordinary least-squares linear regression model.

        Parameters
        ----------
        x:
            Predictor matrix or one-dimensional predictor.
        y:
            Response vector.
        add_intercept:
            Whether to add an intercept column.
        robust_covariance:
            Optional statsmodels covariance estimator, such as ``"HC1"``.

        Returns
        -------
        dict[str, Any]
            Regression coefficients, uncertainty estimates, fit statistics,
            and diagnostics.
        """
        predictors = self._as_design_matrix(
            x,
        )
        response = self._as_1d_array(
            y,
        )

        if predictors.shape[0] != response.size:
            raise ModelValidationError(
                "x and y must contain the same number of observations."
            )

        design = predictors

        if add_intercept:
            design = sm.add_constant(
                design,
                has_constant="add",
            )

        model = sm.OLS(
            response,
            design,
        )

        if robust_covariance is None:
            fitted = model.fit()
        else:
            fitted = model.fit(
                cov_type=robust_covariance,
            )

        parameter_names = self._parameter_names(
            predictors.shape[1],
            add_intercept,
        )

        return {
            "coefficients": {
                name: float(value)
                for name, value in zip(
                    parameter_names,
                    fitted.params, strict=False,
                )
            },
            "standard_errors": {
                name: float(value)
                for name, value in zip(
                    parameter_names,
                    fitted.bse, strict=False,
                )
            },
            "t_statistics": {
                name: float(value)
                for name, value in zip(
                    parameter_names,
                    fitted.tvalues, strict=False,
                )
            },
            "p_values": {
                name: float(value)
                for name, value in zip(
                    parameter_names,
                    fitted.pvalues, strict=False,
                )
            },
            "confidence_intervals": {
                name: [
                    float(bound)
                    for bound in interval
                ]
                for name, interval in zip(
                    parameter_names,
                    fitted.conf_int(), strict=False,
                )
            },
            "r_squared": float(fitted.rsquared),
            "adjusted_r_squared": float(
                fitted.rsquared_adj
            ),
            "aic": float(fitted.aic),
            "bic": float(fitted.bic),
            "f_statistic": float(fitted.fvalue),
            "f_p_value": float(fitted.f_pvalue),
            "residual_sum_of_squares": float(
                np.sum(
                    np.square(
                        fitted.resid
                    )
                )
            ),
            "n_observations": int(
                fitted.nobs
            ),
            "degrees_of_freedom_residual": float(
                fitted.df_resid
            ),
            "covariance_type": fitted.cov_type,
            "method": "ordinary_least_squares",
        }

    def robust_regression(
        self,
        x: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
        y: Sequence[float] | np.ndarray,
        *,
        add_intercept: bool = True,
        norm: str = "huber",
    ) -> dict[str, Any]:
        """Fit a robust linear regression model (M-estimation).

        Uses statsmodels ``RLM`` which is less sensitive to outliers
        than ordinary least squares.

        Parameters
        ----------
        x:
            Predictor matrix or one-dimensional predictor.
        y:
            Response vector.
        add_intercept:
            Whether to add an intercept column.
        norm:
            Robust norm: ``"huber"`` (Huber's T, default),
            ``"least_squares"``, ``"hampel"``, ``"andrew_wave"``,
            ``"ramsay_e"`` (Ramsay's Ea), or ``"tukey"`` (Tukey's
            biweight).

        Returns
        -------
        dict[str, Any]
            Robust regression coefficients, standard errors, t/p values,
            confidence intervals, residual scale, and iteration count.
            Note that R-squared and likelihood-based criteria are not
            defined for M-estimators and are therefore not reported.
        """
        supported_norms = {
            "huber": sm.robust.norms.HuberT(),
            "least_squares": sm.robust.norms.LeastSquares(),
            "hampel": sm.robust.norms.Hampel(),
            "andrew_wave": sm.robust.norms.AndrewWave(),
            "ramsay_e": sm.robust.norms.RamsayE(),
            "tukey": sm.robust.norms.TukeyBiweight(),
        }
        key = str(norm).lower().strip()
        if key not in supported_norms:
            raise ModelValidationError(
                f"Unknown robust norm: {norm!r}. Choose from "
                f"{sorted(supported_norms)}."
            )

        predictors = self._as_design_matrix(
            x,
        )
        response = self._as_1d_array(
            y,
        )

        if predictors.shape[0] != response.size:
            raise ModelValidationError(
                "x and y must contain the same number of observations."
            )

        design = (
            sm.add_constant(
                predictors,
                has_constant="add",
            )
            if add_intercept
            else predictors
        )

        fitted = sm.RLM(
            response,
            design,
            M=supported_norms[key],
        ).fit()

        parameter_names = self._parameter_names(
            predictors.shape[1],
            add_intercept,
        )

        return {
            "coefficients": {
                name: float(value)
                for name, value in zip(
                    parameter_names,
                    fitted.params, strict=False,
                )
            },
            "standard_errors": {
                name: float(value)
                for name, value in zip(
                    parameter_names,
                    fitted.bse, strict=False,
                )
            },
            "t_statistics": {
                name: float(value)
                for name, value in zip(
                    parameter_names,
                    fitted.tvalues, strict=False,
                )
            },
            "p_values": {
                name: float(value)
                for name, value in zip(
                    parameter_names,
                    fitted.pvalues, strict=False,
                )
            },
            "confidence_intervals": {
                name: [
                    float(bound)
                    for bound in interval
                ]
                for name, interval in zip(
                    parameter_names,
                    fitted.conf_int(), strict=False,
                )
            },
            "residual_scale": float(fitted.scale),
            "n_observations": int(fitted.nobs),
            "degrees_of_freedom_residual": float(
                fitted.df_resid
            ),
            "iterations": int(
                fitted.fit_history.get("iteration", 0)
            ),
            "norm": key,
            "method": "statsmodels.RLM",
        }

    def regression_summary(
        self,
        x: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
        y: Sequence[float] | np.ndarray,
        *,
        add_intercept: bool = True,
    ) -> str:
        """Return the native textual OLS summary.

        This method exists primarily for diagnostic and human-readable
        reporting. Structured results should generally use
        :meth:`linear_regression`.
        """
        predictors = self._as_design_matrix(
            x,
        )
        response = self._as_1d_array(
            y,
        )

        if predictors.shape[0] != response.size:
            raise ModelValidationError(
                "x and y must contain the same number of observations."
            )

        design = (
            sm.add_constant(
                predictors,
                has_constant="add",
            )
            if add_intercept
            else predictors
        )

        fitted = sm.OLS(
            response,
            design,
        ).fit()

        return fitted.summary().as_text()

    def formula_regression(
        self,
        formula: str,
        data: Mapping[str, Sequence[Any]],
    ) -> dict[str, Any]:
        """Fit an OLS model from a statsmodels formula.

        Parameters
        ----------
        formula:
            Patsy-compatible regression formula.
        data:
            Mapping of column names to observations.

        Returns
        -------
        dict[str, Any]
            Structured regression output.
        """
        if not isinstance(formula, str) or not formula.strip():
            raise ModelValidationError(
                "formula must be a non-empty string."
            )

        dataframe = self._as_dataframe(
            data,
        )

        fitted = smf.ols(
            formula=formula,
            data=dataframe,
        ).fit()

        return {
            "coefficients": {
                str(name): float(value)
                for name, value in fitted.params.items()
            },
            "standard_errors": {
                str(name): float(value)
                for name, value in fitted.bse.items()
            },
            "t_statistics": {
                str(name): float(value)
                for name, value in fitted.tvalues.items()
            },
            "p_values": {
                str(name): float(value)
                for name, value in fitted.pvalues.items()
            },
            "confidence_intervals": {
                str(name): [
                    float(bound)
                    for bound in interval
                ]
                for name, interval in fitted.conf_int().iterrows()
            },
            "r_squared": float(fitted.rsquared),
            "adjusted_r_squared": float(
                fitted.rsquared_adj
            ),
            "aic": float(fitted.aic),
            "bic": float(fitted.bic),
            "f_statistic": float(fitted.fvalue),
            "f_p_value": float(fitted.f_pvalue),
            "n_observations": int(fitted.nobs),
            "degrees_of_freedom_residual": float(
                fitted.df_resid
            ),
            "method": "formula_ordinary_least_squares",
            "formula": formula,
        }

    # ------------------------------------------------------------------
    # ANOVA
    # ------------------------------------------------------------------

    def one_way_anova(
        self,
        *groups: Sequence[float] | np.ndarray,
    ) -> dict[str, Any]:
        """Perform a one-way ANOVA across independent groups."""
        if len(groups) < 2:
            raise ModelValidationError(
                "At least two groups are required for ANOVA."
            )

        values = [
            self._as_1d_array(group)
            for group in groups
        ]

        if any(group.size < 2 for group in values):
            raise ModelValidationError(
                "Each ANOVA group must contain at least two observations."
            )

        statistic, p_value = stats.f_oneway(
            *values,
        )

        total_observations = sum(
            group.size
            for group in values
        )

        between_df = len(values) - 1
        within_df = total_observations - len(values)

        return {
            "statistic": float(statistic),
            "p_value": float(p_value),
            "between_group_degrees_of_freedom": int(
                between_df
            ),
            "within_group_degrees_of_freedom": int(
                within_df
            ),
            "number_of_groups": len(values),
            "total_observations": int(total_observations),
            "method": "one_way_anova",
        }

    # ------------------------------------------------------------------
    # Confidence intervals
    # ------------------------------------------------------------------

    def mean_confidence_interval(
        self,
        data: Sequence[float] | np.ndarray,
        *,
        confidence: float = 0.95,
    ) -> dict[str, Any]:
        """Compute a Student-t confidence interval for a population mean."""
        values = self._as_1d_array(data)

        if not 0.0 < confidence < 1.0:
            raise ModelValidationError(
                "confidence must lie strictly between 0 and 1."
            )

        if values.size < 2:
            raise ModelValidationError(
                "At least two observations are required."
            )

        mean = float(np.mean(values))
        standard_error = float(
            stats.sem(values)
        )

        interval = stats.t.interval(
            confidence,
            df=values.size - 1,
            loc=mean,
            scale=standard_error,
        )

        return {
            "mean": mean,
            "standard_error": standard_error,
            "confidence_level": confidence,
            "lower": float(interval[0]),
            "upper": float(interval[1]),
            "degrees_of_freedom": int(values.size - 1),
            "method": "student_t_mean_interval",
        }

    # ------------------------------------------------------------------
    # Effect sizes
    # ------------------------------------------------------------------

    def cohens_d(
        self,
        first: Sequence[float] | np.ndarray,
        second: Sequence[float] | np.ndarray,
        *,
        paired: bool = False,
    ) -> dict[str, Any]:
        """Compute Cohen's d effect size.

        For independent samples, the pooled standard deviation is used.
        For paired samples, the standardized mean difference is computed
        from within-pair differences.
        """
        first_values, second_values = self._paired_samples(
            first,
            second,
        )

        if paired:
            differences = first_values - second_values
            mean_difference = float(
                np.mean(differences)
            )
            standard_deviation = float(
                np.std(
                    differences,
                    ddof=1,
                )
            )

            if standard_deviation == 0.0:
                effect = (
                    0.0
                    if mean_difference == 0.0
                    else float(np.sign(mean_difference) * np.inf)
                )
            else:
                effect = (
                    mean_difference
                    / standard_deviation
                )

            return {
                "cohens_d": float(effect),
                "paired": True,
                "mean_difference": mean_difference,
                "method": "paired_cohens_d",
            }

        n_first = first_values.size
        n_second = second_values.size

        variance_first = np.var(
            first_values,
            ddof=1,
        )
        variance_second = np.var(
            second_values,
            ddof=1,
        )

        pooled_variance = (
            (
                (n_first - 1) * variance_first
                + (n_second - 1) * variance_second
            )
            / (
                n_first
                + n_second
                - 2
            )
        )

        pooled_standard_deviation = float(
            np.sqrt(
                pooled_variance
            )
        )

        mean_difference = float(
            np.mean(first_values)
            - np.mean(second_values)
        )

        if pooled_standard_deviation == 0.0:
            effect = (
                0.0
                if mean_difference == 0.0
                else float(np.sign(mean_difference) * np.inf)
            )
        else:
            effect = (
                mean_difference
                / pooled_standard_deviation
            )

        return {
            "cohens_d": float(effect),
            "paired": False,
            "mean_difference": mean_difference,
            "pooled_standard_deviation": pooled_standard_deviation,
            "method": "independent_cohens_d",
        }

    # ------------------------------------------------------------------
    # Time-series diagnostics
    # ------------------------------------------------------------------

    def durbin_watson(
        self,
        residuals: Sequence[float] | np.ndarray,
    ) -> float:
        """Compute the Durbin-Watson statistic.

        The statistic is

        $$DW =
        \\frac{\\sum_{t=2}^{n}(e_t-e_{t-1})^2}
        {\\sum_{t=1}^{n}e_t^2}.$$
        """
        values = self._as_1d_array(
            residuals,
        )

        if values.size < 2:
            raise ModelValidationError(
                "At least two residuals are required."
            )

        denominator = float(
            np.sum(
                np.square(values)
            )
        )

        if denominator == 0.0:
            return 0.0

        numerator = float(
            np.sum(
                np.square(
                    np.diff(values)
                )
            )
        )

        return numerator / denominator

    def jarque_bera(
        self,
        residuals: Sequence[float] | np.ndarray,
    ) -> dict[str, Any]:
        """Compute the Jarque-Bera normality diagnostic."""
        values = self._as_1d_array(
            residuals,
        )

        result = stats.jarque_bera(
            values,
        )

        return {
            "statistic": float(result.statistic),
            "p_value": float(result.pvalue),
            "method": "jarque_bera",
            "n": int(values.size),
        }

    # ------------------------------------------------------------------
    # Internal validation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _as_1d_array(
        values: Sequence[float] | np.ndarray,
    ) -> np.ndarray:
        """Convert input to a validated one-dimensional float array."""
        try:
            array = np.asarray(
                values,
                dtype=float,
            )
        except (TypeError, ValueError) as exc:
            raise ModelValidationError(
                "Data must be numeric."
            ) from exc

        if array.ndim != 1:
            raise ModelValidationError(
                "Expected one-dimensional numeric data."
            )

        if array.size == 0:
            raise ModelValidationError(
                "Data cannot be empty."
            )

        if not np.all(
            np.isfinite(array)
        ):
            raise ModelValidationError(
                "Data must contain only finite values."
            )

        return array

    @staticmethod
    def _as_2d_array(
        values: Sequence[Sequence[float]] | np.ndarray,
    ) -> np.ndarray:
        """Convert input to a validated two-dimensional array."""
        try:
            array = np.asarray(
                values,
                dtype=float,
            )
        except (TypeError, ValueError) as exc:
            raise ModelValidationError(
                "Data must be numeric."
            ) from exc

        if array.ndim != 2:
            raise ModelValidationError(
                "Expected two-dimensional numeric data."
            )

        if array.shape[0] < 2:
            raise ModelValidationError(
                "At least two observations are required."
            )

        if array.shape[1] < 1:
            raise ModelValidationError(
                "At least one variable is required."
            )

        if not np.all(
            np.isfinite(array)
        ):
            raise ModelValidationError(
                "Data must contain only finite values."
            )

        return array

    @staticmethod
    def _as_design_matrix(
        values: Sequence[float]
        | Sequence[Sequence[float]]
        | np.ndarray,
    ) -> np.ndarray:
        """Convert predictor data into a two-dimensional design matrix."""
        try:
            array = np.asarray(
                values,
                dtype=float,
            )
        except (TypeError, ValueError) as exc:
            raise ModelValidationError(
                "Predictors must be numeric."
            ) from exc

        if array.ndim == 1:
            array = array.reshape(-1, 1)

        if array.ndim != 2:
            raise ModelValidationError(
                "Predictors must be one- or two-dimensional."
            )

        if array.shape[0] < 2:
            raise ModelValidationError(
                "At least two observations are required."
            )

        if array.shape[1] < 1:
            raise ModelValidationError(
                "At least one predictor is required."
            )

        if not np.all(
            np.isfinite(array)
        ):
            raise ModelValidationError(
                "Predictors must contain only finite values."
            )

        return array

    @staticmethod
    def _as_dataframe(
        data: Mapping[str, Sequence[Any]],
    ):
        """Convert mapping data into a pandas DataFrame.

        Pandas is imported lazily because formula-based regression is the
        only operation in this engine that requires it directly.
        """
        if not isinstance(data, Mapping):
            raise ModelValidationError(
                "data must be a mapping of column names to observations."
            )

        if not data:
            raise ModelValidationError(
                "data cannot be empty."
            )

        try:
            import pandas as pd
        except ImportError as exc:
            raise ModelValidationError(
                "Formula regression requires pandas, which is not installed."
            ) from exc

        try:
            dataframe = pd.DataFrame(data)
        except (TypeError, ValueError) as exc:
            raise ModelValidationError(
                "Unable to construct a data frame from supplied data."
            ) from exc

        if dataframe.empty:
            raise ModelValidationError(
                "data cannot produce an empty data frame."
            )

        return dataframe

    @staticmethod
    def _paired_samples(
        first: Sequence[float] | np.ndarray,
        second: Sequence[float] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Validate two samples with identical lengths."""
        first_values = StatisticsEngine._as_1d_array(
            first,
        )
        second_values = StatisticsEngine._as_1d_array(
            second,
        )

        if first_values.size != second_values.size:
            raise ModelValidationError(
                "Paired samples must have the same number of observations."
            )

        return first_values, second_values

    @staticmethod
    def _paired_independent_samples(
        first: Sequence[float] | np.ndarray,
        second: Sequence[float] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Validate two independent samples."""
        first_values = StatisticsEngine._as_1d_array(
            first,
        )
        second_values = StatisticsEngine._as_1d_array(
            second,
        )

        if first_values.size < 2 or second_values.size < 2:
            raise ModelValidationError(
                "Each sample must contain at least two observations."
            )

        return first_values, second_values

    @staticmethod
    def _validate_quantiles(
        quantiles: Sequence[float],
    ) -> tuple[float, ...]:
        """Validate quantile probabilities."""
        try:
            values = tuple(
                float(value)
                for value in quantiles
            )
        except (TypeError, ValueError) as exc:
            raise ModelValidationError(
                "Quantiles must be numeric."
            ) from exc

        if not values:
            raise ModelValidationError(
                "At least one quantile is required."
            )

        if any(
            not 0.0 <= value <= 1.0
            for value in values
        ):
            raise ModelValidationError(
                "Quantiles must lie in the interval [0, 1]."
            )

        return values

    @staticmethod
    def _validate_alternative(
        alternative: str,
    ) -> str:
        """Validate a hypothesis-test alternative."""
        if not isinstance(alternative, str):
            raise ModelValidationError(
                "alternative must be a string."
            )

        normalized = alternative.strip().lower()

        if normalized not in {
            "two-sided",
            "less",
            "greater",
        }:
            raise ModelValidationError(
                "alternative must be 'two-sided', 'less', or 'greater'."
            )

        return normalized

    @staticmethod
    def _parameter_names(
        predictor_count: int,
        add_intercept: bool,
    ) -> list[str]:
        """Generate stable parameter names."""
        names = []

        if add_intercept:
            names.append("intercept")

        names.extend(
            f"x{index + 1}"
            for index in range(
                predictor_count
            )
        )

        return names

    @staticmethod
    def _welch_degrees_of_freedom(
        first: np.ndarray,
        second: np.ndarray,
    ) -> float:
        """Compute Welch-Satterthwaite degrees of freedom."""
        variance_first = np.var(
            first,
            ddof=1,
        )
        variance_second = np.var(
            second,
            ddof=1,
        )

        n_first = first.size
        n_second = second.size

        numerator = (
            variance_first / n_first
            + variance_second / n_second
        ) ** 2

        denominator = (
            (
                variance_first / n_first
            ) ** 2
            / (n_first - 1)
        ) + (
            (
                variance_second / n_second
            ) ** 2
            / (n_second - 1)
        )

        if denominator == 0.0:
            return float("inf")

        return float(
            numerator / denominator
        )

    @staticmethod
    def _confidence_interval_from_result(
        result: Any,
    ) -> list[float] | None:
        """Extract a confidence interval when supported by a result."""
        confidence_interval = getattr(
            result,
            "confidence_interval",
            None,
        )

        if confidence_interval is None:
            return None

        try:
            interval = confidence_interval()
        except (AttributeError, TypeError):
            return None

        return [
            float(interval.low),
            float(interval.high),
        ]


__all__ = [
    "StatisticsEngine",
]
