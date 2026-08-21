"""High-level statistical operations for Numerawis."""

from __future__ import annotations

import warnings as _warnings
from collections.abc import Sequence
from typing import Any

import numpy as np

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

    def paired_t_test(
        self,
        before: Sequence[float],
        after: Sequence[float],
    ) -> dict[str, Any]:
        """Perform a paired-sample t-test.

        Tests whether the mean difference between paired observations is
        significantly different from zero.
        """
        import numpy as np
        import scipy.stats

        before_arr = np.asarray(before, dtype=float)
        after_arr = np.asarray(after, dtype=float)
        if before_arr.size != after_arr.size:
            raise ModelValidationError(
                "before and after must have the same length."
            )
        if before_arr.size < 2:
            raise ModelValidationError(
                "Need at least 2 paired observations."
            )

        differences = after_arr - before_arr
        n = len(differences)
        mean_diff = float(np.mean(differences))
        std_diff = float(np.std(differences, ddof=1))
        se = std_diff / np.sqrt(n)
        t_stat = mean_diff / se if se > 0 else 0.0
        df = n - 1
        p_value = float(2 * scipy.stats.t.sf(abs(t_stat), df))

        return self._result(
            result={
                "t_statistic": t_stat,
                "p_value": p_value,
                "degrees_of_freedom": df,
                "mean_difference": mean_diff,
                "std_difference": std_diff,
                "standard_error": se,
                "n": n,
                "significant_at_0.05": p_value < 0.05,
            },
            method="scipy.stats.ttest_rel",
            assumptions=[
                "The differences between paired observations are approximately normally distributed.",
                "The pairs are dependent (matched/paired data).",
                "The test is two-sided.",
            ],
            verification={"numerical": True},
        )

    def anova(
        self,
        groups: list[Sequence[float]],
    ) -> dict[str, Any]:
        """Perform one-way ANOVA to compare means across multiple groups.

        Tests whether the means of two or more independent groups are equal.
        """
        import scipy.stats

        if len(groups) < 2:
            raise ModelValidationError(
                "ANOVA requires at least 2 groups."
            )
        for i, g in enumerate(groups):
            if len(g) < 1:
                raise ModelValidationError(
                    f"Group {i} is empty."
                )

        f_stat, p_value = scipy.stats.f_oneway(*groups)

        k = len(groups)
        n_total = sum(len(g) for g in groups)
        group_means = [float(np.mean(g)) for g in groups]
        overall_mean = float(np.mean([v for g in groups for v in g]))

        ss_between = sum(
            len(g) * (float(np.mean(g)) - overall_mean) ** 2
            for g in groups
        )
        ss_within = sum(
            sum((x - float(np.mean(g))) ** 2 for x in g)
            for g in groups
        )
        df_between = k - 1
        df_within = n_total - k

        return self._result(
            result={
                "f_statistic": float(f_stat),
                "p_value": float(p_value),
                "df_between": df_between,
                "df_within": df_within,
                "ss_between": float(ss_between),
                "ss_within": float(ss_within),
                "n_groups": k,
                "n_total": n_total,
                "group_means": group_means,
                "significant_at_0.05": float(p_value) < 0.05,
            },
            method="scipy.stats.f_oneway",
            assumptions=[
                "Observations within each group are independent.",
                "Groups are independent of each other.",
                "Data is approximately normally distributed within each group.",
                "Groups have approximately equal variances (homoscedasticity).",
            ],
            verification={"numerical": True},
        )

    def chi_square_test(
        self,
        observed: Sequence[float],
        expected: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Perform a chi-squared goodness-of-fit test.

        If expected frequencies are not provided, tests for uniform
        distribution across categories.
        """
        import numpy as np
        import scipy.stats

        observed_arr = np.asarray(observed, dtype=float)
        n_categories = len(observed_arr)
        n_total = float(observed_arr.sum())

        if expected is None:
            expected_arr = np.full(n_categories, n_total / n_categories)
        else:
            expected_arr = np.asarray(expected, dtype=float)

        if len(expected_arr) != n_categories:
            raise ModelValidationError(
                "observed and expected must have the same length."
            )

        zero_expected = expected_arr == 0
        if zero_expected.any():
            raise ModelValidationError(
                "Expected frequencies must be nonzero."
            )

        chi2_stat = float(np.sum((observed_arr - expected_arr) ** 2 / expected_arr))
        df = n_categories - 1
        p_value = float(scipy.stats.chi2.sf(chi2_stat, df))

        return self._result(
            result={
                "chi2_statistic": chi2_stat,
                "p_value": p_value,
                "degrees_of_freedom": df,
                "n_categories": n_categories,
                "n_total": n_total,
                "observed": observed_arr.tolist(),
                "expected": expected_arr.tolist(),
                "residuals": ((observed_arr - expected_arr) / np.sqrt(expected_arr)).tolist(),
                "significant_at_0.05": p_value < 0.05,
            },
            method="scipy.stats.chisquare",
            assumptions=[
                "Expected frequency in each category should be at least 5.",
                "Observations are independent.",
                "Categories are mutually exclusive.",
            ],
            verification={"numerical": True},
        )

    def correlation_test(
        self,
        x: Sequence[float],
        y: Sequence[float],
        *,
        method: str = "pearson",
    ) -> dict[str, Any]:
        """Perform a correlation hypothesis test.

        Tests whether the correlation between x and y is significantly
        different from zero.
        """
        import scipy.stats

        x_arr = list(x)
        y_arr = list(y)
        if len(x_arr) != len(y_arr):
            raise ModelValidationError("x and y must have the same length.")
        if len(x_arr) < 3:
            raise ModelValidationError(
                "Need at least 3 observations for a correlation test."
            )

        if method == "pearson":
            corr, p_value = scipy.stats.pearsonr(x_arr, y_arr)
            test_name = "Pearson"
        elif method == "spearman":
            corr, p_value = scipy.stats.spearmanr(x_arr, y_arr)
            test_name = "Spearman"
        elif method == "kendall":
            corr, p_value = scipy.stats.kendalltau(x_arr, y_arr)
            test_name = "Kendall"
        else:
            raise ModelValidationError(
                f"Unknown correlation method: {method!r}. "
                "Choose 'pearson', 'spearman', or 'kendall'."
            )

        n = len(x_arr)
        return self._result(
            result={
                "correlation": float(corr),
                "p_value": float(p_value),
                "method": test_name,
                "n": n,
                "significant_at_0.05": float(p_value) < 0.05,
            },
            method=f"scipy.stats.{test_name.lower()}r",
            assumptions=[
                f"The {test_name} correlation tests for monotonic/linear association.",
                "The test is two-sided.",
                "p < 0.05 suggests the correlation is significantly different from zero.",
            ],
            verification={"numerical": True},
        )

    # ------------------------------------------------------------------
    # Non-parametric tests
    # ------------------------------------------------------------------

    def mann_whitney(
        self,
        first: Sequence[float],
        second: Sequence[float],
        *,
        alternative: str = "two-sided",
    ) -> dict[str, Any]:
        """Perform a Mann-Whitney U test (non-parametric two-sample test).

        Tests whether two independent samples come from the same distribution
        without assuming normality.
        """
        import scipy.stats

        a = np.asarray(list(first), dtype=float)
        b = np.asarray(list(second), dtype=float)
        if len(a) < 1 or len(b) < 1:
            raise ModelValidationError(
                "Both samples must be non-empty."
            )
        stat, p = scipy.stats.mannwhitneyu(
            a, b, alternative=alternative
        )
        return self._result(
            result={
                "statistic": float(stat),
                "p_value": float(p),
                "n_first": len(a),
                "n_second": len(b),
                "alternative": alternative,
                "significant_005": float(p) < 0.05,
                "significant_001": float(p) < 0.01,
            },
            method="scipy.stats.mannwhitneyu",
            assumptions=[
                "Non-parametric test; does not assume normality.",
                "Tests whether the two samples are drawn from the same distribution.",
                f"Alternative hypothesis: {alternative}.",
            ],
            verification={"numerical": True},
        )

    def wilcoxon(
        self,
        first: Sequence[float],
        second: Sequence[float],
        *,
        alternative: str = "two-sided",
    ) -> dict[str, Any]:
        """Perform a Wilcoxon signed-rank test (non-parametric paired test).

        Tests whether the median difference between paired samples is zero,
        without assuming normality of differences.
        """
        import scipy.stats

        a = np.asarray(list(first), dtype=float)
        b = np.asarray(list(second), dtype=float)
        if len(a) != len(b):
            raise ModelValidationError(
                "Both samples must have equal length for paired test."
            )
        if len(a) < 1:
            raise ModelValidationError(
                "Samples must be non-empty."
            )
        stat, p = scipy.stats.wilcoxon(a, b, alternative=alternative)
        return self._result(
            result={
                "statistic": float(stat),
                "p_value": float(p),
                "n_pairs": len(a),
                "alternative": alternative,
                "significant_005": float(p) < 0.05,
                "significant_001": float(p) < 0.01,
            },
            method="scipy.stats.wilcoxon",
            assumptions=[
                "Non-parametric paired test; does not assume normality.",
                "Tests whether the median of differences is zero.",
                f"Alternative hypothesis: {alternative}.",
            ],
            verification={"numerical": True},
        )

    def fisher_exact_test(
        self,
        contingency_table: list[list[int]],
    ) -> dict[str, Any]:
        """Perform Fisher's exact test on a 2x2 contingency table.

        Tests the null hypothesis of independence between rows and columns.
        """
        import scipy.stats

        table = np.asarray(contingency_table, dtype=int)
        if table.shape != (2, 2):
            raise ModelValidationError(
                "Fisher's exact test requires a 2x2 contingency table."
            )
        odds_ratio, p = scipy.stats.fisher_exact(table)
        return self._result(
            result={
                "odds_ratio": float(odds_ratio),
                "p_value": float(p),
                "contingency_table": table.tolist(),
                "significant_005": float(p) < 0.05,
                "significant_001": float(p) < 0.01,
            },
            method="scipy.stats.fisher_exact",
            assumptions=[
                "Exact test for 2x2 contingency tables.",
                "Tests independence of rows and columns.",
            ],
            verification={"numerical": True},
        )

    def cohens_d(
        self,
        first: Sequence[float],
        second: Sequence[float],
    ) -> dict[str, Any]:
        """Compute Cohen's d effect size for two independent samples.

        Measures the standardized difference between two group means.
        """
        a = np.asarray(list(first), dtype=float)
        b = np.asarray(list(second), dtype=float)
        if len(a) < 2 or len(b) < 2:
            raise ModelValidationError(
                "Both samples must have at least 2 observations."
            )
        n1, n2 = len(a), len(b)
        var1, var2 = np.var(a, ddof=1), np.var(b, ddof=1)
        pooled_std = np.sqrt(
            ((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2)
        )
        if pooled_std == 0:
            d = 0.0
        else:
            d = float((np.mean(a) - np.mean(b)) / pooled_std)
        abs_d = abs(d)
        if abs_d < 0.2:
            magnitude = "negligible"
        elif abs_d < 0.5:
            magnitude = "small"
        elif abs_d < 0.8:
            magnitude = "medium"
        else:
            magnitude = "large"
        return self._result(
            result={
                "cohens_d": d,
                "magnitude": magnitude,
                "mean_first": float(np.mean(a)),
                "mean_second": float(np.mean(b)),
                "pooled_std": float(pooled_std),
                "n_first": n1,
                "n_second": n2,
            },
            method="Cohen's d (pooled standard deviation)",
            assumptions=[
                "Effect size measure for difference between two group means.",
                "Interpretation: |d|<0.2 negligible, <0.5 small, <0.8 medium, >=0.8 large.",
            ],
            verification={"numerical": True},
        )

    def durbin_watson(
        self,
        residuals: Sequence[float],
    ) -> dict[str, Any]:
        """Compute the Durbin-Watson statistic for autocorrelation.

        Tests for first-order autocorrelation in regression residuals.
        Statistic ranges from 0 to 4; values near 2 indicate no autocorrelation.
        """
        r = np.asarray(list(residuals), dtype=float)
        if len(r) < 2:
            raise ModelValidationError(
                "Need at least 2 residuals for Durbin-Watson test."
            )
        diff = np.diff(r)
        dw = float(np.sum(diff**2) / np.sum(r**2))
        if dw < 1.5:
            interpretation = "positive autocorrelation"
        elif dw > 2.5:
            interpretation = "negative autocorrelation"
        else:
            interpretation = "no significant autocorrelation"
        return self._result(
            result={
                "durbin_watson": dw,
                "interpretation": interpretation,
                "n_residuals": len(r),
            },
            method="Durbin-Watson statistic",
            assumptions=[
                "Tests for first-order autocorrelation in residuals.",
                "DW ≈ 2: no autocorrelation; DW < 1.5: positive; DW > 2.5: negative.",
            ],
            verification={"numerical": True},
        )

    def regression_diagnostics(
        self,
        x: Sequence[float] | Sequence[Sequence[float]],
        y: Sequence[float],
        *,
        add_intercept: bool = True,
    ) -> dict[str, Any]:
        """Compute comprehensive regression diagnostics.

        Returns coefficients, standard errors, confidence intervals, p-values,
        R-squared, adjusted R-squared, residual diagnostics, and
        multicollinearity indicators.
        """
        import statsmodels.api as sm

        y_arr = np.asarray(list(y), dtype=float)
        x_raw = list(x)
        if len(x_raw) == 0:
            raise ModelValidationError("x must not be empty.")
        if isinstance(x_raw[0], (list, tuple, np.ndarray)):
            X_arr = np.asarray(x_raw, dtype=float)
        else:
            X_arr = np.asarray(x_raw, dtype=float).reshape(-1, 1)

        if add_intercept:
            X = sm.add_constant(X_arr)
        else:
            X = X_arr

        if len(y_arr) != X.shape[0]:
            raise ModelValidationError(
                "x and y must have the same number of observations."
            )
        if X.shape[0] <= X.shape[1]:
            raise ModelValidationError(
                "Need more observations than parameters for regression diagnostics."
            )

        model = sm.OLS(y_arr, X).fit()
        n, k = X.shape

        residuals = model.resid
        fitted = model.fittedvalues

        # Durbin-Watson
        diff = np.diff(residuals)
        dw = float(np.sum(diff**2) / np.sum(residuals**2))

        # Condition number of design matrix
        cond_num = float(np.linalg.cond(X))

        # Variance inflation factors (simplified)
        vifs = {}
        if X.shape[1] > 2:
            for j in range(1, X.shape[1]):
                other = np.delete(X, j, axis=1)
                if other.shape[1] > 0:
                    r_sq_j = sm.OLS(X[:, j], sm.add_constant(other)).fit().rsquared
                    vifs[f"var_{j}"] = (
                        1.0 / (1.0 - r_sq_j) if r_sq_j < 1.0 else float("inf")
                    )

        return self._result(
            result={
                "coefficients": {
                    f"coef_{i}": float(c) for i, c in enumerate(model.params)
                },
                "standard_errors": {
                    f"se_{i}": float(s) for i, s in enumerate(model.bse)
                },
                "p_values": {
                    f"p_{i}": float(p) for i, p in enumerate(model.pvalues)
                },
                "confidence_intervals": {
                    f"coef_{i}": [float(ci[0]), float(ci[1])]
                    for i, ci in enumerate(model.conf_int())
                },
                "r_squared": float(model.rsquared),
                "adj_r_squared": float(model.rsquared_adj),
                "f_statistic": float(model.fvalue),
                "f_p_value": float(model.f_pvalue),
                "aic": float(model.aic),
                "bic": float(model.bic),
                "durbin_watson": dw,
                "condition_number": cond_num,
                "vif": vifs if vifs else None,
                "n_observations": n,
                "n_parameters": k,
                "residual_mean": float(np.mean(residuals)),
                "residual_std": float(np.std(residuals, ddof=1)),
            },
            method="statsmodels.OLS",
            assumptions=[
                "Ordinary least squares regression diagnostics.",
                "VIF > 10 suggests multicollinearity.",
                "Durbin-Watson near 2 suggests no autocorrelation.",
                "Condition number > 30 suggests ill-conditioning.",
            ],
            verification={"numerical": True},
        )

    def logistic_regression(
        self,
        x: Sequence[float] | Sequence[Sequence[float]],
        y: Sequence[float],
        *,
        add_intercept: bool = True,
    ) -> dict[str, Any]:
        """Fit a logistic regression model for binary classification.

        Parameters
        ----------
        x:
            Predictor(s). A 1-D list for simple regression, or a 2-D list
            of columns for multiple regression.
        y:
            Binary response variable (0/1, same length as x).
        add_intercept:
            Whether to include an intercept term (default True).

        Returns
        -------
        dict with coefficients, odds ratios, standard errors, p-values,
        pseudo R-squared, accuracy, and classification metrics.
        """
        import statsmodels.api as sm

        y_arr = np.asarray(list(y), dtype=float)
        x_raw = list(x)
        if len(x_raw) == 0:
            raise ModelValidationError("x must not be empty.")
        if isinstance(x_raw[0], (list, tuple, np.ndarray)):
            X_arr = np.asarray(x_raw, dtype=float)
        else:
            X_arr = np.asarray(x_raw, dtype=float).reshape(-1, 1)

        if add_intercept:
            X = sm.add_constant(X_arr)
        else:
            X = X_arr

        if len(y_arr) != X.shape[0]:
            raise ModelValidationError(
                "x and y must have the same number of observations."
            )
        if X.shape[0] <= X.shape[1]:
            raise ModelValidationError(
                "Need more observations than parameters for logistic regression."
            )

        unique_y = np.unique(y_arr)
        if not np.all(np.isin(unique_y, [0.0, 1.0])):
            raise ModelValidationError(
                "y must contain only binary values (0 and 1)."
            )

        try:
            from statsmodels.tools.sm_exceptions import (
                ConvergenceWarning,
                PerfectSeparationWarning,
            )
        except Exception:  # pragma: no cover - statsmodels always installed
            ConvergenceWarning = None  # type: ignore[assignment]
            PerfectSeparationWarning = None  # type: ignore[assignment]

        warn_messages: list[str] = []
        captured_perfect = False
        captured_convergence = False

        def _record_separation(
            message,
            category,
            *_args,
            **_kwargs,
        ):
            nonlocal captured_perfect, captured_convergence
            label = type(category).__name__
            text = f"{message}"
            if PerfectSeparationWarning is not None and (
                category is PerfectSeparationWarning
                or "PerfectSeparation" in label
                or "PerfectSeparation" in text
            ):
                captured_perfect = True
            if ConvergenceWarning is not None and (
                category is ConvergenceWarning
                or "Convergence" in label
                or "converge" in text.lower()
            ):
                captured_convergence = True

        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", RuntimeWarning)
            _warnings.showwarning = _record_separation
            if ConvergenceWarning is not None:
                _warnings.simplefilter("always", ConvergenceWarning)
            if PerfectSeparationWarning is not None:
                _warnings.simplefilter("always", PerfectSeparationWarning)
            try:
                model = sm.Logit(y_arr, X).fit(disp=0)
            except np.linalg.LinAlgError:
                warn_messages.append(
                    "Default Newton fit raised a singular-Hessian error "
                    "(common under perfect separation); retrying with "
                    "BFGS optimization. Coefficient estimates and standard "
                    "errors may be unstable."
                )
                model = sm.Logit(y_arr, X).fit(disp=0, method="bfgs")

        params = np.asarray(model.params, dtype=float)
        if captured_perfect or bool(np.any(np.abs(params) > 1e6)):
            warn_messages.append(
                "Perfect or near-perfect separation detected: parameter "
                "estimates may be poorly identified (coefficients diverge); "
                "standard errors, confidence intervals, and p-values can be "
                "unreliable for separated classes."
            )
        if captured_convergence:
            warn_messages.append(
                "Maximum-likelihood optimization did not fully converge; "
                "coefficient and standard-error estimates may be unstable."
            )

        n, k = X.shape

        predicted_probs = model.predict(X)
        predicted_labels = (predicted_probs >= 0.5).astype(float)
        accuracy = float(np.mean(predicted_labels == y_arr))

        # Confusion matrix components
        tp = float(np.sum((predicted_labels == 1) & (y_arr == 1)))
        tn = float(np.sum((predicted_labels == 0) & (y_arr == 0)))
        fp = float(np.sum((predicted_labels == 1) & (y_arr == 0)))
        fn = float(np.sum((predicted_labels == 0) & (y_arr == 1)))
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else None
        specificity = tn / (tn + fp) if (tn + fp) > 0 else None

        # McFadden's pseudo R-squared
        ll_model = float(model.llf)
        ll_null = float(model.llnull) if hasattr(model, 'llnull') else None
        pseudo_r2 = 1.0 - ll_model / ll_null if ll_null is not None and ll_null != 0 else None

        # Odds ratios: clip extreme perfect-separation values to avoid
        # overflow in np.exp (e^1e9 is +inf, e^-1e9 is 0). Use a safe exp.
        params_arr = np.asarray(params, dtype=float)
        with np.errstate(over="ignore", under="ignore"):
            odds_ratios = {}
            for i, c in enumerate(params_arr):
                if not np.isfinite(c):
                    odds_ratios[f"or_{i}"] = float(c)
                elif c > 700.0:
                    odds_ratios[f"or_{i}"] = float("inf")
                elif c < -700.0:
                    odds_ratios[f"or_{i}"] = 0.0
                else:
                    odds_ratios[f"or_{i}"] = float(np.exp(c))

        return self._result(
            result={
                "coefficients": {
                    f"coef_{i}": float(c) for i, c in enumerate(params_arr)
                },
                "standard_errors": {
                    f"se_{i}": float(s) for i, s in enumerate(model.bse)
                },
                "p_values": {
                    f"p_{i}": float(p) for i, p in enumerate(model.pvalues)
                },
                "confidence_intervals": {
                    f"coef_{i}": [float(ci[0]), float(ci[1])]
                    for i, ci in enumerate(model.conf_int())
                },
                "odds_ratios": odds_ratios,
                "pseudo_r_squared": pseudo_r2,
                "log_likelihood": ll_model,
                "aic": float(model.aic),
                "bic": float(model.bic),
                "accuracy": accuracy,
                "confusion_matrix": {
                    "true_positive": tp,
                    "true_negative": tn,
                    "false_positive": fp,
                    "false_negative": fn,
                },
                "sensitivity": sensitivity,
                "specificity": specificity,
                "n_observations": n,
                "n_parameters": k,
            },
            method="statsmodels.Logit",
            assumptions=[
                "Binary logistic regression (binary outcome: 0 or 1).",
                "Logit link function maps linear predictor to probability.",
                "Maximum likelihood estimation.",
                "Pseudo R-squared is McFadden's; not directly comparable to OLS R-squared.",
            ],
            warnings=warn_messages,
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


def median(values: Sequence[float]) -> dict[str, Any]:
    """Compute the median."""
    return get_statistics_tool().median(values)


def mode(values: Sequence[float]) -> dict[str, Any]:
    """Compute the statistical mode."""
    return get_statistics_tool().mode(values)


def quantile(
    values: Sequence[float],
    probability: float,
) -> dict[str, Any]:
    """Compute a quantile."""
    return get_statistics_tool().quantile(values, probability)


def percentile(
    values: Sequence[float],
    percentile: float,
) -> dict[str, Any]:
    """Compute a percentile."""
    return get_statistics_tool().percentile(values, percentile)


def covariance(
    x: Sequence[float],
    y: Sequence[float],
    *,
    sample: bool = True,
) -> dict[str, Any]:
    """Compute covariance between two variables."""
    return get_statistics_tool().covariance(x, y, sample=sample)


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


def robust_regression(
    x: list[float] | list[list[float]],
    y: list[float],
    *,
    add_intercept: bool = True,
    norm: str = "huber",
) -> dict[str, Any]:
    """Fit a robust linear regression model (M-estimation).

    Uses statsmodels RLM, which is less sensitive to outliers than
    ordinary least squares.

    Parameters
    ----------
    x:
        Predictor(s). A 1-D list for simple regression, or a 2-D list
        of columns for multiple regression.
    y:
        Response variable (1-D list of same length as x).
    add_intercept:
        Whether to include an intercept term (default True).
    norm:
        Robust norm: "huber" (default), "least_squares",
        "least_absolute_deviation", "ramsay_e", or "tukey".

    Returns
    -------
    dict
        Coefficients, standard errors, t/p values, confidence intervals,
        residual scale, and convergence information. R-squared and
        likelihood criteria are not defined for M-estimators and are not
        reported.
    """
    engine = StatisticsEngine()
    return engine.robust_regression(
        x, y, add_intercept=add_intercept, norm=norm,
    )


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


def paired_t_test(
    before: Sequence[float],
    after: Sequence[float],
) -> dict[str, Any]:
    """Perform a paired-sample t-test."""
    return get_statistics_tool().paired_t_test(before, after)


def anova(groups: list[Sequence[float]]) -> dict[str, Any]:
    """Perform one-way ANOVA to compare means across multiple groups."""
    return get_statistics_tool().anova(groups)


def chi_square_test(
    observed: Sequence[float],
    expected: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Perform a chi-squared goodness-of-fit test."""
    return get_statistics_tool().chi_square_test(observed, expected=expected)


def correlation_test(
    x: Sequence[float],
    y: Sequence[float],
    *,
    method: str = "pearson",
) -> dict[str, Any]:
    """Perform a correlation hypothesis test."""
    return get_statistics_tool().correlation_test(x, y, method=method)


def mann_whitney(
    first: Sequence[float],
    second: Sequence[float],
    *,
    alternative: str = "two-sided",
) -> dict[str, Any]:
    """Perform a Mann-Whitney U test (non-parametric two-sample test)."""
    return get_statistics_tool().mann_whitney(
        first, second, alternative=alternative
    )


def wilcoxon(
    first: Sequence[float],
    second: Sequence[float],
    *,
    alternative: str = "two-sided",
) -> dict[str, Any]:
    """Perform a Wilcoxon signed-rank test (non-parametric paired test)."""
    return get_statistics_tool().wilcoxon(
        first, second, alternative=alternative
    )


def fisher_exact_test(
    contingency_table: list[list[int]],
) -> dict[str, Any]:
    """Perform Fisher's exact test on a 2x2 contingency table."""
    return get_statistics_tool().fisher_exact_test(contingency_table)


def cohens_d(
    first: Sequence[float],
    second: Sequence[float],
) -> dict[str, Any]:
    """Compute Cohen's d effect size for two independent samples."""
    return get_statistics_tool().cohens_d(first, second)


def durbin_watson(
    residuals: Sequence[float],
) -> dict[str, Any]:
    """Compute the Durbin-Watson statistic for autocorrelation."""
    return get_statistics_tool().durbin_watson(residuals)


def regression_diagnostics(
    x: Sequence[float] | Sequence[Sequence[float]],
    y: Sequence[float],
    *,
    add_intercept: bool = True,
) -> dict[str, Any]:
    """Compute comprehensive regression diagnostics."""
    return get_statistics_tool().regression_diagnostics(
        x, y, add_intercept=add_intercept
    )


def logistic_regression(
    x: Sequence[float] | Sequence[Sequence[float]],
    y: Sequence[float],
    *,
    add_intercept: bool = True,
) -> dict[str, Any]:
    """Fit a logistic regression model for binary classification.

    Parameters
    ----------
    x:
        Predictor(s). A 1-D list for simple regression, or a 2-D list
        of columns for multiple regression.
    y:
        Binary response variable (0/1, same length as x).
    add_intercept:
        Whether to include an intercept term (default True).

    Returns
    -------
    dict with coefficients, odds ratios, standard errors, p-values,
    pseudo R-squared, accuracy, and classification metrics.
    """
    return get_statistics_tool().logistic_regression(
        x, y, add_intercept=add_intercept,
    )


def compare_distributions(
    values: list[float],
    *,
    distributions: list[str] | None = None,
) -> dict[str, Any]:
    """Fit and compare candidate probability distributions to observed data.

    Fits each candidate distribution via maximum likelihood and ranks them
    by AIC, BIC, and log-likelihood. Reports the best distribution per
    criterion without declaring a single 'winner' without context.

    Parameters
    ----------
    values:
        Observed data points.
    distributions:
        Candidate distribution names (default: ``['norm', 'expon', 'gamma',
        'lognorm', 'beta', 'uniform', 'weibull_min', 'cauchy', 'laplace',
        'rayleigh']``).

    Returns
    -------
    dict with ``fits`` (per-distribution stats), ``ranking_aic``,
    ``ranking_bic``, ``best_by_aic``, ``best_by_bic``, and ``n_observations``.
    """
    import scipy.stats as st

    if distributions is None:
        distributions = [
            "norm", "expon", "gamma", "lognorm", "beta",
            "uniform", "weibull_min", "cauchy", "laplace", "rayleigh",
        ]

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

            # Kolmogorov-Smirnov goodness-of-fit
            ks_stat, ks_p = st.kstest(data, dist_name, args=params)

            results.append({
                "distribution": dist_name,
                "parameters": {f"param_{i}": float(p) for i, p in enumerate(params)},
                "log_likelihood": loglik,
                "aic": float(aic),
                "bic": float(bic),
                "n_parameters": k,
                "ks_statistic": float(ks_stat),
                "ks_p_value": float(ks_p),
                "status": "success",
            })
        except Exception as exc:
            results.append({
                "distribution": dist_name,
                "status": "failed",
                "error": str(exc),
            })

    successful = [r for r in results if r["status"] == "success"]

    # Rankings (lower AIC/BIC is better; higher log-likelihood is better)
    ranking_aic = sorted(
        [r["distribution"] for r in successful],
        key=lambda d: next(r["aic"] for r in successful if r["distribution"] == d),
    )
    ranking_bic = sorted(
        [r["distribution"] for r in successful],
        key=lambda d: next(r["bic"] for r in successful if r["distribution"] == d),
    )
    ranking_ll = sorted(
        [r["distribution"] for r in successful],
        key=lambda d: next(r["log_likelihood"] for r in successful if r["distribution"] == d),
        reverse=True,
    )

    best_aic = ranking_aic[0] if ranking_aic else None
    best_bic = ranking_bic[0] if ranking_bic else None

    return {
        "status": "success",
        "result": {
            "fits": results,
            "ranking_aic": ranking_aic,
            "ranking_bic": ranking_bic,
            "ranking_log_likelihood": ranking_ll,
            "best_by_aic": best_aic,
            "best_by_bic": best_bic,
            "n_observations": n,
        },
        "method": "scipy.stats.fit (MLE) + KS test",
        "precision": "floating_point",
        "assumptions": [
            "Each candidate distribution is fitted by maximum likelihood.",
            "AIC and BIC are used to rank distributions (lower is better).",
            "KS test assesses goodness-of-fit (higher p-value is better).",
            "Different criteria may select different 'best' distributions.",
            "Goodness-of-fit should be validated visually and statistically.",
        ],
        "warnings": [],
        "verification": {},
    }


__all__ = [
    "StatisticsTool",
    "anova",
    "chi_square_test",
    "cohens_d",
    "compare_distributions",
    "confidence_interval_mean",
    "correlation",
    "correlation_test",
    "covariance",
    "durbin_watson",
    "entropy",
    "fisher_exact_test",
    "fit_distribution",
    "compare_distributions",
    "get_statistics_tool",
    "independent_t_test",
    "kurtosis",
    "linear_regression",
    "logistic_regression",
    "mann_whitney",
    "mean",
    "median",
    "mode",
    "normality_test",
    "one_sample_t_test",
    "paired_t_test",
    "percentile",
    "polynomial_regression",
    "robust_regression",
    "quantile",
    "regression_diagnostics",
    "skewness",
    "spearman_correlation",
    "standard_deviation",
    "summary",
    "variance",
    "wilcoxon",
    "z_scores",
]
