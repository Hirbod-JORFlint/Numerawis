"""Comprehensive correctness tests for the 24 new MCP tools.

These tests verify that tool results are mathematically correct, not
just that tools run without error.  Each tool is tested for accurate
numerical values, correct structural output, and proper validation.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import sympy as sp

from numerawis.models.errors import ModelValidationError


# ======================================================================
# Linear Algebra — 9 tools
# ======================================================================


class TestMatrixAdd:
    """Correctness tests for matrix_add."""

    def test_basic_addition(self) -> None:
        from numerawis.tools.linear_algebra import matrix_add

        result = matrix_add([[1, 2], [3, 4]], [[5, 6], [7, 8]])
        assert result["status"] == "success"
        mat = result["result"]
        assert mat[0] == ["6", "8"]
        assert mat[1] == ["10", "12"]
        assert result["method"] == "sympy.matrix_add"

    def test_addition_with_negatives(self) -> None:
        from numerawis.tools.linear_algebra import matrix_add

        result = matrix_add([[1, -1], [0, 2]], [[-1, 1], [3, -2]])
        assert result["status"] == "success"
        mat = result["result"]
        assert mat[0] == ["0", "0"]
        assert mat[1] == ["3", "0"]

    def test_addition_identity(self) -> None:
        from numerawis.tools.linear_algebra import matrix_add

        a = [[1, 2, 3], [4, 5, 6]]
        result = matrix_add(a, [[0, 0, 0], [0, 0, 0]])
        assert result["status"] == "success"
        mat = result["result"]
        assert mat[0] == ["1", "2", "3"]
        assert mat[1] == ["4", "5", "6"]

    def test_result_has_standard_envelope(self) -> None:
        from numerawis.tools.linear_algebra import matrix_add

        result = matrix_add([[1]], [[2]])
        for key in ("status", "result", "method", "precision", "warnings"):
            assert key in result


class TestMatrixSubtract:
    """Correctness tests for matrix_subtract."""

    def test_basic_subtraction(self) -> None:
        from numerawis.tools.linear_algebra import matrix_subtract

        result = matrix_subtract([[5, 6], [7, 8]], [[1, 2], [3, 4]])
        assert result["status"] == "success"
        mat = result["result"]
        assert mat[0] == ["4", "4"]
        assert mat[1] == ["4", "4"]

    def test_subtract_self_is_zero(self) -> None:
        from numerawis.tools.linear_algebra import matrix_subtract

        a = [[1, 2], [3, 4]]
        result = matrix_subtract(a, a)
        assert result["status"] == "success"
        mat = result["result"]
        assert mat[0] == ["0", "0"]
        assert mat[1] == ["0", "0"]

    def test_subtraction_adds_to_original(self) -> None:
        from numerawis.tools.linear_algebra import matrix_add, matrix_subtract

        a = [[10, 20], [30, 40]]
        b = [[1, 2], [3, 4]]
        diff = matrix_subtract(a, b)
        recon = matrix_add(diff["result"], b)
        for i in range(2):
            for j in range(2):
                assert int(recon["result"][i][j]) == a[i][j]


class TestMatrixPower:
    """Correctness tests for matrix_power."""

    def test_identity_squared(self) -> None:
        from numerawis.tools.linear_algebra import matrix_power

        result = matrix_power([[1, 0], [0, 1]], 2)
        assert result["status"] == "success"
        mat = result["result"]
        assert mat[0] == ["1", "0"]
        assert mat[1] == ["0", "1"]
        assert result["verification"]["symbolic"] is True

    def test_diagonal_power(self) -> None:
        from numerawis.tools.linear_algebra import matrix_power

        result = matrix_power([[2, 0], [0, 3]], 3)
        assert result["status"] == "success"
        mat = result["result"]
        assert mat[0] == ["8", "0"]
        assert mat[1] == ["0", "27"]

    def test_power_zero_is_identity(self) -> None:
        from numerawis.tools.linear_algebra import matrix_power

        result = matrix_power([[5, 7], [2, 3]], 0)
        assert result["status"] == "success"
        mat = result["result"]
        assert mat[0] == ["1", "0"]
        assert mat[1] == ["0", "1"]

    def test_rejects_nonsquare(self) -> None:
        from numerawis.tools.linear_algebra import matrix_power

        with pytest.raises(ModelValidationError, match="square"):
            matrix_power([[1, 2, 3], [4, 5, 6]], 2)


class TestLUDecomposition:
    """Correctness tests for lu_decomposition."""

    def test_reconstructs_original(self) -> None:
        from numerawis.tools.linear_algebra import lu_decomposition

        A = [[2, 1], [5, 3]]
        result = lu_decomposition(A)
        assert result["status"] == "success"
        P = np.array(result["result"]["P"], dtype=float)
        L = np.array(result["result"]["L"], dtype=float)
        U = np.array(result["result"]["U"], dtype=float)
        reconstructed = P @ L @ U
        original = np.array(A, dtype=float)
        np.testing.assert_allclose(reconstructed, original, atol=1e-10)

    def test_upper_triangular(self) -> None:
        from numerawis.tools.linear_algebra import lu_decomposition

        result = lu_decomposition([[4, 3], [6, 3]])
        U = np.array(result["result"]["U"], dtype=float)
        assert abs(U[1, 0]) < 1e-10

    def test_lower_triangular(self) -> None:
        from numerawis.tools.linear_algebra import lu_decomposition

        result = lu_decomposition([[4, 3], [6, 3]])
        L = np.array(result["result"]["L"], dtype=float)
        assert abs(L[0, 1]) < 1e-10

    def test_rejects_nonsquare(self) -> None:
        from numerawis.tools.linear_algebra import lu_decomposition

        with pytest.raises(ModelValidationError, match="square"):
            lu_decomposition([[1, 2, 3], [4, 5, 6]])

    def test_3x3_decomposition(self) -> None:
        from numerawis.tools.linear_algebra import lu_decomposition

        A = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
        result = lu_decomposition(A)
        assert result["status"] == "success"
        P = np.array(result["result"]["P"], dtype=float)
        L = np.array(result["result"]["L"], dtype=float)
        U = np.array(result["result"]["U"], dtype=float)
        np.testing.assert_allclose(P @ L @ U, A, atol=1e-10)


class TestQRDecomposition:
    """Correctness tests for qr_decomposition."""

    def test_orthonormal_q(self) -> None:
        from numerawis.tools.linear_algebra import qr_decomposition

        result = qr_decomposition([[1, 2], [3, 4]])
        assert result["status"] == "success"
        Q = np.array(result["result"]["Q"], dtype=float)
        product = Q.T @ Q
        np.testing.assert_allclose(product, np.eye(2), atol=1e-10)

    def test_upper_triangular_r(self) -> None:
        from numerawis.tools.linear_algebra import qr_decomposition

        result = qr_decomposition([[1, 2], [3, 4]])
        R = np.array(result["result"]["R"], dtype=float)
        assert abs(R[1, 0]) < 1e-10

    def test_reconstructs_original(self) -> None:
        from numerawis.tools.linear_algebra import qr_decomposition

        A = [[1, 2, 3], [4, 5, 6]]
        result = qr_decomposition(A)
        Q = np.array(result["result"]["Q"], dtype=float)
        R = np.array(result["result"]["R"], dtype=float)
        np.testing.assert_allclose(Q @ R, A, atol=1e-10)

    def test_rectangular_matrix(self) -> None:
        from numerawis.tools.linear_algebra import qr_decomposition

        result = qr_decomposition([[1, 2, 3], [4, 5, 6]])
        assert result["status"] == "success"
        assert result["method"] == "numpy.linalg.qr"


class TestSVDDecomposition:
    """Correctness tests for svd_decomposition."""

    def test_svd_reconstructs(self) -> None:
        from numerawis.tools.linear_algebra import svd_decomposition

        A = [[1, 2], [3, 4]]
        result = svd_decomposition(A)
        assert result["status"] == "success"
        U = np.array(result["result"]["U"], dtype=float)
        S = np.array(result["result"]["S"], dtype=float)
        Vt = np.array(result["result"]["Vt"], dtype=float)
        reconstructed = U @ np.diag(S) @ Vt
        np.testing.assert_allclose(reconstructed, A, atol=1e-10)

    def test_singular_values_nonneg(self) -> None:
        from numerawis.tools.linear_algebra import svd_decomposition

        result = svd_decomposition([[3, 1], [1, 3]])
        S = result["result"]["S"]
        assert all(float(s) >= 0 for s in S)

    def test_s_values_count(self) -> None:
        from numerawis.tools.linear_algebra import svd_decomposition

        result = svd_decomposition([[1, 2, 3], [4, 5, 6]])
        assert len(result["result"]["S"]) == 2


class TestCholeskyDecomposition:
    """Correctness tests for cholesky_decomposition."""

    def test_reconstructs_original(self) -> None:
        from numerawis.tools.linear_algebra import cholesky_decomposition

        A = [[4, 2], [2, 3]]
        result = cholesky_decomposition(A)
        assert result["status"] == "success"
        L = np.array(result["result"]["L"], dtype=float)
        reconstructed = L @ L.T
        np.testing.assert_allclose(reconstructed, A, atol=1e-10)

    def test_lower_triangular(self) -> None:
        from numerawis.tools.linear_algebra import cholesky_decomposition

        result = cholesky_decomposition([[4, 2], [2, 3]])
        L = np.array(result["result"]["L"], dtype=float)
        assert abs(L[0, 1]) < 1e-10

    def test_rejects_nonsquare(self) -> None:
        from numerawis.tools.linear_algebra import cholesky_decomposition

        with pytest.raises(ModelValidationError, match="square"):
            cholesky_decomposition([[1, 2, 3], [4, 5, 6]])

    def test_rejects_non_positive_definite(self) -> None:
        from numerawis.tools.linear_algebra import cholesky_decomposition

        with pytest.raises(ModelValidationError):
            cholesky_decomposition([[1, 2], [2, 1]])

    def test_3x3_positive_definite(self) -> None:
        from numerawis.tools.linear_algebra import cholesky_decomposition

        A = [[4, 2, -2], [2, 5, 1], [-2, 1, 6]]
        result = cholesky_decomposition(A)
        L = np.array(result["result"]["L"], dtype=float)
        np.testing.assert_allclose(L @ L.T, A, atol=1e-10)

    def test_has_assumption(self) -> None:
        from numerawis.tools.linear_algebra import cholesky_decomposition

        result = cholesky_decomposition([[4, 2], [2, 3]])
        assert any("positive definite" in a.lower() for a in result["assumptions"])


class TestIsPositiveDefinite:
    """Correctness tests for is_positive_definite."""

    def test_identity_is_pd(self) -> None:
        from numerawis.tools.linear_algebra import is_positive_definite

        result = is_positive_definite([[1, 0], [0, 1]])
        assert result["status"] == "success"
        assert result["result"] is True

    def test_negative_diagonal_not_pd(self) -> None:
        from numerawis.tools.linear_algebra import is_positive_definite

        result = is_positive_definite([[-1, 0], [0, -1]])
        assert result["status"] == "success"
        assert result["result"] is False

    def test_nonsquare_returns_false(self) -> None:
        from numerawis.tools.linear_algebra import is_positive_definite

        result = is_positive_definite([[1, 2, 3], [4, 5, 6]])
        assert result["result"] is False
        assert any("square" in w.lower() for w in result["warnings"])

    def test_2x2_positive_definite(self) -> None:
        from numerawis.tools.linear_algebra import is_positive_definite

        result = is_positive_definite([[4, 2], [2, 3]])
        assert result["result"] is True

    def test_indefinite_matrix(self) -> None:
        from numerawis.tools.linear_algebra import is_positive_definite

        result = is_positive_definite([[1, 2], [2, 1]])
        assert result["result"] is False


class TestIsOrthogonal:
    """Correctness tests for is_orthogonal."""

    def test_identity_is_orthogonal(self) -> None:
        from numerawis.tools.linear_algebra import is_orthogonal

        result = is_orthogonal([[1, 0], [0, 1]])
        assert result["status"] == "success"
        assert result["result"] is True

    def test_rotation_matrix(self) -> None:
        from numerawis.tools.linear_algebra import is_orthogonal

        # Use exact rational approximation of a rotation matrix.
        # cos(π/3)=1/2, sin(π/3)=√3/2 — instead use a known rational
        # orthogonal matrix: 3x3 rotation by 90° around z-axis.
        Q = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        result = is_orthogonal(Q)
        assert result["result"] is True

    def test_nonsquare_returns_false(self) -> None:
        from numerawis.tools.linear_algebra import is_orthogonal

        result = is_orthogonal([[1, 2, 3], [4, 5, 6]])
        assert result["result"] is False

    def test_nonorthogonal_returns_false(self) -> None:
        from numerawis.tools.linear_algebra import is_orthogonal

        result = is_orthogonal([[1, 1], [0, 1]])
        assert result["result"] is False

    def test_hadamard_4x4(self) -> None:
        from numerawis.tools.linear_algebra import is_orthogonal

        # Use exact fractions so SymPy comparison works
        H = [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]
        scaled = [[sp.Rational(x, 2) for x in row] for row in H]
        result = is_orthogonal(scaled)
        assert result["result"] is True


class TestIsUnitary:
    """Correctness tests for is_unitary."""

    def test_identity_is_unitary(self) -> None:
        from numerawis.tools.linear_algebra import is_unitary

        result = is_unitary([[1, 0], [0, 1]])
        assert result["status"] == "success"
        assert result["result"] is True

    def test_real_rotation_is_unitary(self) -> None:
        from numerawis.tools.linear_algebra import is_unitary

        # A real orthogonal matrix is also unitary.
        Q = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        result = is_unitary(Q)
        assert result["result"] is True

    def test_nonsquare_returns_false(self) -> None:
        from numerawis.tools.linear_algebra import is_unitary

        result = is_unitary([[1, 2, 3], [4, 5, 6]])
        assert result["result"] is False
        assert any("square" in w for w in result["warnings"])

    def test_nonunitary_returns_false(self) -> None:
        from numerawis.tools.linear_algebra import is_unitary

        result = is_unitary([[2, 0], [0, 2]])
        assert result["result"] is False


class TestIsPositiveSemidefinite:
    """Correctness tests for is_positive_semidefinite."""

    def test_identity_is_psd(self) -> None:
        from numerawis.tools.linear_algebra import is_positive_semidefinite

        result = is_positive_semidefinite([[1, 0], [0, 1]])
        assert result["status"] == "success"
        assert result["result"] is True

    def test_singular_matrix_with_zero_eigenvalue(self) -> None:
        from numerawis.tools.linear_algebra import is_positive_semidefinite

        # Eigenvalues are 3 and 0 -> semidefinite but not definite.
        A = [[sp.Rational(3, 2), sp.Rational(3, 2)],
             [sp.Rational(3, 2), sp.Rational(3, 2)]]
        result = is_positive_semidefinite(A)
        assert result["result"] is True

    def test_indefinite_returns_false(self) -> None:
        from numerawis.tools.linear_algebra import is_positive_semidefinite

        result = is_positive_semidefinite([[1, 0], [0, -1]])
        assert result["result"] is False

    def test_negative_definite_returns_false(self) -> None:
        from numerawis.tools.linear_algebra import is_positive_semidefinite

        result = is_positive_semidefinite([[-2, 0], [0, -3]])
        assert result["result"] is False

    def test_nonsquare_returns_false(self) -> None:
        from numerawis.tools.linear_algebra import is_positive_semidefinite

        result = is_positive_semidefinite([[1, 2, 3], [4, 5, 6]])
        assert result["result"] is False


# ======================================================================
# Statistics — 4 tools
# ======================================================================


class TestPairedTTest:
    """Correctness tests for paired_t_test."""

    def test_detects_significant_difference(self) -> None:
        from numerawis.tools.statistics import paired_t_test

        before = [10, 12, 14, 15, 18]
        after = [15, 17, 20, 22, 28]
        result = paired_t_test(before, after)
        assert result["status"] == "success"
        assert result["result"]["p_value"] < 0.05
        assert result["result"]["significant_at_0.05"] is True
        assert result["result"]["degrees_of_freedom"] == 4
        assert result["result"]["n"] == 5

    def test_no_difference(self) -> None:
        from numerawis.tools.statistics import paired_t_test

        data = [10, 12, 14, 15, 18]
        result = paired_t_test(data, data)
        assert result["status"] == "success"
        assert result["result"]["mean_difference"] == pytest.approx(0.0, abs=1e-10)
        assert result["result"]["significant_at_0.05"] is False

    def test_mean_difference_accuracy(self) -> None:
        from numerawis.tools.statistics import paired_t_test

        before = [1, 2, 3, 4, 5]
        after = [2, 4, 6, 8, 10]
        result = paired_t_test(before, after)
        assert result["result"]["mean_difference"] == pytest.approx(3.0)

    def test_rejects_different_lengths(self) -> None:
        from numerawis.tools.statistics import paired_t_test

        with pytest.raises(ModelValidationError):
            paired_t_test([1, 2], [1, 2, 3])

    def test_rejects_too_few(self) -> None:
        from numerawis.tools.statistics import paired_t_test

        with pytest.raises(ModelValidationError):
            paired_t_test([1], [2])

    def test_has_assumptions(self) -> None:
        from numerawis.tools.statistics import paired_t_test

        result = paired_t_test([1, 2, 3, 4, 5], [2, 3, 4, 5, 6])
        assert len(result["assumptions"]) >= 2


class TestAnova:
    """Correctness tests for anova."""

    def test_detects_group_difference(self) -> None:
        from numerawis.tools.statistics import anova

        result = anova([[1, 2, 3], [10, 11, 12], [5, 6, 7]])
        assert result["status"] == "success"
        assert result["result"]["significant_at_0.05"] is True
        assert result["result"]["f_statistic"] > 1

    def test_identical_groups_not_significant(self) -> None:
        from numerawis.tools.statistics import anova

        result = anova([[5, 5, 5], [5, 5, 5], [5, 5, 5]])
        assert result["status"] == "success"
        assert result["result"]["significant_at_0.05"] is False

    def test_group_means_accuracy(self) -> None:
        from numerawis.tools.statistics import anova

        result = anova([[1, 2, 3], [4, 5, 6]])
        means = result["result"]["group_means"]
        assert means[0] == pytest.approx(2.0)
        assert means[1] == pytest.approx(5.0)

    def test_degrees_of_freedom(self) -> None:
        from numerawis.tools.statistics import anova

        result = anova([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        assert result["result"]["df_between"] == 2
        assert result["result"]["df_within"] == 6
        assert result["result"]["n_groups"] == 3
        assert result["result"]["n_total"] == 9

    def test_rejects_too_few_groups(self) -> None:
        from numerawis.tools.statistics import anova

        with pytest.raises(ModelValidationError):
            anova([[1, 2, 3]])

    def test_rejects_empty_group(self) -> None:
        from numerawis.tools.statistics import anova

        with pytest.raises(ModelValidationError):
            anova([[1, 2], []])


class TestChiSquareTest:
    """Correctness tests for chi_square_test."""

    def test_uniform_observed(self) -> None:
        from numerawis.tools.statistics import chi_square_test

        result = chi_square_test([10, 10, 10, 10])
        assert result["status"] == "success"
        assert result["result"]["chi2_statistic"] == pytest.approx(0.0, abs=1e-10)
        assert result["result"]["significant_at_0.05"] is False

    def test_nonuniform_detected(self) -> None:
        from numerawis.tools.statistics import chi_square_test

        result = chi_square_test([50, 10, 10, 10, 10])
        assert result["status"] == "success"
        assert result["result"]["chi2_statistic"] > 0
        assert result["result"]["significant_at_0.05"] is True

    def test_custom_expected(self) -> None:
        from numerawis.tools.statistics import chi_square_test

        result = chi_square_test([10, 20, 30], expected=[20, 20, 20])
        assert result["status"] == "success"
        assert result["result"]["chi2_statistic"] > 0

    def test_degrees_of_freedom(self) -> None:
        from numerawis.tools.statistics import chi_square_test

        result = chi_square_test([10, 20, 30])
        assert result["result"]["degrees_of_freedom"] == 2
        assert result["result"]["n_categories"] == 3

    def test_residuals_computed(self) -> None:
        from numerawis.tools.statistics import chi_square_test

        result = chi_square_test([10, 20, 30], expected=[20, 20, 20])
        residuals = result["result"]["residuals"]
        assert len(residuals) == 3
        for r in residuals:
            assert isinstance(float(r), float)

    def test_rejects_mismatched_lengths(self) -> None:
        from numerawis.tools.statistics import chi_square_test

        with pytest.raises(ModelValidationError):
            chi_square_test([10, 20], expected=[10, 20, 30])

    def test_rejects_zero_expected(self) -> None:
        from numerawis.tools.statistics import chi_square_test

        with pytest.raises(ModelValidationError):
            chi_square_test([10, 20], expected=[0, 20])


class TestCorrelationTest:
    """Correctness tests for correlation_test."""

    def test_perfect_positive_pearson(self) -> None:
        from numerawis.tools.statistics import correlation_test

        result = correlation_test([1, 2, 3, 4, 5], [2, 4, 6, 8, 10])
        assert result["status"] == "success"
        assert result["result"]["correlation"] == pytest.approx(1.0)
        assert result["result"]["p_value"] < 0.05

    def test_perfect_negative_pearson(self) -> None:
        from numerawis.tools.statistics import correlation_test

        result = correlation_test([1, 2, 3, 4, 5], [10, 8, 6, 4, 2])
        assert result["status"] == "success"
        assert result["result"]["correlation"] == pytest.approx(-1.0)

    def test_no_correlation(self) -> None:
        from numerawis.tools.statistics import correlation_test

        result = correlation_test([1, 3, 2, 5, 4], [3, 1, 5, 2, 4])
        assert result["status"] == "success"
        assert abs(float(result["result"]["correlation"])) < 0.5

    def test_spearman_method(self) -> None:
        from numerawis.tools.statistics import correlation_test

        result = correlation_test(
            [1, 2, 3, 4, 5], [1, 4, 9, 16, 25], method="spearman"
        )
        assert result["status"] == "success"
        assert result["result"]["correlation"] == pytest.approx(1.0)

    def test_kendall_method(self) -> None:
        from numerawis.tools.statistics import correlation_test

        result = correlation_test(
            [1, 2, 3, 4, 5], [2, 4, 6, 8, 10], method="kendall"
        )
        assert result["status"] == "success"
        assert result["result"]["correlation"] == pytest.approx(1.0)

    def test_rejects_unknown_method(self) -> None:
        from numerawis.tools.statistics import correlation_test

        with pytest.raises(ModelValidationError):
            correlation_test([1, 2, 3], [4, 5, 6], method="unknown")

    def test_rejects_mismatched_lengths(self) -> None:
        from numerawis.tools.statistics import correlation_test

        with pytest.raises(ModelValidationError):
            correlation_test([1, 2], [4, 5, 6])

    def test_rejects_too_few(self) -> None:
        from numerawis.tools.statistics import correlation_test

        with pytest.raises(ModelValidationError):
            correlation_test([1, 2], [3, 4])

    def test_method_label_in_result(self) -> None:
        from numerawis.tools.statistics import correlation_test

        result = correlation_test([1, 2, 3, 4, 5], [1, 3, 5, 7, 9])
        assert result["result"]["method"] == "Pearson"


# ======================================================================
# Probability Distribution API — 7 tools
# ======================================================================


class TestDistributionPDF:
    """Correctness tests for distribution_pdf."""

    def test_normal_pdf_at_zero(self) -> None:
        from numerawis.tools.probability import distribution_pdf

        result = distribution_pdf("normal", 0.0, loc=0.0, scale=1.0)
        assert result["status"] == "success"
        expected = 1.0 / math.sqrt(2 * math.pi)
        assert result["result"]["pdf"] == pytest.approx(expected, rel=1e-10)

    def test_normal_pdf_symmetry(self) -> None:
        from numerawis.tools.probability import distribution_pdf

        r1 = distribution_pdf("normal", 1.0, loc=0.0, scale=1.0)
        r2 = distribution_pdf("normal", -1.0, loc=0.0, scale=1.0)
        assert r1["result"]["pdf"] == pytest.approx(
            r2["result"]["pdf"], rel=1e-10
        )

    def test_poisson_pmf(self) -> None:
        from numerawis.tools.probability import distribution_pdf

        result = distribution_pdf("poisson", 2, mu=2.0)
        assert result["status"] == "success"
        assert float(result["result"]["pdf"]) > 0

    def test_unsupported_distribution_raises(self) -> None:
        from numerawis.tools.probability import distribution_pdf

        with pytest.raises(ModelValidationError):
            distribution_pdf("nonexistent", 0.0)

    def test_gaussian_alias(self) -> None:
        from numerawis.tools.probability import distribution_pdf

        r1 = distribution_pdf("normal", 0.0)
        r2 = distribution_pdf("gaussian", 0.0)
        assert r1["result"]["pdf"] == pytest.approx(
            r2["result"]["pdf"], rel=1e-10
        )


class TestDistributionPMF:
    """Correctness tests for distribution_pmf."""

    def test_binomial_pmf_exact_value(self) -> None:
        from numerawis.tools.probability import distribution_pmf

        result = distribution_pmf("binomial", 5, n=10, p=0.5)
        assert result["status"] == "success"
        assert result["result"]["pmf"] == pytest.approx(0.24609375, rel=1e-10)
        assert result["result"]["k"] == 5

    def test_poisson_pmf(self) -> None:
        import math

        from numerawis.tools.probability import distribution_pmf

        result = distribution_pmf("poisson", 2, mu=3)
        assert result["status"] == "success"
        expected = math.exp(-3) * 9 / 2
        assert result["result"]["pmf"] == pytest.approx(expected, rel=1e-10)

    def test_geometric_pmf(self) -> None:
        from numerawis.tools.probability import distribution_pmf

        result = distribution_pmf("geometric", 1, p=0.25)
        assert result["status"] == "success"
        assert result["result"]["pmf"] == pytest.approx(0.25, rel=1e-10)

    def test_non_integer_k_rejected(self) -> None:
        from numerawis.models.errors import ModelValidationError
        from numerawis.tools.probability import distribution_pmf

        with pytest.raises(ModelValidationError):
            distribution_pmf("binomial", 2.5, n=10, p=0.5)

    def test_unknown_distribution_rejected(self) -> None:
        from numerawis.models.errors import ModelValidationError
        from numerawis.tools.probability import distribution_pmf

        with pytest.raises(ModelValidationError):
            distribution_pmf("no_such_distribution", 1)


class TestDistributionCDF:
    """Correctness tests for distribution_cdf."""

    def test_normal_cdf_at_mean(self) -> None:
        from numerawis.tools.probability import distribution_cdf

        result = distribution_cdf("normal", 0.0, loc=0.0, scale=1.0)
        assert result["status"] == "success"
        assert result["result"]["cdf"] == pytest.approx(0.5, rel=1e-10)

    def test_cdf_monotone(self) -> None:
        from numerawis.tools.probability import distribution_cdf

        r1 = distribution_cdf("normal", -1.0)
        r2 = distribution_cdf("normal", 0.0)
        r3 = distribution_cdf("normal", 1.0)
        assert r1["result"]["cdf"] < r2["result"]["cdf"] < r3["result"]["cdf"]

    def test_exponential_cdf(self) -> None:
        from numerawis.tools.probability import distribution_cdf

        result = distribution_cdf("exponential", 0.0, scale=1.0)
        assert result["status"] == "success"
        assert result["result"]["cdf"] == pytest.approx(0.0, abs=1e-10)

    def test_binomial_cdf(self) -> None:
        from numerawis.tools.probability import distribution_cdf

        result = distribution_cdf("binomial", 10, n=10, p=0.5)
        assert result["status"] == "success"
        assert result["result"]["cdf"] == pytest.approx(1.0, abs=1e-10)


class TestDistributionQuantile:
    """Correctness tests for distribution_quantile."""

    def test_normal_median(self) -> None:
        from numerawis.tools.probability import distribution_quantile

        result = distribution_quantile("normal", 0.5, loc=0.0, scale=1.0)
        assert result["status"] == "success"
        assert result["result"]["value"] == pytest.approx(0.0, abs=1e-10)

    def test_quantile_0_is_min(self) -> None:
        from numerawis.tools.probability import distribution_quantile

        result = distribution_quantile("normal", 0.0)
        assert result["status"] == "success"
        assert result["result"]["value"] < -3.0

    def test_quantile_1_is_max(self) -> None:
        from numerawis.tools.probability import distribution_quantile

        result = distribution_quantile("normal", 1.0)
        assert result["status"] == "success"
        assert result["result"]["value"] > 3.0

    def test_rejects_q_out_of_range(self) -> None:
        from numerawis.tools.probability import distribution_quantile

        with pytest.raises(ModelValidationError):
            distribution_quantile("normal", -0.1)

        with pytest.raises(ModelValidationError):
            distribution_quantile("normal", 1.1)


class TestDistributionMean:
    """Correctness tests for distribution_mean."""

    def test_normal_mean(self) -> None:
        from numerawis.tools.probability import distribution_mean

        result = distribution_mean("normal", loc=5.0, scale=1.0)
        assert result["status"] == "success"
        assert result["result"]["mean"] == pytest.approx(5.0)

    def test_exponential_mean(self) -> None:
        from numerawis.tools.probability import distribution_mean

        result = distribution_mean("exponential", scale=3.0)
        assert result["status"] == "success"
        assert result["result"]["mean"] == pytest.approx(3.0)

    def test_binomial_mean(self) -> None:
        from numerawis.tools.probability import distribution_mean

        result = distribution_mean("binomial", n=20, p=0.3)
        assert result["status"] == "success"
        assert result["result"]["mean"] == pytest.approx(6.0)


class TestDistributionVariance:
    """Correctness tests for distribution_variance."""

    def test_normal_variance(self) -> None:
        from numerawis.tools.probability import distribution_variance

        result = distribution_variance("normal", loc=0.0, scale=2.0)
        assert result["status"] == "success"
        assert result["result"]["variance"] == pytest.approx(4.0)

    def test_exponential_variance(self) -> None:
        from numerawis.tools.probability import distribution_variance

        result = distribution_variance("exponential", scale=3.0)
        assert result["status"] == "success"
        assert result["result"]["variance"] == pytest.approx(9.0)

    def test_binomial_variance(self) -> None:
        from numerawis.tools.probability import distribution_variance

        result = distribution_variance("binomial", n=10, p=0.5)
        assert result["status"] == "success"
        assert result["result"]["variance"] == pytest.approx(2.5)


class TestDistributionEntropy:
    """Correctness tests for distribution_entropy."""

    def test_normal_entropy(self) -> None:
        from numerawis.tools.probability import distribution_entropy

        result = distribution_entropy("normal", loc=0.0, scale=1.0)
        assert result["status"] == "success"
        expected = 0.5 * math.log(2 * math.pi * math.e)
        assert result["result"]["entropy"] == pytest.approx(expected, rel=1e-10)

    def test_entropy_positive(self) -> None:
        from numerawis.tools.probability import distribution_entropy

        result = distribution_entropy("exponential", scale=1.0)
        assert result["result"]["entropy"] > 0

    def test_entropy_increases_with_scale(self) -> None:
        from numerawis.tools.probability import distribution_entropy

        r1 = distribution_entropy("normal", scale=1.0)
        r2 = distribution_entropy("normal", scale=2.0)
        assert r2["result"]["entropy"] > r1["result"]["entropy"]


class TestDistributionSample:
    """Correctness tests for distribution_sample."""

    def test_sample_size(self) -> None:
        from numerawis.tools.probability import distribution_sample

        result = distribution_sample("normal", size=50, seed=42)
        assert result["status"] == "success"
        assert len(result["result"]["samples"]) == 50

    def test_reproducible_with_seed(self) -> None:
        from numerawis.tools.probability import distribution_sample

        r1 = distribution_sample("normal", size=20, seed=123)
        r2 = distribution_sample("normal", size=20, seed=123)
        assert r1["result"]["samples"] == r2["result"]["samples"]

    def test_different_seeds_differ(self) -> None:
        from numerawis.tools.probability import distribution_sample

        r1 = distribution_sample("normal", size=100, seed=1)
        r2 = distribution_sample("normal", size=100, seed=2)
        assert r1["result"]["samples"] != r2["result"]["samples"]

    def test_sample_mean_close_to_true_mean(self) -> None:
        from numerawis.tools.probability import distribution_sample

        result = distribution_sample(
            "normal", size=10000, seed=42, loc=5.0, scale=0.1
        )
        samples = result["result"]["samples"]
        assert abs(sum(samples) / len(samples) - 5.0) < 0.05

    def test_unsupported_distribution_raises(self) -> None:
        from numerawis.tools.probability import distribution_sample

        with pytest.raises(ModelValidationError):
            distribution_sample("nonexistent", size=10)


# ======================================================================
# Numerical Analysis — 3 tools
# ======================================================================


class TestRobustRegression:
    """Correctness tests for robust_regression."""

    def test_clean_data_recovers_slope(self) -> None:
        from numerawis.tools.statistics import robust_regression

        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        y = [2.1, 3.9, 6.2, 7.8, 10.1]
        result = robust_regression(x, y)
        assert result["iterations"] >= 1
        assert result["method"] == "statsmodels.RLM"
        assert result["coefficients"]["x1"] == pytest.approx(2.0, abs=0.05)
        assert result["coefficients"]["intercept"] == pytest.approx(0.0, abs=0.15)

    def test_outlier_resistance_better_than_ols(self) -> None:
        import numpy as np

        from numerawis.engines.statistics import StatisticsEngine
        from numerawis.tools.statistics import robust_regression

        x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        y = [2.0, 4.0, 6.0, 8.0, 10.0, 40.0]
        robust = robust_regression(x, y)
        ols = StatisticsEngine().linear_regression(x, y)
        robust_slope_err = abs(robust["coefficients"]["x1"] - 2.0)
        ols_slope_err = abs(ols["coefficients"]["x1"] - 2.0)
        assert robust_slope_err < ols_slope_err
        assert np.isfinite(robust["residual_scale"])

    def test_unknown_norm_rejected(self) -> None:
        from numerawis.models.errors import ModelValidationError
        from numerawis.tools.statistics import robust_regression

        with pytest.raises(ModelValidationError):
            robust_regression([1.0, 2.0], [1.0, 2.0], norm="bogus_norm")

    def test_length_mismatch_rejected(self) -> None:
        from numerawis.models.errors import ModelValidationError
        from numerawis.tools.statistics import robust_regression

        with pytest.raises(ModelValidationError):
            robust_regression([1.0, 2.0, 3.0], [1.0, 2.0])

    def test_lad_norm_runs(self) -> None:
        from numerawis.tools.statistics import robust_regression

        result = robust_regression(
            [1.0, 2.0, 3.0], [2.0, 4.0, 6.0], norm="hampel"
        )
        assert result["norm"] == "hampel"
        assert result["iterations"] >= 1


class TestLogisticRegression:
    """Correctness tests for logistic_regression."""

    def test_separable_data_positive_coefficient(self) -> None:
        from numerawis.tools.statistics import logistic_regression

        x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        y = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
        result = logistic_regression(x, y)
        assert result["method"] == "statsmodels.Logit"
        assert result["result"]["coefficients"]["coef_1"] > 0
        assert result["result"]["accuracy"] >= 0.75
        pseudo_r2 = result["result"]["pseudo_r_squared"]
        assert pseudo_r2 is not None and 0 < pseudo_r2 < 1

    def test_confusion_matrix_sums_to_n(self) -> None:
        from numerawis.tools.statistics import logistic_regression

        x = [float(i) for i in range(12)]
        y = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        result = logistic_regression(x, y)
        cm = result["result"]["confusion_matrix"]
        total = sum(cm.values())
        assert total == result["result"]["n_observations"] == 12

    def test_multiple_predictors_parameter_count(self) -> None:
        from numerawis.tools.statistics import logistic_regression

        x = [
            [1.0, 10.0], [2.0, 9.0], [3.0, 8.0], [4.0, 7.0],
            [5.0, 6.0], [6.0, 5.0], [7.0, 4.0], [8.0, 3.0],
        ]
        y = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
        result = logistic_regression(x, y)
        assert result["result"]["n_parameters"] == 3

    def test_no_intercept(self) -> None:
        from numerawis.tools.statistics import logistic_regression

        x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        y = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        result = logistic_regression(x, y, add_intercept=False)
        assert result["result"]["n_parameters"] == 1

    def test_non_binary_y_rejected(self) -> None:
        from numerawis.tools.statistics import logistic_regression

        with pytest.raises(ModelValidationError):
            logistic_regression(
                [1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 2.0, 1.0]
            )

    def test_length_mismatch_rejected(self) -> None:
        from numerawis.tools.statistics import logistic_regression

        with pytest.raises(ModelValidationError):
            logistic_regression([1.0, 2.0, 3.0], [0.0, 1.0])

    def test_fewer_observations_than_parameters_rejected(self) -> None:
        from numerawis.tools.statistics import logistic_regression

        with pytest.raises(ModelValidationError):
            logistic_regression([[1.0, 2.0]], [0.0])

    def test_empty_x_rejected(self) -> None:
        from numerawis.tools.statistics import logistic_regression

        with pytest.raises(ModelValidationError):
            logistic_regression([], [])

    def test_perfect_separation_reported_as_warning(self) -> None:
        """Perfectly separable data should be flagged via warnings, not crash."""
        from numerawis.tools.statistics import logistic_regression

        x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        y = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
        result = logistic_regression(x, y)
        assert result["status"] == "success"
        # Warning(s) should be present about separation/convergence
        assert len(result["warnings"]) >= 1
        assert any(
            "separation" in w.lower() or "converge" in w.lower()
            for w in result["warnings"]
        )
        # Odds ratios must be finite, even under separation
        for v in result["result"]["odds_ratios"].values():
            assert v == v  # not NaN



class TestConvertUnits:
    """Correctness tests for convert_units."""

    def test_km_per_hour_to_m_per_second(self) -> None:
        from numerawis.tools.units import convert_units

        result = convert_units(100, "km/h", "m/s")
        assert result["status"] == "success"
        assert result["result"]["converted_value"] == pytest.approx(
            100 / 3.6, rel=1e-12
        )

    def test_round_trip(self) -> None:
        from numerawis.tools.units import convert_units

        forward = convert_units(5, "mile", "km")
        back = convert_units(forward["result"]["converted_value"], "km", "mile")
        assert back["result"]["converted_value"] == pytest.approx(5.0, rel=1e-12)

    def test_incompatible_dimensions_rejected(self) -> None:
        from numerawis.models.errors import ModelValidationError
        from numerawis.tools.units import convert_units

        with pytest.raises(ModelValidationError):
            convert_units(1, "m", "s")

    def test_unknown_unit_rejected(self) -> None:
        from numerawis.models.errors import ModelValidationError
        from numerawis.tools.units import convert_units

        with pytest.raises(ModelValidationError):
            convert_units(1, "bogus_unit", "m")


class TestCheckDimensions:
    """Correctness tests for check_dimensions."""

    def test_newton_dimensions(self) -> None:
        from numerawis.tools.units import check_dimensions

        result = check_dimensions("kg*m/s**2")
        assert result["result"]["dimensions"] == {
            "length": 1,
            "mass": 1,
            "time": -2,
        }
        assert result["result"]["is_dimensionless"] is False

    def test_dimensionless_expression(self) -> None:
        from numerawis.tools.units import check_dimensions

        result = check_dimensions("N*m/J")
        assert result["result"]["is_dimensionless"] is True

    def test_unknown_symbol_becomes_independent_dimension(self) -> None:
        from numerawis.tools.units import check_dimensions

        result = check_dimensions("x*meter")
        assert result["result"]["dimensions"].get("x") == 1


class TestSimplifyUnits:
    """Correctness tests for simplify_units."""

    def test_cancels_compatible_units(self) -> None:
        from numerawis.tools.units import simplify_units

        result = simplify_units("km/h*h/km")
        assert result["status"] == "success"
        assert result["result"]["dimensions"] == {}

    def test_newton_meter_over_joule_is_dimensionless(self) -> None:
        from numerawis.tools.units import simplify_units

        result = simplify_units("N*m/J")
        assert result["result"]["is_dimensionless"] is True


class TestAddQuantities:
    """Correctness tests for add_quantities."""

    def test_mixed_length_units(self) -> None:
        from numerawis.tools.units import add_quantities

        result = add_quantities(["3 m", "50 cm", "1.2 km"])
        assert result["result"]["sum"] == pytest.approx(1203.5, rel=1e-12)
        assert result["result"]["units"] == "meter"

    def test_incompatible_addition_rejected(self) -> None:
        from numerawis.models.errors import ModelValidationError
        from numerawis.tools.units import add_quantities

        with pytest.raises(ModelValidationError):
            add_quantities(["3 m", "5 s"])

    def test_single_quantity_rejected(self) -> None:
        from numerawis.models.errors import ModelValidationError
        from numerawis.tools.units import add_quantities

        with pytest.raises(ModelValidationError):
            add_quantities(["3 m"])


class TestMultiplyQuantities:
    """Correctness tests for multiply_quantities."""

    def test_force_times_distance(self) -> None:
        from numerawis.tools.units import multiply_quantities

        result = multiply_quantities(["5 N", "3 m"])
        assert result["result"]["product"] == pytest.approx(15.0, rel=1e-12)
        assert result["result"]["dimension"] == "L^2*M*T^-2"

    def test_velocity_times_time_gives_length(self) -> None:
        from numerawis.tools.units import multiply_quantities

        result = multiply_quantities(["9.81 m/s", "2 s"])
        assert result["result"]["product"] == pytest.approx(19.62, rel=1e-12)
        assert result["result"]["dimension"] == "L"


class TestVerifyPhysicalEquation:
    """Correctness tests for verify_physical_equation."""

    def test_newton_second_law_dimensionally_consistent(self) -> None:
        from numerawis.tools.units import verify_physical_equation

        result = verify_physical_equation(
            "F",
            "m*a",
            symbol_dimensions={
                "F": "force",
                "m": "mass",
                "a": "acceleration",
            },
        )
        assert result["result"]["dimensionally_consistent"] is True
        assert result["result"]["symbolically_consistent"] is None

    def test_numeric_quantities_agree(self) -> None:
        from numerawis.tools.units import verify_physical_equation

        result = verify_physical_equation(
            "9.81 m/s**2 * 2 kg", "19.62 N"
        )
        assert result["result"]["dimensionally_consistent"] is True
        assert result["result"]["symbolically_consistent"] is True

    def test_wrong_numeric_value_detected(self) -> None:
        from numerawis.tools.units import verify_physical_equation

        result = verify_physical_equation(
            "9.81 m/s**2 * 2 kg", "20 N"
        )
        assert result["result"]["dimensionally_consistent"] is True
        assert result["result"]["symbolically_consistent"] is False
        assert result["warnings"]

    def test_inconsistent_dimensions_detected(self) -> None:
        from numerawis.tools.units import verify_physical_equation

        result = verify_physical_equation(
            "E",
            "m*c**3",
            symbol_dimensions={
                "E": "energy",
                "m": "mass",
                "c": "velocity",
            },
        )
        assert result["result"]["dimensionally_consistent"] is False

    def test_undeclared_symbols_are_independent_dimensions(self) -> None:
        from numerawis.tools.units import verify_physical_equation

        result = verify_physical_equation("q1", "q2")
        assert result["result"]["dimensionally_consistent"] is False

    def test_unknown_declared_dimension_rejected(self) -> None:
        from numerawis.models.errors import ModelValidationError
        from numerawis.tools.units import verify_physical_equation

        with pytest.raises(ModelValidationError):
            verify_physical_equation(
                "x", "y", symbol_dimensions={"x": "bogus_dim"}
            )

    def test_limitations_always_reported(self) -> None:
        from numerawis.tools.units import verify_physical_equation

        result = verify_physical_equation(
            "9.81 m/s**2 * 2 kg", "19.62 N"
        )
        limitations = result["limitations"]
        assert any("not sufficient" in item for item in limitations)


class TestIntervalAdd:
    """Correctness tests for interval_add."""

    def test_simple_sum(self) -> None:
        from numerawis.tools.intervals import interval_add

        result = interval_add([1, 2], [3, 4])
        assert result["result"]["lower"] == pytest.approx(4.0)
        assert result["result"]["upper"] == pytest.approx(6.0)

    def test_scalar_operand(self) -> None:
        from numerawis.tools.intervals import interval_add

        result = interval_add(1.0, [0.5, 1.5])
        assert result["result"]["lower"] == pytest.approx(1.5)
        assert result["result"]["upper"] == pytest.approx(2.5)

    def test_reversed_bounds_rejected(self) -> None:
        from numerawis.models.errors import ModelValidationError
        from numerawis.tools.intervals import interval_add

        with pytest.raises(ModelValidationError):
            interval_add([2, 1], [3, 4])


class TestIntervalMultiply:
    """Correctness tests for interval_multiply."""

    def test_mixed_sign_product(self) -> None:
        from numerawis.tools.intervals import interval_multiply

        result = interval_multiply([-1, 2], [-3, 4])
        assert result["result"]["lower"] == pytest.approx(-6.0)
        assert result["result"]["upper"] == pytest.approx(8.0)

    def test_negative_intervals(self) -> None:
        from numerawis.tools.intervals import interval_multiply

        result = interval_multiply([-2, -1], [-3, -2])
        assert result["result"]["lower"] == pytest.approx(2.0)
        assert result["result"]["upper"] == pytest.approx(6.0)


class TestIntervalEvaluate:
    """Correctness tests for interval_evaluate."""

    def test_enclosure_contains_true_range(self) -> None:
        import math

        from numerawis.tools.intervals import interval_evaluate

        result = interval_evaluate("sin(x) + x**2", "x", 1, 2)
        assert result["status"] == "success"
        lower = result["result"]["lower"]
        upper = result["result"]["upper"]
        assert lower <= math.sin(1) + 1 + 1e-12
        assert upper >= 4 + math.sin(2) - 1e-12
        assert result["result"]["bounded"] is True

    def test_singularity_reported_unbounded(self) -> None:
        from numerawis.tools.intervals import interval_evaluate

        result = interval_evaluate("1/x", "x", -1, 1)
        assert result["result"]["bounded"] is False
        assert result["warnings"]

    def test_unsupported_function_rejected(self) -> None:
        from numerawis.models.errors import ModelValidationError
        from numerawis.tools.intervals import interval_evaluate

        with pytest.raises(ModelValidationError):
            interval_evaluate("atan(x)", "x", 0, 1)

    def test_wrong_variable_rejected(self) -> None:
        from numerawis.models.errors import ModelValidationError
        from numerawis.tools.intervals import interval_evaluate

        with pytest.raises(ModelValidationError):
            interval_evaluate("x**2", "t", 0, 1)


class TestIntervalIntegrate:
    """Correctness tests for interval_integrate."""

    def test_bounds_contain_true_value(self) -> None:
        from numerawis.tools.intervals import interval_integrate

        result = interval_integrate("exp(-x**2)", "x", 0, 1, panels=64)
        lower = result["result"]["lower_bound"]
        upper = result["result"]["upper_bound"]
        true_value = 0.7468241328124271
        assert lower <= true_value <= upper
        assert result["result"]["bound_width"] < 0.05

    def test_more_panels_tighten_bounds(self) -> None:
        from numerawis.tools.intervals import interval_integrate

        coarse = interval_integrate("exp(-x**2)", "x", 0, 1, panels=8)
        fine = interval_integrate("exp(-x**2)", "x", 0, 1, panels=128)
        assert (
            fine["result"]["bound_width"] < coarse["result"]["bound_width"]
        )

    def test_singular_integrand_reports_no_bound(self) -> None:
        from numerawis.tools.intervals import interval_integrate

        result = interval_integrate("1/x", "x", -1, 1)
        assert result["result"]["bounded"] is False
        assert result["result"]["lower_bound"] is None

    def test_invalid_panels_rejected(self) -> None:
        from numerawis.models.errors import ModelValidationError
        from numerawis.tools.intervals import interval_integrate

        with pytest.raises(ModelValidationError):
            interval_integrate("x", "x", 0, 1, panels=0)


class TestIntervalSolve:
    """Correctness tests for interval_solve."""

    def test_finds_both_sqrt_two_roots(self) -> None:
        import math

        from numerawis.tools.intervals import interval_solve

        result = interval_solve("x**2 - 2", "x", -3, 3, tolerance=1e-8)
        roots = result["result"]["roots"]
        assert len(roots) == 2
        centers = sorted(
            (r["enclosure"][0] + r["enclosure"][1]) / 2 for r in roots
        )
        assert centers[0] == pytest.approx(-math.sqrt(2), abs=1e-6)
        assert centers[1] == pytest.approx(math.sqrt(2), abs=1e-6)

    def test_tangency_root_reported_indeterminate(self) -> None:
        from numerawis.tools.intervals import interval_solve

        result = interval_solve("(x - 1)**2", "x", 0, 2, tolerance=1e-6)
        assert result["result"]["roots"] == []
        assert result["result"]["indeterminate_regions"]

    def test_invalid_bracket_rejected(self) -> None:
        from numerawis.models.errors import ModelValidationError
        from numerawis.tools.intervals import interval_solve

        with pytest.raises(ModelValidationError):
            interval_solve("x", "x", 1, 0)


class TestIntervalRoot:
    """Correctness tests for interval_root."""

    def test_square_root_enclosure(self) -> None:
        import math

        from numerawis.tools.intervals import interval_root

        result = interval_root(2, 2)
        # Endpoints are converted to Python floats, which can round
        # either way at the last bit; compare with a tiny tolerance.
        assert result["result"]["lower"] <= math.sqrt(2) + 1e-12
        assert result["result"]["upper"] >= math.sqrt(2) - 1e-12

    def test_negative_odd_root(self) -> None:
        from numerawis.tools.intervals import interval_root

        result = interval_root(-27, 3)
        assert result["result"]["lower"] <= -3.0
        assert result["result"]["upper"] >= -3.0

    def test_even_root_of_negative_rejected(self) -> None:
        from numerawis.models.errors import ModelValidationError
        from numerawis.tools.intervals import interval_root

        with pytest.raises(ModelValidationError):
            interval_root(-8, 2)

    def test_degree_below_two_rejected(self) -> None:
        from numerawis.models.errors import ModelValidationError
        from numerawis.tools.intervals import interval_root

        with pytest.raises(ModelValidationError):
            interval_root(8, 1)


class TestIdentifySequence:
    """Correctness tests for identify_sequence."""

    def test_geometric(self) -> None:
        from numerawis.tools.sequences_series import identify_sequence

        result = identify_sequence([2, 4, 8, 16, 32])
        assert result["result"]["identified_type"] == "geometric"
        assert result["result"]["parameters"]["common_ratio"] == "2"
        assert result["result"]["verified_on_all_terms"] is True

    def test_arithmetic(self) -> None:
        from numerawis.tools.sequences_series import identify_sequence

        result = identify_sequence([3, 7, 11, 15])
        assert result["result"]["identified_type"] == "arithmetic"
        assert result["result"]["parameters"]["common_difference"] == "4"

    def test_constant(self) -> None:
        from numerawis.tools.sequences_series import identify_sequence

        result = identify_sequence([5, 5, 5, 5])
        assert result["result"]["identified_type"] == "constant"

    def test_polynomial_squares(self) -> None:
        from numerawis.tools.sequences_series import identify_sequence

        result = identify_sequence([1, 4, 9, 16, 25])
        assert result["result"]["identified_type"] == "polynomial_degree_2"
        assert result["result"]["formula"] == "n**2"

    def test_polynomial_cubes(self) -> None:
        from numerawis.tools.sequences_series import identify_sequence

        result = identify_sequence([1, 8, 27, 64, 125])
        assert result["result"]["identified_type"] == "polynomial_degree_3"
        assert result["result"]["formula"] == "n**3"

    def test_rational_terms(self) -> None:
        from numerawis.tools.sequences_series import identify_sequence

        result = identify_sequence(["1/3", "2/3", "1", "4/3"])
        assert result["result"]["identified_type"] == "arithmetic"
        assert result["result"]["parameters"]["common_difference"] == "1/3"

    def test_fibonacci_not_misidentified(self) -> None:
        from numerawis.tools.sequences_series import identify_sequence

        result = identify_sequence([1, 1, 2, 3, 5, 8])
        assert result["result"]["identified_type"] is None
        assert result["warnings"]

    def test_too_few_terms_rejected(self) -> None:
        from numerawis.models.errors import ModelValidationError
        from numerawis.tools.sequences_series import identify_sequence

        with pytest.raises(ModelValidationError):
            identify_sequence([1, 2])

    def test_non_numeric_rejected(self) -> None:
        from numerawis.models.errors import ModelValidationError
        from numerawis.tools.sequences_series import identify_sequence

        with pytest.raises(ModelValidationError):
            identify_sequence([1, "abc", 3])

    def test_limitations_reported(self) -> None:
        from numerawis.tools.sequences_series import identify_sequence

        result = identify_sequence([2, 4, 6, 8])
        assert any("not proof" in item for item in result["limitations"])


class TestFindAllRoots:
    """Correctness tests for find_all_roots."""

    def test_finds_two_roots_of_parabola(self) -> None:
        from numerawis.tools.numerical_analysis import find_all_roots

        result = find_all_roots(lambda x: x**2 - 1, -3.0, 3.0)
        assert result["status"] == "success"
        roots = [r["root"] for r in result["result"]["roots"]]
        assert len(roots) >= 2
        assert any(abs(r - 1.0) < 1e-6 for r in roots)
        assert any(abs(r + 1.0) < 1e-6 for r in roots)

    def test_finds_sine_roots(self) -> None:
        from numerawis.tools.numerical_analysis import find_all_roots

        result = find_all_roots(math.sin, 0.0, 2 * math.pi + 0.1)
        assert result["status"] == "success"
        roots = [r["root"] for r in result["result"]["roots"]]
        assert len(roots) >= 3
        assert result["result"]["n_roots"] >= 3

    def test_residuals_are_small(self) -> None:
        from numerawis.tools.numerical_analysis import find_all_roots

        result = find_all_roots(lambda x: x**3 - 6 * x**2 + 11 * x - 6, 0.0, 4.0)
        for root_info in result["result"]["roots"]:
            assert root_info["absolute_residual"] < 1e-8

    def test_no_roots_returns_empty(self) -> None:
        from numerawis.tools.numerical_analysis import find_all_roots

        result = find_all_roots(lambda x: x**2 + 1, 0.0, 5.0)
        assert result["status"] == "success"
        assert result["result"]["n_roots"] == 0
        assert any("No roots" in w for w in result["warnings"])

    def test_rejects_noncallable(self) -> None:
        from numerawis.tools.numerical_analysis import find_all_roots

        with pytest.raises(ModelValidationError):
            find_all_roots("not a function", 0.0, 1.0)

    def test_rejects_invalid_interval(self) -> None:
        from numerawis.tools.numerical_analysis import find_all_roots

        with pytest.raises(ModelValidationError):
            find_all_roots(lambda x: x, 5.0, 2.0)


class TestBracketRoot:
    """Correctness tests for bracket_root."""

    def test_finds_bracket_for_parabola(self) -> None:
        from numerawis.tools.numerical_analysis import bracket_root

        result = bracket_root(lambda x: x**2 - 2, -3.0, 3.0)
        assert result["status"] == "success"
        assert result["result"]["n_brackets"] >= 2

    def test_bracket_signs_opposite(self) -> None:
        from numerawis.tools.numerical_analysis import bracket_root

        result = bracket_root(lambda x: x**2 - 2, -3.0, 3.0)
        for bracket in result["result"]["brackets"]:
            f_lower = float(bracket["f_lower"])
            f_upper = float(bracket["f_upper"])
            assert f_lower * f_upper < 0

    def test_single_bracket(self) -> None:
        from numerawis.tools.numerical_analysis import bracket_root

        result = bracket_root(lambda x: x - 0.5, 0.0, 1.0)
        assert result["status"] == "success"
        assert result["result"]["n_brackets"] == 1

    def test_search_metadata(self) -> None:
        from numerawis.tools.numerical_analysis import bracket_root

        result = bracket_root(lambda x: x - 1, 0.0, 2.0)
        assert result["result"]["search_interval"] == [0.0, 2.0]
        assert result["result"]["n_points_scanned"] == 100


class TestVerifyRoot:
    """Correctness tests for verify_root."""

    def test_good_root(self) -> None:
        from numerawis.tools.numerical_analysis import verify_root

        result = verify_root(lambda x: x**2 - 2, math.sqrt(2))
        assert result["status"] == "success"
        assert result["result"]["is_root"] is True
        assert result["result"]["absolute_residual"] < 1e-12
        assert result["result"]["precision_achieved"] > 10

    def test_bad_root(self) -> None:
        from numerawis.tools.numerical_analysis import verify_root

        result = verify_root(lambda x: x**2 - 2, 1.0)
        assert result["status"] == "success"
        assert result["result"]["is_root"] is False
        assert result["result"]["absolute_residual"] > 0.5

    def test_derivative_at_root(self) -> None:
        from numerawis.tools.numerical_analysis import verify_root

        result = verify_root(lambda x: x - 1.0, 1.0)
        assert result["status"] == "success"
        assert result["result"]["derivative_at_root"] is not None
        assert abs(float(result["result"]["derivative_at_root"]) - 1.0) < 0.01

    def test_residual_in_envelope(self) -> None:
        from numerawis.tools.numerical_analysis import verify_root

        result = verify_root(lambda x: x**2 - 4, 2.0)
        assert result["error_estimate"] == pytest.approx(0.0, abs=1e-12)

    def test_rejects_noncallable(self) -> None:
        from numerawis.tools.numerical_analysis import verify_root

        with pytest.raises(ModelValidationError):
            verify_root("not callable", 1.0)

    def test_rejects_non_finite_candidate(self) -> None:
        from numerawis.tools.numerical_analysis import verify_root

        with pytest.raises(ModelValidationError):
            verify_root(lambda x: x, float("nan"))

    def test_warning_for_bad_root(self) -> None:
        from numerawis.tools.numerical_analysis import verify_root

        result = verify_root(lambda x: x - 1.0, 5.0, tolerance=1e-12)
        assert any("residual" in w.lower() for w in result["warnings"])


# ======================================================================
# Complex Analysis — 2 tools
# ======================================================================


class TestContourIntegral:
    """Correctness tests for contour_integral."""

    def test_simple_pole_at_origin(self) -> None:
        from numerawis.tools.complex_analysis import contour_integral

        result = contour_integral("1/z", "z", center="0", radius="2")
        assert result["status"] == "success"
        assert result["result"]["poles_inside"] >= 1
        assert result["method"] == "residue_theorem"

    def test_no_poles(self) -> None:
        from numerawis.tools.complex_analysis import contour_integral

        result = contour_integral("1", "z", center="0", radius="1")
        assert result["status"] == "success"
        assert result["result"]["poles_inside"] == 0
        assert "0" in result["result"]["integral"]

    def test_has_assumptions(self) -> None:
        from numerawis.tools.complex_analysis import contour_integral

        result = contour_integral("1/(z-1)", "z", center="0", radius="2")
        assert len(result["assumptions"]) >= 2
        assert result["result"]["poles_inside"] >= 1

    def test_rejects_empty_expression(self) -> None:
        from numerawis.tools.complex_analysis import contour_integral

        with pytest.raises(ModelValidationError):
            contour_integral("", "z")

    def test_rejects_empty_variable(self) -> None:
        from numerawis.tools.complex_analysis import contour_integral

        with pytest.raises(ModelValidationError):
            contour_integral("1/z", "")


class TestAnalyticityCheck:
    """Correctness tests for analyticity_check."""

    def test_polynomial_is_analytic(self) -> None:
        from numerawis.tools.complex_analysis import analyticity_check

        result = analyticity_check("z**2 + 1", "z")
        assert result["status"] == "success"
        assert result["result"]["is_analytic"] is True
        assert result["result"]["n_singularities"] == 0

    def test_rational_has_singularity(self) -> None:
        from numerawis.tools.complex_analysis import analyticity_check

        result = analyticity_check("1/(z - 1)", "z")
        assert result["status"] == "success"
        assert result["result"]["n_singularities"] >= 1

    def test_classification_structure(self) -> None:
        from numerawis.tools.complex_analysis import analyticity_check

        result = analyticity_check("1/(z - 1)", "z")
        classification = result["result"]["classification"]
        assert "poles" in classification
        assert "removable" in classification
        assert "essential" in classification

    def test_rejects_empty_expression(self) -> None:
        from numerawis.tools.complex_analysis import analyticity_check

        with pytest.raises(ModelValidationError):
            analyticity_check("", "z")


# ======================================================================
# Optimization — 1 tool
# ======================================================================


class TestOptimizationDiagnostics:
    """Correctness tests for optimization_diagnostics."""

    def test_converged_result(self) -> None:
        from numerawis.tools.optimization import optimization_diagnostics

        result = optimization_diagnostics({
            "success": True,
            "fun": 0.0,
            "x": [0.0],
            "nfev": 10,
            "nit": 5,
            "status": 0,
            "message": "Optimization terminated successfully.",
        })
        assert result["status"] == "success"
        assert result["result"]["converged"] is True
        assert result["result"]["objective_value"] == 0.0
        assert result["result"]["function_evaluations"] == 10
        assert result["result"]["iterations"] == 5

    def test_nonconverged_result(self) -> None:
        from numerawis.tools.optimization import optimization_diagnostics

        result = optimization_diagnostics({
            "success": False,
            "fun": 5.0,
            "x": [2.0],
            "nfev": 100,
            "nit": 50,
            "status": 1,
            "message": "Maximum iterations reached.",
        })
        assert result["result"]["converged"] is False
        assert any("converge" in w.lower() for w in result["warnings"])

    def test_nested_envelope(self) -> None:
        from numerawis.tools.optimization import optimization_diagnostics

        inner = {
            "success": True,
            "fun": 1.0,
            "x": [0.0],
            "nfev": 5,
            "nit": 3,
            "status": 0,
            "message": "ok",
        }
        result = optimization_diagnostics({"result": inner, "status": "success"})
        assert result["result"]["converged"] is True
        assert result["result"]["objective_value"] == 1.0

    def test_default_values(self) -> None:
        from numerawis.tools.optimization import optimization_diagnostics

        result = optimization_diagnostics({})
        assert result["status"] == "success"
        assert result["result"]["converged"] is False
        assert result["result"]["objective_value"] is None

    def test_gradient_norm(self) -> None:
        from numerawis.tools.optimization import optimization_diagnostics

        result = optimization_diagnostics({
            "success": True,
            "fun": 0.0,
            "jac": np.array([0.1, 0.2]),
            "message": "ok",
        })
        assert result["result"]["gradient_norm"] is not None
        assert abs(float(result["result"]["gradient_norm"]) - np.linalg.norm([0.1, 0.2])) < 1e-10


# ======================================================================
# Tensor — 1 tool
# ======================================================================


class TestTensorTrace:
    """Correctness tests for tensor_trace."""

    def test_identity_trace(self) -> None:
        from numerawis.tools.tensor import tensor_trace

        result = tensor_trace([[1, 0], [0, 1]])
        assert result["status"] == "success"
        assert result["result"]["trace_value"] == 2.0

    def test_diagonal_trace(self) -> None:
        from numerawis.tools.tensor import tensor_trace

        result = tensor_trace([[5, 0, 0], [0, 3, 0], [0, 0, 7]])
        assert result["status"] == "success"
        assert result["result"]["trace_value"] == 15.0

    def test_nondiagonal_trace(self) -> None:
        from numerawis.tools.tensor import tensor_trace

        result = tensor_trace([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        assert result["status"] == "success"
        assert result["result"]["trace_value"] == 15.0

    def test_shape_reported(self) -> None:
        from numerawis.tools.tensor import tensor_trace

        result = tensor_trace([[1, 2], [3, 4]])
        assert result["result"]["shape"] == [2, 2]

    def test_rejects_nonsquare(self) -> None:
        from numerawis.tools.tensor import tensor_trace

        with pytest.raises(ModelValidationError):
            tensor_trace([[1, 2, 3], [4, 5, 6]])

    def test_rejects_1d(self) -> None:
        from numerawis.tools.tensor import tensor_trace

        with pytest.raises(ModelValidationError):
            tensor_trace([1, 2, 3])

    def test_1x1_trace(self) -> None:
        from numerawis.tools.tensor import tensor_trace

        result = tensor_trace([[42]])
        assert result["result"]["trace_value"] == 42.0
        assert result["result"]["shape"] == [1, 1]


# ======================================================================
# Schur Decomposition (Section 9)
# ======================================================================


class TestSchurDecomposition:
    """Correctness tests for schur_decomposition."""

    def test_symmetric_matrix(self) -> None:
        from numerawis.tools.linear_algebra import schur_decomposition

        result = schur_decomposition([[2, 1], [1, 3]])
        assert result["status"] == "success"
        t_mat = result["result"]["T"]
        z_mat = result["result"]["Z"]
        assert result["result"]["reconstruction_error"] < 1e-10
        reconstructed = np.array(z_mat) @ np.array(t_mat) @ np.array(z_mat).T
        original = np.array([[2, 1], [1, 3]])
        assert np.allclose(reconstructed, original, atol=1e-10)

    def test_diagonal_matrix(self) -> None:
        from numerawis.tools.linear_algebra import schur_decomposition

        result = schur_decomposition([[5, 0], [0, 3]])
        assert result["status"] == "success"
        assert result["result"]["reconstruction_error"] < 1e-10

    def test_3x3_matrix(self) -> None:
        from numerawis.tools.linear_algebra import schur_decomposition

        result = schur_decomposition(
            [[1, 2, 3], [0, 4, 5], [0, 0, 6]]
        )
        assert result["status"] == "success"
        assert result["result"]["reconstruction_error"] < 1e-10

    def test_rejects_nonsquare(self) -> None:
        from numerawis.tools.linear_algebra import schur_decomposition

        with pytest.raises(ModelValidationError):
            schur_decomposition([[1, 2, 3], [4, 5, 6]])

    def test_standard_envelope(self) -> None:
        from numerawis.tools.linear_algebra import schur_decomposition

        result = schur_decomposition([[1, 0], [0, 2]])
        for key in ("status", "result", "method", "precision", "warnings"):
            assert key in result

    def test_result_has_t_and_z(self) -> None:
        from numerawis.tools.linear_algebra import schur_decomposition

        result = schur_decomposition([[4, 1], [2, 3]])
        assert "T" in result["result"]
        assert "Z" in result["result"]
        assert "reconstruction_error" in result["result"]


# ======================================================================
# Root Sensitivity (Section 7)
# ======================================================================


class TestRootSensitivity:
    """Correctness tests for root_sensitivity."""

    def test_simple_root_sensitivity(self) -> None:
        from numerawis.tools.numerical_analysis import root_sensitivity

        result = root_sensitivity(lambda x: x**2 - 4, 2.0)
        assert result["status"] == "success"
        r = result["result"]
        assert r["root"] == 2.0
        assert abs(r["analytical_sensitivity"] - (-0.25)) < 0.01

    def test_linear_function_sensitivity(self) -> None:
        from numerawis.tools.numerical_analysis import root_sensitivity

        result = root_sensitivity(lambda x: 2 * x - 6, 3.0)
        assert result["status"] == "success"
        r = result["result"]
        assert r["root"] == 3.0
        assert abs(r["analytical_sensitivity"] - (-0.5)) < 0.01

    def test_residual_near_zero(self) -> None:
        from numerawis.tools.numerical_analysis import root_sensitivity

        result = root_sensitivity(lambda x: x - 1, 1.0)
        assert result["status"] == "success"
        assert abs(result["result"]["residual"]) < 1e-10

    def test_standard_envelope(self) -> None:
        from numerawis.tools.numerical_analysis import root_sensitivity

        result = root_sensitivity(lambda x: x**2 - 1, 1.0)
        for key in ("status", "result", "method", "precision", "warnings"):
            assert key in result

    def test_custom_perturbations(self) -> None:
        from numerawis.tools.numerical_analysis import root_sensitivity

        result = root_sensitivity(
            lambda x: x**2 - 9, 3.0, perturbations=[1e-3, 1e-5]
        )
        assert result["status"] == "success"
        assert len(result["result"]["perturbation_analysis"]) == 2


# ======================================================================
# Integer Programming (Section 26)
# ======================================================================


class TestIntegerProgramming:
    """Correctness tests for integer_programming."""

    def test_basic_ip(self) -> None:
        from numerawis.tools.optimization import integer_programming

        result = integer_programming(
            [1, -2],
            inequality_matrix=[[1, 1]],
            inequality_bounds=[6],
            bounds=[(0, None), (0, None)],
        )
        assert result["status"] == "success"
        assert result["result"]["success"]
        x = result["result"]["x"]
        assert all(v == int(v) for v in x)
        assert x[0] == 0
        assert x[1] == 6

    def test_knapsack_style(self) -> None:
        from numerawis.tools.optimization import integer_programming

        result = integer_programming(
            [-3, -5],
            inequality_matrix=[[1, 2], [2, 1]],
            inequality_bounds=[8, 7],
            bounds=[(0, None), (0, None)],
        )
        assert result["status"] == "success"
        assert result["result"]["success"]
        x = result["result"]["x"]
        assert all(v == int(v) for v in x)

    def test_equality_constraint(self) -> None:
        from numerawis.tools.optimization import integer_programming

        result = integer_programming(
            [1, 1],
            equality_matrix=[[1, 1]],
            equality_bounds=[5],
            bounds=[(0, None), (0, None)],
        )
        assert result["status"] == "success"
        assert result["result"]["success"]
        assert abs(sum(result["result"]["x"]) - 5) < 1e-6

    def test_standard_envelope(self) -> None:
        from numerawis.tools.optimization import integer_programming

        result = integer_programming(
            [1, 1],
            bounds=[(0, 10), (0, 10)],
        )
        for key in ("status", "result", "method", "assumptions", "verification"):
            assert key in result

    def test_infeasible_mismatch_bounds_raises(self) -> None:
        from numerawis.tools.optimization import integer_programming

        with pytest.raises(ModelValidationError):
            integer_programming(
                [1],
                inequality_matrix=[[1]],
                inequality_bounds=[5],
                bounds=[(0, 10)],
                equality_matrix=[[1]],
            )


# ======================================================================
# Mixed-Integer Programming (Section 26)
# ======================================================================


class TestMixedIntegerProgramming:
    """Correctness tests for mixed_integer_programming."""

    def test_all_integer_default(self) -> None:
        from numerawis.tools.optimization import mixed_integer_programming

        result = mixed_integer_programming(
            [1, -2],
            inequality_matrix=[[1, 1]],
            inequality_bounds=[6],
            bounds=[(0, None), (0, None)],
        )
        assert result["status"] == "success"
        assert result["result"]["success"]
        x = result["result"]["x"]
        assert all(v == int(v) for v in x)

    def test_selective_integer(self) -> None:
        from numerawis.tools.optimization import mixed_integer_programming

        result = mixed_integer_programming(
            [1, 1],
            integer_variables=[0],
            inequality_matrix=[[1, 1]],
            inequality_bounds=[5],
            bounds=[(0, None), (0, None)],
        )
        assert result["status"] == "success"
        assert result["result"]["success"]
        x = result["result"]["x"]
        assert x[0] == int(x[0])

    def test_standard_envelope(self) -> None:
        from numerawis.tools.optimization import mixed_integer_programming

        result = mixed_integer_programming(
            [1, 1],
            bounds=[(0, 10), (0, 10)],
        )
        for key in ("status", "result", "method", "assumptions", "verification"):
            assert key in result

    def test_integer_variables_recorded(self) -> None:
        from numerawis.tools.optimization import mixed_integer_programming

        result = mixed_integer_programming(
            [1, 1, 1],
            integer_variables=[0, 2],
            bounds=[(0, 5), (0, 5), (0, 5)],
        )
        assert result["status"] == "success"
        assert result["result"]["integer_variables"] == [0, 2]

    def test_out_of_range_index_raises(self) -> None:
        from numerawis.tools.optimization import mixed_integer_programming

        with pytest.raises(ModelValidationError):
            mixed_integer_programming(
                [1, 1],
                integer_variables=[5],
                bounds=[(0, 10), (0, 10)],
            )


class TestConstraintOptimization:
    """Correctness tests for constraint_optimization."""

    def test_inequality_constraint(self) -> None:
        from numerawis.tools.optimization import constraint_optimization

        result = constraint_optimization(
            "(x-1)**2 + (y-2)**2",
            ["x", "y"],
            inequalities=["x + y >= 4"],
        )
        assert result["status"] == "success"
        assert result["result"]["success"]
        x, y = result["result"]["x"]
        assert x + y == pytest.approx(4.0, abs=1e-5)
        assert abs(result["result"]["constraint_residuals"]["x + y >= 4"]) < 1e-5
        assert "x + y >= 4" in result["result"]["active_constraints"]

    def test_equality_constraint_lhs_rhs(self) -> None:
        from numerawis.tools.optimization import constraint_optimization

        result = constraint_optimization(
            "(x-2)**2",
            ["x"],
            equalities=["x = 4"],
        )
        assert result["status"] == "success"
        assert result["result"]["x"][0] == pytest.approx(4.0, abs=1e-6)
        assert result["result"]["objective_value"] == pytest.approx(
            4.0, abs=1e-6
        )

    def test_unconstrained_fallback_warns(self) -> None:
        from numerawis.tools.optimization import constraint_optimization

        result = constraint_optimization("x**2 + y**2", ["x", "y"])
        assert result["status"] == "success"
        assert result["result"]["objective_value"] == pytest.approx(
            0.0, abs=1e-8
        )
        assert result["warnings"]

    def test_undeclared_symbol_rejected(self) -> None:
        from numerawis.models.errors import ModelValidationError
        from numerawis.tools.optimization import constraint_optimization

        with pytest.raises(ModelValidationError):
            constraint_optimization("x**2 + z**2", ["x"])

    def test_duplicate_variable_rejected(self) -> None:
        from numerawis.models.errors import ModelValidationError
        from numerawis.tools.optimization import constraint_optimization

        with pytest.raises(ModelValidationError):
            constraint_optimization("x**2", ["x", "x"])

    def test_bounds_and_initial_guess(self) -> None:
        from numerawis.tools.optimization import constraint_optimization

        result = constraint_optimization(
            "-x",
            ["x"],
            bounds=[(-2.0, 5.0)],
            initial_guess=[0.0],
        )
        assert result["status"] == "success"
        assert result["result"]["x"][0] == pytest.approx(5.0, abs=1e-6)

    def test_verification_reports_residuals(self) -> None:
        from numerawis.tools.optimization import constraint_optimization

        result = constraint_optimization(
            "x**2 + y**2",
            ["x", "y"],
            equalities=["x + y - 2"],
        )
        verification = result["verification"]
        assert "constraint_residuals" in verification
        assert (
            verification["max_abs_constraint_residual"] < 1e-5
        )


class TestAlgebraicSimplify:
    """Regression tests for algebraic_simplify."""

    def test_simplifies_radical_expression(self) -> None:
        from numerawis.tools.algebraic import algebraic_simplify

        result = algebraic_simplify("sqrt(8) + sqrt(2)")
        assert result["status"] == "success"
        assert sp.simplify(
            sp.sympify(result["result"]["simplified"]) - 3 * sp.sqrt(2)
        ) == 0

    def test_radical_form_present(self) -> None:
        from numerawis.tools.algebraic import algebraic_simplify

        result = algebraic_simplify("sqrt(12)")
        assert result["status"] == "success"
        assert sp.simplify(
            sp.sympify(result["result"]["radical_form"]) - 2 * sp.sqrt(3)
        ) == 0

    def test_rational_input(self) -> None:
        from numerawis.tools.algebraic import algebraic_simplify

        result = algebraic_simplify("(x**2 - 1)/(x - 1)")
        assert result["status"] == "success"
        assert result["result"]["is_rational"] is None or isinstance(
            result["result"]["is_rational"], bool
        )

    def test_standard_envelope(self) -> None:
        from numerawis.tools.algebraic import algebraic_simplify

        result = algebraic_simplify("sqrt(2)")
        for key in ("status", "result", "method", "precision", "warnings"):
            assert key in result


class TestTrajectory:
    """Correctness tests for the trajectory MCP wrapper."""

    def test_exponential_decay_trajectory(self) -> None:
        import numpy as np

        from numerawis.tools.mcp_wrappers import trajectory

        result = trajectory(
            "-y", "t", "y", [0.0, 1.0], [1.0], [0.0, 0.5, 1.0]
        )
        assert result["status"] == "success"
        payload = result["result"]
        times = np.asarray(payload["t"], dtype=float)
        values = np.asarray(payload["y"], dtype=float)
        assert times.tolist() == [0.0, 0.5, 1.0]
        expected = np.exp(-times)
        assert np.allclose(values, expected, atol=1e-6)

    def test_output_times_respected(self) -> None:
        from numerawis.tools.mcp_wrappers import trajectory

        result = trajectory(
            "-y", "t", "y", [0.0, 2.0], [2.0], [0.0, 1.0, 2.0]
        )
        assert result["status"] == "success"
        payload = result["result"]
        assert len(payload["t"]) == 3
        assert payload["t"][0] == 0.0
        assert payload["t"][-1] == 2.0

    def test_output_time_outside_span_raises(self) -> None:
        from numerawis.models.errors import ModelValidationError
        from numerawis.tools.mcp_wrappers import trajectory

        with pytest.raises(ModelValidationError):
            trajectory(
                "-y", "t", "y", [0.0, 1.0], [1.0], [0.0, 2.0]
            )

    def test_standard_envelope(self) -> None:
        from numerawis.tools.mcp_wrappers import trajectory

        result = trajectory("-y", "t", "y", [0.0, 1.0], [1.0], [0.0, 1.0])
        for key in ("status", "result", "method", "precision"):
            assert key in result
