"""Tests for tensor operations tools."""

from __future__ import annotations

import pytest


class TestTensorProduct:
    def test_outer_product_vectors(self) -> None:
        from numerawis.tools.tensor import tensor_product
        result = tensor_product([[1, 2]], [[3, 4]])
        assert result["status"] == "success"
        r = result["result"]
        assert r["data"] == [[3, 4], [6, 8]]


class TestTensorContract:
    def test_matrix_trace(self) -> None:
        from numerawis.tools.tensor import tensor_contract
        result = tensor_contract([[1, 2], [3, 4]], [0, 1])
        assert result["status"] == "success"
        r = result["result"]
        assert r["trace_value"] == 5.0


class TestTensorTranspose:
    def test_transpose_matrix(self) -> None:
        from numerawis.tools.tensor import tensor_transpose
        result = tensor_transpose([[1, 2, 3], [4, 5, 6]])
        assert result["status"] == "success"
        r = result["result"]
        assert r["data"] == [[1, 4], [2, 5], [3, 6]]


class TestTensorTrace:
    def test_trace_diagonal(self) -> None:
        from numerawis.tools.tensor import tensor_trace
        result = tensor_trace([[1, 2], [3, 4]])
        assert result["status"] == "success"
        r = result["result"]
        assert r["trace_value"] == 5.0

    def test_trace_identity(self) -> None:
        from numerawis.tools.tensor import tensor_trace
        result = tensor_trace([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        assert result["status"] == "success"
        r = result["result"]
        assert r["trace_value"] == 3.0


class TestKroneckerProduct:
    def test_kronecker_2x2(self) -> None:
        from numerawis.tools.tensor import kronecker_product
        result = kronecker_product([[1, 0], [0, 1]], [[1, 2], [3, 4]])
        assert result["status"] == "success"
        r = result["result"]
        assert r["data"] == [[1, 2, 0, 0], [3, 4, 0, 0], [0, 0, 1, 2], [0, 0, 3, 4]]


class TestEinsum:
    def test_matrix_multiply(self) -> None:
        from numerawis.tools.tensor import einsum
        result = einsum("ij,jk->ik", [[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
        assert result["status"] == "success"
        r = result["result"]
        assert r["data"] == [[19, 22], [43, 50]]


class TestTensorNorm:
    def test_frobenius_norm(self) -> None:
        from numerawis.tools.tensor import tensor_norm
        result = tensor_norm([[1, 0], [0, 1]])
        assert result["status"] == "success"
        r = result["result"]
        assert r["norm_value"] == pytest.approx(2**0.5)

    def test_norm_of_zero_matrix(self) -> None:
        from numerawis.tools.tensor import tensor_norm
        result = tensor_norm([[0, 0], [0, 0]])
        assert result["status"] == "success"
        r = result["result"]
        assert r["norm_value"] == pytest.approx(0.0)


class TestTensorDot:
    def test_matrix_multiply(self) -> None:
        from numerawis.tools.tensor import tensor_dot
        result = tensor_dot([[1, 2], [3, 4]], [[5, 6], [7, 8]])
        assert result["status"] == "success"
        r = result["result"]
        assert r["data"] == [[19.0, 22.0], [43.0, 50.0]]
