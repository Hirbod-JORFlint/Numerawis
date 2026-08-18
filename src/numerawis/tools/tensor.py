"""High-level tensor operations for Numerawis.

This module provides a coherent interface for tensor arithmetic
including products, contractions, transposes, and Kronecker products.
NumPy is used as the numerical backend for array operations.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from numerawis.models.errors import ModelValidationError


class TensorTool:
    """Reasoning-oriented interface for tensor operations."""

    name = "tensor"

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def tensor_product(
        self,
        left: list[list[float]],
        right: list[list[float]],
    ) -> dict[str, Any]:
        """Compute the outer (tensor) product of two vectors/matrices.

        The outer product of vectors **a** and **b** is the matrix
        ``a ⊗ b`` with elements ``(a ⊗ b)_{ij} = a_i * b_j``.

        Parameters
        ----------
        left: first tensor as nested list.
        right: second tensor as nested list.

        Returns
        -------
        dict with ``result`` (nested list) and ``shape``.
        """
        a = np.asarray(left)
        b = np.asarray(right)

        # Flatten to vectors for outer product
        a_flat = a.flatten()
        b_flat = b.flatten()

        result = np.outer(a_flat, b_flat)

        return self._result(
            result={
                "data": result.tolist(),
                "shape": list(result.shape),
            },
            method="numpy_outer",
            precision="approximate",
        )

    def tensor_contract(
        self,
        data: list[list[float]],
        axes: list[int],
    ) -> dict[str, Any]:
        """Compute the trace (contraction) along specified axes.

        For a matrix, contracting axes [0, 1] gives the trace.

        Parameters
        ----------
        data: the tensor as nested list.
        axes: pair of axes to contract over.

        Returns
        -------
        dict with ``result``, ``trace_value``.
        """
        if len(axes) != 2:
            raise ModelValidationError(
                "Exactly two axes must be specified for contraction."
            )

        arr = np.asarray(data, dtype=float)
        trace_val = np.trace(arr)

        return self._result(
            result={
                "trace_value": float(trace_val),
                "shape": list(arr.shape),
                "contracted_axes": axes,
            },
            method="numpy_trace",
            precision="approximate",
        )

    def tensor_transpose(
        self,
        data: list[list[float]],
        axes: list[int] | None = None,
    ) -> dict[str, Any]:
        """Transpose a tensor (optionally along specified axes).

        Parameters
        ----------
        data: the tensor as nested list.
        axes: new axis order; if None, full reversal.

        Returns
        -------
        dict with ``data`` (transposed) and ``shape``.
        """
        arr = np.asarray(data, dtype=float)

        if axes is None:
            result = arr.T
        else:
            result = np.transpose(arr, axes)

        return self._result(
            result={
                "data": result.tolist(),
                "shape": list(result.shape),
            },
            method="numpy_transpose",
            precision="exact",
        )

    def kronecker_product(
        self,
        left: list[list[float]],
        right: list[list[float]],
    ) -> dict[str, Any]:
        """Compute the Kronecker (tensor) product of two matrices.

        The Kronecker product ``A ⊗ B`` produces a block matrix where
        each block ``(i,j)`` is ``A[i,j] * B``.

        Parameters
        ----------
        left: first matrix as nested list.
        right: second matrix as nested list.

        Returns
        -------
        dict with ``data`` and ``shape``.
        """
        a = np.asarray(left, dtype=float)
        b = np.asarray(right, dtype=float)

        result = np.kron(a, b)

        return self._result(
            result={
                "data": result.tolist(),
                "shape": list(result.shape),
            },
            method="numpy_kronecker",
            precision="approximate",
        )

    def einsum(
        self,
        expression: str,
        operands: list[list[list[float]]],
    ) -> dict[str, Any]:
        """Perform Einstein summation.

        Parameters
        ----------
        expression: einsum string, e.g. ``'ij,jk->ik'``.
        operands: list of tensors as nested lists.

        Returns
        -------
        dict with ``result`` (nested list) and ``shape``.
        """
        arrays = [np.asarray(op, dtype=float) for op in operands]

        result = np.einsum(expression, *arrays)

        return self._result(
            result={
                "data": result.tolist() if result.ndim > 0 else float(result),
                "shape": list(result.shape) if hasattr(result, "shape") else [],
            },
            method="numpy_einsum",
            precision="approximate",
        )

    def tensor_norm(
        self,
        data: list[list[float]],
        *,
        order: str | int = "fro",
    ) -> dict[str, Any]:
        """Compute the norm of a tensor.

        Parameters
        ----------
        data: tensor as nested list.
        order: norm order – ``'fro'`` for Frobenius, ``1``, ``2``,
               ``np.inf``, or ``'inf'``.

        Returns
        -------
        dict with ``norm_value`` and ``order``.
        """
        arr = np.asarray(data, dtype=float)

        if order == "inf" or order == np.inf:
            norm_val = np.linalg.norm(arr, ord=np.inf)
        else:
            norm_val = np.linalg.norm(arr, ord=order)

        return self._result(
            result={
                "norm_value": float(norm_val),
                "order": str(order),
                "shape": list(arr.shape),
            },
            method="numpy_norm",
            precision="approximate",
        )

    def tensor_dot(
        self,
        left: list[list[float]],
        right: list[list[float]],
    ) -> dict[str, Any]:
        """Compute the dot product (inner product) or matrix product.

        For 1-D operands, this is the inner product (scalar result).
        For 2-D operands, this is matrix multiplication.

        Parameters
        ----------
        left: first operand as nested list.
        right: second operand as nested list.

        Returns
        -------
        dict with ``result`` and ``shape``.
        """
        a = np.asarray(left, dtype=float)
        b = np.asarray(right, dtype=float)

        result = np.dot(a, b)

        result_list = (
            result.tolist()
            if hasattr(result, "tolist")
            else float(result)
        )
        result_shape = (
            list(result.shape) if hasattr(result, "shape") else []
        )

        return self._result(
            result={"data": result_list, "shape": result_shape},
            method="numpy_dot",
            precision="approximate",
        )

    def tensor_trace(
        self,
        data: list[list[float]],
    ) -> dict[str, Any]:
        """Compute the trace (sum of diagonal elements) of a square matrix.

        Parameters
        ----------
        data: the tensor as nested list (must be square).

        Returns
        -------
        dict with ``trace_value`` and ``shape``.
        """
        arr = np.asarray(data)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise ModelValidationError(
                "Input must be a square matrix for trace."
            )

        trace_val = float(np.trace(arr))

        return self._result(
            result={
                "trace_value": trace_val,
                "shape": list(arr.shape),
            },
            method="numpy.trace",
            precision="approximate",
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _result(
        *,
        result: Any,
        method: str,
        precision: str,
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

_default_tool: TensorTool | None = None


def get_tensor_tool() -> TensorTool:
    """Return the lazily initialized default tensor tool."""
    global _default_tool
    if _default_tool is None:
        _default_tool = TensorTool()
    return _default_tool


def tensor_product(
    left: list[list[float]],
    right: list[list[float]],
) -> dict[str, Any]:
    """Compute the outer (tensor) product."""
    return get_tensor_tool().tensor_product(left, right)


def tensor_contract(
    data: list[list[float]],
    axes: list[int],
) -> dict[str, Any]:
    """Compute the trace (contraction) along specified axes."""
    return get_tensor_tool().tensor_contract(data, axes)


def tensor_transpose(
    data: list[list[float]],
    axes: list[int] | None = None,
) -> dict[str, Any]:
    """Transpose a tensor."""
    return get_tensor_tool().tensor_transpose(data, axes)


def kronecker_product(
    left: list[list[float]],
    right: list[list[float]],
) -> dict[str, Any]:
    """Compute the Kronecker product of two matrices."""
    return get_tensor_tool().kronecker_product(left, right)


def einsum(
    expression: str,
    operands: list[list[list[float]]],
) -> dict[str, Any]:
    """Perform Einstein summation."""
    return get_tensor_tool().einsum(expression, operands)


def tensor_norm(
    data: list[list[float]],
    *,
    order: str | int = "fro",
) -> dict[str, Any]:
    """Compute the norm of a tensor."""
    return get_tensor_tool().tensor_norm(data, order=order)


def tensor_dot(
    left: list[list[float]],
    right: list[list[float]],
) -> dict[str, Any]:
    """Compute the dot product or matrix product."""
    return get_tensor_tool().tensor_dot(left, right)


def tensor_trace(
    data: list[list[float]],
) -> dict[str, Any]:
    """Compute the trace of a square matrix."""
    return get_tensor_tool().tensor_trace(data)


__all__ = [
    "TensorTool",
    "einsum",
    "get_tensor_tool",
    "kronecker_product",
    "tensor_contract",
    "tensor_dot",
    "tensor_norm",
    "tensor_product",
    "tensor_trace",
    "tensor_transpose",
]