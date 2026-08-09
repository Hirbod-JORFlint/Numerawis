"""NumPy backend adapter for numerical computation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from numerawis.models.errors import ModelValidationError


class NumpyEngine:
    """Backend adapter for NumPy numerical operations."""

    name = "numpy"

    def array(
        self,
        values: Any,
        *,
        dtype: np.dtype[Any] | type[Any] | None = None,
    ) -> np.ndarray[Any, Any]:
        """Create a NumPy array.

        Parameters
        ----------
        values:
            Input values.
        dtype:
            Optional NumPy data type.

        Returns
        -------
        numpy.ndarray
            Constructed array.
        """
        return np.asarray(values, dtype=dtype)

    def evaluate(
        self,
        function: Any,
        x: Any,
    ) -> np.ndarray[Any, Any]:
        """Evaluate a callable numerically.

        Parameters
        ----------
        function:
            Callable accepting numerical input.
        x:
            Scalar or array-like input.

        Returns
        -------
        numpy.ndarray
            Numerical result.
        """
        if not callable(function):
            raise ModelValidationError(
                "function must be callable."
            )

        values = np.asarray(x)

        try:
            return np.asarray(function(values))
        except (TypeError, ValueError, FloatingPointError) as exc:
            raise ModelValidationError(
                "Numerical function evaluation failed."
            ) from exc

    def dot(
        self,
        left: Any,
        right: Any,
    ) -> np.ndarray[Any, Any]:
        """Compute a dot product or matrix product.

        Parameters
        ----------
        left:
            Left operand.
        right:
            Right operand.

        Returns
        -------
        numpy.ndarray
            Numerical product.
        """
        return np.asarray(np.dot(left, right))

    def matmul(
        self,
        left: Any,
        right: Any,
    ) -> np.ndarray[Any, Any]:
        """Compute matrix multiplication.

        Parameters
        ----------
        left:
            Left matrix or compatible array.
        right:
            Right matrix or compatible array.

        Returns
        -------
        numpy.ndarray
            Matrix product.
        """
        return np.asarray(np.matmul(left, right))

    def norm(
        self,
        values: Any,
        *,
        ord: int | float | str | None = None,
        axis: int | tuple[int, ...] | None = None,
    ) -> np.ndarray[Any, Any] | np.floating[Any]:
        """Compute a vector or matrix norm.

        Parameters
        ----------
        values:
            Input array.
        ord:
            Norm order.
        axis:
            Axis or axes over which to calculate the norm.

        Returns
        -------
        numpy.ndarray or numpy.floating
            Computed norm.
        """
        return np.linalg.norm(
            np.asarray(values),
            ord=ord,
            axis=axis,
        )

    def solve_linear_system(
        self,
        matrix: Any,
        vector: Any,
    ) -> np.ndarray[Any, Any]:
        """Solve a linear system ``Ax = b``.

        Parameters
        ----------
        matrix:
            Square coefficient matrix.
        vector:
            Right-hand-side vector or matrix.

        Returns
        -------
        numpy.ndarray
            Solution.

        Raises
        ------
        ModelValidationError
            If the input is not a valid square system.
        """
        coefficients = np.asarray(matrix)
        rhs = np.asarray(vector)

        if coefficients.ndim != 2:
            raise ModelValidationError(
                "Linear-system matrix must be two-dimensional."
            )

        rows, columns = coefficients.shape

        if rows != columns:
            raise ModelValidationError(
                "Linear-system matrix must be square."
            )

        if rhs.shape[0] != rows:
            raise ModelValidationError(
                "Right-hand-side dimension does not match the matrix."
            )

        try:
            return np.asarray(np.linalg.solve(coefficients, rhs))
        except np.linalg.LinAlgError as exc:
            raise ModelValidationError(
                "Linear system could not be solved."
            ) from exc

    def eigenvalues(
        self,
        matrix: Any,
    ) -> np.ndarray[Any, Any]:
        """Compute eigenvalues of a square matrix.

        Parameters
        ----------
        matrix:
            Square matrix.

        Returns
        -------
        numpy.ndarray
            Eigenvalues.
        """
        values = np.asarray(matrix)

        if values.ndim != 2 or values.shape[0] != values.shape[1]:
            raise ModelValidationError(
                "Eigenvalue computation requires a square matrix."
            )

        try:
            return np.asarray(np.linalg.eigvals(values))
        except np.linalg.LinAlgError as exc:
            raise ModelValidationError(
                "Eigenvalue computation failed."
            ) from exc

    def eigenpairs(
        self,
        matrix: Any,
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """Compute eigenvalues and right eigenvectors.

        Parameters
        ----------
        matrix:
            Square matrix.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray]
            Eigenvalues and corresponding eigenvectors.
        """
        values = np.asarray(matrix)

        if values.ndim != 2 or values.shape[0] != values.shape[1]:
            raise ModelValidationError(
                "Eigenpair computation requires a square matrix."
            )

        try:
            eigenvalues, eigenvectors = np.linalg.eig(values)
        except np.linalg.LinAlgError as exc:
            raise ModelValidationError(
                "Eigenpair computation failed."
            ) from exc

        return np.asarray(eigenvalues), np.asarray(eigenvectors)

    def determinant(self, matrix: Any) -> np.floating[Any]:
        """Compute the determinant of a square matrix.

        Parameters
        ----------
        matrix:
            Square matrix.

        Returns
        -------
        numpy.floating
            Determinant.
        """
        values = np.asarray(matrix)

        if values.ndim != 2 or values.shape[0] != values.shape[1]:
            raise ModelValidationError(
                "Determinant requires a square matrix."
            )

        return np.linalg.det(values)

    def inverse(self, matrix: Any) -> np.ndarray[Any, Any]:
        """Compute the inverse of a square matrix.

        Parameters
        ----------
        matrix:
            Square nonsingular matrix.

        Returns
        -------
        numpy.ndarray
            Matrix inverse.
        """
        values = np.asarray(matrix)

        if values.ndim != 2 or values.shape[0] != values.shape[1]:
            raise ModelValidationError(
                "Matrix inversion requires a square matrix."
            )

        try:
            return np.asarray(np.linalg.inv(values))
        except np.linalg.LinAlgError as exc:
            raise ModelValidationError(
                "Matrix is singular and cannot be inverted."
            ) from exc

    def mean(
        self,
        values: Any,
        *,
        axis: int | tuple[int, ...] | None = None,
    ) -> np.floating[Any] | np.ndarray[Any, Any]:
        """Compute the arithmetic mean."""
        return np.mean(np.asarray(values), axis=axis)

    def variance(
        self,
        values: Any,
        *,
        axis: int | tuple[int, ...] | None = None,
        ddof: int = 0,
    ) -> np.floating[Any] | np.ndarray[Any, Any]:
        """Compute variance.

        Parameters
        ----------
        values:
            Input observations.
        axis:
            Axis over which to compute variance.
        ddof:
            Delta degrees of freedom.
        """
        if ddof < 0:
            raise ModelValidationError(
                "ddof cannot be negative."
            )

        return np.var(
            np.asarray(values),
            axis=axis,
            ddof=ddof,
        )

    def random_uniform(
        self,
        shape: int | Sequence[int],
        *,
        low: float = 0.0,
        high: float = 1.0,
        seed: int | None = None,
    ) -> np.ndarray[Any, Any]:
        """Generate reproducible uniform random samples.

        Parameters
        ----------
        shape:
            Output shape.
        low:
            Lower bound.
        high:
            Upper bound.
        seed:
            Optional random seed.

        Returns
        -------
        numpy.ndarray
            Random samples.
        """
        if high <= low:
            raise ModelValidationError(
                "high must be greater than low."
            )

        generator = np.random.default_rng(seed)

        return generator.uniform(
            low=low,
            high=high,
            size=shape,
        )