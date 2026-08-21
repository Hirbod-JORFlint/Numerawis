"""High-level linear algebra operations for Numerawis."""

from __future__ import annotations

from typing import Any

from numerawis.engines import SympyEngine
from numerawis.models.errors import ModelValidationError


class LinearAlgebraTool:
    """Reasoning-oriented interface for exact linear algebra."""

    name = "linear_algebra"

    def __init__(
        self,
        *,
        engine: SympyEngine | None = None,
    ) -> None:
        """Initialize the linear algebra tool."""
        self.engine = engine or SympyEngine()

    def shape(
        self,
        matrix: list[list[Any]],
    ) -> dict[str, Any]:
        """Return matrix dimensions."""
        rows, columns = self.engine.matrix_shape(matrix)

        return self._result(
            result={
                "rows": rows,
                "columns": columns,
            },
            method="sympy.matrix.shape",
        )

    def determinant(
        self,
        matrix: list[list[Any]],
    ) -> dict[str, Any]:
        """Compute the exact determinant of a square matrix."""
        result = self.engine.determinant(matrix)

        return self._result(
            result=str(result),
            method="sympy.det",
            verification={"symbolic": True},
        )

    def inverse(
        self,
        matrix: list[list[Any]],
    ) -> dict[str, Any]:
        """Compute the exact inverse of a nonsingular matrix."""
        result = self.engine.inverse(matrix)

        return self._result(
            result=self._serialize_matrix(result),
            method="sympy.inv",
            verification={"symbolic": True},
        )

    def solve(
        self,
        matrix: list[list[Any]],
        vector: list[Any],
    ) -> dict[str, Any]:
        """Solve the linear system ``A x = b``."""
        if not vector:
            raise ModelValidationError(
                "vector cannot be empty."
            )

        result = self.engine.solve_linear_system(
            matrix,
            vector,
        )

        return self._result(
            result=self._serialize_vector(result),
            method="sympy.linear_solve",
            verification={
                "symbolic": True,
                "equation": "A*x=b",
            },
        )

    def eigenvalues(
        self,
        matrix: list[list[Any]],
    ) -> dict[str, Any]:
        """Compute exact eigenvalues and algebraic multiplicities."""
        result = self.engine.eigenvalues(matrix)

        return self._result(
            result=result,
            method="sympy.eigenvals",
            verification={"symbolic": True},
        )

    def eigenvectors(
        self,
        matrix: list[list[Any]],
    ) -> dict[str, Any]:
        """Compute exact eigenvalues and eigenvector bases."""
        result = self.engine.eigenvectors(matrix)

        return self._result(
            result=result,
            method="sympy.eigenvects",
            verification={"symbolic": True},
        )

    def rank(
        self,
        matrix: list[list[Any]],
    ) -> dict[str, Any]:
        """Compute the exact rank of a matrix."""
        result = self.engine.rank(matrix)

        return self._result(
            result=result,
            method="sympy.rank",
            verification={"symbolic": True},
        )

    def trace(
        self,
        matrix: list[list[Any]],
    ) -> dict[str, Any]:
        """Compute the trace of a square matrix."""
        result = self.engine.trace(matrix)

        return self._result(
            result=str(result),
            method="sympy.trace",
            verification={"symbolic": True},
        )

    def transpose(
        self,
        matrix: list[list[Any]],
    ) -> dict[str, Any]:
        """Transpose a matrix."""
        result = self.engine.transpose(matrix)

        return self._result(
            result=self._serialize_matrix(result),
            method="sympy.transpose",
        )

    def multiply(
        self,
        left: list[list[Any]],
        right: list[list[Any]],
    ) -> dict[str, Any]:
        """Multiply two compatible matrices."""
        result = self.engine.matrix_multiply(
            left,
            right,
        )

        return self._result(
            result=self._serialize_matrix(result),
            method="sympy.matrix_multiply",
        )

    def is_symmetric(
        self,
        matrix: list[list[Any]],
    ) -> dict[str, Any]:
        """Determine whether a matrix is symmetric."""
        rows, columns = self.engine.matrix_shape(matrix)

        if rows != columns:
            return self._result(
                result=False,
                method="sympy.matrix",
                warnings=[
                    "A non-square matrix cannot be symmetric."
                ],
            )

        symbolic_matrix = self.engine.matrix(matrix)

        return self._result(
            result=bool(
                symbolic_matrix == symbolic_matrix.T
            ),
            method="sympy.matrix",
            verification={"symbolic": True},
        )

    def is_invertible(
        self,
        matrix: list[list[Any]],
    ) -> dict[str, Any]:
        """Determine whether a square matrix is invertible."""
        determinant = self.engine.determinant(matrix)

        return self._result(
            result=determinant != 0,
            method="sympy.det",
            verification={
                "symbolic": True,
                "criterion": "det(A) != 0",
            },
        )

    def add(
        self,
        left: list[list[Any]],
        right: list[list[Any]],
    ) -> dict[str, Any]:
        """Add two matrices element-wise."""
        left_m = self.engine.matrix(left)
        right_m = self.engine.matrix(right)
        result = left_m + right_m

        return self._result(
            result=self._serialize_matrix(result),
            method="sympy.matrix_add",
        )

    def subtract(
        self,
        left: list[list[Any]],
        right: list[list[Any]],
    ) -> dict[str, Any]:
        """Subtract the second matrix from the first."""
        left_m = self.engine.matrix(left)
        right_m = self.engine.matrix(right)
        result = left_m - right_m

        return self._result(
            result=self._serialize_matrix(result),
            method="sympy.matrix_subtract",
        )

    def power(
        self,
        matrix: list[list[Any]],
        exponent: int,
    ) -> dict[str, Any]:
        """Raise a square matrix to an integer power."""
        rows, columns = self.engine.matrix_shape(matrix)
        if rows != columns:
            raise ModelValidationError(
                "Matrix power requires a square matrix."
            )

        symbolic_matrix = self.engine.matrix(matrix)
        result = symbolic_matrix**exponent

        return self._result(
            result=self._serialize_matrix(result),
            method="sympy.matrix_pow",
            verification={"symbolic": True},
        )

    def lu_decomposition(
        self,
        matrix: list[list[Any]],
    ) -> dict[str, Any]:
        """Compute the LU decomposition (with partial pivoting).

        Returns L, U, P matrices and permutation vector.
        """
        import numpy as np

        numeric = np.array(
            [[float(v) for v in row] for row in matrix],
            dtype=float,
        )
        rows, columns = numeric.shape
        if rows != columns:
            raise ModelValidationError(
                "LU decomposition requires a square matrix."
            )

        try:
            from scipy.linalg import lu

            p_mat, l_mat, u_mat = lu(numeric)
        except Exception as exc:
            raise ModelValidationError(
                f"LU decomposition failed: {exc}"
            ) from exc

        return self._result(
            result={
                "P": p_mat.tolist(),
                "L": l_mat.tolist(),
                "U": u_mat.tolist(),
            },
            method="scipy.linalg.lu",
            precision="floating_point",
        )

    def qr_decomposition(
        self,
        matrix: list[list[Any]],
    ) -> dict[str, Any]:
        """Compute the QR decomposition using Householder reflections.

        Returns Q (orthogonal) and R (upper triangular) matrices.
        """
        import numpy as np

        numeric = np.array(
            [[float(v) for v in row] for row in matrix],
            dtype=float,
        )

        try:
            from numpy.linalg import qr

            q_mat, r_mat = qr(numeric)
        except Exception as exc:
            raise ModelValidationError(
                f"QR decomposition failed: {exc}"
            ) from exc

        return self._result(
            result={
                "Q": q_mat.tolist(),
                "R": r_mat.tolist(),
            },
            method="numpy.linalg.qr",
            precision="floating_point",
        )

    def svd_decomposition(
        self,
        matrix: list[list[Any]],
    ) -> dict[str, Any]:
        """Compute the Singular Value Decomposition (SVD).

        Returns U, S (singular values), and Vt matrices.
        """
        import numpy as np

        numeric = np.array(
            [[float(v) for v in row] for row in matrix],
            dtype=float,
        )

        try:
            from numpy.linalg import svd

            u_mat, s_vec, vt_mat = svd(numeric)
        except Exception as exc:
            raise ModelValidationError(
                f"SVD decomposition failed: {exc}"
            ) from exc

        return self._result(
            result={
                "U": u_mat.tolist(),
                "S": s_vec.tolist(),
                "Vt": vt_mat.tolist(),
            },
            method="numpy.linalg.svd",
            precision="floating_point",
        )

    def cholesky_decomposition(
        self,
        matrix: list[list[Any]],
    ) -> dict[str, Any]:
        """Compute the Cholesky decomposition for a positive-definite matrix.

        Returns L such that A = L * L^T.
        """
        import numpy as np

        numeric = np.array(
            [[float(v) for v in row] for row in matrix],
            dtype=float,
        )
        rows, columns = numeric.shape
        if rows != columns:
            raise ModelValidationError(
                "Cholesky decomposition requires a square matrix."
            )

        try:
            from numpy.linalg import cholesky

            l_mat = cholesky(numeric)
        except Exception as exc:
            raise ModelValidationError(
                f"Cholesky decomposition failed: {exc}. "
                "The matrix may not be positive definite."
            ) from exc

        return self._result(
            result={
                "L": l_mat.tolist(),
            },
            method="numpy.linalg.cholesky",
            precision="floating_point",
            assumptions=[
                "Matrix must be positive definite.",
            ],
        )

    def schur_decomposition(
        self,
        matrix: list[list[Any]],
    ) -> dict[str, Any]:
        """Compute the Schur decomposition of a square matrix.

        Returns T (quasi-upper-triangular) and Z (unitary) such that
        A = Z * T * Z^H.
        """
        import numpy as np

        numeric = np.array(
            [[float(v) for v in row] for row in matrix],
            dtype=float,
        )
        rows, columns = numeric.shape

        if rows != columns:
            raise ModelValidationError(
                "Schur decomposition requires a square matrix."
            )

        try:
            from scipy.linalg import schur as scipy_schur

            t_mat, z_mat = scipy_schur(numeric)
        except Exception as exc:
            raise ModelValidationError(
                f"Schur decomposition failed: {exc}"
            ) from exc

        reconstructed = z_mat @ t_mat @ z_mat.T
        error = float(np.linalg.norm(reconstructed - numeric))

        return self._result(
            result={
                "T": t_mat.tolist(),
                "Z": z_mat.tolist(),
                "reconstruction_error": error,
            },
            method="scipy.linalg.schur",
            precision="floating_point",
            assumptions=[
                "A = Z * T * Z^H where Z is unitary and T is "
                "quasi-upper-triangular.",
            ],
            verification={
                "numerical": True,
                "reconstruction_error": error,
            },
        )

    def is_positive_definite(
        self,
        matrix: list[list[Any]],
    ) -> dict[str, Any]:
        """Check if a matrix is positive definite (all eigenvalues > 0)."""
        rows, columns = self.engine.matrix_shape(matrix)
        if rows != columns:
            return self._result(
                result=False,
                method="sympy.eigenvals",
                warnings=[
                    "Positive definiteness requires a square matrix."
                ],
            )

        eigenvals = self.engine.eigenvalues(matrix)
        if isinstance(eigenvals, dict):
            vals = list(eigenvals.keys())
        elif isinstance(eigenvals, list):
            vals = eigenvals
        else:
            vals = [eigenvals]

        try:
            numeric_vals = [float(v) for v in vals]
            is_pd = all(v > 0 for v in numeric_vals)
        except (TypeError, ValueError):
            return self._result(
                result="indeterminate",
                method="sympy.eigenvals",
                warnings=[
                    "Could not determine eigenvalue signs symbolically."
                ],
            )

        return self._result(
            result=is_pd,
            method="sympy.eigenvals",
            verification={"symbolic": True},
        )

    def is_orthogonal(
        self,
        matrix: list[list[Any]],
    ) -> dict[str, Any]:
        """Check if a matrix is orthogonal (A^T * A = I)."""
        rows, columns = self.engine.matrix_shape(matrix)
        if rows != columns:
            return self._result(
                result=False,
                method="sympy.matrix",
                warnings=[
                    "Orthogonality requires a square matrix."
                ],
            )

        symbolic_matrix = self.engine.matrix(matrix)
        product = symbolic_matrix.T * symbolic_matrix
        identity = self.engine.matrix(
            [[1 if i == j else 0 for j in range(rows)] for i in range(rows)]
        )

        return self._result(
            result=bool(product == identity),
            method="sympy.matrix",
            verification={"symbolic": True},
        )

    def is_unitary(
        self,
        matrix: list[list[Any]],
    ) -> dict[str, Any]:
        """Check if a matrix is unitary (A^H * A = I)."""
        rows, columns = self.engine.matrix_shape(matrix)
        if rows != columns:
            return self._result(
                result=False,
                method="sympy.matrix",
                warnings=[
                    "Unitarity requires a square matrix."
                ],
            )

        symbolic_matrix = self.engine.matrix(matrix)
        identity = self.engine.matrix(
            [[1 if i == j else 0 for j in range(rows)] for i in range(rows)]
        )
        difference = symbolic_matrix.H * symbolic_matrix - identity

        try:
            max_abs = max(abs(float(entry)) for entry in difference)
            unitary = max_abs <= 1e-9
        except (TypeError, ValueError):
            unitary = bool(difference == identity * 0)

        return self._result(
            result=unitary,
            method="sympy.matrix",
            verification={"symbolic": True},
        )

    def is_positive_semidefinite(
        self,
        matrix: list[list[Any]],
    ) -> dict[str, Any]:
        """Check if a matrix is positive semidefinite (all eigenvalues >= 0)."""
        rows, columns = self.engine.matrix_shape(matrix)
        if rows != columns:
            return self._result(
                result=False,
                method="sympy.eigenvals",
                warnings=[
                    "Positive semidefiniteness requires a square matrix."
                ],
            )

        eigenvals = self.engine.eigenvalues(matrix)
        if isinstance(eigenvals, dict):
            vals = list(eigenvals.keys())
        elif isinstance(eigenvals, list):
            vals = eigenvals
        else:
            vals = [eigenvals]

        try:
            numeric_vals = [float(v) for v in vals]
            is_psd = all(v >= 0 for v in numeric_vals)
        except (TypeError, ValueError):
            return self._result(
                result="indeterminate",
                method="sympy.eigenvals",
                warnings=[
                    "Could not determine eigenvalue signs symbolically."
                ],
            )

        return self._result(
            result=is_psd,
            method="sympy.eigenvals",
            verification={"symbolic": True},
        )

    def characteristic_polynomial(
        self,
        matrix: list[list[Any]],
        variable: str = "lambda",
    ) -> dict[str, Any]:
        """Compute the characteristic polynomial."""
        rows, columns = self.engine.matrix_shape(matrix)

        if rows != columns:
            raise ModelValidationError(
                "Characteristic polynomial requires a square matrix."
            )

        symbolic_matrix = self.engine.matrix(matrix)
        polynomial = symbolic_matrix.charpoly(
            self.engine.coerce_symbol(variable)
        ).as_expr()

        return self._result(
            result=str(
                self.engine.simplify(polynomial)
            ),
            method="sympy.charpoly",
            verification={"symbolic": True},
        )

    def matrix_norm(
        self,
        matrix: list[list[Any]],
        ord_: str | int = "fro",
    ) -> dict[str, Any]:
        """Compute the norm of a matrix.

        Parameters
        ----------
        matrix:
            Input matrix as a list of lists.
        ord_:
            Norm order: ``'fro'`` (Frobenius), ``1``, ``2``, ``'inf'``,
            or ``'nuc'`` (nuclear/Schatten 1).

        Returns
        -------
        dict with ``result`` (the norm value).
        """
        import numpy as np

        numeric = np.array(
            [[float(v) for v in row] for row in matrix],
            dtype=float,
        )

        try:
            value = float(np.linalg.norm(numeric, ord=ord_))
        except Exception as exc:
            raise ModelValidationError(
                f"Matrix norm computation failed: {exc}"
            ) from exc

        return self._result(
            result=value,
            method=f"numpy.linalg.norm(ord={ord_!r})",
            precision="floating_point",
        )

    def matrix_condition(
        self,
        matrix: list[list[Any]],
        ord_: str | int = 2,
    ) -> dict[str, Any]:
        """Compute the condition number of a matrix.

        Parameters
        ----------
        matrix:
            Input matrix as a list of lists.
        ord_:
            Norm order for condition number computation.

        Returns
        -------
        dict with ``result`` (the condition number).
        """
        import numpy as np

        rows, columns = self.engine.matrix_shape(matrix)

        if rows != columns:
            raise ModelValidationError(
                "Condition number requires a square matrix."
            )

        numeric = np.array(
            [[float(v) for v in row] for row in matrix],
            dtype=float,
        )

        try:
            value = float(np.linalg.cond(numeric, p=ord_))
        except Exception as exc:
            raise ModelValidationError(
                f"Condition number computation failed: {exc}"
            ) from exc

        warnings: list[str] = []
        if value > 1e12:
            warnings.append(
                "Matrix is severely ill-conditioned "
                f"(condition number ~{value:.2e})."
            )
        elif value > 1e8:
            warnings.append(
                "Matrix is ill-conditioned "
                f"(condition number ~{value:.2e})."
            )

        return self._result(
            result=value,
            method=f"numpy.linalg.cond(ord={ord_!r})",
            precision="floating_point",
            warnings=warnings,
        )

    @staticmethod
    def _serialize_matrix(matrix: Any) -> list[list[str]]:
        """Serialize a symbolic matrix into nested lists."""
        return [
            [str(value) for value in row]
            for row in matrix.tolist()
        ]

    @staticmethod
    def _serialize_vector(vector: Any) -> list[str]:
        """Serialize a symbolic vector."""
        return [str(value) for value in list(vector)]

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


_default_tool: LinearAlgebraTool | None = None


def get_linear_algebra_tool() -> LinearAlgebraTool:
    """Return the lazily initialized default linear-algebra tool."""
    global _default_tool

    if _default_tool is None:
        _default_tool = LinearAlgebraTool()

    return _default_tool


def determinant(matrix: list[list[Any]]) -> dict[str, Any]:
    """Compute the exact determinant of a square matrix."""
    return get_linear_algebra_tool().determinant(matrix)


def inverse_matrix(matrix: list[list[Any]]) -> dict[str, Any]:
    """Compute the exact inverse of a nonsingular matrix."""
    return get_linear_algebra_tool().inverse(matrix)


def solve_linear_system(
    matrix: list[list[Any]],
    vector: list[Any],
) -> dict[str, Any]:
    """Solve the linear system A x = b."""
    return get_linear_algebra_tool().solve(matrix, vector)


def eigenvalues(matrix: list[list[Any]]) -> dict[str, Any]:
    """Compute exact eigenvalues and algebraic multiplicities."""
    return get_linear_algebra_tool().eigenvalues(matrix)


def eigenvectors(matrix: list[list[Any]]) -> dict[str, Any]:
    """Compute exact eigenvalues and eigenvector bases."""
    return get_linear_algebra_tool().eigenvectors(matrix)


def matrix_rank(matrix: list[list[Any]]) -> dict[str, Any]:
    """Compute the exact rank of a matrix."""
    return get_linear_algebra_tool().rank(matrix)


def trace(matrix: list[list[Any]]) -> dict[str, Any]:
    """Compute the trace of a square matrix."""
    return get_linear_algebra_tool().trace(matrix)


def transpose(matrix: list[list[Any]]) -> dict[str, Any]:
    """Transpose a matrix."""
    return get_linear_algebra_tool().transpose(matrix)


def matrix_multiply(
    left: list[list[Any]],
    right: list[list[Any]],
) -> dict[str, Any]:
    """Multiply two compatible matrices."""
    return get_linear_algebra_tool().multiply(left, right)


def is_symmetric(matrix: list[list[Any]]) -> dict[str, Any]:
    """Determine whether a matrix is symmetric."""
    return get_linear_algebra_tool().is_symmetric(matrix)


def is_invertible(matrix: list[list[Any]]) -> dict[str, Any]:
    """Determine whether a square matrix is invertible."""
    return get_linear_algebra_tool().is_invertible(matrix)


def characteristic_polynomial(
    matrix: list[list[Any]],
    variable: str = "lambda",
) -> dict[str, Any]:
    """Compute the characteristic polynomial of a matrix."""
    return get_linear_algebra_tool().characteristic_polynomial(
        matrix,
        variable,
    )


def matrix_norm(
    matrix: list[list[Any]],
    ord_: str | int = "fro",
) -> dict[str, Any]:
    """Compute the norm of a matrix."""
    return get_linear_algebra_tool().matrix_norm(matrix, ord_=ord_)


def matrix_condition(
    matrix: list[list[Any]],
    ord_: str | int = 2,
) -> dict[str, Any]:
    """Compute the condition number of a matrix."""
    return get_linear_algebra_tool().matrix_condition(matrix, ord_=ord_)


def matrix_add(
    left: list[list[Any]],
    right: list[list[Any]],
) -> dict[str, Any]:
    """Add two matrices element-wise."""
    return get_linear_algebra_tool().add(left, right)


def matrix_subtract(
    left: list[list[Any]],
    right: list[list[Any]],
) -> dict[str, Any]:
    """Subtract the second matrix from the first."""
    return get_linear_algebra_tool().subtract(left, right)


def matrix_power(
    matrix: list[list[Any]],
    exponent: int,
) -> dict[str, Any]:
    """Raise a square matrix to an integer power."""
    return get_linear_algebra_tool().power(matrix, exponent)


def lu_decomposition(
    matrix: list[list[Any]],
) -> dict[str, Any]:
    """Compute the LU decomposition with partial pivoting."""
    return get_linear_algebra_tool().lu_decomposition(matrix)


def qr_decomposition(
    matrix: list[list[Any]],
) -> dict[str, Any]:
    """Compute the QR decomposition using Householder reflections."""
    return get_linear_algebra_tool().qr_decomposition(matrix)


def svd_decomposition(
    matrix: list[list[Any]],
) -> dict[str, Any]:
    """Compute the Singular Value Decomposition."""
    return get_linear_algebra_tool().svd_decomposition(matrix)


def cholesky_decomposition(
    matrix: list[list[Any]],
) -> dict[str, Any]:
    """Compute the Cholesky decomposition for a positive-definite matrix."""
    return get_linear_algebra_tool().cholesky_decomposition(matrix)


def is_positive_definite(
    matrix: list[list[Any]],
) -> dict[str, Any]:
    """Check if a matrix is positive definite."""
    return get_linear_algebra_tool().is_positive_definite(matrix)


def is_orthogonal(
    matrix: list[list[Any]],
) -> dict[str, Any]:
    """Check if a matrix is orthogonal."""
    return get_linear_algebra_tool().is_orthogonal(matrix)


def is_unitary(
    matrix: list[list[Any]],
) -> dict[str, Any]:
    """Check if a matrix is unitary."""
    return get_linear_algebra_tool().is_unitary(matrix)


def is_positive_semidefinite(
    matrix: list[list[Any]],
) -> dict[str, Any]:
    """Check if a matrix is positive semidefinite."""
    return get_linear_algebra_tool().is_positive_semidefinite(matrix)


def schur_decomposition(
    matrix: list[list[Any]],
) -> dict[str, Any]:
    """Compute the Schur decomposition of a square matrix."""
    return get_linear_algebra_tool().schur_decomposition(matrix)


__all__ = [
    "LinearAlgebraTool",
    "cholesky_decomposition",
    "characteristic_polynomial",
    "determinant",
    "eigenvalues",
    "eigenvectors",
    "get_linear_algebra_tool",
    "inverse_matrix",
    "is_invertible",
    "is_orthogonal",
    "is_positive_definite",
    "is_positive_semidefinite",
    "is_symmetric",
    "is_unitary",
    "lu_decomposition",
    "matrix_add",
    "matrix_condition",
    "matrix_multiply",
    "matrix_norm",
    "matrix_power",
    "matrix_rank",
    "matrix_subtract",
    "qr_decomposition",
    "schur_decomposition",
    "solve_linear_system",
    "svd_decomposition",
    "trace",
    "transpose",
]
