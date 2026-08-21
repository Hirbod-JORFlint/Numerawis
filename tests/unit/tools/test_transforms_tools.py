"""Tests for integral transforms tools.

Covers: fourier_transform, inverse_fourier_transform, laplace_transform,
inverse_laplace_transform, z_transform, inverse_z_transform.
"""

from __future__ import annotations

import pytest


class TestFourierTransform:
    """Tests for the fourier_transform tool."""

    def test_exponential_decay(self) -> None:
        from numerawis.tools.transforms import fourier_transform

        result = fourier_transform("exp(-x)", "x")
        assert result["status"] == "success"

    def test_delta_function(self) -> None:
        from numerawis.tools.transforms import fourier_transform

        result = fourier_transform("1", "x")
        assert result["status"] == "success"


class TestInverseFourierTransform:
    """Tests for the inverse_fourier_transform tool."""

    def test_inverse_of_delta(self) -> None:
        from numerawis.tools.transforms import inverse_fourier_transform

        result = inverse_fourier_transform("1", "w")
        assert result["status"] == "success"


class TestLaplaceTransform:
    """Tests for the laplace_transform tool."""

    def test_exponential(self) -> None:
        from numerawis.tools.transforms import laplace_transform

        result = laplace_transform("exp(-x)", "x")
        assert result["status"] == "success"

    def test_constant(self) -> None:
        from numerawis.tools.transforms import laplace_transform

        result = laplace_transform("1", "x")
        assert result["status"] == "success"


class TestInverseLaplaceTransform:
    """Tests for the inverse_laplace_transform tool."""

    def test_inverse_laplace_of_1(self) -> None:
        from numerawis.tools.transforms import inverse_laplace_transform

        result = inverse_laplace_transform("1/s", "s")
        assert result["status"] == "success"

    def test_inverse_laplace_of_1_over_s_plus_a(self) -> None:
        from numerawis.tools.transforms import inverse_laplace_transform

        result = inverse_laplace_transform("1/(s + 1)", "s")
        assert result["status"] == "success"


class TestZTransform:
    """Tests for the z_transform tool."""

    def test_z_transform_of_constant(self) -> None:
        from numerawis.tools.transforms import z_transform

        result = z_transform("1", "n")
        assert result["status"] == "success"

    def test_z_transform_of_step(self) -> None:
        from numerawis.tools.transforms import z_transform

        result = z_transform("1", "n", z_variable="z")
        assert result["status"] == "success"


class TestInverseZTransform:
    """Tests for the inverse_z_transform tool."""

    def test_inverse_z_transform(self) -> None:
        from numerawis.tools.transforms import inverse_z_transform

        result = inverse_z_transform("z/(z - 1)", "z")
        assert result["status"] == "success"