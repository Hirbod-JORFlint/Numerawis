"""Matplotlib backend adapter for mathematical visualization."""

from __future__ import annotations

import io
from collections.abc import Sequence
from typing import Any

import matplotlib

# Numerawis is an MCP/server application and should not require a GUI display.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from numerawis.models.errors import ModelValidationError


class MatplotlibEngine:
    """Backend adapter for non-interactive mathematical visualization."""

    name = "matplotlib"

    def line_plot(
        self,
        x: Sequence[float] | np.ndarray,
        y: Sequence[float] | np.ndarray,
        *,
        title: str | None = None,
        x_label: str | None = None,
        y_label: str | None = None,
        legend: str | None = None,
        grid: bool = True,
        figure_size: tuple[float, float] = (8.0, 5.0),
    ) -> bytes:
        """Create a line plot and return it as PNG bytes.

        Parameters
        ----------
        x:
            X coordinates.
        y:
            Y coordinates.
        title:
            Optional figure title.
        x_label:
            Optional x-axis label.
        y_label:
            Optional y-axis label.
        legend:
            Optional line label.
        grid:
            Whether to display a grid.
        figure_size:
            Figure dimensions in inches.

        Returns
        -------
        bytes
            PNG-encoded figure.
        """
        x_values, y_values = self._validate_xy(x, y)

        figure, axis = plt.subplots(figsize=figure_size)

        try:
            axis.plot(
                x_values,
                y_values,
                label=legend,
            )

            self._configure_axis(
                axis,
                title=title,
                x_label=x_label,
                y_label=y_label,
                grid=grid,
                has_legend=legend is not None,
            )

            return self._figure_to_png(figure)
        finally:
            plt.close(figure)

    def scatter_plot(
        self,
        x: Sequence[float] | np.ndarray,
        y: Sequence[float] | np.ndarray,
        *,
        title: str | None = None,
        x_label: str | None = None,
        y_label: str | None = None,
        grid: bool = True,
        figure_size: tuple[float, float] = (8.0, 5.0),
    ) -> bytes:
        """Create a scatter plot and return PNG bytes."""
        x_values, y_values = self._validate_xy(x, y)

        figure, axis = plt.subplots(figsize=figure_size)

        try:
            axis.scatter(
                x_values,
                y_values,
            )

            self._configure_axis(
                axis,
                title=title,
                x_label=x_label,
                y_label=y_label,
                grid=grid,
            )

            return self._figure_to_png(figure)
        finally:
            plt.close(figure)

    def histogram(
        self,
        values: Sequence[float] | np.ndarray,
        *,
        bins: int | Sequence[float] = 30,
        density: bool = False,
        title: str | None = None,
        x_label: str | None = None,
        y_label: str | None = None,
        grid: bool = True,
        figure_size: tuple[float, float] = (8.0, 5.0),
    ) -> bytes:
        """Create a histogram and return PNG bytes.

        Parameters
        ----------
        values:
            Observations.
        bins:
            Number of bins or explicit bin edges.
        density:
            Whether to normalize the histogram to a density.
        title:
            Optional title.
        x_label:
            Optional x-axis label.
        y_label:
            Optional y-axis label.
        grid:
            Whether to display a grid.
        figure_size:
            Figure dimensions.

        Returns
        -------
        bytes
            PNG-encoded figure.
        """
        data = self._validate_vector(values)

        if isinstance(bins, int) and bins < 1:
            raise ModelValidationError(
                "bins must be at least one."
            )

        figure, axis = plt.subplots(figsize=figure_size)

        try:
            axis.hist(
                data,
                bins=bins,
                density=density,
            )

            self._configure_axis(
                axis,
                title=title,
                x_label=x_label,
                y_label=y_label,
                grid=grid,
            )

            return self._figure_to_png(figure)
        finally:
            plt.close(figure)

    def heatmap(
        self,
        matrix: Sequence[Sequence[float]] | np.ndarray,
        *,
        title: str | None = None,
        x_label: str | None = None,
        y_label: str | None = None,
        colorbar: bool = True,
        figure_size: tuple[float, float] = (7.0, 6.0),
    ) -> bytes:
        """Create a matrix heatmap and return PNG bytes.

        Parameters
        ----------
        matrix:
            Two-dimensional numerical matrix.
        title:
            Optional figure title.
        x_label:
            Optional x-axis label.
        y_label:
            Optional y-axis label.
        colorbar:
            Whether to include a colorbar.
        figure_size:
            Figure dimensions.

        Returns
        -------
        bytes
            PNG-encoded figure.
        """
        values = np.asarray(matrix, dtype=float)

        if values.ndim != 2:
            raise ModelValidationError(
                "matrix must be two-dimensional."
            )

        if values.size == 0:
            raise ModelValidationError(
                "matrix cannot be empty."
            )

        if np.any(~np.isfinite(values)):
            raise ModelValidationError(
                "matrix must contain only finite values."
            )

        figure, axis = plt.subplots(figsize=figure_size)

        try:
            image = axis.imshow(
                values,
                aspect="auto",
                interpolation="nearest",
            )

            if colorbar:
                figure.colorbar(image, ax=axis)

            self._configure_axis(
                axis,
                title=title,
                x_label=x_label,
                y_label=y_label,
                grid=False,
            )

            return self._figure_to_png(figure)
        finally:
            plt.close(figure)

    def function_plot(
        self,
        function: Any,
        lower: float,
        upper: float,
        *,
        samples: int = 500,
        title: str | None = None,
        x_label: str | None = "x",
        y_label: str | None = "f(x)",
        grid: bool = True,
        figure_size: tuple[float, float] = (8.0, 5.0),
    ) -> bytes:
        """Sample and plot a scalar function.

        Parameters
        ----------
        function:
            Callable accepting a NumPy array or scalar.
        lower:
            Lower x-axis bound.
        upper:
            Upper x-axis bound.
        samples:
            Number of sampling points.
        title:
            Optional figure title.
        x_label:
            Optional x-axis label.
        y_label:
            Optional y-axis label.
        grid:
            Whether to display a grid.
        figure_size:
            Figure dimensions.

        Returns
        -------
        bytes
            PNG-encoded figure.
        """
        if not callable(function):
            raise ModelValidationError(
                "function must be callable."
            )

        if not np.isfinite(lower) or not np.isfinite(upper):
            raise ModelValidationError(
                "Function bounds must be finite."
            )

        if lower >= upper:
            raise ModelValidationError(
                "Function lower bound must be smaller than upper bound."
            )

        if samples < 2:
            raise ModelValidationError(
                "At least two sampling points are required."
            )

        x_values = np.linspace(
            lower,
            upper,
            samples,
        )

        try:
            y_values = np.asarray(
                function(x_values),
                dtype=float,
            )
        except (TypeError, ValueError, FloatingPointError) as exc:
            raise ModelValidationError(
                "Function evaluation failed during plotting."
            ) from exc

        if y_values.ndim == 0:
            y_values = np.full_like(
                x_values,
                float(y_values),
            )

        if y_values.shape != x_values.shape:
            raise ModelValidationError(
                "Function must return one value for each x coordinate."
            )

        return self.line_plot(
            x_values,
            y_values,
            title=title,
            x_label=x_label,
            y_label=y_label,
            grid=grid,
            figure_size=figure_size,
        )

    def multiple_lines(
        self,
        x: Sequence[float] | np.ndarray,
        series: Sequence[Sequence[float] | np.ndarray],
        *,
        labels: Sequence[str] | None = None,
        title: str | None = None,
        x_label: str | None = None,
        y_label: str | None = None,
        grid: bool = True,
        figure_size: tuple[float, float] = (8.0, 5.0),
    ) -> bytes:
        """Plot multiple y-series against a shared x-axis.

        Parameters
        ----------
        x:
            Shared x coordinates.
        series:
            Collection of y-series.
        labels:
            Optional line labels.
        title:
            Optional title.
        x_label:
            Optional x-axis label.
        y_label:
            Optional y-axis label.
        grid:
            Whether to display a grid.
        figure_size:
            Figure dimensions.

        Returns
        -------
        bytes
            PNG-encoded figure.
        """
        x_values = self._validate_vector(x)

        if not series:
            raise ModelValidationError(
                "At least one series is required."
            )

        if labels is not None and len(labels) != len(series):
            raise ModelValidationError(
                "labels must contain one label per series."
            )

        y_values = [
            self._validate_vector(values)
            for values in series
        ]

        for values in y_values:
            if values.size != x_values.size:
                raise ModelValidationError(
                    "Every series must have the same length as x."
                )

        figure, axis = plt.subplots(figsize=figure_size)

        try:
            for index, values in enumerate(y_values):
                label = labels[index] if labels is not None else None

                axis.plot(
                    x_values,
                    values,
                    label=label,
                )

            self._configure_axis(
                axis,
                title=title,
                x_label=x_label,
                y_label=y_label,
                grid=grid,
                has_legend=labels is not None,
            )

            return self._figure_to_png(figure)
        finally:
            plt.close(figure)

    @staticmethod
    def _validate_vector(
        values: Sequence[float] | np.ndarray,
    ) -> np.ndarray:
        """Convert and validate a numerical vector."""
        try:
            array = np.asarray(values, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ModelValidationError(
                "Plot values must be numeric."
            ) from exc

        if array.ndim != 1:
            raise ModelValidationError(
                "Plot values must be one-dimensional."
            )

        if array.size == 0:
            raise ModelValidationError(
                "Plot values cannot be empty."
            )

        if np.any(~np.isfinite(array)):
            raise ModelValidationError(
                "Plot values must be finite."
            )

        return array

    @classmethod
    def _validate_xy(
        cls,
        x: Sequence[float] | np.ndarray,
        y: Sequence[float] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Validate paired x/y vectors."""
        x_values = cls._validate_vector(x)
        y_values = cls._validate_vector(y)

        if x_values.size != y_values.size:
            raise ModelValidationError(
                "x and y must have the same number of elements."
            )

        return x_values, y_values

    @staticmethod
    def _configure_axis(
        axis: Any,
        *,
        title: str | None,
        x_label: str | None,
        y_label: str | None,
        grid: bool,
        has_legend: bool = False,
    ) -> None:
        """Apply common axis configuration."""
        if title is not None:
            axis.set_title(title)

        if x_label is not None:
            axis.set_xlabel(x_label)

        if y_label is not None:
            axis.set_ylabel(y_label)

        axis.grid(grid)

        if has_legend:
            axis.legend()

    @staticmethod
    def _figure_to_png(figure: Any) -> bytes:
        """Serialize a Matplotlib figure to PNG bytes."""
        buffer = io.BytesIO()

        try:
            figure.savefig(
                buffer,
                format="png",
                bbox_inches="tight",
            )
        except (OSError, ValueError) as exc:
            raise ModelValidationError(
                "Unable to serialize Matplotlib figure."
            ) from exc

        return buffer.getvalue()
