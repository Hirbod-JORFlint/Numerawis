"""High-level mathematical visualization tools for Numerawis.

The functions in this module provide reasoning-oriented visualization
operations while keeping Matplotlib implementation details inside the
Matplotlib engine.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from numerawis.engines.matplotlib import MatplotlibEngine
from numerawis.models.errors import ModelValidationError


class VisualizationTools:
    """High-level visualization operations for mathematical data."""

    name = "visualization"

    def __init__(
        self,
        engine: MatplotlibEngine | None = None,
    ) -> None:
        """Initialize visualization tools.

        Parameters
        ----------
        engine:
            Optional Matplotlib backend adapter. If omitted, a new adapter
            is created.
        """
        self.engine = (
            engine
            if engine is not None
            else MatplotlibEngine()
        )

    def plot_function(
        self,
        x: Sequence[float] | np.ndarray,
        y: Sequence[float] | np.ndarray,
        *,
        title: str | None = None,
        x_label: str = "x",
        y_label: str = "f(x)",
        label: str | None = None,
        grid: bool = True,
        output_path: str | Path | None = None,
        output_format: str = "png",
        dpi: int = 120,
        include_bytes: bool = False,
    ) -> dict[str, Any]:
        """Plot sampled values of a mathematical function.

        Parameters
        ----------
        x:
            Sample locations.
        y:
            Function values.
        title:
            Optional plot title.
        x_label:
            Label for the horizontal axis.
        y_label:
            Label for the vertical axis.
        label:
            Optional series label.
        grid:
            Whether to display a grid.
        output_path:
            Optional filesystem destination.
        output_format:
            Serialization format when returning bytes.
        dpi:
            Output resolution.
        include_bytes:
            Whether to include serialized image bytes in the result.

        Returns
        -------
        dict[str, Any]
            Structured visualization result.
        """
        figure = None

        try:
            figure, _ = self.engine.function(
                x,
                y,
                title=title,
                x_label=x_label,
                y_label=y_label,
                label=label,
                grid=grid,
            )

            return self._finalize(
                figure,
                method="function_plot",
                output_path=output_path,
                output_format=output_format,
                dpi=dpi,
                include_bytes=include_bytes,
            )
        finally:
            if figure is not None:
                self.engine.close(figure)

    def plot_lines(
        self,
        series: Sequence[Mapping[str, Any]],
        *,
        title: str | None = None,
        x_label: str | None = None,
        y_label: str | None = None,
        grid: bool = False,
        output_path: str | Path | None = None,
        output_format: str = "png",
        dpi: int = 120,
        include_bytes: bool = False,
    ) -> dict[str, Any]:
        """Plot multiple mathematical or numerical series."""
        figure = None

        try:
            figure, _ = self.engine.lines(
                series,
                title=title,
                x_label=x_label,
                y_label=y_label,
                grid=grid,
            )

            return self._finalize(
                figure,
                method="line_plot",
                output_path=output_path,
                output_format=output_format,
                dpi=dpi,
                include_bytes=include_bytes,
            )
        finally:
            if figure is not None:
                self.engine.close(figure)

    def plot_scatter(
        self,
        x: Sequence[float] | np.ndarray,
        y: Sequence[float] | np.ndarray,
        *,
        title: str | None = None,
        x_label: str | None = None,
        y_label: str | None = None,
        label: str | None = None,
        point_size: float = 24.0,
        alpha: float = 1.0,
        grid: bool = False,
        output_path: str | Path | None = None,
        output_format: str = "png",
        dpi: int = 120,
        include_bytes: bool = False,
    ) -> dict[str, Any]:
        """Create a scatter plot for paired observations."""
        figure = None

        try:
            figure, _ = self.engine.scatter(
                x,
                y,
                title=title,
                x_label=x_label,
                y_label=y_label,
                label=label,
                size=point_size,
                alpha=alpha,
                grid=grid,
            )

            return self._finalize(
                figure,
                method="scatter_plot",
                output_path=output_path,
                output_format=output_format,
                dpi=dpi,
                include_bytes=include_bytes,
            )
        finally:
            if figure is not None:
                self.engine.close(figure)

    def plot_histogram(
        self,
        data: Sequence[float] | np.ndarray,
        *,
        bins: int | Sequence[float] = 30,
        density: bool = False,
        title: str | None = None,
        x_label: str | None = None,
        y_label: str | None = None,
        grid: bool = False,
        output_path: str | Path | None = None,
        output_format: str = "png",
        dpi: int = 120,
        include_bytes: bool = False,
    ) -> dict[str, Any]:
        """Visualize a sample distribution with a histogram."""
        figure = None

        try:
            figure, _ = self.engine.histogram(
                data,
                bins=bins,
                density=density,
                title=title,
                x_label=x_label,
                y_label=y_label,
                grid=grid,
            )

            return self._finalize(
                figure,
                method="histogram",
                output_path=output_path,
                output_format=output_format,
                dpi=dpi,
                include_bytes=include_bytes,
            )
        finally:
            if figure is not None:
                self.engine.close(figure)

    def plot_heatmap(
        self,
        matrix: Sequence[Sequence[float]] | np.ndarray,
        *,
        title: str | None = None,
        x_label: str | None = None,
        y_label: str | None = None,
        colorbar: bool = True,
        interpolation: str = "nearest",
        output_path: str | Path | None = None,
        output_format: str = "png",
        dpi: int = 120,
        include_bytes: bool = False,
    ) -> dict[str, Any]:
        """Visualize a numeric matrix as a heatmap."""
        figure = None

        try:
            figure, _ = self.engine.heatmap(
                matrix,
                title=title,
                x_label=x_label,
                y_label=y_label,
                colorbar=colorbar,
                interpolation=interpolation,
            )

            return self._finalize(
                figure,
                method="heatmap",
                output_path=output_path,
                output_format=output_format,
                dpi=dpi,
                include_bytes=include_bytes,
            )
        finally:
            if figure is not None:
                self.engine.close(figure)

    def compare_series(
        self,
        first_x: Sequence[float] | np.ndarray,
        first_y: Sequence[float] | np.ndarray,
        second_x: Sequence[float] | np.ndarray,
        second_y: Sequence[float] | np.ndarray,
        *,
        first_label: str = "first",
        second_label: str = "second",
        title: str | None = None,
        x_label: str | None = None,
        y_label: str | None = None,
        grid: bool = True,
        output_path: str | Path | None = None,
        output_format: str = "png",
        dpi: int = 120,
        include_bytes: bool = False,
    ) -> dict[str, Any]:
        """Compare two sampled mathematical series in one figure."""
        series = [
            {
                "x": first_x,
                "y": first_y,
                "label": first_label,
            },
            {
                "x": second_x,
                "y": second_y,
                "label": second_label,
            },
        ]

        return self.plot_lines(
            series,
            title=title,
            x_label=x_label,
            y_label=y_label,
            grid=grid,
            output_path=output_path,
            output_format=output_format,
            dpi=dpi,
            include_bytes=include_bytes,
        )

    def plot_error(
        self,
        x: Sequence[float] | np.ndarray,
        error: Sequence[float] | np.ndarray,
        *,
        title: str | None = "Numerical Error",
        x_label: str | None = None,
        y_label: str = "Error",
        log_scale: bool = False,
        output_path: str | Path | None = None,
        output_format: str = "png",
        dpi: int = 120,
        include_bytes: bool = False,
    ) -> dict[str, Any]:
        """Plot a numerical error curve.

        When ``log_scale`` is enabled, the vertical axis uses logarithmic
        scaling. Error values must therefore be strictly positive.
        """
        x_values = self._as_1d_array(
            x,
            "x",
        )
        error_values = self._as_1d_array(
            error,
            "error",
        )

        if x_values.size != error_values.size:
            raise ModelValidationError(
                "x and error must have the same number of observations."
            )

        if log_scale and np.any(error_values <= 0):
            raise ModelValidationError(
                "Log-scaled errors must be strictly positive."
            )

        figure = None

        try:
            figure, axes = self.engine.line(
                x_values,
                error_values,
                title=title,
                x_label=x_label,
                y_label=y_label,
                grid=True,
            )

            if log_scale:
                axes.set_yscale("log")
                figure.tight_layout()

            return self._finalize(
                figure,
                method="error_plot",
                output_path=output_path,
                output_format=output_format,
                dpi=dpi,
                include_bytes=include_bytes,
            )
        finally:
            if figure is not None:
                self.engine.close(figure)

    def plot_convergence(
        self,
        iterations: Sequence[float] | np.ndarray,
        values: Sequence[float] | np.ndarray,
        *,
        title: str | None = "Convergence",
        x_label: str = "Iteration",
        y_label: str = "Value",
        log_scale: bool = False,
        output_path: str | Path | None = None,
        output_format: str = "png",
        dpi: int = 120,
        include_bytes: bool = False,
    ) -> dict[str, Any]:
        """Plot the convergence history of a numerical algorithm."""
        iteration_values = self._as_1d_array(
            iterations,
            "iterations",
        )
        value_values = self._as_1d_array(
            values,
            "values",
        )

        if iteration_values.size != value_values.size:
            raise ModelValidationError(
                "iterations and values must have the same length."
            )

        if log_scale and np.any(value_values <= 0):
            raise ModelValidationError(
                "Log-scaled convergence values must be strictly positive."
            )

        figure = None

        try:
            figure, axes = self.engine.line(
                iteration_values,
                value_values,
                title=title,
                x_label=x_label,
                y_label=y_label,
                marker="o",
                grid=True,
            )

            if log_scale:
                axes.set_yscale("log")
                figure.tight_layout()

            return self._finalize(
                figure,
                method="convergence_plot",
                output_path=output_path,
                output_format=output_format,
                dpi=dpi,
                include_bytes=include_bytes,
            )
        finally:
            if figure is not None:
                self.engine.close(figure)

    def _finalize(
        self,
        figure: Any,
        *,
        method: str,
        output_path: str | Path | None,
        output_format: str,
        dpi: int,
        include_bytes: bool,
    ) -> dict[str, Any]:
        """Convert a Matplotlib figure into a structured tool result."""
        if figure is None:
            raise ModelValidationError(
                "Visualization produced no figure."
            )

        metadata = self.engine.metadata(
            figure
        )

        result: dict[str, Any] = {
            "status": "success",
            "result": metadata,
            "method": method,
            "precision": "floating_point",
            "error_estimate": None,
            "assumptions": [],
            "warnings": [],
            "verification": {
                "visualization": True,
            },
        }

        if output_path is not None:
            result["output_path"] = self.engine.save(
                figure,
                output_path,
                format=output_format,
                dpi=dpi,
            )

        if include_bytes:
            result["image_bytes"] = self.engine.to_bytes(
                figure,
                format=output_format,
                dpi=dpi,
            )

        return result

    @staticmethod
    def _as_1d_array(
        values: Sequence[float] | np.ndarray,
        name: str,
    ) -> np.ndarray:
        """Validate a finite one-dimensional numeric sequence."""
        try:
            array = np.asarray(
                values,
                dtype=float,
            )
        except (TypeError, ValueError) as exc:
            raise ModelValidationError(
                f"{name} must contain numeric values."
            ) from exc

        if array.ndim != 1:
            raise ModelValidationError(
                f"{name} must be one-dimensional."
            )

        if array.size == 0:
            raise ModelValidationError(
                f"{name} cannot be empty."
            )

        if not np.all(np.isfinite(array)):
            raise ModelValidationError(
                f"{name} must contain only finite values."
            )

        return array


_default_tool: VisualizationTools | None = None


def get_visualization_tool() -> VisualizationTools:
    """Return the lazily initialized default visualization tool."""
    global _default_tool

    if _default_tool is None:
        _default_tool = VisualizationTools()

    return _default_tool


def plot_function(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience wrapper around :class:`VisualizationTools`."""
    return VisualizationTools().plot_function(
        x,
        y,
        **kwargs,
    )


def plot_lines(
    series: Sequence[Mapping[str, Any]],
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience wrapper for plotting multiple series."""
    return VisualizationTools().plot_lines(
        series,
        **kwargs,
    )


def plot_scatter(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience wrapper for scatter visualization."""
    return VisualizationTools().plot_scatter(
        x,
        y,
        **kwargs,
    )


def plot_histogram(
    data: Sequence[float] | np.ndarray,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience wrapper for histogram visualization."""
    return VisualizationTools().plot_histogram(
        data,
        **kwargs,
    )


def plot_heatmap(
    matrix: Sequence[Sequence[float]] | np.ndarray,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience wrapper for heatmap visualization."""
    return VisualizationTools().plot_heatmap(
        matrix,
        **kwargs,
    )


def compare_series(
    first_x: Sequence[float] | np.ndarray,
    first_y: Sequence[float] | np.ndarray,
    second_x: Sequence[float] | np.ndarray,
    second_y: Sequence[float] | np.ndarray,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience wrapper for comparing two series."""
    return VisualizationTools().compare_series(
        first_x,
        first_y,
        second_x,
        second_y,
        **kwargs,
    )


def plot_error(
    x: Sequence[float] | np.ndarray,
    error: Sequence[float] | np.ndarray,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience wrapper for numerical error visualization."""
    return VisualizationTools().plot_error(
        x,
        error,
        **kwargs,
    )


def plot_convergence(
    iterations: Sequence[float] | np.ndarray,
    values: Sequence[float] | np.ndarray,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience wrapper for convergence visualization."""
    return VisualizationTools().plot_convergence(
        iterations,
        values,
        **kwargs,
    )


__all__ = [
    "VisualizationTools",
    "compare_series",
    "get_visualization_tool",
    "plot_convergence",
    "plot_error",
    "plot_function",
    "plot_heatmap",
    "plot_histogram",
    "plot_lines",
    "plot_scatter",
]
