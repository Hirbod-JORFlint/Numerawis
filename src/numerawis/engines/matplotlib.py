"""Matplotlib backend adapter for Numerawis visualization tools.

This module isolates Matplotlib from higher-level Numerawis tools. It uses
the non-interactive Agg backend so plotting remains safe in MCP/server
environments without a graphical display.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from numerawis.models.errors import ModelValidationError


class MatplotlibEngine:
    """Backend adapter for deterministic server-side plotting.

    The engine provides a small, reasoning-oriented plotting interface rather
    than exposing the complete Matplotlib API to higher-level Numerawis code.

    Notes
    -----
    Figures are created using Matplotlib's ``Agg`` backend. This prevents
    visualization requests from requiring an interactive display and makes
    the engine suitable for MCP server execution.
    """

    name = "matplotlib"

    _SUPPORTED_FORMATS = {
        "png",
        "jpg",
        "jpeg",
        "svg",
        "pdf",
        "webp",
    }

    # ------------------------------------------------------------------
    # Figure lifecycle
    # ------------------------------------------------------------------

    def create_figure(
        self,
        *,
        width: float = 6.4,
        height: float = 4.8,
        dpi: int = 100,
        title: str | None = None,
        x_label: str | None = None,
        y_label: str | None = None,
    ) -> tuple[Any, Any]:
        """Create a Matplotlib figure and axes.

        Parameters
        ----------
        width:
            Figure width in inches.
        height:
            Figure height in inches.
        dpi:
            Figure resolution.
        title:
            Optional axes title.
        x_label:
            Optional x-axis label.
        y_label:
            Optional y-axis label.

        Returns
        -------
        tuple
            ``(figure, axes)`` Matplotlib objects.
        """
        self._validate_positive(
            width,
            "width",
        )
        self._validate_positive(
            height,
            "height",
        )

        if not isinstance(dpi, int) or dpi <= 0:
            raise ModelValidationError(
                "dpi must be a positive integer."
            )

        figure, axes = plt.subplots(
            figsize=(width, height),
            dpi=dpi,
        )

        if title is not None:
            axes.set_title(
                str(title)
            )

        if x_label is not None:
            axes.set_xlabel(
                str(x_label)
            )

        if y_label is not None:
            axes.set_ylabel(
                str(y_label)
            )

        return figure, axes

    def close(
        self,
        figure: Any,
    ) -> None:
        """Close a Matplotlib figure."""
        if figure is None:
            return

        plt.close(
            figure
        )

    # ------------------------------------------------------------------
    # Line plots
    # ------------------------------------------------------------------

    def line(
        self,
        x: Sequence[float] | np.ndarray,
        y: Sequence[float] | np.ndarray,
        *,
        figure: Any | None = None,
        axes: Any | None = None,
        label: str | None = None,
        title: str | None = None,
        x_label: str | None = None,
        y_label: str | None = None,
        linewidth: float = 1.5,
        marker: str | None = None,
        grid: bool = False,
    ) -> tuple[Any, Any]:
        """Create or update a line plot.

        Parameters
        ----------
        x:
            One-dimensional x coordinates.
        y:
            One-dimensional y coordinates.
        figure:
            Existing Matplotlib figure.
        axes:
            Existing Matplotlib axes.
        label:
            Optional series label.
        title:
            Optional plot title.
        x_label:
            Optional x-axis label.
        y_label:
            Optional y-axis label.
        linewidth:
            Width of the plotted line.
        marker:
            Optional marker style.
        grid:
            Whether to display grid lines.

        Returns
        -------
        tuple
            ``(figure, axes)``.
        """
        x_values, y_values = self._paired_xy(
            x,
            y,
        )

        figure, axes = self._resolve_axes(
            figure,
            axes,
        )

        if linewidth <= 0:
            raise ModelValidationError(
                "linewidth must be positive."
            )

        axes.plot(
            x_values,
            y_values,
            label=label,
            linewidth=linewidth,
            marker=marker,
        )

        self._apply_axes_options(
            axes,
            title=title,
            x_label=x_label,
            y_label=y_label,
            grid=grid,
        )

        if label is not None:
            axes.legend()

        figure.tight_layout()

        return figure, axes

    def lines(
        self,
        series: Sequence[Mapping[str, Any]],
        *,
        figure: Any | None = None,
        axes: Any | None = None,
        title: str | None = None,
        x_label: str | None = None,
        y_label: str | None = None,
        grid: bool = False,
    ) -> tuple[Any, Any]:
        """Plot multiple line series on the same axes.

        Each series mapping must contain ``x`` and ``y``. An optional
        ``label`` may be supplied.
        """
        if not series:
            raise ModelValidationError(
                "At least one series is required."
            )

        figure, axes = self._resolve_axes(
            figure,
            axes,
        )

        for index, item in enumerate(series):
            if not isinstance(item, Mapping):
                raise ModelValidationError(
                    f"Series {index} must be a mapping."
                )

            if "x" not in item or "y" not in item:
                raise ModelValidationError(
                    f"Series {index} must contain 'x' and 'y'."
                )

            x_values, y_values = self._paired_xy(
                item["x"],
                item["y"],
            )

            axes.plot(
                x_values,
                y_values,
                label=(
                    None
                    if item.get("label") is None
                    else str(item["label"])
                ),
                linewidth=float(
                    item.get(
                        "linewidth",
                        1.5,
                    )
                ),
                marker=item.get(
                    "marker"
                ),
                linestyle=item.get(
                    "linestyle",
                    "-",
                ),
            )

        self._apply_axes_options(
            axes,
            title=title,
            x_label=x_label,
            y_label=y_label,
            grid=grid,
        )

        labels_present = any(
            item.get("label") is not None
            for item in series
            if isinstance(item, Mapping)
        )

        if labels_present:
            axes.legend()

        figure.tight_layout()

        return figure, axes

    # ------------------------------------------------------------------
    # Scatter plots
    # ------------------------------------------------------------------

    def scatter(
        self,
        x: Sequence[float] | np.ndarray,
        y: Sequence[float] | np.ndarray,
        *,
        figure: Any | None = None,
        axes: Any | None = None,
        label: str | None = None,
        title: str | None = None,
        x_label: str | None = None,
        y_label: str | None = None,
        size: float = 24.0,
        alpha: float = 1.0,
        grid: bool = False,
    ) -> tuple[Any, Any]:
        """Create or update a scatter plot."""
        x_values, y_values = self._paired_xy(
            x,
            y,
        )

        figure, axes = self._resolve_axes(
            figure,
            axes,
        )

        if size <= 0:
            raise ModelValidationError(
                "size must be positive."
            )

        if not 0.0 < alpha <= 1.0:
            raise ModelValidationError(
                "alpha must satisfy 0 < alpha <= 1."
            )

        axes.scatter(
            x_values,
            y_values,
            label=label,
            s=size,
            alpha=alpha,
        )

        self._apply_axes_options(
            axes,
            title=title,
            x_label=x_label,
            y_label=y_label,
            grid=grid,
        )

        if label is not None:
            axes.legend()

        figure.tight_layout()

        return figure, axes

    # ------------------------------------------------------------------
    # Histograms
    # ------------------------------------------------------------------

    def histogram(
        self,
        data: Sequence[float] | np.ndarray,
        *,
        bins: int | Sequence[float] = 30,
        figure: Any | None = None,
        axes: Any | None = None,
        density: bool = False,
        title: str | None = None,
        x_label: str | None = None,
        y_label: str | None = None,
        grid: bool = False,
    ) -> tuple[Any, Any]:
        """Create a histogram."""
        values = self._as_1d_array(
            data,
            name="data",
        )

        if isinstance(bins, int):
            if bins <= 0:
                raise ModelValidationError(
                    "bins must be a positive integer."
                )
        else:
            try:
                bin_edges = np.asarray(
                    bins,
                    dtype=float,
                )
            except (TypeError, ValueError) as exc:
                raise ModelValidationError(
                    "bins must be an integer or numeric sequence."
                ) from exc

            if bin_edges.ndim != 1 or bin_edges.size < 2:
                raise ModelValidationError(
                    "Explicit histogram bins require at least two edges."
                )

            if not np.all(
                np.diff(bin_edges) > 0
            ):
                raise ModelValidationError(
                    "Histogram bin edges must be strictly increasing."
                )

        figure, axes = self._resolve_axes(
            figure,
            axes,
        )

        axes.hist(
            values,
            bins=bins,
            density=density,
        )

        self._apply_axes_options(
            axes,
            title=title,
            x_label=x_label,
            y_label=y_label,
            grid=grid,
        )

        figure.tight_layout()

        return figure, axes

    # ------------------------------------------------------------------
    # Function plots
    # ------------------------------------------------------------------

    def function(
        self,
        x: Sequence[float] | np.ndarray,
        y: Sequence[float] | np.ndarray,
        *,
        figure: Any | None = None,
        axes: Any | None = None,
        label: str | None = None,
        title: str | None = None,
        x_label: str | None = "x",
        y_label: str | None = "f(x)",
        grid: bool = True,
    ) -> tuple[Any, Any]:
        """Plot sampled function values.

        This method is semantically equivalent to a line plot but provides
        a clearer interface for mathematical tools.
        """
        return self.line(
            x,
            y,
            figure=figure,
            axes=axes,
            label=label,
            title=title,
            x_label=x_label,
            y_label=y_label,
            grid=grid,
        )

    # ------------------------------------------------------------------
    # Image-like matrix plots
    # ------------------------------------------------------------------

    def heatmap(
        self,
        matrix: Sequence[Sequence[float]] | np.ndarray,
        *,
        figure: Any | None = None,
        axes: Any | None = None,
        title: str | None = None,
        x_label: str | None = None,
        y_label: str | None = None,
        colorbar: bool = True,
        interpolation: str = "nearest",
    ) -> tuple[Any, Any]:
        """Render a two-dimensional numeric matrix as a heatmap."""
        values = self._as_2d_array(
            matrix,
            name="matrix",
        )

        figure, axes = self._resolve_axes(
            figure,
            axes,
        )

        image = axes.imshow(
            values,
            interpolation=interpolation,
            aspect="auto",
        )

        if colorbar:
            figure.colorbar(
                image,
                ax=axes,
            )

        self._apply_axes_options(
            axes,
            title=title,
            x_label=x_label,
            y_label=y_label,
            grid=False,
        )

        figure.tight_layout()

        return figure, axes

    # ------------------------------------------------------------------
    # Figure annotations
    # ------------------------------------------------------------------

    def add_text(
        self,
        text: str,
        *,
        x: float = 0.5,
        y: float = 0.5,
        figure: Any | None = None,
        axes: Any | None = None,
        coordinates: str = "axes",
        horizontal_alignment: str = "center",
        vertical_alignment: str = "center",
    ) -> tuple[Any, Any]:
        """Add text annotation to an existing or new figure."""
        if not isinstance(text, str):
            raise ModelValidationError(
                "text must be a string."
            )

        figure, axes = self._resolve_axes(
            figure,
            axes,
        )

        if coordinates == "axes":
            axes.text(
                x,
                y,
                text,
                transform=axes.transAxes,
                ha=horizontal_alignment,
                va=vertical_alignment,
            )
        elif coordinates == "data":
            axes.text(
                x,
                y,
                text,
                ha=horizontal_alignment,
                va=vertical_alignment,
            )
        else:
            raise ModelValidationError(
                "coordinates must be either 'axes' or 'data'."
            )

        figure.tight_layout()

        return figure, axes

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def save(
        self,
        figure: Any,
        path: str | Path,
        *,
        format: str | None = None,
        dpi: int | None = None,
        transparent: bool = False,
        bbox_inches: str | None = "tight",
    ) -> str:
        """Save a figure to a filesystem path.

        Parameters
        ----------
        figure:
            Matplotlib figure.
        path:
            Destination file.
        format:
            Optional output format. If omitted, Matplotlib infers it from
            the file extension.
        dpi:
            Optional output resolution.
        transparent:
            Whether to save with a transparent background.
        bbox_inches:
            Bounding-box behavior passed to Matplotlib.

        Returns
        -------
        str
            Absolute output path.
        """
        if figure is None:
            raise ModelValidationError(
                "A figure is required."
            )

        destination = Path(path).expanduser()

        if destination.name == "":
            raise ModelValidationError(
                "Output path must name a file."
            )

        selected_format = (
            format.lower().lstrip(".")
            if format is not None
            else destination.suffix.lower().lstrip(".")
        )

        if selected_format:
            self._validate_format(
                selected_format
            )

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        save_kwargs: dict[str, Any] = {
            "transparent": transparent,
        }

        if format is not None:
            save_kwargs["format"] = selected_format

        if dpi is not None:
            if not isinstance(dpi, int) or dpi <= 0:
                raise ModelValidationError(
                    "dpi must be a positive integer."
                )

            save_kwargs["dpi"] = dpi

        if bbox_inches is not None:
            save_kwargs["bbox_inches"] = bbox_inches

        figure.savefig(
            destination,
            **save_kwargs,
        )

        return str(
            destination.resolve()
        )

    def to_bytes(
        self,
        figure: Any,
        *,
        format: str = "png",
        dpi: int | None = None,
        transparent: bool = False,
    ) -> bytes:
        """Serialize a figure to bytes.

        This is useful for MCP responses where returning a filesystem path
        is undesirable or impossible.
        """
        if figure is None:
            raise ModelValidationError(
                "A figure is required."
            )

        selected_format = format.lower().lstrip(
            "."
        )

        self._validate_format(
            selected_format
        )

        save_kwargs: dict[str, Any] = {
            "format": selected_format,
            "transparent": transparent,
        }

        if dpi is not None:
            if not isinstance(dpi, int) or dpi <= 0:
                raise ModelValidationError(
                    "dpi must be a positive integer."
                )

            save_kwargs["dpi"] = dpi

        from io import BytesIO

        buffer = BytesIO()

        figure.savefig(
            buffer,
            **save_kwargs,
        )

        return buffer.getvalue()

    # ------------------------------------------------------------------
    # Figure inspection
    # ------------------------------------------------------------------

    def metadata(
        self,
        figure: Any,
    ) -> dict[str, Any]:
        """Return basic metadata for a Matplotlib figure."""
        if figure is None:
            raise ModelValidationError(
                "A figure is required."
            )

        axes_metadata: list[dict[str, Any]] = []

        for axes in figure.axes:
            axes_metadata.append(
                {
                    "title": axes.get_title(),
                    "x_label": axes.get_xlabel(),
                    "y_label": axes.get_ylabel(),
                    "x_limits": [
                        float(value)
                        for value in axes.get_xlim()
                    ],
                    "y_limits": [
                        float(value)
                        for value in axes.get_ylim()
                    ],
                    "line_count": len(
                        axes.lines
                    ),
                    "collection_count": len(
                        axes.collections
                    ),
                    "image_count": len(
                        axes.images
                    ),
                }
            )

        return {
            "width_inches": float(
                figure.get_figwidth()
            ),
            "height_inches": float(
                figure.get_figheight()
            ),
            "dpi": float(
                figure.get_dpi()
            ),
            "axes_count": len(
                figure.axes
            ),
            "axes": axes_metadata,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_axes(
        figure: Any | None,
        axes: Any | None,
    ) -> tuple[Any, Any]:
        """Resolve a valid figure/axes pair."""
        if axes is not None:
            if figure is None:
                figure = axes.figure

            return figure, axes

        if figure is not None:
            if not figure.axes:
                axes = figure.add_subplot(
                    1,
                    1,
                    1,
                )
            else:
                axes = figure.axes[0]

            return figure, axes

        return MatplotlibEngine.create_figure()

    @staticmethod
    def _paired_xy(
        x: Sequence[float] | np.ndarray,
        y: Sequence[float] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Validate paired x/y data."""
        x_values = MatplotlibEngine._as_1d_array(
            x,
            name="x",
        )
        y_values = MatplotlibEngine._as_1d_array(
            y,
            name="y",
        )

        if x_values.size != y_values.size:
            raise ModelValidationError(
                "x and y must have the same number of observations."
            )

        return x_values, y_values

    @staticmethod
    def _as_1d_array(
        values: Sequence[float] | np.ndarray,
        *,
        name: str,
    ) -> np.ndarray:
        """Convert input to a finite one-dimensional array."""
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

        if not np.all(
            np.isfinite(array)
        ):
            raise ModelValidationError(
                f"{name} must contain only finite values."
            )

        return array

    @staticmethod
    def _as_2d_array(
        values: Sequence[Sequence[float]] | np.ndarray,
        *,
        name: str,
    ) -> np.ndarray:
        """Convert input to a finite two-dimensional array."""
        try:
            array = np.asarray(
                values,
                dtype=float,
            )
        except (TypeError, ValueError) as exc:
            raise ModelValidationError(
                f"{name} must contain numeric values."
            ) from exc

        if array.ndim != 2:
            raise ModelValidationError(
                f"{name} must be two-dimensional."
            )

        if array.size == 0:
            raise ModelValidationError(
                f"{name} cannot be empty."
            )

        if not np.all(
            np.isfinite(array)
        ):
            raise ModelValidationError(
                f"{name} must contain only finite values."
            )

        return array

    @staticmethod
    def _apply_axes_options(
        axes: Any,
        *,
        title: str | None,
        x_label: str | None,
        y_label: str | None,
        grid: bool,
    ) -> None:
        """Apply common axes configuration."""
        if title is not None:
            axes.set_title(
                str(title)
            )

        if x_label is not None:
            axes.set_xlabel(
                str(x_label)
            )

        if y_label is not None:
            axes.set_ylabel(
                str(y_label)
            )

        axes.grid(
            bool(grid)
        )

    @staticmethod
    def _validate_positive(
        value: float,
        name: str,
    ) -> None:
        """Validate a positive numeric value."""
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ModelValidationError(
                f"{name} must be numeric."
            ) from exc

        if not np.isfinite(numeric) or numeric <= 0:
            raise ModelValidationError(
                f"{name} must be positive and finite."
            )

    @classmethod
    def _validate_format(
        cls,
        format: str,
    ) -> None:
        """Validate a supported output format."""
        if format not in cls._SUPPORTED_FORMATS:
            supported = ", ".join(
                sorted(
                    cls._SUPPORTED_FORMATS
                )
            )
            raise ModelValidationError(
                f"Unsupported image format '{format}'. "
                f"Supported formats: {supported}."
            )


__all__ = [
    "MatplotlibEngine",
]
