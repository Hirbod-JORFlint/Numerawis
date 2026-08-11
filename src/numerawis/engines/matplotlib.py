"""Matplotlib backend adapter for Numerawis visualization tools.

This module isolates Matplotlib from higher-level Numerawis tools. It uses
the non-interactive Agg backend so plotting remains safe in MCP/server
environments without a graphical display.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from numerawis.models.errors import ModelValidationError


class MatplotlibEngine:
    """Backend adapter for deterministic server-side plotting.

    The engine provides a small reasoning-oriented plotting interface instead
    of exposing the complete Matplotlib API to higher-level Numerawis code.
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
            ``(figure, axes)``.
        """
        self._validate_positive(width, "width")
        self._validate_positive(height, "height")

        if not isinstance(dpi, int) or dpi <= 0:
            raise ModelValidationError(
                "dpi must be a positive integer."
            )

        figure, axes = plt.subplots(
            figsize=(width, height),
            dpi=dpi,
        )

        self._apply_axes_options(
            axes,
            title=title,
            x_label=x_label,
            y_label=y_label,
            grid=False,
        )

        return figure, axes

    def close(self, figure: Any) -> None:
        """Close a Matplotlib figure."""
        if figure is not None:
            plt.close(figure)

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
        linestyle: str = "-",
        grid: bool = False,
    ) -> tuple[Any, Any]:
        """Create or update a line plot."""
        x_values, y_values = self._paired_xy(x, y)

        if linewidth <= 0:
            raise ModelValidationError(
                "linewidth must be positive."
            )

        figure, axes = self._resolve_axes(
            figure,
            axes,
        )

        axes.plot(
            x_values,
            y_values,
            label=label,
            linewidth=linewidth,
            marker=marker,
            linestyle=linestyle,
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
        """Plot multiple line series on shared axes.

        Each series must contain ``x`` and ``y``. Optional keys include
        ``label``, ``linewidth``, ``marker``, and ``linestyle``.
        """
        if not series:
            raise ModelValidationError(
                "At least one series is required."
            )

        figure, axes = self._resolve_axes(
            figure,
            axes,
        )

        labels_present = False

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

            linewidth = float(
                item.get("linewidth", 1.5)
            )

            if linewidth <= 0:
                raise ModelValidationError(
                    f"Series {index} has invalid linewidth."
                )

            label = item.get("label")
            labels_present |= label is not None

            axes.plot(
                x_values,
                y_values,
                label=(
                    None
                    if label is None
                    else str(label)
                ),
                linewidth=linewidth,
                marker=item.get("marker"),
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

        if labels_present:
            axes.legend()

        figure.tight_layout()
        return figure, axes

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
        x_values, y_values = self._paired_xy(x, y)

        if size <= 0:
            raise ModelValidationError(
                "size must be positive."
            )

        if not 0.0 < alpha <= 1.0:
            raise ModelValidationError(
                "alpha must satisfy 0 < alpha <= 1."
            )

        figure, axes = self._resolve_axes(
            figure,
            axes,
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
                edges = np.asarray(
                    bins,
                    dtype=float,
                )
            except (TypeError, ValueError) as exc:
                raise ModelValidationError(
                    "bins must be an integer or numeric sequence."
                ) from exc

            if edges.ndim != 1 or edges.size < 2:
                raise ModelValidationError(
                    "Explicit histogram bins require at least two edges."
                )

            if not np.all(np.diff(edges) > 0):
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
        """Plot sampled function values."""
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
        """Add a text annotation to a figure."""
        if not isinstance(text, str):
            raise ModelValidationError(
                "text must be a string."
            )

        if coordinates not in {"axes", "data"}:
            raise ModelValidationError(
                "coordinates must be either 'axes' or 'data'."
            )

        figure, axes = self._resolve_axes(
            figure,
            axes,
        )

        transform = (
            axes.transAxes
            if coordinates == "axes"
            else None
        )

        axes.text(
            x,
            y,
            text,
            transform=transform,
            ha=horizontal_alignment,
            va=vertical_alignment,
        )

        figure.tight_layout()
        return figure, axes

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
        """Save a figure and return its absolute filesystem path."""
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
            self._validate_format(selected_format)

        if dpi is not None and (
            not isinstance(dpi, int) or dpi <= 0
        ):
            raise ModelValidationError(
                "dpi must be a positive integer."
            )

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        kwargs: dict[str, Any] = {
            "transparent": transparent,
        }

        if format is not None:
            kwargs["format"] = selected_format

        if dpi is not None:
            kwargs["dpi"] = dpi

        if bbox_inches is not None:
            kwargs["bbox_inches"] = bbox_inches

        figure.savefig(
            destination,
            **kwargs,
        )

        return str(destination.resolve())

    def to_bytes(
        self,
        figure: Any,
        *,
        format: str = "png",
        dpi: int | None = None,
        transparent: bool = False,
    ) -> bytes:
        """Serialize a figure to bytes."""
        if figure is None:
            raise ModelValidationError(
                "A figure is required."
            )

        selected_format = format.lower().lstrip(".")
        self._validate_format(selected_format)

        if dpi is not None and (
            not isinstance(dpi, int) or dpi <= 0
        ):
            raise ModelValidationError(
                "dpi must be a positive integer."
            )

        buffer = BytesIO()

        kwargs: dict[str, Any] = {
            "format": selected_format,
            "transparent": transparent,
        }

        if dpi is not None:
            kwargs["dpi"] = dpi

        figure.savefig(
            buffer,
            **kwargs,
        )

        return buffer.getvalue()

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
                    "line_count": len(axes.lines),
                    "collection_count": len(
                        axes.collections
                    ),
                    "image_count": len(axes.images),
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
            "axes_count": len(figure.axes),
            "axes": axes_metadata,
        }

    def _resolve_axes(
        self,
        figure: Any | None,
        axes: Any | None,
    ) -> tuple[Any, Any]:
        """Resolve a valid figure/axes pair.

        This is intentionally an instance method so creation uses the same
        engine instance and avoids invoking ``create_figure`` incorrectly
        through the class.
        """
        if axes is not None:
            if figure is None:
                figure = axes.figure
            return figure, axes

        if figure is not None:
            if not figure.axes:
                axes = figure.add_subplot(1, 1, 1)
            else:
                axes = figure.axes[0]
            return figure, axes

        return self.create_figure()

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

        if not np.all(np.isfinite(array)):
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

        if not np.all(np.isfinite(array)):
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
            axes.set_title(str(title))

        if x_label is not None:
            axes.set_xlabel(str(x_label))

        if y_label is not None:
            axes.set_ylabel(str(y_label))

        axes.grid(bool(grid))

    @staticmethod
    def _validate_positive(
        value: float,
        name: str,
    ) -> None:
        """Validate a positive finite numeric value."""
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
        """Validate an output format."""
        if format not in cls._SUPPORTED_FORMATS:
            supported = ", ".join(
                sorted(cls._SUPPORTED_FORMATS)
            )
            raise ModelValidationError(
                f"Unsupported image format '{format}'. "
                f"Supported formats: {supported}."
            )


__all__ = [
    "MatplotlibEngine",
]
