"""High-level Euclidean geometry operations for Numerawis."""

from __future__ import annotations

from collections.abc import Sequence
from math import acos, atan2, cos, degrees, pi, sin, sqrt
from typing import Any

from numerawis.models.errors import ModelValidationError


class GeometryTool:
    """Reasoning-oriented interface for exact and numerical geometry.

    Coordinates are represented by finite real-valued sequences. Operations
    are dimension-aware where possible and return structured Numerawis
    results rather than raw numerical values.
    """

    name = "geometry"

    def distance(
        self,
        point_a: Sequence[float],
        point_b: Sequence[float],
    ) -> dict[str, Any]:
        """Compute Euclidean distance between two points.

        For points $x,y\\in\\mathbb{R}^n$,

        $$d(x,y)=\\sqrt{\\sum_i(x_i-y_i)^2}.$$
        """
        a = self._point(point_a, "point_a")
        b = self._point(point_b, "point_b")
        self._same_dimension(a, b)

        squared_distance = sum(
            (x - y) ** 2
            for x, y in zip(a, b, strict=False)
        )
        value = sqrt(squared_distance)

        return self._result(
            result=value,
            method="euclidean_distance",
            precision="numerical",
            verification={
                "nonnegative": value >= 0.0,
                "squared_distance": squared_distance,
            },
        )

    def midpoint(
        self,
        point_a: Sequence[float],
        point_b: Sequence[float],
    ) -> dict[str, Any]:
        """Compute the midpoint of two points."""
        a = self._point(point_a, "point_a")
        b = self._point(point_b, "point_b")
        self._same_dimension(a, b)

        value = [
            (x + y) / 2.0
            for x, y in zip(a, b, strict=False)
        ]

        return self._result(
            result=value,
            method="coordinatewise_midpoint",
            precision="numerical",
            verification={
                "equidistant_construction": True,
            },
        )

    def vector(
        self,
        point_a: Sequence[float],
        point_b: Sequence[float],
    ) -> dict[str, Any]:
        """Return the displacement vector from ``point_a`` to ``point_b``."""
        a = self._point(point_a, "point_a")
        b = self._point(point_b, "point_b")
        self._same_dimension(a, b)

        value = [
            y - x
            for x, y in zip(a, b, strict=False)
        ]

        return self._result(
            result=value,
            method="coordinatewise_displacement",
            precision="exact"
            if all(isinstance(v, int) for v in (*a, *b))
            else "numerical",
            verification={
                "dimension": len(value),
            },
        )

    def dot_product(
        self,
        vector_a: Sequence[float],
        vector_b: Sequence[float],
    ) -> dict[str, Any]:
        """Compute the Euclidean inner product."""
        a = self._vector(vector_a, "vector_a")
        b = self._vector(vector_b, "vector_b")
        self._same_dimension(a, b)

        value = sum(
            x * y
            for x, y in zip(a, b, strict=False)
        )

        return self._result(
            result=value,
            method="euclidean_inner_product",
            precision="numerical",
            verification={
                "dimension": len(a),
            },
        )

    def norm(
        self,
        vector: Sequence[float],
        *,
        order: float = 2.0,
    ) -> dict[str, Any]:
        """Compute an $L^p$ vector norm.

        For finite $p$,

        $$\\|x\\|_p
        =
        \\left(\\sum_i|x_i|^p\\right)^{1/p}.$$

        ``order=float("inf")`` computes the infinity norm.
        """
        values = self._vector(
            vector,
            "vector",
        )

        if order <= 0.0 and order != float("inf"):
            raise ModelValidationError(
                "order must be positive or infinity."
            )

        if order == float("inf"):
            value = max(
                abs(component)
                for component in values
            )
        else:
            value = sum(
                abs(component) ** order
                for component in values
            ) ** (1.0 / order)

        return self._result(
            result=value,
            method=f"l{order:g}_norm",
            precision="numerical",
            verification={
                "nonnegative": value >= 0.0,
                "order": order,
            },
        )

    def angle(
        self,
        vector_a: Sequence[float],
        vector_b: Sequence[float],
        *,
        unit: str = "radians",
    ) -> dict[str, Any]:
        """Compute the angle between two nonzero vectors.

        The angle is

        $$\\theta
        =
        \\arccos
        \\left(
        \\frac{a\\cdot b}
        {\\|a\\|\\|b\\|}
        \\right).$$
        """
        a = self._vector(vector_a, "vector_a")
        b = self._vector(vector_b, "vector_b")
        self._same_dimension(a, b)

        norm_a = sqrt(sum(x * x for x in a))
        norm_b = sqrt(sum(y * y for y in b))

        if norm_a == 0.0 or norm_b == 0.0:
            raise ModelValidationError(
                "The angle is undefined for a zero vector."
            )

        cosine = sum(
            x * y
            for x, y in zip(a, b, strict=False)
        ) / (norm_a * norm_b)

        cosine = max(
            -1.0,
            min(1.0, cosine),
        )

        radians = acos(cosine)

        if unit == "radians":
            value = radians
        elif unit == "degrees":
            value = degrees(radians)
        else:
            raise ModelValidationError(
                "unit must be 'radians' or 'degrees'."
            )

        return self._result(
            result=value,
            method="inverse_cosine_inner_product",
            precision="numerical",
            verification={
                "cosine_clamped": cosine,
                "range_valid": (
                    0.0 <= radians <= pi
                ),
                "unit": unit,
            },
        )

    def cross_product(
        self,
        vector_a: Sequence[float],
        vector_b: Sequence[float],
    ) -> dict[str, Any]:
        """Compute the three-dimensional cross product.

        For $a,b\\in\\mathbb{R}^3$,

        $$a\\times b =
        \\begin{pmatrix}
        a_2b_3-a_3b_2\\\\
        a_3b_1-a_1b_3\\\\
        a_1b_2-a_2b_1
        \\end{pmatrix}.$$
        """
        a = self._vector(vector_a, "vector_a")
        b = self._vector(vector_b, "vector_b")

        if len(a) != 3 or len(b) != 3:
            raise ModelValidationError(
                "cross_product requires two three-dimensional vectors."
            )

        value = [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]

        return self._result(
            result=value,
            method="three_dimensional_cross_product",
            precision="numerical",
            verification={
                "orthogonal_to_a": (
                    abs(
                        sum(x * y for x, y in zip(value, a, strict=False))
                    ) <= 1e-12
                ),
                "orthogonal_to_b": (
                    abs(
                        sum(x * y for x, y in zip(value, b, strict=False))
                    ) <= 1e-12
                ),
            },
        )

    def triangle_area(
        self,
        point_a: Sequence[float],
        point_b: Sequence[float],
        point_c: Sequence[float],
    ) -> dict[str, Any]:
        """Compute the area of a triangle in 2D or 3D.

        In two dimensions the shoelace formula is used. In three dimensions,

        $$A =
        \\frac12
        \\| (b-a)\\times(c-a) \\|.$$
        """
        a = self._point(point_a, "point_a")
        b = self._point(point_b, "point_b")
        c = self._point(point_c, "point_c")

        self._same_dimension(a, b)
        self._same_dimension(a, c)

        if len(a) == 2:
            value = abs(
                a[0] * (b[1] - c[1])
                + b[0] * (c[1] - a[1])
                + c[0] * (a[1] - b[1])
            ) / 2.0
            method = "shoelace_formula"
        elif len(a) == 3:
            ab = [
                b[i] - a[i]
                for i in range(3)
            ]
            ac = [
                c[i] - a[i]
                for i in range(3)
            ]

            cross = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ]

            value = (
                sqrt(sum(component * component for component in cross))
                / 2.0
            )
            method = "cross_product_area"
        else:
            raise ModelValidationError(
                "triangle_area supports only 2D and 3D points."
            )

        return self._result(
            result=value,
            method=method,
            precision="numerical",
            verification={
                "nonnegative": value >= 0.0,
            },
        )

    def polygon_area(
        self,
        vertices: Sequence[Sequence[float]],
    ) -> dict[str, Any]:
        """Compute the signed-independent area of a simple 2D polygon.

        The shoelace formula gives

        $$A =
        \\frac12
        \\left|
        \\sum_{i=1}^{n}
        x_i y_{i+1}-y_i x_{i+1}
        \\right|.$$
        """
        points = self._points(
            vertices,
            "vertices",
        )

        if len(points) < 3:
            raise ModelValidationError(
                "A polygon requires at least three vertices."
            )

        if any(len(point) != 2 for point in points):
            raise ModelValidationError(
                "polygon_area requires two-dimensional vertices."
            )

        cross_sum = sum(
            points[i][0] * points[(i + 1) % len(points)][1]
            - points[i][1] * points[(i + 1) % len(points)][0]
            for i in range(len(points))
        )

        value = abs(cross_sum) / 2.0

        return self._result(
            result=value,
            method="shoelace_formula",
            precision="numerical",
            verification={
                "nonnegative": value >= 0.0,
                "vertices": len(points),
            },
        )

    def polygon_centroid(
        self,
        vertices: Sequence[Sequence[float]],
    ) -> dict[str, Any]:
        """Compute the centroid of a simple nondegenerate 2D polygon.

        The standard area-weighted polygon centroid formula is used.
        """
        points = self._points(
            vertices,
            "vertices",
        )

        if len(points) < 3:
            raise ModelValidationError(
                "A polygon requires at least three vertices."
            )

        if any(len(point) != 2 for point in points):
            raise ModelValidationError(
                "polygon_centroid requires two-dimensional vertices."
            )

        cross_terms = [
            (
                points[i][0] * points[(i + 1) % len(points)][1]
                - points[(i + 1) % len(points)][0] * points[i][1]
            )
            for i in range(len(points))
        ]

        signed_area = sum(cross_terms) / 2.0

        if signed_area == 0.0:
            raise ModelValidationError(
                "The polygon is degenerate and has zero signed area."
            )

        centroid_x = sum(
            (
                points[i][0]
                + points[(i + 1) % len(points)][0]
            )
            * cross_terms[i]
            for i in range(len(points))
        ) / (6.0 * signed_area)

        centroid_y = sum(
            (
                points[i][1]
                + points[(i + 1) % len(points)][1]
            )
            * cross_terms[i]
            for i in range(len(points))
        ) / (6.0 * signed_area)

        return self._result(
            result=[centroid_x, centroid_y],
            method="area_weighted_polygon_centroid",
            precision="numerical",
            verification={
                "nonzero_signed_area": True,
                "dimension": 2,
            },
        )

    def circle(
        self,
        radius: float,
    ) -> dict[str, Any]:
        """Return circumference and area of a circle."""
        radius = self._scalar(
            radius,
            "radius",
        )

        if radius < 0.0:
            raise ModelValidationError(
                "radius must be non-negative."
            )

        circumference = 2.0 * pi * radius
        area = pi * radius * radius

        return self._result(
            result={
                "radius": radius,
                "circumference": circumference,
                "area": area,
            },
            method="circle_closed_form",
            precision="numerical",
            verification={
                "area_nonnegative": area >= 0.0,
                "circumference_nonnegative": circumference >= 0.0,
            },
        )

    def sphere(
        self,
        radius: float,
    ) -> dict[str, Any]:
        """Return surface area and volume of a sphere."""
        radius = self._scalar(
            radius,
            "radius",
        )

        if radius < 0.0:
            raise ModelValidationError(
                "radius must be non-negative."
            )

        surface_area = 4.0 * pi * radius**2
        volume = (4.0 / 3.0) * pi * radius**3

        return self._result(
            result={
                "radius": radius,
                "surface_area": surface_area,
                "volume": volume,
            },
            method="sphere_closed_form",
            precision="numerical",
            verification={
                "surface_area_nonnegative": surface_area >= 0.0,
                "volume_nonnegative": volume >= 0.0,
            },
        )

    def cylinder(
        self,
        radius: float,
        height: float,
    ) -> dict[str, Any]:
        """Return lateral area, surface area, and volume of a cylinder."""
        radius = self._scalar(
            radius,
            "radius",
        )
        height = self._scalar(
            height,
            "height",
        )

        if radius < 0.0 or height < 0.0:
            raise ModelValidationError(
                "radius and height must be non-negative."
            )

        lateral_area = 2.0 * pi * radius * height
        surface_area = (
            lateral_area
            + 2.0 * pi * radius**2
        )
        volume = pi * radius**2 * height

        return self._result(
            result={
                "lateral_area": lateral_area,
                "surface_area": surface_area,
                "volume": volume,
            },
            method="cylinder_closed_form",
            precision="numerical",
            verification={
                "volume_nonnegative": volume >= 0.0,
            },
        )

    def sphere_distance(
        self,
        point_a: Sequence[float],
        point_b: Sequence[float],
        radius: float,
    ) -> dict[str, Any]:
        """Compute great-circle distance between two latitude/longitude points.

        Coordinates are supplied as ``[latitude, longitude]`` in degrees.
        The haversine formula is used:

        $$d =
        2R\\arcsin
        \\left(
        \\sqrt{
        \\sin^2\\frac{\\Delta\\varphi}{2}
        +
        \\cos\\varphi_1\\cos\\varphi_2
        \\sin^2\\frac{\\Delta\\lambda}{2}}
        \\right).$$
        """
        point_a = self._point(
            point_a,
            "point_a",
        )
        point_b = self._point(
            point_b,
            "point_b",
        )

        if len(point_a) != 2 or len(point_b) != 2:
            raise ModelValidationError(
                "sphere_distance requires latitude/longitude pairs."
            )

        radius = self._scalar(
            radius,
            "radius",
        )

        if radius < 0.0:
            raise ModelValidationError(
                "radius must be non-negative."
            )

        latitude_a, longitude_a = point_a
        latitude_b, longitude_b = point_b

        if not -90.0 <= latitude_a <= 90.0:
            raise ModelValidationError(
                "point_a latitude must be between -90 and 90 degrees."
            )

        if not -90.0 <= latitude_b <= 90.0:
            raise ModelValidationError(
                "point_b latitude must be between -90 and 90 degrees."
            )

        phi_a = radians(latitude_a)
        phi_b = radians(latitude_b)
        delta_phi = phi_b - phi_a
        delta_lambda = radians(
            longitude_b - longitude_a
        )

        haversine = (
            sin(delta_phi / 2.0) ** 2
            + cos(phi_a)
            * cos(phi_b)
            * sin(delta_lambda / 2.0) ** 2
        )

        haversine = max(
            0.0,
            min(1.0, haversine),
        )

        value = (
            2.0
            * radius
            * atan2(
                sqrt(haversine),
                sqrt(1.0 - haversine),
            )
        )

        return self._result(
            result=value,
            method="haversine_great_circle_distance",
            precision="numerical",
            assumptions=[
                "The sphere is represented by a constant radius.",
                "Latitude and longitude are measured in degrees.",
            ],
            verification={
                "nonnegative": value >= 0.0,
                "radius": radius,
            },
        )

    def line_intersection(
        self,
        line1_point: Sequence[float],
        line1_direction: Sequence[float],
        line2_point: Sequence[float],
        line2_direction: Sequence[float],
    ) -> dict[str, Any]:
        """Find the intersection of two 2D parametric lines.

        Lines are represented as

        $$p_1+t d_1$$

        and

        $$p_2+s d_2.$$

        The result contains the intersection point when a unique
        intersection exists.
        """
        p1 = self._point(
            line1_point,
            "line1_point",
        )
        d1 = self._vector(
            line1_direction,
            "line1_direction",
        )
        p2 = self._point(
            line2_point,
            "line2_point",
        )
        d2 = self._vector(
            line2_direction,
            "line2_direction",
        )

        if (
            len(p1) != 2
            or len(d1) != 2
            or len(p2) != 2
            or len(d2) != 2
        ):
            raise ModelValidationError(
                "line_intersection requires two-dimensional inputs."
            )

        determinant = (
            d1[0] * d2[1]
            - d1[1] * d2[0]
        )

        if determinant == 0.0:
            return self._result(
                result=None,
                method="two_dimensional_line_intersection",
                precision="numerical",
                warnings=[
                    "The lines are parallel or coincident; "
                    "there is no unique intersection."
                ],
                verification={
                    "unique": False,
                    "parallel_directions": True,
                },
            )

        delta_x = p2[0] - p1[0]
        delta_y = p2[1] - p1[1]

        parameter_t = (
            delta_x * d2[1]
            - delta_y * d2[0]
        ) / determinant

        parameter_s = (
            delta_x * d1[1]
            - delta_y * d1[0]
        ) / determinant

        intersection = [
            p1[0] + parameter_t * d1[0],
            p1[1] + parameter_t * d1[1],
        ]

        return self._result(
            result={
                "point": intersection,
                "line1_parameter": parameter_t,
                "line2_parameter": parameter_s,
            },
            method="two_dimensional_line_intersection",
            precision="numerical",
            verification={
                "unique": True,
                "residual_line1": self._line_residual(
                    intersection,
                    p1,
                    d1,
                ),
                "residual_line2": self._line_residual(
                    intersection,
                    p2,
                    d2,
                ),
            },
        )

    def project_point_onto_line(
        self,
        point: Sequence[float],
        line_point: Sequence[float],
        line_direction: Sequence[float],
    ) -> dict[str, Any]:
        """Project a point orthogonally onto a line."""
        p = self._point(
            point,
            "point",
        )
        q = self._point(
            line_point,
            "line_point",
        )
        direction = self._vector(
            line_direction,
            "line_direction",
        )

        self._same_dimension(p, q)
        self._same_dimension(p, direction)

        denominator = sum(
            component * component
            for component in direction
        )

        if denominator == 0.0:
            raise ModelValidationError(
                "line_direction must be nonzero."
            )

        relative = [
            p[i] - q[i]
            for i in range(len(p))
        ]

        parameter = sum(
            relative[i] * direction[i]
            for i in range(len(p))
        ) / denominator

        projection = [
            q[i] + parameter * direction[i]
            for i in range(len(p))
        ]

        return self._result(
            result={
                "point": projection,
                "parameter": parameter,
            },
            method="orthogonal_line_projection",
            precision="numerical",
            verification={
                "orthogonality_residual": sum(
                    (p[i] - projection[i]) * direction[i]
                    for i in range(len(p))
                ),
            },
        )

    @staticmethod
    def _line_residual(
        point: Sequence[float],
        line_point: Sequence[float],
        direction: Sequence[float],
    ) -> float:
        """Return the squared residual from a parametric line."""
        denominator = sum(
            component * component
            for component in direction
        )

        if denominator == 0.0:
            return float("inf")

        relative = [
            point[i] - line_point[i]
            for i in range(len(point))
        ]

        parameter = sum(
            relative[i] * direction[i]
            for i in range(len(point))
        ) / denominator

        residual = [
            relative[i] - parameter * direction[i]
            for i in range(len(point))
        ]

        return sum(
            component * component
            for component in residual
        )

    @staticmethod
    def _scalar(
        value: float,
        name: str,
    ) -> float:
        """Validate a finite scalar."""
        if isinstance(value, bool):
            raise ModelValidationError(
                f"{name} must be a real scalar."
            )

        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ModelValidationError(
                f"{name} must be a real scalar."
            ) from exc

        if not _isfinite(numeric):
            raise ModelValidationError(
                f"{name} must be finite."
            )

        return numeric

    @classmethod
    def _point(
        cls,
        point: Sequence[float],
        name: str,
    ) -> list[float]:
        """Validate and normalize a point."""
        if isinstance(point, (str, bytes)):
            raise ModelValidationError(
                f"{name} must be a coordinate sequence."
            )

        try:
            values = list(point)
        except TypeError as exc:
            raise ModelValidationError(
                f"{name} must be a coordinate sequence."
            ) from exc

        if not values:
            raise ModelValidationError(
                f"{name} cannot be empty."
            )

        return [
            cls._scalar(
                value,
                f"{name}[{index}]",
            )
            for index, value in enumerate(values)
        ]

    @classmethod
    def _vector(
        cls,
        vector: Sequence[float],
        name: str,
    ) -> list[float]:
        """Validate and normalize a vector."""
        return cls._point(
            vector,
            name,
        )

    @classmethod
    def _points(
        cls,
        points: Sequence[Sequence[float]],
        name: str,
    ) -> list[list[float]]:
        """Validate a collection of points."""
        if isinstance(points, (str, bytes)):
            raise ModelValidationError(
                f"{name} must be a sequence of points."
            )

        try:
            values = list(points)
        except TypeError as exc:
            raise ModelValidationError(
                f"{name} must be a sequence of points."
            ) from exc

        return [
            cls._point(
                point,
                f"{name}[{index}]",
            )
            for index, point in enumerate(values)
        ]

    @staticmethod
    def _same_dimension(
        point_a: Sequence[float],
        point_b: Sequence[float],
    ) -> None:
        """Validate that two vectors have equal dimension."""
        if len(point_a) != len(point_b):
            raise ModelValidationError(
                "Inputs must have the same dimension."
            )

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


def radians(degrees_value: float) -> float:
    """Convert degrees to radians without importing an additional package."""
    return degrees_value * pi / 180.0


def _isfinite(value: float) -> bool:
    """Return whether a scalar is finite."""
    return value == value and abs(value) != float("inf")


# ----------------------------------------------------------------------
# Public module-level interface
# ----------------------------------------------------------------------


_default_tool: GeometryTool | None = None


def get_geometry_tool() -> GeometryTool:
    """Return the lazily initialized default geometry tool."""
    global _default_tool

    if _default_tool is None:
        _default_tool = GeometryTool()

    return _default_tool


def distance(
    point_a: Sequence[float],
    point_b: Sequence[float],
) -> dict[str, Any]:
    """Compute Euclidean distance between two points."""
    return get_geometry_tool().distance(point_a, point_b)


def triangle_area(
    point_a: Sequence[float],
    point_b: Sequence[float],
    point_c: Sequence[float],
) -> dict[str, Any]:
    """Compute the area of a triangle."""
    return get_geometry_tool().triangle_area(point_a, point_b, point_c)


def circle(radius: float) -> dict[str, Any]:
    """Return circumference and area of a circle."""
    return get_geometry_tool().circle(radius)


def sphere(radius: float) -> dict[str, Any]:
    """Return surface area and volume of a sphere."""
    return get_geometry_tool().sphere(radius)


def midpoint(
    point_a: Sequence[float],
    point_b: Sequence[float],
) -> dict[str, Any]:
    """Compute the midpoint of two points."""
    return get_geometry_tool().midpoint(point_a, point_b)


def vector(
    point_a: Sequence[float],
    point_b: Sequence[float],
) -> dict[str, Any]:
    """Return the displacement vector from ``point_a`` to ``point_b``."""
    return get_geometry_tool().vector(point_a, point_b)


def dot_product(
    vector_a: Sequence[float],
    vector_b: Sequence[float],
) -> dict[str, Any]:
    """Compute the Euclidean inner product."""
    return get_geometry_tool().dot_product(vector_a, vector_b)


def norm(
    vector: Sequence[float],
    *,
    order: float = 2.0,
) -> dict[str, Any]:
    """Compute an L^p vector norm."""
    return get_geometry_tool().norm(vector, order=order)


def angle(
    vector_a: Sequence[float],
    vector_b: Sequence[float],
    *,
    unit: str = "radians",
) -> dict[str, Any]:
    """Compute the angle between two nonzero vectors."""
    return get_geometry_tool().angle(vector_a, vector_b, unit=unit)


def cross_product(
    vector_a: Sequence[float],
    vector_b: Sequence[float],
) -> dict[str, Any]:
    """Compute the three-dimensional cross product."""
    return get_geometry_tool().cross_product(vector_a, vector_b)


def polygon_area(
    vertices: Sequence[Sequence[float]],
) -> dict[str, Any]:
    """Compute the area of a simple 2D polygon."""
    return get_geometry_tool().polygon_area(vertices)


def polygon_centroid(
    vertices: Sequence[Sequence[float]],
) -> dict[str, Any]:
    """Compute the centroid of a simple nondegenerate 2D polygon."""
    return get_geometry_tool().polygon_centroid(vertices)


def cylinder(
    radius: float,
    height: float,
) -> dict[str, Any]:
    """Return lateral area, surface area, and volume of a cylinder."""
    return get_geometry_tool().cylinder(radius, height)


def sphere_distance(
    point_a: Sequence[float],
    point_b: Sequence[float],
    radius: float,
) -> dict[str, Any]:
    """Compute great-circle distance between two latitude/longitude points."""
    return get_geometry_tool().sphere_distance(point_a, point_b, radius)


def line_intersection(
    line1_point: Sequence[float],
    line1_direction: Sequence[float],
    line2_point: Sequence[float],
    line2_direction: Sequence[float],
) -> dict[str, Any]:
    """Find the intersection of two 2D parametric lines."""
    return get_geometry_tool().line_intersection(
        line1_point, line1_direction, line2_point, line2_direction,
    )


def project_point_onto_line(
    point: Sequence[float],
    line_point: Sequence[float],
    line_direction: Sequence[float],
) -> dict[str, Any]:
    """Project a point orthogonally onto a line."""
    return get_geometry_tool().project_point_onto_line(
        point, line_point, line_direction,
    )


__all__ = [
    "GeometryTool",
    "angle",
    "circle",
    "cross_product",
    "cylinder",
    "distance",
    "dot_product",
    "get_geometry_tool",
    "line_intersection",
    "midpoint",
    "norm",
    "polygon_area",
    "polygon_centroid",
    "project_point_onto_line",
    "sphere",
    "sphere_distance",
    "triangle_area",
    "vector",
]
