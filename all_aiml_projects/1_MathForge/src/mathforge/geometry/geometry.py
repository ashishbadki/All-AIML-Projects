"""Robust elementary computational geometry operations."""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


@dataclass(frozen=True, order=True, slots=True)
class Point2D:
    """An immutable finite Cartesian point in the plane."""
    x: float
    y: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", _number(self.x, "x"))
        object.__setattr__(self, "y", _number(self.y, "y"))


@dataclass(frozen=True, slots=True)
class Point3D:
    """An immutable finite Cartesian point in three-dimensional space."""
    x: float
    y: float
    z: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", _number(self.x, "x"))
        object.__setattr__(self, "y", _number(self.y, "y"))
        object.__setattr__(self, "z", _number(self.z, "z"))


def _same_dimension(first: Point2D | Point3D, second: Point2D | Point3D) -> None:
    if type(first) is not type(second):
        raise TypeError("points must have the same dimension")


def distance(first: Point2D | Point3D, second: Point2D | Point3D) -> float:
    """Return Euclidean distance between same-dimensional points."""
    _same_dimension(first, second)
    if isinstance(first, Point2D):
        return math.hypot(first.x - second.x, first.y - second.y)  # type: ignore[union-attr]
    return math.hypot(first.x - second.x, first.y - second.y, first.z - second.z)  # type: ignore[union-attr]


def manhattan_distance(first: Point2D | Point3D, second: Point2D | Point3D) -> float:
    """Return Manhattan distance between same-dimensional points."""
    _same_dimension(first, second)
    if isinstance(first, Point2D):
        return abs(first.x - second.x) + abs(first.y - second.y)  # type: ignore[union-attr]
    return abs(first.x - second.x) + abs(first.y - second.y) + abs(first.z - second.z)  # type: ignore[union-attr]


def midpoint(first: Point2D | Point3D, second: Point2D | Point3D) -> Point2D | Point3D:
    """Return the midpoint of two same-dimensional points."""
    _same_dimension(first, second)
    if isinstance(first, Point2D):
        return Point2D((first.x + second.x) / 2.0, (first.y + second.y) / 2.0)  # type: ignore[union-attr]
    return Point3D((first.x + second.x) / 2.0, (first.y + second.y) / 2.0, (first.z + second.z) / 2.0)  # type: ignore[union-attr]


def slope(first: Point2D, second: Point2D) -> float:
    """Return the slope of a non-vertical line through two distinct points."""
    if first == second:
        raise ValueError("a line requires distinct points")
    if first.x == second.x:
        raise ValueError("vertical lines have undefined slope")
    return (second.y - first.y) / (second.x - first.x)


def orientation(first: Point2D, second: Point2D, third: Point2D, *, tolerance: float = 1e-12) -> int:
    """Return 1 for counterclockwise, -1 for clockwise, and 0 for collinear."""
    tolerance = _number(tolerance, "tolerance")
    if tolerance < 0.0:
        raise ValueError("tolerance must be non-negative")
    cross = (second.x - first.x) * (third.y - first.y) - (second.y - first.y) * (third.x - first.x)
    return 1 if cross > tolerance else -1 if cross < -tolerance else 0


def line_intersection(first: Point2D, second: Point2D, third: Point2D, fourth: Point2D) -> Point2D | None:
    """Return intersection of infinite lines, or ``None`` for parallel lines."""
    denominator = (first.x - second.x) * (third.y - fourth.y) - (first.y - second.y) * (third.x - fourth.x)
    if math.isclose(denominator, 0.0, abs_tol=1e-12):
        return None
    det_one = first.x * second.y - first.y * second.x
    det_two = third.x * fourth.y - third.y * fourth.x
    return Point2D((det_one * (third.x - fourth.x) - (first.x - second.x) * det_two) / denominator, (det_one * (third.y - fourth.y) - (first.y - second.y) * det_two) / denominator)


def point_in_triangle(point: Point2D, first: Point2D, second: Point2D, third: Point2D) -> bool:
    """Return whether a point lies in or on a non-degenerate triangle."""
    signs = [orientation(first, second, point), orientation(second, third, point), orientation(third, first, point)]
    if orientation(first, second, third) == 0:
        raise ValueError("triangle points must not be collinear")
    return not (1 in signs and -1 in signs)


def polygon_area(points: Sequence[Point2D]) -> float:
    """Return unsigned polygon area using the shoelace formula."""
    if not isinstance(points, Sequence) or len(points) < 3:
        raise ValueError("a polygon requires at least three points")
    if not all(isinstance(point, Point2D) for point in points):
        raise TypeError("points must be Point2D instances")
    return abs(sum(point.x * points[(i + 1) % len(points)].y - point.y * points[(i + 1) % len(points)].x for i, point in enumerate(points))) / 2.0


def point_in_polygon(point: Point2D, polygon: Sequence[Point2D]) -> bool:
    """Return whether a point is inside or on the boundary of a simple polygon."""
    if len(polygon) < 3:
        raise ValueError("a polygon requires at least three points")
    inside = False
    vertices = tuple(polygon)
    for first, second in zip(vertices, vertices[1:] + vertices[:1]):
        if orientation(first, second, point) == 0 and min(first.x, second.x) <= point.x <= max(first.x, second.x) and min(first.y, second.y) <= point.y <= max(first.y, second.y):
            return True
        if (first.y > point.y) != (second.y > point.y):
            crossing = (second.x - first.x) * (point.y - first.y) / (second.y - first.y) + first.x
            if point.x < crossing:
                inside = not inside
    return inside


def convex_hull(points: Sequence[Point2D]) -> tuple[Point2D, ...]:
    """Return counterclockwise convex hull vertices using Andrew's monotone chain."""
    if not isinstance(points, Sequence) or not points:
        raise ValueError("points must be a non-empty sequence")
    unique = sorted(set(points))
    if len(unique) <= 2:
        return tuple(unique)
    def build(items: Sequence[Point2D]) -> list[Point2D]:
        hull: list[Point2D] = []
        for item in items:
            while len(hull) >= 2 and orientation(hull[-2], hull[-1], item) <= 0:
                hull.pop()
            hull.append(item)
        return hull
    return tuple(build(unique)[:-1] + build(list(reversed(unique)))[:-1])


def centroid(points: Sequence[Point2D | Point3D]) -> Point2D | Point3D:
    """Return arithmetic centroid of a non-empty collection of matching points."""
    if not isinstance(points, Sequence) or not points:
        raise ValueError("points must be non-empty")
    first = points[0]
    if not all(type(point) is type(first) for point in points):
        raise TypeError("points must share a dimension")
    count = len(points)
    if isinstance(first, Point2D):
        planar = [point for point in points if isinstance(point, Point2D)]
        return Point2D(sum(point.x for point in planar) / count, sum(point.y for point in planar) / count)
    spatial = [point for point in points if isinstance(point, Point3D)]
    return Point3D(sum(point.x for point in spatial) / count, sum(point.y for point in spatial) / count, sum(point.z for point in spatial) / count)
