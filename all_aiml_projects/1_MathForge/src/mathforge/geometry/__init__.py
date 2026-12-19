"""Computational geometry in two and three dimensions."""

from .geometry import (
    Point2D,
    Point3D,
    centroid,
    convex_hull,
    distance,
    line_intersection,
    manhattan_distance,
    midpoint,
    orientation,
    point_in_polygon,
    point_in_triangle,
    polygon_area,
    slope,
)

__all__ = [
    "Point2D", "Point3D", "centroid", "convex_hull", "distance",
    "line_intersection", "manhattan_distance", "midpoint", "orientation",
    "point_in_polygon", "point_in_triangle", "polygon_area", "slope",
]
