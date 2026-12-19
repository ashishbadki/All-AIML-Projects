# Geometry

`mathforge.geometry` contains frozen `Point2D` and `Point3D` records, Euclidean and Manhattan distance, midpoint, slope, orientation, line intersection, containment tests, polygon area, convex hull, and centroid.

The geometry algorithms are deliberately limited to two and three dimensions as indicated by their point types. A slope for a vertical 2D segment is undefined; parallel lines have no unique `line_intersection`. See [geometry tutorial](../tutorials/geometry.md) and [API reference](../api/geometry.md).
