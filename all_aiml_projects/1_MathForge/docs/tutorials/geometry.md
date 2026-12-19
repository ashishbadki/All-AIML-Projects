# Geometry

The geometry module supplies immutable 2D/3D points and common planar operations.

```python
from mathforge.geometry import Point2D, distance, polygon_area

first = Point2D(0, 0)
second = Point2D(3, 4)
print(distance(first, second))
print(polygon_area([Point2D(0, 0), Point2D(2, 0), Point2D(0, 1)]))
```

```text
5.0
1.0
```

Distance uses the Euclidean metric. Polygon area uses the shoelace formula; point order affects orientation but the public area result is non-negative. Use points of matching dimensions for distance, Manhattan distance, and midpoint.
