"""Vector operations for MathForge.

This module provides a dependency-free Vector class for basic linear algebra.

The implementation uses Python's standard library only. It intentionally
stores values as an immutable tuple and returns new Vector instances from
operations rather than modifying existing vectors.

Examples:
    >>> a = Vector([3, 4])
    >>> b = Vector([1, 2])
    >>> a + b
    Vector([4, 6])
    >>> a @ b
    11
    >>> a.magnitude()
    5.0
    >>> a.normalize()
    Vector([0.6, 0.8])
"""

from __future__ import annotations

import math


class Vector:
    """Represent a non-empty, finite-dimensional numeric vector.

    Elements must be integers or floats. Boolean values are rejected even
    though ``bool`` is a subclass of ``int`` in Python.

    The input must be a list or tuple. Values are copied into an immutable
    tuple so later changes to the original list cannot change this Vector.

    Notes:
        NaN and infinity are accepted as floating-point values. Individual
        operations document or naturally propagate their floating-point
        behavior; callers should use finite inputs for ordinary geometry.
    """

    def __init__(self, values: list[int | float] | tuple[int | float, ...]):
        """Create a vector from a non-empty list or tuple of numbers.

        Args:
            values: Components of the vector.

        Raises:
            TypeError: If values is not a list or tuple, or contains a
                boolean or a non-numeric component.
            ValueError: If values is empty.
        """
        if not isinstance(values, (list, tuple)):
            raise TypeError("Vector values must be a list or tuple.")

        if not values:
            raise ValueError("A vector cannot be empty.")

        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError("Vector elements must be integers or floats.")

        self._values = tuple(values)

    @property
    def values(self) -> tuple[int | float, ...]:
        """Return the vector components as an immutable tuple."""
        return self._values

    @property
    def dimension(self) -> int:
        """Return the number of components in the vector."""
        return len(self._values)

    def __len__(self) -> int:
        """Return the number of components."""
        return self.dimension

    def __repr__(self) -> str:
        """Return an unambiguous representation suitable for debugging."""
        return f"Vector({list(self._values)})"

    @staticmethod
    def _validate_vector(other: object, operation: str) -> None:
        """Validate that ``other`` is a Vector."""
        if not isinstance(other, Vector):
            raise TypeError(f"{operation} requires another Vector.")

    def _validate_dimensions(self, other: Vector, operation: str) -> None:
        """Validate that two vectors have equal dimensions."""
        if self.dimension != other.dimension:
            raise ValueError(
                f"Vectors must have the same dimension for {operation}."
            )

    @staticmethod
    def _validate_scalar(scalar: object, operation: str) -> None:
        """Validate a numeric scalar, excluding booleans."""
        if isinstance(scalar, bool) or not isinstance(scalar, (int, float)):
            raise TypeError(f"Scalar for {operation} must be an integer or float.")

    def add(self, other: Vector) -> Vector:
        """Return the component-wise sum of two vectors.

        Formula:
            (a + b)[i] = a[i] + b[i]

        Time complexity: O(n). Auxiliary space: O(n).
        """
        self._validate_vector(other, "Vector addition")
        self._validate_dimensions(other, "addition")
        return Vector([a + b for a, b in zip(self._values, other._values)])

    def __add__(self, other: object) -> Vector:
        """Support vector addition with the ``+`` operator."""
        if not isinstance(other, Vector):
            return NotImplemented
        return self.add(other)

    def subtract(self, other: Vector) -> Vector:
        """Return the component-wise difference of two vectors.

        Formula:
            (a - b)[i] = a[i] - b[i]

        Time complexity: O(n). Auxiliary space: O(n).
        """
        self._validate_vector(other, "Vector subtraction")
        self._validate_dimensions(other, "subtraction")
        return Vector([a - b for a, b in zip(self._values, other._values)])

    def __sub__(self, other: object) -> Vector:
        """Support vector subtraction with the ``-`` operator."""
        if not isinstance(other, Vector):
            return NotImplemented
        return self.subtract(other)

    def multiply(self, scalar: float) -> Vector:
        """Return a new vector with every component multiplied by scalar.

        Formula:
            (c * a)[i] = c * a[i]

        Time complexity: O(n). Auxiliary space: O(n).
        """
        self._validate_scalar(scalar, "multiplication")
        return Vector([value * scalar for value in self._values])

    def __mul__(self, scalar: object) -> Vector:
        """Support scalar multiplication with the ``*`` operator."""
        if isinstance(scalar, bool) or not isinstance(scalar, (int, float)):
            return NotImplemented
        return self.multiply(scalar)

    def __rmul__(self, scalar: object) -> Vector:
        """Support scalar multiplication when the scalar is on the left."""
        return self.__mul__(scalar)

    def divide(self, scalar: float) -> Vector:
        """Return a new vector with every component divided by scalar.

        Raises:
            ZeroDivisionError: If scalar is zero.
            TypeError: If scalar is not an integer or float.

        Time complexity: O(n). Auxiliary space: O(n).
        """
        self._validate_scalar(scalar, "division")
        if scalar == 0:
            raise ZeroDivisionError("Cannot divide a vector by zero.")
        return Vector([value / scalar for value in self._values])

    def __truediv__(self, scalar: object) -> Vector:
        """Support scalar division with the ``/`` operator."""
        if isinstance(scalar, bool) or not isinstance(scalar, (int, float)):
            return NotImplemented
        return self.divide(scalar)

    def dot(self, other: Vector) -> int | float:
        """Return the dot product of two vectors.

        Formula:
            a · b = sum(a[i] * b[i] for i in dimensions)

        The result is a scalar, not a Vector.

        Time complexity: O(n). Auxiliary space: O(1) apart from the
        iterator/generator machinery.
        """
        self._validate_vector(other, "Dot product")
        self._validate_dimensions(other, "dot product")
        return math.fsum(a * b for a, b in zip(self._values, other._values))

    def __matmul__(self, other: object) -> int | float:
        """Support the dot product with the ``@`` operator."""
        if not isinstance(other, Vector):
            return NotImplemented
        return self.dot(other)

    def magnitude(self) -> float:
        """Return the Euclidean (L2) norm using scaled sum-of-squares.

        Formula:
            ||v||₂ = sqrt(sum(v[i]²))

        Scaling before squaring reduces avoidable intermediate overflow and
        underflow. An infinite component makes the result infinity; otherwise
        a NaN component makes the result NaN.

        Time complexity: O(n). Auxiliary space: O(1).
        """
        if any(math.isinf(value) for value in self._values):
            return math.inf
        if any(math.isnan(value) for value in self._values):
            return math.nan

        scale = max(abs(value) for value in self._values)
        if scale == 0:
            return 0.0

        scaled_sum = math.fsum((value / scale) ** 2 for value in self._values)
        return scale * math.sqrt(scaled_sum)

    def l1_norm(self) -> float:
        """Return the L1 (Manhattan) norm.

        Formula:
            ||v||₁ = sum(abs(v[i]))

        Time complexity: O(n). Auxiliary space: O(1).
        """
        return float(sum(abs(value) for value in self._values))

    def linf_norm(self) -> float:
        """Return the L-infinity (maximum) norm.

        Formula:
            ||v||∞ = max(abs(v[i]))

        Time complexity: O(n). Auxiliary space: O(1).
        """
        return float(max(abs(value) for value in self._values))

    def normalize(self) -> Vector:
        """Return the unit vector in the same direction.

        Formula:
            v̂ = v / ||v||₂

        The calculation scales the components first to avoid directly
        squaring very large or very small values.

        Raises:
            ValueError: If the vector is zero or contains non-finite values.

        Time complexity: O(n). Auxiliary space: O(n).
        """
        if any(not math.isfinite(value) for value in self._values):
            raise ValueError("Cannot normalize a vector containing NaN or infinity.")

        scale = max(abs(value) for value in self._values)
        if scale == 0:
            raise ValueError("Cannot normalize a zero vector.")

        scaled_values = [value / scale for value in self._values]
        scaled_norm = math.sqrt(math.fsum(value * value for value in scaled_values))
        return Vector([value / scaled_norm for value in scaled_values])

    def euclidean_distance(self, other: Vector) -> float:
        """Return the Euclidean distance between two vectors.

        Formula:
            d(a, b) = sqrt(sum((a[i] - b[i])²))

        ``math.hypot`` uses a scaled algorithm and is more robust than
        explicitly squaring each difference.

        Time complexity: O(n). Auxiliary space: O(n) for the differences.
        """
        self._validate_vector(other, "Euclidean distance")
        self._validate_dimensions(other, "Euclidean distance")
        differences = (a - b for a, b in zip(self._values, other._values))
        return float(math.hypot(*differences))

    def manhattan_distance(self, other: Vector) -> float:
        """Return the Manhattan (L1) distance between two vectors.

        Formula:
            d₁(a, b) = sum(abs(a[i] - b[i]))

        Time complexity: O(n). Auxiliary space: O(1).
        """
        self._validate_vector(other, "Manhattan distance")
        self._validate_dimensions(other, "Manhattan distance")
        return float(sum(abs(a - b) for a, b in zip(self._values, other._values)))

    def cosine_similarity(self, other: Vector) -> float:
        """Return the cosine similarity between two vectors.

        Formula:
            cos(theta) = (a · b) / (||a||₂ * ||b||₂)

        Each vector is independently scaled before the dot product and norm
        calculations. This avoids avoidable overflow in the intermediate
        squared magnitudes.

        Returns NaN if either vector contains NaN or infinity.

        Raises:
            TypeError: If other is not a Vector.
            ValueError: If dimensions differ or either vector is zero.

        Time complexity: O(n). Auxiliary space: O(n).
        """
        self._validate_vector(other, "Cosine similarity")
        self._validate_dimensions(other, "cosine similarity")

        if any(not math.isfinite(value) for value in self._values + other._values):
            return math.nan

        scale_a = max(abs(value) for value in self._values)
        scale_b = max(abs(value) for value in other._values)

        if scale_a == 0 or scale_b == 0:
            raise ValueError("Cosine similarity is undefined for zero vectors.")

        scaled_a = [value / scale_a for value in self._values]
        scaled_b = [value / scale_b for value in other._values]

        dot_product = math.fsum(a * b for a, b in zip(scaled_a, scaled_b))
        magnitude_a = math.sqrt(math.fsum(value * value for value in scaled_a))
        magnitude_b = math.sqrt(math.fsum(value * value for value in scaled_b))

        similarity = dot_product / (magnitude_a * magnitude_b)
        if math.isnan(similarity):
            return math.nan

        return float(max(-1.0, min(1.0, similarity)))

    def is_orthogonal(self, other: Vector) -> bool:
        """Return whether two vectors are approximately orthogonal.

        Orthogonality is characterized by a dot product of zero. The
        comparison uses an absolute tolerance of 1e-9.

        Args:
            other: The vector to compare with.

        Raises:
            TypeError: If other is not a Vector.
            ValueError: If dimensions differ.

        Time complexity: O(n). Auxiliary space: O(1).
        """
        self._validate_vector(other, "Orthogonality check")
        self._validate_dimensions(other, "orthogonality check")
        return math.isclose(self.dot(other), 0.0, abs_tol=1e-9)

    def projection_onto(self, other: Vector) -> Vector:
        """Return the vector projection of this vector onto ``other``.

        Formula:
            proj_b(a) = ((a · b) / (b · b)) * b

        The calculation uses a scaled form of ``other`` to avoid squaring
        very large components of the target vector.

        Raises:
            TypeError: If other is not a Vector.
            ValueError: If dimensions differ or other is the zero vector.

        Time complexity: O(n). Auxiliary space: O(n).
        """
        self._validate_vector(other, "Vector projection")
        self._validate_dimensions(other, "projection")

        if any(not math.isfinite(value) for value in self._values + other._values):
            raise ValueError("Projection requires vectors with finite components.")

        scale_b = max(abs(value) for value in other._values)
        if scale_b == 0:
            raise ValueError("Cannot project onto a zero vector.")

        scale_a = max(abs(value) for value in self._values)
        if scale_a == 0:
            return Vector([0.0] * self.dimension)

        scaled_a = [value / scale_a for value in self._values]
        scaled_b = [value / scale_b for value in other._values]
        denominator = math.fsum(value * value for value in scaled_b)

        # Compute the dimensionless projection factor first. Scaling ``a``
        # prevents the dot product from overflowing before the final result.
        numerator = math.fsum(
            a * b for a, b in zip(scaled_a, scaled_b)
        )
        factor = numerator / denominator
        return Vector([
            scale_a * (factor * value) for value in scaled_b
        ])
