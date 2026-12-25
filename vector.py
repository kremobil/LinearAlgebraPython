from __future__ import annotations

import math
from typing import Iterator, TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.axes import Axes


class Vector:
    """Represents a vector."""
    def __init__(self, *dimensions: float | int) -> None:
        self.dimensions_values = dimensions

    def add(self, other: Vector) -> Vector:
        if not isinstance(other, Vector):
            raise TypeError("You can only add Vectors")
        if len(self.dimensions_values) != len(other.dimensions_values):
            raise ValueError("Vectors must have the same length")
        new_dimensions = [v_i + w_i for v_i, w_i in zip(self.dimensions_values, other.dimensions_values)]
        return Vector(*new_dimensions)

    def __add__(self, other: Vector) -> Vector:
        return self.add(other)

    def subtract(self, other: Vector) -> Vector:
        if not isinstance(other, Vector):
            raise TypeError("You can only subtract Vectors")
        if len(self.dimensions_values) != len(other.dimensions_values):
            raise ValueError("Vectors must have the same length")
        new_dimensions = [v_i - w_i for v_i, w_i in zip(self.dimensions_values, other.dimensions_values)]
        return Vector(*new_dimensions)

    def __sub__(self, other: Vector) -> Vector:
        return self.subtract(other)

    def __repr__(self) -> str:
        return f"Vector({', '.join(map(str, self.dimensions_values))})"

    def scalar_multiply(self, scalar: float | int) -> Vector:
        if not (isinstance(scalar, int) or isinstance(scalar, float)):
            raise TypeError("You can only multiply by a number")
        return Vector(*map(lambda dim: dim * scalar, self.dimensions_values))

    def multiply(self, other: Vector) -> Vector:
        if not isinstance(other, Vector):
            raise TypeError("You can only multiply by a Vectors")
        if len(self.dimensions_values) != len(other.dimensions_values):
            raise ValueError("Vectors must have the same length")
        new_dimensions = [v_i * w_i for v_i, w_i in zip(self.dimensions_values, other.dimensions_values)]
        return Vector(*new_dimensions)

    def dot(self, other: Vector) -> float | int:
        product = self.multiply(other)
        return sum(product.dimensions_values)

    def __mul__(self, other: Vector | int | float) -> Vector:
        if isinstance(other, int) or isinstance(other, float):
            return self.scalar_multiply(other)
        if isinstance(other, Vector):
            return self.multiply(other)
        else:
            raise TypeError("You can only multiply by a Vector or a scalar")

    def __rmul__(self, other: Vector | int | float) -> Vector:
        return self.__mul__(other)

    def __matmul__(self, other: Vector) -> float | int:
        return self.dot(other)

    def distance(self, other: Vector) -> float | int:
        return  self.subtract(other).magnitude

    def __eq__(self, value: object, /) -> bool:
        if not isinstance(value, Vector):
            return False
        return self.dimensions_values == value.dimensions_values

    def __bool__(self) -> bool:
        return any(self.dimensions_values)

    def __getitem__(self, item):
        return self.dimensions_values[item]

    def __len__(self) -> int:
        return len(self.dimensions_values)

    def __iter__(self) -> Iterator[float | int]:
        for dimension in self.dimensions_values:
            yield dimension

    def plot(self, ax: Axes | None = None, origin: Vector | None = None, **kwargs) -> Axes:
        if self.dimensions > 3:
            raise ValueError("You can only plot a vector with up to 3 dimensions")
        import matplotlib.pyplot as plt
        if ax is None:
            ax = plt.gca()
        if ax.name not in ("3d", "rectilinear"):
            raise ValueError("Axes must have the same dimensions as vector")
        if origin is None:
            origin = Vector(*([0] * self.dimensions))
        kwargs.setdefault("angles", "xy")
        kwargs.setdefault("scale_units", "xy")
        kwargs.setdefault("scale", 1)
        if origin.dimensions != self.dimensions:
            raise ValueError("Origin must have the same dimensions as vector")

        ax.quiver(*origin, *self, **kwargs)

        ax.update_datalim([origin.dimensions_values, (origin + self).dimensions_values])
        ax.autoscale_view()
        return ax


    @property
    def dimensions(self) -> int:
        return len(self)

    @property
    def sum_of_squares(self):
        return self.dot(self)

    @property
    def magnitude(self):
        return math.sqrt(self.sum_of_squares)

    @classmethod
    def sum(cls, *vectors: Vector) -> Vector:
        return sum(vectors, start=Vector(*([0] * len(vectors[0].dimensions_values))))

    @classmethod
    def mean(cls, *vectors: Vector) -> Vector:
        vectors_sum = cls.sum(*vectors)
        return vectors_sum.scalar_multiply(1/len(vectors))
