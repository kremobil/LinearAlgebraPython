from typing import List, Callable

from vector import Vector


class Matrix:

    @classmethod
    def from_list(cls, data: List[List[int|float]]) -> Matrix:
        return cls(*[Vector(*row) for row in data])

    @classmethod
    def from_shape(cls, rows: int, cols: int, entry_fn: Callable[[int, int], int|float] = lambda i, j: 0) -> Matrix:
        return cls(
            *[Vector(*[entry_fn(i, j) for j in range(cols)]) for i in range(rows)]
        )



    def __init__(self, *rows: Vector):
        if not all(isinstance(row, Vector) for row in rows):
            raise ValueError("All rows must be instances of Vector")
        if not all(len(row) == len(rows[0]) for row in rows):
            raise ValueError("All rows must have the same length")
        self.rows = rows

    def row(self, i: int) -> Vector:
        return self.rows[i]

    def col(self, j: int) -> Vector:
        return Vector(*[row[j] for row in self.rows])

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.rows), len(self.rows[0])

    @property
    def cols(self) -> tuple[Vector]:
        return tuple(Vector(*col) for col in zip(*self.rows))

    @property
    def T(self) -> Matrix:
        return Matrix(*self.cols)

    def __repr__(self):
        return f'Matrix([\n{"\n".join(map(lambda row: f"[{', '.join(map(str, row))}]", self.rows))}\n])'

    def __getitem__(self, item):
        if isinstance(item, int):
            return self.row(item)
        if isinstance(item, slice):
            return Matrix(*self.rows[item])
        if isinstance(item, tuple):
            if len(item) != 2:
                raise ValueError("Invalid index")
            row_idx, col_idx = item
            if isinstance(row_idx, int) and isinstance(col_idx, int):
                return self.row(row_idx)[col_idx]
            if isinstance(row_idx, int) and isinstance(col_idx, slice):
                return self.row(row_idx)[col_idx]
            if isinstance(row_idx, slice) and isinstance(col_idx, int):
                return Matrix(*[Vector(row[col_idx]) for row in self.rows[row_idx]])
            if isinstance(row_idx, slice) and isinstance(col_idx, slice):
                return Matrix(*[Vector(*row[col_idx]) for row in self.rows[row_idx]])
            raise TypeError("Invalid index")

    def add(self, other: Matrix) -> Matrix:
        if not isinstance(other, Matrix):
            raise TypeError("Invalid type for addition")

        if self.shape != other.shape:
            raise ValueError("Matrices must have the same shape")

        return Matrix(*[X + Y for X, Y in zip(self.rows, other.rows)])

    def __add__(self, other: Matrix) -> Matrix:
        return self.add(other)

    def subtract(self, other: Matrix) -> Matrix:
        if not isinstance(other, Matrix):
            raise TypeError("Invalid type for subtraction")

        if self.shape != other.shape:
            raise ValueError("Matrices must have the same shape")

        return Matrix(*[X - Y for X, Y in zip(self.rows, other.rows)])

    def __sub__(self, other: Matrix) -> Matrix:
        return self.subtract(other)

    def scalar_multiply(self, scalar: int | float) -> Matrix:
        if not isinstance(scalar, (int, float)):
            raise TypeError("Invalid type for scalar multiplication")
        return Matrix(*[row.scalar_multiply(scalar) for row in self.rows])

    def matrix_multiply(self, other: Matrix) -> Matrix:
        if not isinstance(other, Matrix):
            raise TypeError("Invalid type for matrix multiplication")

        if self.shape[1] != other.shape[0]:
            raise ValueError("Matrices must have compatible shapes for multiplication")

        return Matrix(*[Vector(*[X.dot(Y) for Y in other.cols]) for X in self.rows])

    def __mul__(self, other: Matrix | int | float) -> Matrix:
        if isinstance(other, (int, float)):
            return self.scalar_multiply(other)
        elif isinstance(other, Matrix):
            return self.matrix_multiply(other)
        else:
            raise TypeError("Invalid type for matrix multiplication")

    def __matmul__(self, other: Matrix) -> Matrix:
        if isinstance(other, Matrix):
            return self.matrix_multiply(other)
        else:
            raise TypeError("Invalid type for matrix multiplication")


A = Matrix.from_list(
[[1, 2, 3], [4, 5, 6]]
)

B = Matrix.from_list(
[[7, 8], [9, 10], [11, 12]]
)

C = A * B

print(A)
print(B)
print(C)