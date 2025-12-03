from __future__ import annotations

import copy
from enum import Enum

from vector import Vector


class Direction(Enum):
    ROW = 'row'
    COLUMN = 'column'

class Matrix:
    def __init__(self, vector_num: int, dimensions: int, direction: Direction = Direction.ROW):
        self.vector_num = vector_num
        self.dimensions = dimensions
        self.direction = direction
        self.vectors = [Vector(dimensions) for _ in range(vector_num)]

    def __getitem__(self, index) -> Vector:
        return self.vectors[index]

    def __setitem__(self, index, value):
        self.vectors[index] = value

    def __str__(self) -> str:
        matrix_str = f"Matrix ({self.vector_num} x {self.dimensions}, direction: {self.direction}):\n"
        # for vec in self.vectors:
            # matrix_str += str(vec) + "\n"
        return matrix_str

    def __add__(self, other: Matrix) -> Matrix:
        if self.vector_num != other.vector_num or self.dimensions != other.dimensions:
            raise ValueError('Matrix dimensions must match for addition')
        if self.direction != other.direction:
            raise ValueError('Matrix directions must match for addition')
        res = Matrix(self.vector_num, self.dimensions, self.direction)
        for i in range(self.vector_num):
            res.vectors[i] = self.vectors[i] + other.vectors[i]
        return res

    def __sub__(self, other):
        raise TypeError("use __add__ and __mul__ instead")

    def __mul__(self, other: Matrix|float|int) -> Matrix:
        if isinstance(other, Matrix):
            if self.direction != Direction.ROW or other.direction != Direction.COLUMN:
                raise ValueError('Matrix multiplication requires first matrix to be ROW and second to be COLUMN')
            if self.dimensions != other.dimensions:
                raise ValueError('Vector dimensions do not align for multiplication')
            # 方向为COLUMN
            res = Matrix(other.vector_num, self.vector_num, Direction.COLUMN)
            for i in range(self.vector_num):
                for j in range(other.vector_num):
                    res.vectors[j][i] = self.vectors[i] * other.vectors[j]
            return res
        elif isinstance(other, (float, int)):
            res = Matrix(self.vector_num, self.dimensions, self.direction)
            for i in range(self.vector_num):
                res.vectors[i] = self.vectors[i] * other
            return res
        else:
            return NotImplemented

    def __truediv__(self, other):
        raise TypeError("matrix can not be divided")

    def __call__(self, *args, **kwargs):
        raise TypeError("matrix can not be called")

    """
    转置矩阵，将行向量矩阵转换为列向量矩阵，反之亦然。
    返回一个新的 Matrix 对象，方向与原矩阵相反。
    """
    def T(self) -> Matrix:
        new_direction = Direction.COLUMN if self.direction == Direction.ROW else Direction.ROW
        transposed = Matrix(self.dimensions, self.vector_num, new_direction)
        for i in range(self.vector_num):
            transposed[i] = copy.deepcopy(self.vectors[i])
        return transposed

    """
    当前矩阵为列向量矩阵时，计算其关于一个向量的线性组合。
    coefficients: 线性组合的系数向量，其维度应与矩阵的向量数量相同。
    返回一个新的 Vector 对象，表示线性组合的结果。
    意思是(c1, c2, ..., cn) * (v1, v2, ..., vn)^T = (c1*v1 + c2*v2 + ... + cn*vn)^T
    用于transform中的attention的某个机制
    """
    def linear_combination(self, coefficients: Vector) -> Vector:
        if self.direction != Direction.COLUMN:
            raise ValueError('Matrix directions must be COLUMN for linear combination')
        if self.vector_num != coefficients.dimensions:
            raise ValueError('Matrix vector_num must match coefficients dimensions for linear combination')
        res = Vector(self.dimensions)
        for i in range(self.vector_num):
            res = res + (self.vectors[i] * coefficients[i])
        return res

    def sigmoid(self) -> Matrix:
        """对矩阵中的每个元素应用 sigmoid 激活函数，返回一个新的矩阵。"""
        res = Matrix(self.vector_num, self.dimensions, self.direction)
        for i in range(self.vector_num):
            res.vectors[i] = self.vectors[i].sigmoid()
        return res

