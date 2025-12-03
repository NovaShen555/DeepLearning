from __future__ import annotations

import copy

from my_array import Array
from utils import sigmoid

"""
实现了一个向量类，支持基本的向量运算，包括加法、减法和乘法（点积和标量乘法）。
不支持除法和调用操作。
"""
class Vector:
    def __init__(self, dimensions: int):
        self.dimensions = dimensions
        self.values = Array(dimensions)

    def __add__(self, other: Vector) -> Vector:
        if not isinstance(other, Vector):
            return NotImplemented('can only add Vector to Vector')
        if self.dimensions != other.dimensions:
            raise ValueError('vector dimensions must match')
        res = Vector(self.dimensions)
        res.values = self.values + other.values
        return res

    def __sub__(self, other: Vector) -> Vector:
        if not isinstance(other, Vector):
            return NotImplemented('can only subtract Vector from Vector')
        if self.dimensions != other.dimensions:
            raise ValueError('vector dimensions must match')
        res = Vector(self.dimensions)
        res.values = self.values - other.values
        return res

    """
    此处实现了向量的乘法操作，支持两种情况：
    1. 当另一个操作数是 Vector 类型时，执行点积运算，返回一个标量值。
    2. 当另一个操作数是标量（float 或 int）时，执行标量乘法，返回一个新的 Vector 对象。
    如果操作数既不是 Vector 也不是标量，则返回 NotImplemented。
    """
    def __mul__(self, other: Vector|float|int) -> Vector|float:
        # 执行点积运算
        if isinstance(other, Vector):
            if self.dimensions != other.dimensions:
                raise ValueError('Vector dimensions must match for dot product')
            res_float = 0.0
            for i in range(self.dimensions):
                res_float += self.values[i] * other.values[i]
            return res_float

        # 执行标量乘法
        elif isinstance(other, (float, int)):
            res_vector = Vector(self.dimensions)
            res_vector.values = self.values * other  # 假设 Array 支持
            return res_vector

        # 既不是 Vector 也不是标量，抛出 NotImplemented
        else:
            return NotImplemented

    def __len__(self) -> int:
        return self.dimensions

    def __str__(self) -> str:
        return "dimensions: " + str(self.dimensions) + ", " + str(self.values)

    def __truediv__(self, other):
        raise TypeError("Vector can not be divided")

    def __call__(self, *args, **kwargs):
        raise TypeError("Vector can not be called")

    def __getitem__(self, item) -> float:
        return self.values[item]

    def __setitem__(self, key, value):
        self.values[key] = value

    def __deepcopy__(self, memo):
        """实现 copy.deepcopy(vector)"""

        # memo 用于避免循环引用，确保每个对象只复制一次
        memo[id(self)] = self

        # 创建一个新的 Vector 实例
        new_vector = Vector(self.dimensions)

        # 深度复制可变容器：调用 Array 的深拷贝方法
        new_vector.values = copy.deepcopy(self.values, memo)

        return new_vector

    def sigmoid(self) -> Vector:
        """对向量的每个元素应用 sigmoid 激活函数，返回一个新的 Vector 对象。"""
        res = Vector(self.dimensions)
        for i in range(self.dimensions):
            res[i] = sigmoid(self[i])
        return res

