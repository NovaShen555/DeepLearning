from __future__ import annotations

import copy

"""
实现了一个简单的一维数组类，支持基本的加法和减法操作，但不支持乘法、除法和调用操作。
"""
class Array:
    def __init__(self, size):
        self.size = size
        self.data = [0.0] * size

    def __getitem__(self, index) -> float:
        return self.data[index]

    def __setitem__(self, index, value):
        self.data[index] = value

    def __len__(self) -> int:
        return self.size

    def __str__(self) -> str:
        return str(self.data)

    def __add__(self, other: Array) -> Array:
        if self.size != other.size:
            raise ValueError('array size must match')
        res = Array(self.size)
        for i in range(self.size):
            res.data[i] = self.data[i] + other.data[i]
        return res

    def __sub__(self, other: Array) -> Array:
        if self.size != other.size:
            raise ValueError('array size must match')
        res = Array(self.size)
        for i in range(self.size):
            res.data[i] = self.data[i] - other.data[i]
        return res

    def __mul__(self, other: float|int) -> Array:
        if not isinstance(other, (float, int)):
            raise TypeError('array can only be multiplied by a scalar')
        res = Array(self.size)
        for i in range(self.size):
            res.data[i] = self.data[i] * other
        return res

    def __truediv__(self, other):
        raise TypeError("array can not be divided")

    def __call__(self, *args, **kwargs):
        raise TypeError("array can not be called")

    def __deepcopy__(self, memo):
        """
        实现 copy.deepcopy(array)
        """
        # 1. 避免循环引用（标准做法）
        # memo 用于存储已复制的对象，防止无限递归
        if id(self) in memo:
            return memo[id(self)]

        # 2. 创建一个新的 Array 实例
        # 注意：size 是 int (不可变)，直接传递即可
        new_array = Array(self.size)

        # 3. 记录新对象，用于循环引用检查
        memo[id(self)] = new_array

        # 4. 深度拷贝核心可变属性 self.data
        # 必须对内部列表进行深拷贝，确保新旧实例的 data 列表是独立的
        new_array.data = copy.deepcopy(self.data, memo)

        return new_array
