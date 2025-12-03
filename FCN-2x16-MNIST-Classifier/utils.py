from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matrix import Matrix

def sigmoid(x):
    """Compute the sigmoid activation function."""
    return 1 / (1 + math.e**(-x))

def sigmoid_derivative(x):
    """Compute the derivative of the sigmoid function."""
    sig = sigmoid(x)
    return sig * (1 - sig)

def relu(x):
    """Compute the ReLU activation function."""
    return max(0, x)

def relu_derivative(x):
    """Compute the derivative of the ReLU function."""
    return 1 if x > 0 else 0


class MSELoss:
    """
    均方误差损失函数（Mean Squared Error Loss）。
    L = 1/N * sum((y_pred - y_true)^2)
    """
    def __init__(self):
        # 初始化方法，MSELoss通常不需要额外的参数
        pass

    def __call__(self, y_pred: Matrix, y_true: Matrix) -> float:
        """
        核心方法：实现损失的计算逻辑。
        使得 MSELoss 的实例可以像函数一样被调用，例如: loss = criterion(y_pred, y_true)

        Args:
            y_pred: 模型的预测值（Matrix）。 batch_size x output_size
            y_true: 真实标签（Matrix）。 batch_size x output_size

        Returns:
            计算得到的损失值（float）。
        """
        if y_pred.dimensions != y_true.dimensions:
            raise ValueError("Prediction and true label dimensions must match.")

        batch_size = y_true.vector_num
        total_squared_error = 0.0

        # 计算每个样本的平方误差并累加
        for i in range(batch_size):
            error_vector = y_pred[i] - y_true[i]
            squared_error = error_vector * error_vector  # 点积，得到标量
            total_squared_error += squared_error

        # 求平均：1/N * sum(...)
        mse_loss = total_squared_error / batch_size
        return mse_loss
