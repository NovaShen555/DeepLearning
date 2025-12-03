
from abc import ABC, abstractmethod

from matrix import Matrix

class Model(ABC):
    def __init__(self):
        pass

    @abstractmethod
    def forward(self, x: Matrix) -> Matrix:
        """
        前向传播
        """
        pass

    @abstractmethod
    def predict(self, x: Matrix) -> int:
        """
        预测
        """
        pass

    @abstractmethod
    def backward(self, dy_hat, learning_rate: float):
        """
        反向传播 (SGD模式)
        """
        pass

    @abstractmethod
    def compute_gradients(self, dy_hat):
        """
        计算梯度但不更新权重
        """
        pass

    @abstractmethod
    def apply_gradients(self, grads, learning_rate: float):
        """
        应用梯度更新权重
        """
        pass

    def get_weights(self):
        """
        获取模型权重
        """
        pass

    def set_weights(self, weights, biases):
        """
        设置模型权重
        """
        pass
