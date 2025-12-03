from utils import sigmoid
from vector import Vector
from matrix import Matrix, Direction
from model import Model

neuron_num = 16

class FCN(Model):
    # 用我自己写的基础库来实现
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes

        # 定义三层全连接层的权重矩阵
        self.weights1 = Matrix(neuron_num, input_size, Direction.ROW)  # 第一层：输入到隐藏层1
        self.biases1 = Matrix(1, neuron_num, Direction.COLUMN)
        self.weights2 = Matrix(neuron_num, neuron_num, Direction.ROW)      # 第二层：隐藏层1到隐藏层2
        self.biases2 = Matrix(1, neuron_num, Direction.COLUMN)
        self.weights3 = Matrix(num_classes, neuron_num, Direction.ROW)  # 第三层：隐藏层2到输出层
        self.biases3 = Matrix(1, num_classes, Direction.COLUMN)

        # 记录每一层的输入输出，用于反向传播
        self.input = None
        self.hidden1_input = None
        self.hidden1_output = None
        self.hidden2_input = None
        self.hidden2_output = None
        self.output_input = None
        self.output = None

    def set_weights(self, weights, biases):
        self.weights1 = weights['weights1']
        self.weights2 = weights['weights2']
        self.weights3 = weights['weights3']
        self.biases1 = biases['biases1']
        self.biases2 = biases['biases2']
        self.biases3 = biases['biases3']

    def get_weights(self):
        return {
            'weights': {
                'weights1': self.weights1,
                'weights2': self.weights2,
                'weights3': self.weights3
            },
            'biases': {
                'biases1': self.biases1,
                'biases2': self.biases2,
                'biases3': self.biases3
            }
        }

    def random_weights(self):
        # 初始化权重（这里简单初始化为小随机数）
        import random
        for i in range(neuron_num):
            for j in range(self.input_size):
                self.weights1[i][j] = random.uniform(-0.1, 0.1)
        for i in range(neuron_num):
            for j in range(neuron_num):
                self.weights2[i][j] = random.uniform(-0.1, 0.1)
        for i in range(self.num_classes):
            for j in range(neuron_num):
                self.weights3[i][j] = random.uniform(-0.1, 0.1)
        for i in range(neuron_num):
            self.biases1[0][i] = random.uniform(-0.1, 0.1)
        for i in range(neuron_num):
            self.biases2[0][i] = random.uniform(-0.1, 0.1)
        for i in range(self.num_classes):
            self.biases3[0][i] = random.uniform(-0.1, 0.1)

    def forward(self, x: Matrix) -> Matrix:
        if x.dimensions != self.input_size:
            raise ValueError('Input vector size must match network input size')
        if x.vector_num != 1:
            raise ValueError('SGD mode only supports single sample input (vector_num=1)')

        # 前向传播
        self.input = x
        # 输入层到隐藏层1
        # print(self.weights1)
        # print(x)
        self.hidden1_input = self.weights1 * x
        # 应用偏置
        # print(self.hidden1_input)
        self.hidden1_input[0] += self.biases1[0]
        # 应用激活函数（sigmoid）
        self.hidden1_output = self.hidden1_input.sigmoid()

        # 隐藏层1到隐藏层2
        self.hidden2_input = self.weights2 * self.hidden1_output
        # 应用偏置
        self.hidden2_input[0] += self.biases2[0]
        # 应用激活函数（sigmoid）
        self.hidden2_output = self.hidden2_input.sigmoid()

        # 隐藏层2到输出层
        self.output_input = self.weights3 * self.hidden2_output
        # 应用偏置
        self.output_input[0] += self.biases3[0]
        # 应用激活函数（sigmoid）
        self.output = self.output_input.sigmoid()

        return self.output

    def predict(self, x: Matrix) -> int:
        output = self.forward(x)[0]
        # 选择输出中值最大的索引作为预测类别
        predicted_class = 0
        max_value = output[0]
        for i in range(1, self.num_classes):
            if output[i] > max_value:
                max_value = output[i]
                predicted_class = i
        return predicted_class

    """
    dy_hat: dL/dy^hat, 单个样本的梯度
    learning_rate: 学习率
    反向传播，更新权重和偏置
    pd(x): dL/dZ^(x), Z^(x)为第x层的加权输入
    递推式: pd(x-1) = pd(x) * da^(x-1)/dZ^(x-1)
    例如使用sigmoid激活函数: da^(x-1)/dZ^(x-1) = σ[Z^(x-1)] * (1 - σ[Z^(x-1)]) = a^(x-1) * [1 - a^(x-1)] = sigmoid_derivative(Z^(x-1))
    """
    def backward(self, dy_hat, learning_rate: float):
        if self.output is None or self.hidden2_output is None or self.hidden1_output is None or self.input is None:
            raise ValueError("Forward pass must be called before backward.")
        
        # 1. 计算 pd3 (输出层 delta)
        pd3 = Matrix(1, self.num_classes, Direction.COLUMN)
        for j in range(self.num_classes):
            pd3[0][j] = dy_hat[j] * self.output[0][j] * (1 - self.output[0][j])

        # 2. 计算 pd2 (隐藏层2 delta)
        pd2 = Matrix(1, neuron_num, Direction.COLUMN)
        for j in range(neuron_num):
            sum_weighted_delta = 0.0
            for k in range(self.num_classes):
                sum_weighted_delta += pd3[0][k] * self.weights3[k][j]
            pd2[0][j] = sum_weighted_delta * self.hidden2_output[0][j] * (1 - self.hidden2_output[0][j])

        # 3. 计算 pd1 (隐藏层1 delta)
        pd1 = Matrix(1, neuron_num, Direction.COLUMN)
        for j in range(neuron_num):
            sum_weighted_delta = 0.0
            for k in range(neuron_num):
                sum_weighted_delta += pd2[0][k] * self.weights2[k][j]
            pd1[0][j] = sum_weighted_delta * self.hidden1_output[0][j] * (1 - self.hidden1_output[0][j])

        # 4. 更新权重和偏置
        
        # 更新 weights3 和 biases3
        for i in range(self.num_classes):
            for j in range(neuron_num):
                self.weights3[i][j] -= learning_rate * pd3[0][i] * self.hidden2_output[0][j]
            self.biases3[0][i] -= learning_rate * pd3[0][i]

        # 更新 weights2 和 biases2
        for i in range(neuron_num):
            for j in range(neuron_num):
                self.weights2[i][j] -= learning_rate * pd2[0][i] * self.hidden1_output[0][j]
            self.biases2[0][i] -= learning_rate * pd2[0][i]

        # 更新 weights1 和 biases1
        for i in range(neuron_num):
            for j in range(self.input_size):
                self.weights1[i][j] -= learning_rate * pd1[0][i] * self.input[0][j]
            self.biases1[0][i] -= learning_rate * pd1[0][i]

    def compute_gradients(self, dy_hat):
        if self.output is None or self.hidden2_output is None or self.hidden1_output is None or self.input is None:
            raise ValueError("Forward pass must be called before backward.")
        
        # 1. 计算 pd3 (输出层 delta)
        pd3 = Matrix(1, self.num_classes, Direction.COLUMN)
        for j in range(self.num_classes):
            pd3[0][j] = dy_hat[j] * self.output[0][j] * (1 - self.output[0][j])

        # 2. 计算 pd2 (隐藏层2 delta)
        pd2 = Matrix(1, neuron_num, Direction.COLUMN)
        for j in range(neuron_num):
            sum_weighted_delta = 0.0
            for k in range(self.num_classes):
                sum_weighted_delta += pd3[0][k] * self.weights3[k][j]
            pd2[0][j] = sum_weighted_delta * self.hidden2_output[0][j] * (1 - self.hidden2_output[0][j])

        # 3. 计算 pd1 (隐藏层1 delta)
        pd1 = Matrix(1, neuron_num, Direction.COLUMN)
        for j in range(neuron_num):
            sum_weighted_delta = 0.0
            for k in range(neuron_num):
                sum_weighted_delta += pd2[0][k] * self.weights2[k][j]
            pd1[0][j] = sum_weighted_delta * self.hidden1_output[0][j] * (1 - self.hidden1_output[0][j])

        # 4. 计算梯度
        grads = {}
        
        # weights3 和 biases3 梯度
        w3_grad = Matrix(self.num_classes, neuron_num, Direction.ROW)
        b3_grad = Matrix(1, self.num_classes, Direction.COLUMN)
        for i in range(self.num_classes):
            for j in range(neuron_num):
                w3_grad[i][j] = pd3[0][i] * self.hidden2_output[0][j]
            b3_grad[0][i] = pd3[0][i]
        grads['weights3'] = w3_grad
        grads['biases3'] = b3_grad

        # weights2 和 biases2 梯度
        w2_grad = Matrix(neuron_num, neuron_num, Direction.ROW)
        b2_grad = Matrix(1, neuron_num, Direction.COLUMN)
        for i in range(neuron_num):
            for j in range(neuron_num):
                w2_grad[i][j] = pd2[0][i] * self.hidden1_output[0][j]
            b2_grad[0][i] = pd2[0][i]
        grads['weights2'] = w2_grad
        grads['biases2'] = b2_grad

        # weights1 和 biases1 梯度
        w1_grad = Matrix(neuron_num, self.input_size, Direction.ROW)
        b1_grad = Matrix(1, neuron_num, Direction.COLUMN)
        for i in range(neuron_num):
            for j in range(self.input_size):
                w1_grad[i][j] = pd1[0][i] * self.input[0][j]
            b1_grad[0][i] = pd1[0][i]
        grads['weights1'] = w1_grad
        grads['biases1'] = b1_grad
        
        return grads

    def apply_gradients(self, grads, learning_rate):
        # 更新 weights3 和 biases3
        w3_grad = grads['weights3']
        b3_grad = grads['biases3']
        for i in range(self.num_classes):
            for j in range(neuron_num):
                self.weights3[i][j] -= learning_rate * w3_grad[i][j]
            self.biases3[0][i] -= learning_rate * b3_grad[0][i]

        # 更新 weights2 和 biases2
        w2_grad = grads['weights2']
        b2_grad = grads['biases2']
        for i in range(neuron_num):
            for j in range(neuron_num):
                self.weights2[i][j] -= learning_rate * w2_grad[i][j]
            self.biases2[0][i] -= learning_rate * b2_grad[0][i]

        # 更新 weights1 和 biases1
        w1_grad = grads['weights1']
        b1_grad = grads['biases1']
        for i in range(neuron_num):
            for j in range(self.input_size):
                self.weights1[i][j] -= learning_rate * w1_grad[i][j]
            self.biases1[0][i] -= learning_rate * b1_grad[0][i]

