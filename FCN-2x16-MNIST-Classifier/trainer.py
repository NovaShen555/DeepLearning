
from model import Model
from matrix import Matrix, Direction
import datetime
import pickle
import os
from multiprocessing import Pool

def worker_task(args):
    model, weights, inputs, target, criterion = args
    # 恢复权重
    model.set_weights(weights['weights'], weights['biases'])
    
    # 构造输入
    input_matrix = Matrix(1, len(inputs), Direction.COLUMN)
    for i in range(len(inputs)):
        input_matrix[0][i] = inputs[i]
        
    # 构造目标
    num_classes = model.num_classes if hasattr(model, 'num_classes') else 10
    targets_matrix = Matrix(1, num_classes, Direction.COLUMN)
    targets_matrix[0][target] = 1
    
    # Forward
    outputs = model.forward(input_matrix)
    
    # Loss
    loss = criterion(outputs, targets_matrix)
    
    # Backward
    dy_hat = (outputs + targets_matrix * -1) * 2
    grads = model.compute_gradients(dy_hat[0])
    
    return grads, loss

class Trainer(object):
    def __init__(self, model: Model, data_loader, criterion, optimizer, learning_rate):
        self.model = model
        self.data_loader = data_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.learning_rate = learning_rate

    def save_model(self, num_epochs):
        # 获取当前时间
        now = datetime.datetime.now()
        time_str = now.strftime("%Y%m%d_%H%M%S")
        
        # 获取样本数
        num_samples = self.data_loader.num_samples
        
        # 构建文件名
        filename = f"{time_str}-{num_epochs}-{num_samples}.pkl"
        
        # 获取模型权重
        if hasattr(self.model, 'get_weights'):
            weights_data = self.model.get_weights()
            
            # 保存到文件
            with open(filename, 'wb') as f:
                pickle.dump(weights_data, f)
            
            print(f"Model saved to {filename}")
        else:
            print("Model does not support saving weights (no get_weights method)")

    def train_parallel(self, num_epochs, num_workers):
        print(f"Training with {num_workers} workers...")
        # 注意：在 Windows 上，Pool 必须在 if __name__ == '__main__' 保护下创建，
        # 但这里是在方法内部，只要调用者在 main block 中即可。
        with Pool(processes=num_workers) as pool:
            for epoch in range(num_epochs):
                total_loss = 0.0
                batch_count = 0
                
                iterator = iter(self.data_loader)
                
                while True:
                    batch_samples = []
                    try:
                        for _ in range(num_workers):
                            batch_samples.append(next(iterator))
                    except StopIteration:
                        pass
                    
                    if not batch_samples:
                        break
                    
                    # 准备任务
                    current_weights = self.model.get_weights()
                    tasks = []
                    for inputs, targets in batch_samples:
                        # inputs: (1, 784) list, targets: (1,) list
                        tasks.append((self.model, current_weights, inputs[0], targets[0], self.criterion))
                    
                    # 并行执行
                    results = pool.map(worker_task, tasks)
                    
                    # 聚合梯度
                    avg_grads = None
                    batch_loss = 0.0
                    
                    for grads, loss in results:
                        batch_loss += loss
                        if avg_grads is None:
                            avg_grads = grads
                        else:
                            for key in grads:
                                avg_grads[key] = avg_grads[key] + grads[key]
                    
                    # 平均
                    real_batch_size = len(results)
                    for key in avg_grads:
                        avg_grads[key] = avg_grads[key] * (1.0 / real_batch_size)
                        
                    # 更新模型
                    self.model.apply_gradients(avg_grads, self.learning_rate)
                    
                    total_loss += batch_loss
                    batch_count += real_batch_size
                
                avg_loss = total_loss / batch_count if batch_count > 0 else 0
                print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")
                
        self.save_model(num_epochs)

    def train(self, num_epochs, num_workers=1):
        if num_workers > 1:
            self.train_parallel(num_epochs, num_workers)
            return

        for epoch in range(num_epochs):
            example_outputs = None
            example_targets = None
            total_loss = 0.0
            for batch_idx, (inputs, targets) in enumerate(self.data_loader):
                
                input_matrix = Matrix(1, len(inputs[0]), Direction.COLUMN)
                for i in range(len(inputs[0])):
                    input_matrix[0][i] = inputs[0][i]
                
                # 前向传播
                outputs = self.model.forward(input_matrix)

                # print("Outputs:", outputs[0])
                example_outputs = outputs[0]
                targets_matrix = Matrix(1, len(outputs[0]), Direction.COLUMN)
                targets_matrix[0][targets[0]] = 1
                # print("Targets:", targets_matrix[0])
                example_targets = targets_matrix[0]
                # 计算损失
                loss = self.criterion(outputs, targets_matrix)
                total_loss += loss

                # 现在我还没有实现基于参数对象的反向传播, 先使用全局的硬算代替
                # # 反向传播和优化
                # self.optimizer.zero_grad()
                # loss.backward()
                # self.optimizer.step()

                # 计算单样本的梯度
                dy_hat = (outputs + targets_matrix * -1) * 2  # dL/dy^hat for MSELoss
                # print("dy_hat[0]", dy_hat[0])
                self.model.backward(dy_hat[0], self.learning_rate)

            avg_loss = total_loss / len(self.data_loader)
            print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")
            if epoch % 10 == 9:
                print("Example output:", example_outputs)
                print("Example target:", example_targets)
        
        # 训练结束后保存模型
        self.save_model(num_epochs)