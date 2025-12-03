import os
import pickle
import glob
from FCN import FCN
from dataLoader import DataLoader, load_images, load_labels
from matrix import Matrix, Direction

def load_latest_model():
    # 查找所有 .pkl 文件
    files = glob.glob("*.pkl")
    if not files:
        print("No model files found.")
        return None, None
    
    # 按修改时间排序，取最新的
    latest_file = max(files, key=os.path.getctime)
    print(f"Loading model from {latest_file}...")
    
    with open(latest_file, 'rb') as f:
        weights_data = pickle.load(f)
        
    return latest_file, weights_data

def evaluate():
    filename, weights_data = load_latest_model()
    if filename is None:
        return

    # 解析文件名获取训练样本数
    # 格式: {时间}-{轮数}-{样本数}.pkl
    try:
        parts = filename.replace('.pkl', '').split('-')
        train_samples = int(parts[-1])
        print(f"Model was trained on {train_samples} samples.")
    except Exception as e:
        print(f"Could not parse training sample count from filename: {e}")
        # 默认值或者询问用户
        train_samples = 3000 # 假设默认值
        print(f"Using default training sample count: {train_samples}")

    # 初始化模型
    model = FCN(input_size=28*28, num_classes=10)
    model.set_weights(weights_data['weights'], weights_data['biases'])
    
    # 加载测试数据 (剩余的样本)
    print("Loading test data...")
    # 读取所有剩余数据
    test_images = load_images('train-images.idx3-ubyte', offset=train_samples)
    test_labels = load_labels('train-labels.idx1-ubyte', offset=train_samples)
    
    if not test_images:
        print("No test data found (maybe all data was used for training?).")
        return

    test_loader = DataLoader(test_images, test_labels, batch_size=1)
    print(f"Test set size: {len(test_loader)}")
    
    correct = 0
    total = 0
    
    print("Starting evaluation...")
    for i, (inputs, targets) in enumerate(test_loader):
        input_matrix = Matrix(1, len(inputs[0]), Direction.COLUMN)
        for j in range(len(inputs[0])):
            input_matrix[0][j] = inputs[0][j]
            
        prediction = model.predict(input_matrix)
        target = targets[0]
        
        if prediction == target:
            correct += 1
        total += 1
        
        if (i + 1) % 1000 == 0:
            print(f"Processed {i + 1}/{len(test_loader)} samples, Current Accuracy: {correct/total:.4f}")

    accuracy = correct / total
    print(f"Final Accuracy: {accuracy:.4f} ({correct}/{total})")

if __name__ == "__main__":
    evaluate()
